"""Plan phase 4 — control over a tree: G7 subtree level floor, G8 sibling
breaker, the narrowing-only property, L3 stop status."""
from __future__ import annotations

import asyncio
import random
from typing import AsyncIterator

import pytest

from axor_core import ChildRole, GovernedSession, presets
from axor_core.capability.executor import CapabilityExecutor
from axor_core.contracts.acceptance import AcceptanceSpec
from axor_core.contracts.degradation import DegradationLevel
from axor_core.contracts.invokable import Invokable
from axor_core.contracts.result import ExecutorEvent, ExecutorEventKind
from axor_core.contracts.trace import TraceConfig, TraceEventKind
from axor_core.kernel.control import (
    Control, at_least_as_narrow, floor_denial, floor_for, narrow, raise_floor,
    sibling_trip, subtree_stop_status,
)
from tests.conftest import EchoExecutor
from tests.node.test_acceptance import EVAL, _Runner

R, L = int(DegradationLevel.RESTRICTED), int(DegradationLevel.LOCKED)


# ── G7 ───────────────────────────────────────────────────────────────────────


def test_a_floor_on_a_subtree_root_binds_its_descendants_only():
    floors = {"lead": R}
    assert floor_for(floors, ("root", "lead", "worker")) == R
    assert floor_for(floors, ("root", "other")) == 0
    assert floor_for({"root": L, "lead": R}, ("root", "lead")) == L


def test_a_floor_is_raised_never_lowered_at_the_adapter():
    assert raise_floor(R, L) == (L, False)
    assert raise_floor(L, R) == (L, True)


def test_floor_denials():
    assert floor_denial(R, "bash") and floor_denial(R, "write")
    assert floor_denial(R, "read") is None and floor_denial(R, "web_fetch") is None
    assert floor_denial(L, "web_fetch") and floor_denial(L, "read") is None
    assert floor_denial(int(DegradationLevel.CAUTIOUS), "bash") is None


class _Floors:
    """A plane adapter offering only floors."""

    def __init__(self, floors):
        self.floors = floors
        self.asked: list = []

    def take_excision(self, provenance):
        return None

    def take_injection(self):
        return None

    def budget_cap_calls(self):
        return None

    def level_floor(self, path):
        self.asked.append(tuple(path))
        return floor_for(self.floors, path)


@pytest.mark.asyncio
async def test_the_kernel_applies_the_floor_at_every_intent():
    parent = EchoExecutor(tool_calls=[("bash", {"command": "ls"}), ("read", {"path": "a"})])
    directives = _Floors({})
    directives.level_floor = lambda path: (directives.asked.append(tuple(path)) or R)
    sess = GovernedSession(executor=parent, capability_executor=CapabilityExecutor(),
                           trace_config=TraceConfig(local_only=True, persist_inputs=False),
                           directives=directives)
    await sess.run("work", policy=presets.get("federated"))
    floored = [str(getattr(e, "reason", "")) for t in sess.all_traces() for e in t.events
               if type(e).__name__ == "IntentDeniedEvent" and "level floor" in
               str(getattr(e, "reason", ""))]
    assert len(floored) == 1 and "'bash'" in floored[0]
    assert directives.asked and directives.asked[0][-1]


# ── G8 ───────────────────────────────────────────────────────────────────────


class _Stage(Invokable):
    """Fast children answer at once; a child asked to be slow hangs."""

    def __init__(self) -> None:
        self.cancelled = 0

    def artifact_digest(self, node_id: str) -> str:
        return "sha:x"

    async def stream(self, envelope) -> AsyncIterator[ExecutorEvent]:
        if "slow" in envelope.task:
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
        yield ExecutorEvent(kind=ExecutorEventKind.TEXT, payload={"text": "done"},
                            node_id=envelope.node_id)
        yield ExecutorEvent(kind=ExecutorEventKind.STOP, payload={"usage": {}},
                            node_id=envelope.node_id)


def _stage(k, passed=False):
    child = _Stage()
    role = ChildRole("coder", executor=None,
                     accept=AcceptanceSpec(kind="command", eval_ref=EVAL,
                                           command="pytest -q", on_reject="drop"),
                     acceptor=_Runner(passed=passed))
    children = [{"task": "fast one", "role": "coder", "task_id": "a"},
                {"task": "fast two", "role": "coder", "task_id": "b"},
                {"task": "slow three", "role": "coder", "task_id": "c"},
                {"task": "slow four", "role": "coder", "task_id": "d"}]
    parent = EchoExecutor(tool_calls=[("spawn_child", {"children": children})])
    sess = GovernedSession(executor=parent, capability_executor=CapabilityExecutor(),
                           child_executor=child, child_roles=[role], sibling_breaker=k,
                           max_parallel_children=4,
                           trace_config=TraceConfig(local_only=True, persist_inputs=False))
    nodes: list = []
    make = sess._make_node
    sess._make_node = lambda *a, **kw: nodes.append(make(*a, **kw)) or nodes[-1]
    return sess, child, nodes


def _events(sess, kind):
    return [e for t in sess.all_traces() for e in t.events if getattr(e, "kind", None) is kind]


@pytest.mark.asyncio
async def test_k_rejected_siblings_stop_the_stage():
    sess, child, nodes = _stage(k=2)
    await asyncio.wait_for(sess.run("orchestrate", policy=presets.get("federated")), 10)
    [trip] = _events(sess, TraceEventKind.SIBLING_BREAKER_TRIPPED)
    assert trip.payload["k"] == 2 and trip.payload["stopped"] == [2, 3]
    assert child.cancelled == 2
    ledger = nodes[0].assignments
    for task in ("c", "d"):   # stopped children produced no result: fenced
        assert ledger.state(task).fenced == frozenset({1})


@pytest.mark.asyncio
async def test_accepted_siblings_do_not_trip_it():
    sess, child, _ = _stage(k=2, passed=True)
    task = asyncio.ensure_future(sess.run("orchestrate", policy=presets.get("federated")))
    await asyncio.sleep(0.5)
    assert not _events(sess, TraceEventKind.SIBLING_BREAKER_TRIPPED)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def test_sibling_trip_counts():
    assert not sibling_trip(["rejected"], 2)
    assert sibling_trip(["rejected", "ok", "restricted"], 2)
    assert not sibling_trip(["rejected"] * 5, None)


# ── no automatic path loosens a control coordinate ──────────────────────────


def _random_control(rng):
    return Control(stopped=rng.random() < 0.2, paused=rng.random() < 0.3,
                   budget_cap=rng.choice([None, 0, 5, 20, 100]),
                   level_floor=rng.randrange(0, 5),
                   broken=frozenset(rng.sample(["a", "b", "c"], rng.randrange(0, 3))))


def test_every_automatic_signal_only_narrows():
    """Property: folding any sequence of automatic signals with ``narrow``
    leaves every coordinate at least as restricted as before each step."""
    rng = random.Random(7)
    for _ in range(500):
        state = _random_control(rng)
        for _ in range(rng.randrange(1, 8)):
            nxt = narrow(state, _random_control(rng))
            assert at_least_as_narrow(nxt, state)
            state = nxt
    assert not at_least_as_narrow(Control(budget_cap=10), Control(budget_cap=5))
    assert not at_least_as_narrow(Control(), Control(level_floor=R))


# ── L3 ───────────────────────────────────────────────────────────────────────


def test_a_stopped_subtree_with_one_unreachable_node_is_unknown():
    now = 1000.0
    nodes = {"a": ("drained", now - 1), "b": ("drained", now - 2), "c": ("applied", now - 90)}
    assert subtree_stop_status(nodes, now, stale_after=30) == "unknown"


def test_subtree_stop_status_is_its_slowest_node():
    now = 1000.0
    assert subtree_stop_status({"a": ("drained", now), "b": ("applied", now)}, now, 30) == "applied"
    assert subtree_stop_status({"a": ("drained", now)}, now, 30) == "drained"
    assert subtree_stop_status({"a": ("running", now), "b": ("drained", now)}, now, 30) == "running"
    assert subtree_stop_status({}, now, 30) == "unknown"


# ── G9 ───────────────────────────────────────────────────────────────────────

from axor_core.kernel.control import child_slice, slice_refund  # noqa: E402
from tests.node.test_budget_cap_runtime import _Handler  # noqa: E402


def test_slices_are_even_shares_of_what_is_left():
    assert child_slice(None, 3) is None
    assert child_slice(10, 4, siblings=3) == 2
    assert child_slice(10, 4, requested=1) == 1
    assert child_slice(5, 9) == 0
    assert slice_refund(4, 1) == 3 and slice_refund(4, None) == 0 and slice_refund(4, 9) == 0


class _Cap(_Floors):
    def __init__(self, cap):
        super().__init__({})
        self.cap = cap

    def budget_cap_calls(self):
        return self.cap

    level_floor = None  # type: ignore[assignment]


async def _sliced(child_reads: int, cap: int = 4):
    cap_ex = CapabilityExecutor()
    cap_ex.register(_Handler("read"))
    parent = EchoExecutor(tool_calls=[("spawn_child", {"task": "look around"}),
                                      ("read", {"path": "p"})])
    child = EchoExecutor(tool_calls=[("read", {"path": f"c{i}"}) for i in range(child_reads)])
    directives = _Cap(cap)
    directives.__dict__.pop("level_floor", None)
    sess = GovernedSession(executor=parent, capability_executor=cap_ex, child_executor=child,
                           directives=directives,
                           trace_config=TraceConfig(local_only=True, persist_inputs=False))
    nodes: list = []
    make = sess._make_node
    sess._make_node = lambda *a, **kw: nodes.append(make(*a, **kw)) or nodes[-1]
    await sess.run("orchestrate", policy=presets.get("federated"))
    return sess, nodes[0]


def _budget_denials(sess):
    return [str(getattr(e, "reason", "")) for t in sess.all_traces() for e in t.events
            if type(e).__name__ == "IntentDeniedEvent" and "call cap" in str(getattr(e, "reason", ""))]


@pytest.mark.asyncio
async def test_the_child_enforces_its_slice_and_the_parent_paid_for_it():
    sess, parent = await _sliced(child_reads=6, cap=4)
    slices = [e.payload for e in _events(sess, TraceEventKind.BUDGET_SLICE)]
    assert slices[0]["reserved"] == 4 and slices[1] == {
        "tool_use_id": slices[1]["tool_use_id"], "reserved": 0, "returned": 0, "used": 4}
    # the child stopped at its slice, and the parent had nothing left for its read
    assert len(_budget_denials(sess)) == 3
    assert parent.last_spent_calls == 4


@pytest.mark.asyncio
async def test_the_unspent_remainder_returns_to_the_parent():
    sess, parent = await _sliced(child_reads=1, cap=4)
    slices = [e.payload for e in _events(sess, TraceEventKind.BUDGET_SLICE)]
    assert slices[0]["reserved"] == 4 and slices[1]["returned"] == 3
    assert not _budget_denials(sess)
    assert parent.last_spent_calls == 2      # the child's one read + its own


def test_replay_folds_slices():
    """A parent that reserved a child's slice spends it in replay too: with a
    cap of 4 and 3 reserved, its second call is over the cap; once 2 come back,
    it is not."""
    from axor_core.kernel.events import Event, EventKind, Verdict
    from axor_core.kernel.replay import KernelConfig, replay

    def ev(seq, kind, verdict=None, **payload):
        return Event(seq=seq, node_id="p", kind=kind, ts="2026-12-10T00:00:00Z",
                     verdict=verdict, payload=payload)

    def call(seq):
        return ev(seq, EventKind.TOOL_CALL, Verdict.PASS, tool="read", args={}, arg_refs={})

    cfg = KernelConfig(allowed_tools=frozenset({"read"}), budget_cap_calls=4)
    held = [ev(0, EventKind.BUDGET_SLICE, reserved=3, returned=0), call(1), call(2)]
    assert replay(held, cfg).steps[-1].reevaluated_verdict is Verdict.DENY
    back = [ev(0, EventKind.BUDGET_SLICE, reserved=3, returned=0),
            ev(1, EventKind.BUDGET_SLICE, reserved=0, returned=2), call(2), call(3)]
    assert replay(back, cfg).steps[-1].reevaluated_verdict is Verdict.PASS
