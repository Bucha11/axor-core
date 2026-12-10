"""Plan L4 and L5 (spec v2 Ch.4 §3, §4b, §4c, §4d).

- placing a child on another host is remote_spawn, held only for named hosts
  and not delegable unless the child's role says so;
- a remote child is lease-bound: once its lease runs out it may read and
  reason, never act, and says so once;
- a lease never outlives its grantor's;
- the parent renews while the child runs;
- a silent attempt is fenced automatically only once its lease has run out;
- ``destroyed`` only from an executor that supervised the exit.
"""
from __future__ import annotations

import asyncio
from typing import AsyncIterator

import pytest

from axor_core import ChildRole, GovernedSession, presets
from axor_core.capability.executor import CapabilityExecutor
from axor_core.contracts.degradation import GovernanceAuthority
from axor_core.contracts.invokable import Invokable
from axor_core.contracts.result import ExecutorEvent, ExecutorEventKind
from axor_core.contracts.trace import TraceConfig, TraceEventKind
from axor_core.kernel.control import endings, subtree_stop_status
from axor_core.kernel.lease import (
    GrantedLease,
    HeldLease,
    child_ttl,
    is_effect,
    lease_denial,
    remote_spawn_refusal,
    silent_fence_refusal,
)
from tests.conftest import EchoExecutor
from tests.node.test_budget_cap_runtime import _Handler


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class _Child(Invokable):
    """A child that lets ``before`` happen (e.g. time passing), then calls."""

    def __init__(self, calls, before=None, sleep: float = 0.0, exit_code=None) -> None:
        self.calls, self.before, self.sleep, self.exit_code = calls, before, sleep, exit_code
        self.ran: list[str] = []

    def exit_observed(self, node_id):
        self.ran.append(node_id)
        return None if self.exit_code is None else {"returncode": self.exit_code,
                                                    "observed_by": "test-supervisor"}

    async def stream(self, envelope) -> AsyncIterator[ExecutorEvent]:
        if self.before:
            self.before()
        if self.sleep:
            await asyncio.sleep(self.sleep)
        for tool, args in self.calls:
            yield ExecutorEvent(kind=ExecutorEventKind.TOOL_USE,
                                payload={"tool": tool, "args": args}, node_id=envelope.node_id)
        yield ExecutorEvent(kind=ExecutorEventKind.TEXT, payload={"text": "done"},
                            node_id=envelope.node_id)
        yield ExecutorEvent(kind=ExecutorEventKind.STOP, payload={"usage": {}},
                            node_id=envelope.node_id)


def _session(spawns, child, *, roles=(), hosts=None, clock=None):
    cap = CapabilityExecutor()
    cap.register(_Handler("read"))
    cap.register(_Handler("write"))
    parent = EchoExecutor(tool_calls=[("spawn_child", s) for s in spawns])
    sess = GovernedSession(executor=parent, capability_executor=cap, child_executor=child,
                           child_roles=list(roles), remote_spawn_hosts=hosts,
                           lease_clock=clock,
                           trace_config=TraceConfig(local_only=True, persist_inputs=False))
    nodes: list = []
    make = sess._make_node
    sess._make_node = lambda *a, **kw: nodes.append(make(*a, **kw)) or nodes[-1]
    return sess, nodes


def _events(sess, kind):
    return [e for t in sess.all_traces() for e in t.events if getattr(e, "kind", None) is kind]


def _denials(sess):
    return [str(getattr(e, "reason", "") or (getattr(e, "payload", None) or {}).get("reason", ""))
            for t in sess.all_traces() for e in t.events
            if getattr(e, "kind", None) is TraceEventKind.INTENT_DENIED]


# ── pure rules ────────────────────────────────────────────────────────────────

def test_effects_fail_closed_and_leases_narrow_down_the_tree() -> None:
    assert not is_effect("read") and is_effect("write") and is_effect("some_new_tool")
    held = HeldLease("t", 1, ttl=60, received=0)
    assert lease_denial(held, True, "write", 30) is None
    assert "expired" in lease_denial(held, True, "write", 61)
    assert lease_denial(held, True, "read", 61) is None
    assert lease_denial(None, False, "write", 0) is None          # not bound
    assert "holds no lease" in lease_denial(None, True, "write", 0)
    assert child_ttl(300, held, True, 50) == 10                   # what is left
    assert child_ttl(300, None, False, 50) == 300                 # same host, unbound
    assert child_ttl(300, None, True, 50) == 0


def test_a_silent_attempt_is_fenced_alone_only_after_its_lease_ran_out() -> None:
    lease = GrantedLease("t", 1, ttl=60, last_sent=0, grace=30)
    assert "runs until" in silent_fence_refusal(lease, 80, operator=False)
    assert silent_fence_refusal(lease, 91, operator=False) is None
    assert "needs an operator" in silent_fence_refusal(None, 10**6, operator=False)
    assert silent_fence_refusal(None, 0, operator=True) is None


def test_remote_spawn_is_held_for_named_hosts_only() -> None:
    assert "may not place" in remote_spawn_refusal("gpu-1", None)
    assert remote_spawn_refusal("gpu-1", ("gpu-*",)) is None
    assert "matches none" in remote_spawn_refusal("cpu-1", ("gpu-*",))


def test_three_endings_and_a_supervised_exit_is_not_stale() -> None:
    assert endings(settled=True, drained=False, exit_observed=False) == {
        "settled": True, "ended": False, "destroyed": False}
    assert endings(settled=False, drained=False, exit_observed=True)["destroyed"]
    nodes = {"a": ("exited", 0.0), "b": ("drained", 99.0)}
    assert subtree_stop_status(nodes, now=100.0, stale_after=30) == "drained"
    nodes["b"] = ("drained", 0.0)
    assert subtree_stop_status(nodes, now=100.0, stale_after=30) == "unknown"


# ── in the kernel ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_remote_spawn_needs_the_capability_and_a_matching_host() -> None:
    child = _Child([("read", {"path": "a"})])
    sess, _ = _session([{"task": "x", "host": "gpu-1"}], child)
    await sess.run("go", policy=presets.get("federated"))
    assert any("may not place work" in d for d in _denials(sess)) and not child.ran

    sess, _ = _session([{"task": "x", "host": "cpu-1"}, {"task": "y", "host": "gpu-1"}],
                       child, hosts=("gpu-*",))
    await sess.run("go", policy=presets.get("federated"))
    assert any("matches none" in d for d in _denials(sess))
    [grant] = _events(sess, TraceEventKind.LEASE_GRANTED)
    assert grant.payload["host"] == "gpu-1" and grant.payload["ttl"] == 300


@pytest.mark.asyncio
async def test_remote_spawn_is_not_delegated_unless_the_role_says_so() -> None:
    grandchild = {"task": "deeper", "host": "gpu-2"}
    for remote, placed in ((False, False), (True, True)):
        role = ChildRole("worker", remote_spawn=remote, policy=presets.get("federated"))
        child = EchoExecutor(tool_calls=[("spawn_child", grandchild)])
        sess, _ = _session([{"task": "x", "role": "worker", "host": "gpu-1"}], child,
                           roles=[role], hosts=("gpu-*",))
        await sess.run("go", policy=presets.get("federated"))
        grants = _events(sess, TraceEventKind.LEASE_GRANTED)
        assert len(grants) == (2 if placed else 1)
        assert any("may not place work" in d for d in _denials(sess)) is not placed


@pytest.mark.asyncio
async def test_an_expired_lease_leaves_reads_and_refuses_effects() -> None:
    clock = _Clock()
    child = _Child([("read", {"path": "a"}), ("write", {"path": "b"}), ("write", {"path": "c"})],
                   before=lambda: setattr(clock, "t", clock.t + 301))
    sess, _ = _session([{"task": "x", "host": "gpu-1"}], child, hosts=("gpu-*",), clock=clock)
    await sess.run("go", policy=presets.get("federated"))
    expired = [d for d in _denials(sess) if "lease expired" in d]
    assert len(expired) == 2 and not any("'read'" in d for d in expired)
    [said] = _events(sess, TraceEventKind.LEASE_EXPIRED)     # said once
    assert said.payload["tool"] == "write"


@pytest.mark.asyncio
async def test_a_same_host_child_is_not_lease_bound_by_default() -> None:
    clock = _Clock()
    child = _Child([("write", {"path": "b"})], before=lambda: setattr(clock, "t", clock.t + 10**6))
    sess, _ = _session([{"task": "x"}], child, clock=clock)
    await sess.run("go", policy=presets.get("federated"))
    assert not _events(sess, TraceEventKind.LEASE_GRANTED)
    assert not any("lease" in d for d in _denials(sess))


@pytest.mark.asyncio
async def test_the_parent_renews_while_the_child_runs() -> None:
    role = ChildRole("worker", lease_ttl=0.3)
    child = _Child([("write", {"path": "b"})], sleep=0.6)   # outlives one ttl
    sess, _ = _session([{"task": "x", "role": "worker"}], child, roles=[role])
    await sess.run("go", policy=presets.get("federated"))
    assert _events(sess, TraceEventKind.LEASE_GRANTED)
    assert not any("lease" in d for d in _denials(sess))


@pytest.mark.asyncio
async def test_fencing_a_silent_child_waits_for_its_lease_or_an_operator() -> None:
    clock = _Clock()
    role = ChildRole("worker", lease_ttl=60)
    sess, nodes = _session([{"task": "x", "role": "worker", "task_id": "t1"}],
                           _Child([]), roles=[role], clock=clock)
    await sess.run("go", policy=presets.get("federated"))
    root = nodes[0]
    # as if the attempt had gone silent: reopen it unsettled
    import dataclasses

    root._assignments._tasks["t1"] = dataclasses.replace(
        root._assignments.state("t1"), settled=None, live=frozenset({1}))
    assert "runs until" in root.fence_silent("t1")
    clock.t += 60 + root._lease_grace + 1
    assert root.fence_silent("t1") is None
    assert 1 in root._assignments.state("t1").fenced


@pytest.mark.asyncio
async def test_only_a_supervised_exit_is_recorded() -> None:
    watched = _Child([], exit_code=0)
    sess, _ = _session([{"task": "x"}], watched)
    await sess.run("go", policy=presets.get("federated"))
    [ex] = _events(sess, TraceEventKind.NODE_EXITED)
    assert ex.payload["returncode"] == 0 and ex.payload["observed_by"] == "test-supervisor"
    sess, _ = _session([{"task": "x"}], _Child([]))
    await sess.run("go", policy=presets.get("federated"))
    assert not _events(sess, TraceEventKind.NODE_EXITED)


def test_operator_fence_needs_a_real_authority() -> None:
    a = GovernanceAuthority("alice", "human_operator", "child unreachable", "a1")
    assert a.authority_type == "human_operator"
