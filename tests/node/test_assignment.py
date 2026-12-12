"""Tasks as attempts, messages as intents (spec v2 Ch.4 §4a, §2; plan G4 + L1)."""
from __future__ import annotations

import asyncio
import dataclasses
from typing import AsyncIterator

import pytest

from axor_core import GovernedSession, presets
from axor_core.capability.executor import CapabilityExecutor
from axor_core.contracts.assignment import Assignment
from axor_core.contracts.degradation import DegradationLevel
from axor_core.contracts.invokable import Invokable
from axor_core.contracts.result import ExecutorEvent, ExecutorEventKind
from axor_core.contracts.trace import (
    AssignmentFencedEvent,
    ChildSpawnedEvent,
    OrphanResultEvent,
    TraceConfig,
)
from axor_core.federation.gateway import FederationGateway
from axor_core.federation.signing import HmacSigner
from axor_core.kernel import assignment as k
from axor_core.kernel.events import EventKind
from axor_core.node.assignment import AssignmentBook
from axor_core.node.messaging import (
    InMemoryMessageBus,
    MessageDenied,
    MessageRejected,
    make_envelope,
)
from axor_core.taint.engine import TaintEngine
from axor_core.taint.fingerprint import content_fingerprint
from tests.conftest import EchoExecutor

CHILD_TEXT = "the child's answer, from attempt one"


class _Waiting(Invokable):
    """A child that answers, then waits for the test before it returns."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def stream(self, envelope) -> AsyncIterator[ExecutorEvent]:
        yield ExecutorEvent(kind=ExecutorEventKind.TEXT, payload={"text": CHILD_TEXT},
                            node_id=envelope.node_id)
        self.started.set()
        await self.release.wait()
        yield ExecutorEvent(kind=ExecutorEventKind.STOP, payload={"usage": {}},
                            node_id=envelope.node_id)


def _session(parent_calls, child, **kw) -> GovernedSession:
    return GovernedSession(
        executor=EchoExecutor(tool_calls=parent_calls),
        capability_executor=CapabilityExecutor(),
        child_executor=child,
        trace_config=TraceConfig(local_only=True, persist_inputs=False),
        # in-process children keep their real provenance, so "arrives tainted"
        # below is the orphan rule, not the default re-mint
        federation_gateway=FederationGateway(peers={}, compatible_kernels=set(),
                                             federated_domains=set()),
        **kw,
    )


def _events(sess, cls) -> list:
    return [e for t in sess.all_traces() for e in t.events if isinstance(e, cls)]


def _denials(sess) -> list[str]:
    return [str(getattr(e, "reason", "")) for t in sess.all_traces() for e in t.events
            if type(e).__name__ == "IntentDeniedEvent"]


_FED = presets.get("federated")


# ── the pure verdicts ──────────────────────────────────────────────────────────


def test_one_live_attempt_per_task() -> None:
    first = k.begin_attempt(None, "t")
    assert first == k.TaskState("t", 1, 0, k.LIVE)
    assert isinstance(k.begin_attempt(first, "t"), str)        # live: refused
    fenced = k.fence(first)
    assert (fenced.status, fenced.epoch) == (k.FENCED, 1)
    second = k.begin_attempt(fenced, "t")
    assert second == k.TaskState("t", 2, 1, k.LIVE)
    assert k.begin_attempt(k.settle(second), "t").attempt == 3  # settled: next one


def test_only_the_live_attempt_at_the_current_epoch_settles() -> None:
    live = k.begin_attempt(None, "t")
    assert k.evaluate_return(live, live.assignment) == "settle"
    assert k.evaluate_return(k.fence(live), live.assignment) == "orphan"
    assert k.evaluate_return(None, live.assignment) == "orphan"
    second = k.begin_attempt(k.fence(live), "t")
    assert k.evaluate_return(second, live.assignment) == "orphan"   # attempt 1, late
    assert k.is_fenced(second, live.assignment)
    assert not k.is_fenced(k.settle(live), live.assignment)


# ── 1. spawning attempt 2 while attempt 1 is live is refused ──────────────────


@pytest.mark.asyncio
async def test_a_second_attempt_while_the_first_is_live_is_refused() -> None:
    child = EchoExecutor()
    batch = {"children": [{"task": "fix the bug", "task_id": "t1"},
                          {"task": "fix the bug again", "task_id": "t1"}]}
    sess = _session([("spawn_child", batch)], child)
    await sess.run("orchestrate", policy=_FED)

    spawned = _events(sess, ChildSpawnedEvent)
    assert [(e.task_id, e.attempt) for e in spawned] == [("t1", 1)]
    assert any("unfenced_predecessor" in r for r in _denials(sess))


@pytest.mark.asyncio
async def test_a_retry_after_a_fence_is_attempt_two() -> None:
    child = _Waiting()
    sess = _session([("spawn_child", {"task": "fix", "task_id": "t1"}),
                     ("spawn_child", {"task": "fix, again", "task_id": "t1"})], child)

    async def fence_then_release() -> None:
        await child.started.wait()
        assert sess.fence("t1", "timeout")
        child.release.set()

    await asyncio.gather(sess.run("orchestrate", policy=_FED), fence_then_release())
    spawned = _events(sess, ChildSpawnedEvent)
    assert [(e.task_id, e.attempt, e.epoch) for e in spawned] == [("t1", 1, 0), ("t1", 2, 1)]


# ── 2. a late return from a fenced attempt is an orphan, and arrives tainted ──


@pytest.mark.asyncio
async def test_a_late_return_from_a_fenced_attempt_does_not_settle_and_arrives_tainted() -> None:
    child = _Waiting()
    sess = _session([("spawn_child", {"task": "fix", "task_id": "t1"})], child)

    async def fence_then_release() -> None:
        await child.started.wait()
        sess.fence("t1", "timeout")
        child.release.set()

    await asyncio.gather(sess.run("orchestrate", policy=_FED), fence_then_release())

    fenced = _events(sess, AssignmentFencedEvent)
    assert [(e.task_id, e.attempt, e.epoch, e.reason) for e in fenced] == [
        ("t1", 1, 1, "timeout")]
    orphans = _events(sess, OrphanResultEvent)
    assert [(e.task_id, e.attempt) for e in orphans] == [("t1", 1)]
    kinds = [e.kind.value for t in sess.all_traces() for e in t.events]
    assert "child_completed" not in kinds                  # it never settled
    assert sess._assignments.state("t1").status == k.FENCED
    assert sess.provenance_of(CHILD_TEXT).is_tainted


@pytest.mark.asyncio
async def test_an_unfenced_return_settles_and_stays_clean() -> None:
    """The control for the test above: the same child, not fenced."""
    child = _Waiting()
    child.release.set()
    sess = _session([("spawn_child", {"task": "fix", "task_id": "t1"})], child)
    await sess.run("orchestrate", policy=_FED)
    assert not _events(sess, OrphanResultEvent)
    assert sess._assignments.state("t1").status == k.SETTLED
    assert not sess.provenance_of(CHILD_TEXT).is_tainted


# ── 3, 4. the envelope's assignment is signed; no assignment = old bytes ──────


def _signed_bus(*nodes):
    signer = HmacSigner(b"k" * 32)
    bus = InMemoryMessageBus(verifier_for=lambda n: signer)
    engines = {n: TaintEngine(node_id=n) for n in nodes}
    for n in nodes:
        bus.register(n, engines[n])
    return bus, engines, signer


def test_swapping_the_assignment_on_a_signed_envelope_is_rejected() -> None:
    bus, eng, signer = _signed_bus("child", "parent")
    env = make_envelope(eng["child"], "child", "parent", "delegation", "result",
                        signer=signer, assignment=Assignment("t1", 1, 0))
    swapped = dataclasses.replace(env, assignment=Assignment("t1", 2, 1))
    with pytest.raises(MessageRejected):
        bus.send(swapped)
    bus.send(env)                                            # the original verifies


def test_an_envelope_without_an_assignment_signs_the_bytes_it_always_did() -> None:
    bus, eng, signer = _signed_bus("a", "b")
    env = make_envelope(eng["a"], "a", "b", "lateral", "hello")
    src = ",".join(sorted(s.value for s in env.root.sources))
    before = (f"{env.msg_id}\x1fa\x1fb\x1flateral\x1f{content_fingerprint('hello')}"
              f"\x1f{src}\x1f{int(env.root.sensitive)}").encode()
    assert env.signed_payload() == before
    # a signature made over the pre-assignment bytes still verifies on delivery
    bus.send(dataclasses.replace(env, signature=signer.sign(before),
                                 algorithm=signer.algorithm))


# ── receiver: a fenced attempt's message is refused on arrival ────────────────


def test_a_message_from_a_fenced_attempt_is_refused_by_the_parent() -> None:
    bus = InMemoryMessageBus()
    eng = {n: TaintEngine(node_id=n) for n in ("child", "parent")}
    book = AssignmentBook()
    book.bind([], "parent")
    bus.register("child", eng["child"])
    bus.register("parent", eng["parent"], assignments=book)
    a1 = book.begin("t1")
    bus.send(make_envelope(eng["child"], "child", "parent", "delegation", "x",
                           assignment=a1))                       # live: delivered
    book.fence("t1", "timeout")
    with pytest.raises(MessageDenied):
        bus.send(make_envelope(eng["child"], "child", "parent", "delegation", "y",
                               assignment=a1))
    assert not eng["parent"].derive_value("y").is_tainted   # never folded


# ── 5. a LOCKED node's send_message is denied by the pipeline ─────────────────


@pytest.mark.asyncio
async def test_a_locked_node_s_send_message_is_denied_before_the_bus() -> None:
    bus_events: list = []
    bus = InMemoryMessageBus(emit=bus_events.append)
    bus.register("peer", TaintEngine(node_id="peer"))
    sess = _session([("send_message", {"to": "peer", "value": "status: done"})],
                    EchoExecutor(), message_bus=bus)
    sess._degradation_engine.tighten(DegradationLevel.LOCKED, reason="test",
                                     trigger_intent="test")
    await sess.run("report", policy=_FED)

    denied = [e for t in sess.all_traces() for e in t.events
              if type(e).__name__ == "IntentDeniedEvent"]
    assert [(e.intent_kind, e.payload.get("category")) for e in denied] == [
        ("send_message", "degradation")]
    assert not [e for e in bus_events if e.kind is EventKind.MESSAGE_SENT]


@pytest.mark.asyncio
async def test_a_send_message_is_gated_then_sent_with_the_sender_s_labels() -> None:
    bus_events: list = []
    bus = InMemoryMessageBus(emit=bus_events.append)
    peer = TaintEngine(node_id="peer")
    bus.register("peer", peer)
    sess = _session([("send_message", {"to": "peer", "value": "status: done"})],
                    EchoExecutor(), message_bus=bus)
    await sess.run("report", policy=_FED)
    sent = [e for e in bus_events if e.kind is EventKind.MESSAGE_SENT]
    assert len(sent) == 1 and sent[0].verdict.value == "pass"
    assert "status: done" in [env.value for env in bus._inboxes["peer"]]


def test_a_task_id_is_judged_only_by_the_parent_that_assigned_it() -> None:
    """Task ids are each parent's own names: another node's "t1" at attempt 2
    does not fence this child's attempt 1 of its own parent's "t1"."""
    bus = InMemoryMessageBus()
    eng = {n: TaintEngine(node_id=n) for n in ("grandchild", "root")}
    root_book = AssignmentBook()
    root_book.bind([], "root")
    root_book.begin("t1")
    root_book.fence("t1", "timeout")
    root_book.begin("t1")                                   # root's t1 is at attempt 2
    bus.register("grandchild", eng["grandchild"])
    bus.register("root", eng["root"], assignments=root_book)
    theirs = Assignment("t1", 1, 0, parent_id="child")
    bus.send(make_envelope(eng["grandchild"], "grandchild", "root", "lateral", "z",
                           assignment=theirs))


def test_an_unknown_recipient_is_refused_not_a_crash() -> None:
    events: list = []
    bus = InMemoryMessageBus(emit=events.append)
    a = TaintEngine(node_id="a")
    bus.register("a", a)
    with pytest.raises(MessageDenied):
        bus.send(make_envelope(a, "a", "nobody", "lateral", "hi"))
    assert [e.verdict.value for e in events if e.kind is EventKind.MESSAGE_SENT] == ["deny"]


@pytest.mark.asyncio
@pytest.mark.parametrize("args", [
    {"to": "nobody", "value": "hi"},                       # unknown recipient
    {"to": "peer", "value": "hi", "edge": "peer"},         # peer edge: not from here
    {"to": "peer", "value": "hi", "edge": ["lateral"]},    # malformed edge
])
async def test_a_bad_send_message_is_denied_and_the_run_goes_on(args) -> None:
    bus = InMemoryMessageBus()
    bus.register("peer", TaintEngine(node_id="peer"))
    sess = _session([("send_message", args)], EchoExecutor(), message_bus=bus)
    result = await sess.run("report", policy=_FED)
    assert result is not None
    denied = [e for t in sess.all_traces() for e in t.events
              if type(e).__name__ == "IntentDeniedEvent"]
    assert [e.intent_kind for e in denied] == ["send_message"]
    assert not bus._inboxes["peer"]


def test_a_crash_fences_its_own_attempt_never_a_later_one() -> None:
    book = AssignmentBook()
    book.bind([], "parent")
    first = book.begin("t1")
    book.fence("t1", "timeout")
    second = book.begin("t1")
    assert not book.fence_attempt(first, "stale")          # attempt 1 crashes late
    assert book.state("t1").assignment == second
    assert book.state("t1").status == k.LIVE
    assert book.fence_attempt(second, "stale")


def test_a_retry_in_a_later_turn_belongs_to_that_turn_s_root() -> None:
    """A session keeps one book across turns, and its root has a new id each
    turn: attempt 2 is assigned by the root that started it, so a message from
    a fenced attempt 2 to that root is still refused."""
    bus = InMemoryMessageBus()
    eng = {n: TaintEngine(node_id=n) for n in ("child", "root2")}
    book = AssignmentBook()
    book.bind([], "root1")
    book.begin("t1")
    book.fence("t1", "timeout")
    book.bind([], "root2")                                  # the next turn
    a2 = book.begin("t1")
    assert a2.parent_id == "root2"
    bus.register("child", eng["child"])
    bus.register("root2", eng["root2"], assignments=book)
    book.fence("t1", "timeout")
    with pytest.raises(MessageDenied):
        bus.send(make_envelope(eng["child"], "child", "root2", "delegation", "late",
                               assignment=a2))
