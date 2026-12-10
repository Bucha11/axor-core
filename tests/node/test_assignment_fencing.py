"""Assignment fencing in the live path (plan phase 1, G4+L1).

- a retry of a task is refused while its previous attempt is live;
- a late return from a fenced attempt settles nothing and arrives tainted;
- the assignment is signed: moving a message to another attempt breaks it;
- send_message is a governed tool: a LOCKED node cannot send.
"""
from __future__ import annotations

import asyncio
import dataclasses
from typing import AsyncIterator

import pytest

from axor_core import GovernedSession, presets
from axor_core.capability.executor import CapabilityExecutor
from axor_core.contracts.degradation import DegradationLevel
from axor_core.contracts.invokable import Invokable
from axor_core.contracts.result import ExecutorEvent, ExecutorEventKind
from axor_core.contracts.trace import TraceConfig, TraceEventKind
from axor_core.federation.signing import HmacSigner
from axor_core.kernel.assignment import Assignment
from axor_core.node.messaging import (
    InMemoryMessageBus,
    MessageRejected,
    SendMessageTool,
    make_envelope,
)
from axor_core.taint.engine import TaintEngine
from tests.conftest import EchoExecutor

KEY = b"fed-key-32-bytes-long-xxxxxxxxxx"


class _Child(Invokable):
    """Answers with a fixed text; a gated child waits for ``release`` first."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release: asyncio.Event | None = None

    async def stream(self, envelope) -> AsyncIterator[ExecutorEvent]:
        self.started.set()
        if self.release is not None:
            gate, self.release = self.release, None
            await gate.wait()
            text = "late answer from attempt one"
        else:
            text = "fresh answer"
        yield ExecutorEvent(kind=ExecutorEventKind.TEXT, payload={"text": text},
                            node_id=envelope.node_id)
        yield ExecutorEvent(kind=ExecutorEventKind.STOP, payload={"usage": {}},
                            node_id=envelope.node_id)


class _Parent(EchoExecutor):
    """Echo parent that records the tool results handed back to it."""

    def __init__(self, calls) -> None:
        super().__init__(tool_calls=calls)


def _session(parent, child, cap=None) -> tuple[GovernedSession, list]:
    sess = GovernedSession(
        executor=parent,
        capability_executor=cap or CapabilityExecutor(),
        child_executor=child,
        trace_config=TraceConfig(local_only=True, persist_inputs=False),
    )
    nodes: list = []
    make = sess._make_node

    def capture(*a, **kw):
        node = make(*a, **kw)
        nodes.append(node)
        return node

    sess._make_node = capture  # type: ignore[method-assign]
    return sess, nodes


def _messaging_policy():
    base = presets.get("federated")
    return dataclasses.replace(base, tool_policy=dataclasses.replace(
        base.tool_policy, extra_allowed=(*base.tool_policy.extra_allowed, "send_message")))


def _events(sess, kind: TraceEventKind) -> list:
    return [e for t in sess.all_traces() for e in t.events
            if getattr(e, "kind", None) is kind]


def _denials(sess) -> list[str]:
    return [str(getattr(e, "reason", "")) for t in sess.all_traces() for e in t.events
            if type(e).__name__ == "IntentDeniedEvent"]


@pytest.mark.asyncio
async def test_retry_while_first_attempt_is_live_is_refused() -> None:
    child = _Child()
    parent = EchoExecutor(tool_calls=[("spawn_child", {"children": [
        {"task": "fix the parser", "task_id": "parser"},
        {"task": "fix the parser again", "task_id": "parser"},
    ]})])
    sess, nodes = _session(parent, child)
    await sess.run("orchestrate", policy=presets.get("federated"))
    assert any("unfenced_predecessor" in r for r in _denials(sess))
    state = nodes[0].assignments.state("parser")
    assert state is not None and state.last_attempt == 1 and state.settled == 1


@pytest.mark.asyncio
async def test_late_return_from_fenced_attempt_is_orphan_and_tainted() -> None:
    child = _Child()
    child.release = asyncio.Event()
    parent = EchoExecutor(tool_calls=[("spawn_child", {"children": [
        {"task": "fix the parser", "task_id": "parser"},
    ]}), ("spawn_child", {"task": "fix the parser", "task_id": "parser"})])
    sess, nodes = _session(parent, child)
    release = child.release

    async def operator() -> None:
        await child.started.wait()
        fenced = nodes[0].fence_assignment("parser", reason="timeout", by="operator")
        assert fenced == [1]
        release.set()

    op = asyncio.create_task(operator())
    await sess.run("orchestrate", policy=presets.get("federated"))
    await op

    node = nodes[0]
    [fence] = _events(sess, TraceEventKind.ASSIGNMENT_FENCED)
    assert fence.payload == {"task_id": "parser", "attempt": 1,
                             "reason": "timeout", "by": "operator"}
    [orphan] = _events(sess, TraceEventKind.ORPHAN_RESULT)
    assert orphan.payload["task_id"] == "parser" and orphan.payload["attempt"] == 1
    # attempt 2 was admitted after the fence and is the one that settled
    state = node.assignments.state("parser")
    assert state.settled == 2 and 1 in state.fenced
    # the orphan's output reached the parent tainted, whatever the child read
    late = "late answer from attempt one"
    assert node._taint_engine.derive_value(late).is_tainted


def test_moving_a_signed_message_to_another_attempt_is_rejected() -> None:
    signer = HmacSigner(shared_key=KEY)
    bus = InMemoryMessageBus(verifier_for=lambda peer: HmacSigner(shared_key=KEY))
    a, b = TaintEngine(node_id="a"), TaintEngine(node_id="b")
    bus.register("a", a)
    bus.register("b", b)
    env = make_envelope(a, "a", "b", "delegation", "result",
                        signer=signer, assignment=Assignment("parser", 1, 0))
    bus.send(env)
    assert len(bus.inbox("b")) == 1
    moved = dataclasses.replace(env, assignment=Assignment("parser", 2, 0))
    with pytest.raises(MessageRejected):
        bus.send(moved)
    stripped = dataclasses.replace(env, assignment=None)
    with pytest.raises(MessageRejected):
        bus.send(stripped)


def test_envelope_without_assignment_signs_the_same_bytes_as_before() -> None:
    a = TaintEngine(node_id="a")
    env = make_envelope(a, "a", "b", "lateral", "v")
    assert env.assignment is None
    assert b"a:" not in env.signed_payload().split(b"\x1f")[-1]
    assert env.signed_payload().count(b"\x1f") == 6


@pytest.mark.asyncio
async def test_locked_node_send_message_is_denied_by_the_pipeline() -> None:
    bus = InMemoryMessageBus()
    sender = TaintEngine(node_id="lead")
    bus.register("lead", sender)
    bus.register("peer", TaintEngine(node_id="peer"))
    cap = CapabilityExecutor()
    cap.register(SendMessageTool(bus, "lead", sender))
    parent = EchoExecutor(tool_calls=[("send_message", {"to": "peer", "value": "hi"})])
    sess, _ = _session(parent, _Child(), cap=cap)
    sess._degradation_engine.tighten(DegradationLevel.LOCKED, reason="test",
                                     trigger_intent="t")
    await sess.run("talk", policy=_messaging_policy())
    assert bus.inbox("peer") == []
    assert any("LOCKED" in r and "send_message" in r for r in _denials(sess))


@pytest.mark.asyncio
async def test_normal_node_send_message_reaches_the_peer() -> None:
    bus = InMemoryMessageBus()
    sender = TaintEngine(node_id="lead")
    bus.register("lead", sender)
    bus.register("peer", TaintEngine(node_id="peer"))
    cap = CapabilityExecutor()
    cap.register(SendMessageTool(bus, "lead", sender))
    parent = EchoExecutor(tool_calls=[("send_message", {"to": "peer", "value": "hi"})])
    sess, _ = _session(parent, _Child(), cap=cap)
    await sess.run("talk", policy=_messaging_policy())
    assert [e.value for e in bus.inbox("peer")] == ["hi"]


@pytest.mark.asyncio
async def test_single_node_trace_carries_no_assignment_events() -> None:
    sess, _ = _session(EchoExecutor(), _Child())
    await sess.run("solo", policy=presets.get("federated"))
    kinds = {getattr(e, "kind", None) for t in sess.all_traces() for e in t.events}
    assert TraceEventKind.ASSIGNMENT_FENCED not in kinds
    assert TraceEventKind.ORPHAN_RESULT not in kinds
