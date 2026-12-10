"""Plan L2: per task_id, three consecutive attempts without a result open the
task's breaker; further spawns are refused; only a signed operator fact
resets it. A reported failure is a result and does not count."""
from __future__ import annotations

from typing import AsyncIterator

import pytest

from axor_core import presets
from axor_core.contracts.degradation import GovernanceAuthority
from axor_core.contracts.invokable import Invokable
from axor_core.contracts.result import ExecutorEvent, ExecutorEventKind
from axor_core.contracts.trace import TraceEventKind
from axor_core.kernel.assignment import (
    TaskState, fence_attempt, open_attempt, settle_attempt, spawn_refusal,
)
from tests.conftest import EchoExecutor
from tests.node.test_assignment_fencing import _denials, _events, _session


class _Flaky(Invokable):
    """Crashes on the attempts listed, answers (a reported failure) otherwise."""

    def __init__(self, crash: set[int]) -> None:
        self.crash, self.n = crash, 0

    async def stream(self, envelope) -> AsyncIterator[ExecutorEvent]:
        self.n += 1
        if self.n in self.crash:
            raise RuntimeError("worker died")
        yield ExecutorEvent(kind=ExecutorEventKind.TEXT,
                            payload={"text": "FAILED: could not fix it"},
                            node_id=envelope.node_id)
        yield ExecutorEvent(kind=ExecutorEventKind.STOP, payload={"usage": {}},
                            node_id=envelope.node_id)


def _spawns(n: int):
    return [("spawn_child", {"task": "fix the parser", "task_id": "parser"})] * n


@pytest.mark.asyncio
async def test_a_respawn_loop_stops_at_the_third_attempt() -> None:
    sess, nodes = _session(EchoExecutor(tool_calls=_spawns(5)), _Flaky({1, 2, 3, 4, 5}))
    await sess.run("orchestrate", policy=presets.get("federated"))
    state = nodes[0].assignments.state("parser")
    assert state.broken and state.last_attempt == 3
    assert sum("task_circuit_broken" in r for r in _denials(sess)) == 2
    [broken] = _events(sess, TraceEventKind.TASK_CIRCUIT_BROKEN)
    assert broken.payload == {"task_id": "parser", "attempts": 3, "last_attempt": 3}


@pytest.mark.asyncio
async def test_a_reported_failure_is_a_result_and_breaks_the_streak() -> None:
    sess, nodes = _session(EchoExecutor(tool_calls=_spawns(5)), _Flaky({1, 2, 4, 5}))
    await sess.run("orchestrate", policy=presets.get("federated"))
    state = nodes[0].assignments.state("parser")
    assert not state.broken and state.last_attempt == 5
    assert not any("task_circuit_broken" in r for r in _denials(sess))


@pytest.mark.asyncio
async def test_only_a_signed_operator_fact_resets_it() -> None:
    sess, nodes = _session(EchoExecutor(tool_calls=_spawns(3)), _Flaky({1, 2, 3}))
    await sess.run("orchestrate", policy=presets.get("federated"))
    ledger = nodes[0].assignments
    assert ledger.reset_breaker("parser", {"authority_type": "human_operator"}) is False
    bot = GovernanceAuthority("auto", "automated_policy", "retry_policy")
    assert ledger.reset_breaker("parser", bot) is False
    assert ledger.state("parser").broken
    op = GovernanceAuthority("alice", "human_operator", "infra fixed", "audit-7")
    assert ledger.reset_breaker("parser", op) is True
    assert spawn_refusal(ledger.state("parser")) is None


def test_the_breaker_never_closes_on_its_own() -> None:
    s, a = open_attempt(None, "t", 0)
    for _ in range(3):
        s = fence_attempt(s, a.attempt)
        s, a = open_attempt(s, "t", 0) if not s.broken else (s, a)
    assert s.broken
    s2 = settle_attempt(s, a.attempt)       # a late result does not close it
    assert s2.broken and "task_circuit_broken" in spawn_refusal(s2)
    assert fence_attempt(s, a.attempt) == s  # fencing twice counts once
    assert TaskState("x").broken is False
