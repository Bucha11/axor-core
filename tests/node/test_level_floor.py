"""The operator's level floor (plan G7): a node held at a level runs at the
higher of it and its own, in observe mode too, and the floor narrows every
source — it never widens, and nothing in the loop lowers it."""
from __future__ import annotations

import dataclasses

import pytest

from axor_core.capability.executor import CapabilityExecutor
from axor_core.contracts.degradation import DegradationLevel
from axor_core.contracts.policy import ToolPolicy
from axor_core.contracts.result import ExecutorEvent, ExecutorEventKind
from axor_core.degradation.engine import DegradationEngine
from axor_core.node.intent_loop import IntentLoop
from tests.node.test_budget_cap_runtime import _envelope, _Handler


class Floor:
    def __init__(self, floor: int | None) -> None:
        self.floor = floor

    def take_excision(self, provenance):  # noqa: ANN001, ANN201
        return None

    def take_injection(self):  # noqa: ANN201
        return None

    def budget_cap_calls(self) -> None:
        return None

    def level_floor(self) -> int | None:
        return self.floor


def _loop(floor: int | None, engine: DegradationEngine | None) -> IntentLoop:
    ex = CapabilityExecutor()
    for name in ("read", "bash", "write"):
        ex.register(_Handler(name))
    return IntentLoop(capability_executor=ex, trace_events=[], directives=Floor(floor),
                      degradation_engine=engine)


def _env():
    env = _envelope()
    policy = dataclasses.replace(env.policy, tool_policy=ToolPolicy(
        allow_read=True, allow_bash=True, allow_write=True))
    caps = dataclasses.replace(env.capabilities,
                               allowed_tools=frozenset({"read", "bash", "write"}))
    return dataclasses.replace(env, policy=policy, capabilities=caps)


async def _run(loop: IntentLoop, tools: list[str]) -> list[bool]:
    env = _env()

    async def _stream():
        for i, tool in enumerate(tools):
            yield ExecutorEvent(kind=ExecutorEventKind.TOOL_USE,
                                payload={"tool": tool, "args": {"command": "ls", "path": "a"},
                                         "tool_use_id": f"t{i}"}, node_id=env.node_id)
        yield ExecutorEvent(kind=ExecutorEventKind.STOP, payload={"usage": {}},
                            node_id=env.node_id)

    out = []
    async for ev in loop.run(_stream(), env):
        if ev.kind == ExecutorEventKind.TEXT and "approved" in ev.payload:
            out.append(ev.payload["approved"])
    return out


TOOLS = ["read", "bash", "write"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("floor", "want"), [
    (None, [True, True, True]),
    (int(DegradationLevel.CAUTIOUS), [True, True, True]),
    (int(DegradationLevel.RESTRICTED), [True, False, False]),
    (int(DegradationLevel.LOCKED), [True, False, False]),
])
async def test_the_floor_narrows_every_source(floor, want) -> None:
    assert await _run(_loop(floor, DegradationEngine()), TOOLS) == want


@pytest.mark.asyncio
async def test_observe_mode_does_not_lift_an_operators_floor() -> None:
    engine = DegradationEngine(observe=True)
    assert await _run(_loop(int(DegradationLevel.LOCKED), engine), TOOLS) == \
        [True, False, False]


@pytest.mark.asyncio
async def test_without_an_engine_a_floor_fails_closed_to_read() -> None:
    assert await _run(_loop(int(DegradationLevel.RESTRICTED), None), TOOLS) == \
        [True, False, False]


@pytest.mark.asyncio
async def test_the_floor_raises_the_session_and_stays_raised() -> None:
    engine = DegradationEngine()
    directives = Floor(int(DegradationLevel.RESTRICTED))
    ex = CapabilityExecutor()
    for name in TOOLS:
        ex.register(_Handler(name))
    loop = IntentLoop(capability_executor=ex, trace_events=[], directives=directives,
                      degradation_engine=engine)
    await _run(loop, ["read"])
    assert engine.state.level == DegradationLevel.RESTRICTED
    # the plane dropping the floor does not lower what the session reached
    directives.floor = None
    await _run(loop, ["read"])
    assert engine.state.level == DegradationLevel.RESTRICTED


def test_a_locked_floor_never_arms_the_terminal_ttl() -> None:
    import asyncio

    engine = DegradationEngine()
    asyncio.run(_run(_loop(int(DegradationLevel.LOCKED), engine), ["read"]))
    assert engine.state.level == DegradationLevel.RESTRICTED
    engine._locked_at = 0.0
    assert engine.check_ttl() is None
    assert engine.tool_denial("write", _env().policy, floor=DegradationLevel.LOCKED)


def test_a_restricted_floor_refuses_writes_by_any_name() -> None:
    engine = DegradationEngine()
    for name in ("apply_patch", "write_file", "notebookedit", "mcp__srv__do"):
        assert engine.tool_denial(name, _env().policy, floor=DegradationLevel.RESTRICTED)
    assert engine.tool_denial("read", _env().policy, floor=DegradationLevel.RESTRICTED) is None
