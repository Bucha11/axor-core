"""A host's spawn callback that takes the three arguments alone still runs a child."""
from __future__ import annotations

import asyncio

from axor_core.node.intent_loop import IntentLoop


def _loop(callback):
    return IntentLoop(capability_executor=None, trace_events=[], spawn_callback=callback)


def test_a_role_and_a_task_id_are_named_only_when_asked_for():
    async def three(_tool_use_id, task, _context_hint):
        return task

    async def named(_tool_use_id, task, _context_hint, **more):
        return more

    assert asyncio.run(_loop(three)._run_child("t", {"task": "x"})) == "x"
    assert asyncio.run(_loop(named)._run_child("t", {"task": "x", "role": "r", "task_id": 7})) == {
        "role": "r", "task_id": "7"}
