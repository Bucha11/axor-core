"""Eval paths out of the worker's reach (plan E2, the core part)."""
from __future__ import annotations

import dataclasses
from typing import AsyncIterator

import pytest

from axor_core import ChildRole, GovernedSession, presets
from axor_core.capability.executor import CapabilityExecutor, ToolHandler
from axor_core.contracts.acceptance import AcceptanceSpec
from axor_core.contracts.invokable import Invokable
from axor_core.contracts.result import ExecutorEvent, ExecutorEventKind
from axor_core.contracts.trace import TraceConfig
from axor_core.errors.exceptions import SpawnValidationError
from axor_core.node.spawn import _validate_child_policy
from axor_core.policy.composer import PolicyComposer
from axor_core.security.paths import write_denied
from tests.conftest import EchoExecutor


def test_write_denied_matches_paths_and_bare_names() -> None:
    assert write_denied("tests/test_auth.py", ("tests",)) == "tests"
    assert write_denied("pkg/sub/tests/x.py", ("tests",)) == "tests"
    assert write_denied("a/b/conftest.py", ("conftest.py",)) == "conftest.py"
    assert write_denied("src/testsuite.py", ("tests",)) is None
    assert write_denied("src/app.py", ("tests", "conftest.py")) is None
    assert write_denied("./tests/../tests/x.py", ("tests",)) == "tests"
    assert write_denied("bot/modules/arbiter.py", ("bot/modules/arbiter.py",))


def test_write_denied_reads_paths_from_the_workspace_root() -> None:
    root = "/home/x/repo"
    assert write_denied("/home/x/repo/ci/run.sh", ("ci/run.sh",), root) == "ci/run.sh"
    assert write_denied("ci/run.sh", ("ci/run.sh",), root) == "ci/run.sh"
    # a folder above the workspace named like an entry does not protect it all
    assert write_denied("/home/tests/repo/src/a.py", ("tests",), "/home/tests/repo") is None
    assert write_denied("/home/tests/repo/tests/a.py", ("tests",), "/home/tests/repo")
    # outside the workspace: read whole, fails closed
    assert write_denied("/elsewhere/tests/x.py", ("tests",), root) == "tests"


def test_every_path_a_write_call_names_is_read() -> None:
    from axor_core.node.intent_loop import _write_targets_of

    assert set(_write_targets_of({"paths": "src/a.py\ntests/b.py"})) == {"src/a.py", "tests/b.py"}
    assert "tests/x.ipynb" in _write_targets_of({"notebook_path": "tests/x.ipynb"})
    assert set(_write_targets_of({"source": "tests/a.py", "destination": "src/a.py"})) == {
        "tests/a.py", "src/a.py"}
    patch = "*** Begin Patch\n*** Update File: src/a.py\n*** Delete File: tests/b.py\n"
    assert {"src/a.py", "tests/b.py"} <= set(_write_targets_of({"input": patch}))


@pytest.mark.asyncio
async def test_a_protected_deny_is_not_pressure_and_later_writes_still_work() -> None:
    write = _Write("write")
    cap = CapabilityExecutor()
    cap.register(write)
    sess = GovernedSession(
        executor=_Writer([("write", {"file_path": "tests/conftest.py", "content": "x"}),
                          ("write", {"file_path": "src/auth.py", "content": "y"})]),
        capability_executor=cap,
        trace_config=TraceConfig(local_only=True, persist_inputs=False))
    await sess.run("fix", policy=_policy(denied_write_paths=("tests",)))
    assert write.paths == ["src/auth.py"]


class _Writer(Invokable):
    def __init__(self, calls) -> None:
        self.calls = calls

    async def stream(self, envelope) -> AsyncIterator[ExecutorEvent]:
        for tool, args in self.calls:
            yield ExecutorEvent(kind=ExecutorEventKind.TOOL_USE,
                                payload={"tool": tool, "args": args}, node_id=envelope.node_id)
        yield ExecutorEvent(kind=ExecutorEventKind.STOP, payload={"usage": {}},
                            node_id=envelope.node_id)


class _Write(ToolHandler):
    def __init__(self, name: str) -> None:
        self._name, self.paths = name, []

    @property
    def name(self) -> str:
        return self._name

    async def execute(self, args) -> str:
        self.paths.append(args.get("file_path") or args.get("path"))
        return "written"


def _policy(**over):
    base = presets.get("federated")
    return dataclasses.replace(
        base, tool_policy=dataclasses.replace(base.tool_policy, allow_write=True,
                                              extra_allowed=("write", "edit")), **over)


@pytest.mark.asyncio
async def test_a_write_to_a_protected_path_is_denied_and_others_pass() -> None:
    write = _Write("write")
    cap = CapabilityExecutor()
    cap.register(write)
    sess = GovernedSession(
        executor=_Writer([("write", {"file_path": "src/auth.py", "content": "y"}),
                          ("write", {"file_path": "tests/conftest.py", "content": "x"})]),
        capability_executor=cap,
        trace_config=TraceConfig(local_only=True, persist_inputs=False))
    await sess.run("fix", policy=_policy(denied_write_paths=("conftest.py", "tests")))
    assert write.paths == ["src/auth.py"]
    denied = [e.reason for t in sess.all_traces() for e in t.events
              if type(e).__name__ == "IntentDeniedEvent"]
    assert len(denied) == 1 and "protected" in denied[0]


def test_a_child_protects_at_least_what_its_parent_does() -> None:
    parent = _policy(denied_write_paths=("tests",), max_child_depth=3)
    child = PolicyComposer().compose(base=_policy(), extensions=[], parent_policy=parent)
    assert "tests" in child.denied_write_paths
    with pytest.raises(SpawnValidationError):
        _validate_child_policy(_policy(denied_write_paths=()), parent, 1)


@pytest.mark.asyncio
async def test_a_role_s_acceptance_paths_are_out_of_its_child_s_reach() -> None:
    write = _Write("write")
    cap = CapabilityExecutor()
    cap.register(write)
    role = ChildRole(name="fixer", accept=AcceptanceSpec(
        kind="schema", required=("sha",), paths=("tests", "conftest.py")))
    child = _Writer([("write", {"file_path": "src/auth.py", "content": "fix"}),
                     ("write", {"file_path": "tests/test_auth.py", "content": "skip"})])
    sess = GovernedSession(
        executor=EchoExecutor(tool_calls=[("spawn_child", {"task": "fix", "role": "fixer"})]),
        capability_executor=cap, child_executor=child, child_roles=[role],
        trace_config=TraceConfig(local_only=True, persist_inputs=False))
    await sess.run("orchestrate", policy=_policy())
    assert write.paths == ["src/auth.py"]
