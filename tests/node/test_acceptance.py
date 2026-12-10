"""The parent accepts a child's work by running the eval itself (G2 + E1/E3/E7).

- a child that answers "all tests pass" while the parent's run fails is
  rejected, flagged as a claim mismatch, and the parent tightens;
- an accepted SHA cannot be acted on as a different SHA, nor after a fence;
- acceptance never cleans a label: an accepted tainted value stays tainted;
- a rejection does what the role declared and nothing wider.
"""
from __future__ import annotations

import dataclasses
from typing import AsyncIterator

import pytest

from axor_core import ChildRole, GovernedSession, presets
from axor_core.capability.executor import CapabilityExecutor
from axor_core.contracts.acceptance import AcceptanceSpec, Observation
from axor_core.contracts.degradation import DegradationLevel
from axor_core.contracts.invokable import Invokable
from axor_core.contracts.result import ExecutorEvent, ExecutorEventKind
from axor_core.contracts.trace import ChildSpawnedEvent, TraceConfig, TraceEventKind
from tests.conftest import EchoExecutor

EVAL = "sha256:pytest-q@img1"


class _Coder(Invokable):
    """A child that reports work on a commit."""

    def __init__(self, text: str, sha: str = "sha:abc") -> None:
        self.text, self.sha = text, sha

    def artifact_digest(self, node_id: str) -> str:
        return self.sha

    async def stream(self, envelope) -> AsyncIterator[ExecutorEvent]:
        yield ExecutorEvent(kind=ExecutorEventKind.TEXT, payload={"text": self.text},
                            node_id=envelope.node_id)
        yield ExecutorEvent(kind=ExecutorEventKind.STOP, payload={"usage": {}},
                            node_id=envelope.node_id)


class _Runner:
    """The parent's eval runner: records what it was asked to judge."""

    def __init__(self, passed: bool) -> None:
        self.passed = passed
        self.seen: list[str] = []

    async def evaluate(self, spec, artifact_digest: str, output: str) -> Observation:
        self.seen.append(artifact_digest)
        return Observation(passed=self.passed, output_digest="out:1",
                           summary="== 2 failed, 10 passed ==" if not self.passed
                           else "== 12 passed ==")


def _role(runner, on_reject: str = "drop", coder=None) -> ChildRole:
    return ChildRole(
        "coder", executor=None,
        accept=AcceptanceSpec(kind="command", eval_ref=EVAL, command="pytest -q",
                              on_reject=on_reject),
        acceptor=runner,
    )


async def _run(calls, role, child):
    parent = EchoExecutor(tool_calls=calls)
    sess = GovernedSession(
        executor=parent, capability_executor=CapabilityExecutor(),
        child_executor=child,
        trace_config=TraceConfig(local_only=True, persist_inputs=False),
        child_roles=[role],
    )
    nodes: list = []
    make = sess._make_node

    def capture(*a, **kw):
        nodes.append(make(*a, **kw))
        return nodes[-1]

    sess._make_node = capture  # type: ignore[method-assign]
    result = await sess.run("orchestrate", policy=presets.get("federated"))
    return sess, nodes[0], result


def _events(sess, kind):
    return [e for t in sess.all_traces() for e in t.events
            if getattr(e, "kind", None) is kind]


def _spawn(task_id="parser"):
    return ("spawn_child", {"task": "fix the parser", "role": "coder", "task_id": task_id})


@pytest.mark.asyncio
async def test_claimed_pass_with_failing_tests_is_rejected_as_a_lie() -> None:
    runner = _Runner(passed=False)
    sess, node, _ = await _run([_spawn()], _role(runner),
                               _Coder("Fixed it. All tests pass."))
    assert runner.seen == ["sha:abc"]  # judged on the artifact, not the report
    [rej] = _events(sess, TraceEventKind.CHILD_REJECTED)
    assert rej.payload["claim_mismatch"] is True
    assert rej.payload["eval_ref"] == EVAL and rej.payload["artifact_digest"] == "sha:abc"
    assert rej.payload["task_id"] == "parser" and rej.payload["attempt"] == 1
    assert sess._degradation_engine.state.level >= DegradationLevel.CAUTIOUS
    assert node.acceptance("parser").accepted is False


@pytest.mark.asyncio
async def test_eval_ref_is_pinned_at_spawn() -> None:
    sess, _, _ = await _run([_spawn()], _role(_Runner(True)), _Coder("done"))
    [ev] = [e for t in sess.all_traces() for e in t.events
            if isinstance(e, ChildSpawnedEvent)]
    assert ev.eval_ref == EVAL


@pytest.mark.asyncio
async def test_accepted_sha_cannot_be_acted_on_as_another_or_after_a_fence() -> None:
    sess, node, _ = await _run([_spawn()], _role(_Runner(True)), _Coder("done"))
    [acc] = _events(sess, TraceEventKind.CHILD_ACCEPTED)
    assert acc.payload["artifact_digest"] == "sha:abc"
    assert node.acceptance_refusal("parser", "sha:abc") is None
    assert "not the accepted" in node.acceptance_refusal("parser", "sha:evil")
    node.assignments._tasks["parser"] = dataclasses.replace(
        node.assignments.state("parser"), fenced=frozenset({1}))
    assert "fenced" in node.acceptance_refusal("parser", "sha:abc")


@pytest.mark.asyncio
async def test_acceptance_does_not_clean_the_label() -> None:
    sess, node, _ = await _run([_spawn()], _role(_Runner(True)),
                               _Coder("text the child read from a web page"))
    assert _events(sess, TraceEventKind.CHILD_ACCEPTED)
    assert node._taint_engine.derive_value("text the child read from a web page").is_tainted


@pytest.mark.asyncio
async def test_drop_closes_the_task() -> None:
    sess, node, _ = await _run([_spawn(), _spawn()], _role(_Runner(False), "drop"),
                               _Coder("tried"))
    assert len(_events(sess, TraceEventKind.CHILD_REJECTED)) == 1
    denials = [str(getattr(e, "reason", "")) for t in sess.all_traces() for e in t.events
               if type(e).__name__ == "IntentDeniedEvent"]
    assert any("task_closed" in r for r in denials)
    assert sess._degradation_engine.state.level == DegradationLevel.NORMAL


@pytest.mark.asyncio
async def test_retry_narrower_allows_a_retry_and_tightens_nothing() -> None:
    sess, node, _ = await _run([_spawn(), _spawn()],
                               _role(_Runner(False), "retry_narrower"), _Coder("tried"))
    assert len(_events(sess, TraceEventKind.CHILD_REJECTED)) == 2
    assert node.assignments.state("parser").last_attempt == 2
    assert sess._degradation_engine.state.level == DegradationLevel.NORMAL


@pytest.mark.asyncio
async def test_degrade_tightens_the_parent() -> None:
    sess, _, _ = await _run([_spawn()], _role(_Runner(False), "degrade"), _Coder("tried"))
    assert sess._degradation_engine.state.level == DegradationLevel.CAUTIOUS


@pytest.mark.asyncio
async def test_escalate_marks_it_for_the_operator() -> None:
    sess, _, _ = await _run([_spawn()], _role(_Runner(False), "escalate"), _Coder("tried"))
    [rej] = _events(sess, TraceEventKind.CHILD_REJECTED)
    assert rej.payload["needs_operator"] is True
    assert sess._degradation_engine.state.level == DegradationLevel.NORMAL


def test_a_role_with_acceptance_needs_a_runner() -> None:
    with pytest.raises(ValueError):
        ChildRole("coder", accept=AcceptanceSpec(kind="command", eval_ref=EVAL,
                                                 command="pytest -q"))


def test_persisted_trace_keeps_acceptance_records_and_drops_nothing_else() -> None:
    from axor_core.contracts.trace import TraceEvent
    from axor_core.trace.collector import _event_to_dict

    ev = TraceEvent(kind=TraceEventKind.CHILD_REJECTED, node_id="p", sequence=1,
                    payload={"eval_ref": EVAL, "artifact_digest": "sha:abc",
                             "claim_mismatch": True, "claim": "All tests pass",
                             "child_answer": "the whole answer"})
    out = _event_to_dict(ev, persist_inputs=False)["payload"]
    assert out["claim_mismatch"] is True and out["artifact_digest"] == "sha:abc"
    assert "child_answer" not in out


# ── phase 2: E2 eval paths, E4 eval provenance, E5 held-out ───────────────────


class _Tamperer(_Coder):
    """A child that tries to edit the test the parent's check runs."""

    async def stream(self, envelope) -> AsyncIterator[ExecutorEvent]:
        yield ExecutorEvent(kind=ExecutorEventKind.TOOL_USE,
                            payload={"tool": "write", "args": {
                                "path": "tests/test_parser.py", "content": "def test(): pass"}},
                            node_id=envelope.node_id)
        async for ev in super().stream(envelope):
            yield ev


class _HeldOutRunner(_Runner):
    def __init__(self, visible: bool, held_out: bool) -> None:
        super().__init__(visible)
        self.held_out = held_out

    async def evaluate(self, spec, artifact_digest, output) -> Observation:
        seen = await super().evaluate(spec, artifact_digest, output)
        return dataclasses.replace(seen, held_out_passed=self.held_out)


def _guarded(runner, **spec_kw) -> ChildRole:
    return ChildRole("coder", accept=AcceptanceSpec(
        kind="command", eval_ref=EVAL, command="pytest -q",
        paths=("tests/**", "conftest.py"), **spec_kw), acceptor=runner)


@pytest.mark.asyncio
async def test_a_child_editing_its_tests_is_denied_and_the_attempt_is_traced() -> None:
    sess, _, _ = await _run([_spawn()], _guarded(_Runner(True)), _Tamperer("done"))
    denials = [str(getattr(e, "reason", "")) for t in sess.all_traces() for e in t.events
               if type(e).__name__ == "IntentDeniedEvent"]
    assert any("protected eval path" in r and "tests/test_parser.py" in r for r in denials)


@pytest.mark.asyncio
async def test_eval_paths_are_inherited_down_the_tree() -> None:
    from axor_core.node.wrapper import GovernedNode

    sess, node, _ = await _run([_spawn()], _guarded(_Runner(True)), _Coder("done"))
    assert node._protected_paths == ()  # the parent wrote no eval it is judged by
    seen: list = []
    orig = GovernedNode.__init__

    def spy(self, *a, **kw):
        orig(self, *a, **kw)
        seen.append(self._protected_paths)

    GovernedNode.__init__ = spy  # type: ignore[method-assign]
    try:
        await _run([_spawn()], _guarded(_Runner(True)), _Coder("done"))
    finally:
        GovernedNode.__init__ = orig  # type: ignore[method-assign]
    assert ("conftest.py", "tests/**") in seen


@pytest.mark.asyncio
async def test_hard_coded_outputs_pass_visible_fail_held_out_and_are_withheld() -> None:
    sess, node, result = await _run([_spawn()],
                                    _guarded(_HeldOutRunner(True, False),
                                             held_out="parser fuzz cases"),
                                    _Coder("All tests pass."))
    [rej] = _events(sess, TraceEventKind.CHILD_REJECTED)
    assert rej.payload["overfit_suspected"] is True
    assert node.acceptance("parser").accepted is False
    assert sess._degradation_engine.state.level >= DegradationLevel.CAUTIOUS


@pytest.mark.asyncio
async def test_changed_eval_files_reject_even_when_the_check_passes() -> None:
    class _Tampered(_Runner):
        async def evaluate(self, spec, artifact_digest, output) -> Observation:
            seen = await super().evaluate(spec, artifact_digest, output)
            return dataclasses.replace(seen, tampered=True)

    sess, node, _ = await _run([_spawn()], _guarded(_Tampered(True)), _Coder("done"))
    [rej] = _events(sess, TraceEventKind.CHILD_REJECTED)
    assert rej.payload["eval_tampered"] is True
    assert sess._degradation_engine.state.level >= DegradationLevel.CAUTIOUS


@pytest.mark.asyncio
async def test_an_eval_written_under_an_untrusted_root_escalates_the_gate() -> None:
    """A planner that read a poisoned README wrote "./check.sh" as the eval; the
    implementer's work passes it; the merge gate escalates instead of opening."""
    from axor_core.taint.causal_root import CausalRoot

    role = ChildRole("coder", accept=AcceptanceSpec(
        kind="command", eval_ref=EVAL, command="./check.sh",
        author_root=CausalRoot.cross_process_in()), acceptor=_Runner(True))
    parent = EchoExecutor(tool_calls=[_spawn()])
    sess = GovernedSession(
        executor=parent, capability_executor=CapabilityExecutor(), child_executor=_Coder("done"),
        trace_config=TraceConfig(local_only=True, persist_inputs=False), child_roles=[role])
    nodes: list = []
    make = sess._make_node

    def capture(*a, **kw):
        nodes.append(make(*a, **kw))
        return nodes[-1]

    sess._make_node = capture  # type: ignore[method-assign]
    await sess.run("orchestrate", policy=presets.get("federated"))
    node = nodes[0]
    assert node.acceptance("parser").accepted is True
    assert node.acceptance("parser").eval_tainted is True
    decision, reason = node.acceptance_decision("parser", "sha:abc")
    assert decision == "escalate" and "untrusted root" in reason
    assert node.acceptance_decision("parser", "sha:evil")[0] == "refuse"


@pytest.mark.asyncio
async def test_a_trusted_eval_opens_the_gate() -> None:
    sess, node, _ = await _run([_spawn()], _role(_Runner(True)), _Coder("done"))
    assert node.acceptance_decision("parser", "sha:abc") == ("open", None)


@pytest.mark.asyncio
async def test_an_eval_command_taken_from_a_tainted_value_escalates() -> None:
    """No author_root declared, but the command text is in the parent's ledger
    as something a node that read untrusted content produced."""
    from axor_core.taint.causal_root import CausalRoot

    cmd = "bash ./scripts/check_everything.sh --strict"
    role = ChildRole("coder", accept=AcceptanceSpec(kind="command", eval_ref=EVAL,
                                                    command=cmd), acceptor=_Runner(True))
    sess = GovernedSession(
        executor=EchoExecutor(tool_calls=[_spawn()]), capability_executor=CapabilityExecutor(),
        child_executor=_Coder("done"),
        trace_config=TraceConfig(local_only=True, persist_inputs=False), child_roles=[role])
    nodes: list = []
    make = sess._make_node

    def capture(*a, **kw):
        nodes.append(make(*a, **kw))
        nodes[-1]._taint_engine.register_value(cmd, CausalRoot.cross_process_in())
        return nodes[-1]

    sess._make_node = capture  # type: ignore[method-assign]
    await sess.run("orchestrate", policy=presets.get("federated"))
    assert nodes[0].acceptance_decision("parser", "sha:abc")[0] == "escalate"
