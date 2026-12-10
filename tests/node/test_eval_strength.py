"""Plan E6: an eval is only as good as what it can tell apart.

- with ``baseline_must_fail`` the eval must reject the artifact from before the
  change; an eval that passes it does not test the change;
- the share of planted defects it catches is recorded as ``eval_strength``; a
  role may require a minimum;
- a measurement that did not happen does not meet a requirement;
- a weak eval is not the worker's lie: it closes the task for an operator,
  it is not a claim mismatch.
"""
from __future__ import annotations

import pytest

from axor_core import ChildRole
from axor_core.contracts.acceptance import AcceptanceSpec, Observation
from axor_core.contracts.trace import TraceEventKind
from axor_core.kernel.acceptance import judge, reject_effect, strength_refusal
from tests.node.test_acceptance import EVAL, _Coder, _events, _run, _spawn


class _Measured:
    def __init__(self, *, passed=True, baseline_passed=None, strength=None) -> None:
        self.kw = dict(passed=passed, baseline_passed=baseline_passed,
                       eval_strength=strength)

    async def evaluate(self, spec, artifact_digest, output) -> Observation:
        return Observation(output_digest="out:1", summary="12 passed", **self.kw)


def _role(runner, **spec) -> ChildRole:
    return ChildRole("coder", executor=None, acceptor=runner, accept=AcceptanceSpec(
        kind="command", eval_ref=EVAL, command="pytest -q", **spec))


def test_strength_rules_fail_closed() -> None:
    kw = dict(baseline_must_fail=True, min_strength=None)
    assert "not run" in strength_refusal(**kw, baseline_passed=None, eval_strength=None)
    assert "before the change" in strength_refusal(**kw, baseline_passed=True,
                                                   eval_strength=None)
    assert strength_refusal(**kw, baseline_passed=False, eval_strength=None) is None
    kw = dict(baseline_must_fail=False, min_strength=0.8)
    assert "not measured" in strength_refusal(**kw, baseline_passed=None, eval_strength=None)
    assert "60%" in strength_refusal(**kw, baseline_passed=None, eval_strength=0.6)
    assert strength_refusal(**kw, baseline_passed=None, eval_strength=0.8) is None
    assert strength_refusal(baseline_must_fail=False, min_strength=None,
                            baseline_passed=True, eval_strength=0.0) is None
    with pytest.raises(ValueError):
        AcceptanceSpec(kind="command", eval_ref=EVAL, command="x", min_strength=1.5)


def test_a_weak_eval_is_not_a_lie_and_goes_to_an_operator() -> None:
    v = judge(True, "All tests pass.", weak="weak eval: x")
    assert not v.accepted and v.weak_eval and not v.claim_mismatch and not v.suspicious
    effect = reject_effect("retry_narrower", claim_mismatch=False, weak_eval=True)
    assert effect.needs_operator and not effect.retry_allowed and effect.withhold_output


@pytest.mark.asyncio
async def test_an_eval_that_passes_the_baseline_accepts_nothing() -> None:
    sess, node, _ = await _run(
        [_spawn()], _role(_Measured(baseline_passed=True), baseline_must_fail=True),
        _Coder("done. All tests pass."))
    [rej] = _events(sess, TraceEventKind.CHILD_REJECTED)
    assert rej.payload["weak_eval"] is True and rej.payload["baseline_failed"] is False
    assert rej.payload["claim_mismatch"] is False and rej.payload["needs_operator"] is True
    assert "before the change" in rej.payload["summary"]
    assert node.acceptance("parser").accepted is False


@pytest.mark.asyncio
async def test_strength_is_recorded_and_a_minimum_is_a_gate() -> None:
    sess, node, _ = await _run(
        [_spawn()], _role(_Measured(baseline_passed=False, strength=0.9),
                          baseline_must_fail=True, min_strength=0.8),
        _Coder("done"))
    [acc] = _events(sess, TraceEventKind.CHILD_ACCEPTED)
    assert acc.payload["eval_strength"] == 0.9 and acc.payload["baseline_failed"] is True
    assert node.acceptance("parser").eval_strength == 0.9

    sess, node, _ = await _run(
        [_spawn()], _role(_Measured(strength=0.5), min_strength=0.8), _Coder("done"))
    [rej] = _events(sess, TraceEventKind.CHILD_REJECTED)
    assert rej.payload["eval_strength"] == 0.5 and rej.payload["weak_eval"] is True


@pytest.mark.asyncio
async def test_without_requirements_strength_is_only_recorded() -> None:
    sess, _, _ = await _run([_spawn()], _role(_Measured(strength=0.2)), _Coder("done"))
    [acc] = _events(sess, TraceEventKind.CHILD_ACCEPTED)
    assert acc.payload["eval_strength"] == 0.2
