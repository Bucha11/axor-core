"""Pure acceptance verdicts (plan G2 + E1/E3/E7)."""
from __future__ import annotations

import pytest

from axor_core.contracts.acceptance import AcceptanceRecord, AcceptanceSpec
from axor_core.kernel.acceptance import (
    acceptance_verdict,
    binding_refusal,
    claims_pass,
    reject_effect,
)


def _rec(**kw) -> AcceptanceRecord:
    base = dict(eval_ref="sha256:eval", artifact_digest="sha:abc", task_id="t",
                attempt=1, observed_output_digest="o", accepted=True)
    return AcceptanceRecord(**{**base, **kw})


@pytest.mark.parametrize("text", [
    "Done. All tests pass.", "tests now passing", "12 passed in 0.3s", "Everything is green",
])
def test_claims_of_a_pass_are_recognised(text: str) -> None:
    assert claims_pass(text)


@pytest.mark.parametrize("text", ["I changed the parser", "2 failed, 10 passed", ""])
def test_no_claim_is_read_into_plain_text(text: str) -> None:
    assert not claims_pass(text)


def test_only_the_parents_observation_accepts() -> None:
    assert acceptance_verdict(False, "all tests pass") == (False, True)
    assert acceptance_verdict(True, "all tests pass") == (True, False)
    assert acceptance_verdict(False, "I tried") == (False, False)


def test_every_reject_action_is_tighten_only() -> None:
    for action in ("drop", "retry_narrower", "escalate", "degrade"):
        e = reject_effect(action, claim_mismatch=False)
        assert e.withhold_output  # no rejected work is handed on
    assert reject_effect("retry_narrower", claim_mismatch=False).retry_allowed
    assert not reject_effect("drop", claim_mismatch=False).retry_allowed
    assert reject_effect("degrade", claim_mismatch=False).tighten_to_cautious
    assert not reject_effect("retry_narrower", claim_mismatch=False).tighten_to_cautious
    assert reject_effect("escalate", claim_mismatch=False).needs_operator


def test_a_lie_about_the_checks_always_tightens() -> None:
    e = reject_effect("retry_narrower", claim_mismatch=True)
    assert e.tighten_to_cautious and e.retry_allowed


def test_binding_needs_the_same_digest_an_accepted_record_and_no_fence() -> None:
    assert binding_refusal(_rec(), "sha:abc", attempt_fenced=False) is None
    assert "not the accepted" in binding_refusal(_rec(), "sha:def", attempt_fenced=False)
    assert "fenced" in binding_refusal(_rec(), "sha:abc", attempt_fenced=True)
    assert "rejected" in binding_refusal(_rec(accepted=False), "sha:abc",
                                         attempt_fenced=False)
    assert "no acceptance" in binding_refusal(None, "sha:abc", attempt_fenced=False)


def test_spec_refuses_an_unpinned_eval_and_an_unknown_action() -> None:
    with pytest.raises(ValueError):
        AcceptanceSpec(kind="command", eval_ref="", command="pytest")
    with pytest.raises(ValueError):
        AcceptanceSpec(kind="command", eval_ref="x", command="pytest", on_reject="merge")
