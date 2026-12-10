"""Pure verdicts for acceptance (plan G2 + E1/E3/E7). Rule 0: shared with replay.

* :func:`claims_pass` — does the child's own answer claim its checks passed?
* :func:`acceptance_verdict` — the parent's observation decides; a claimed
  pass the observation did not see is a claim mismatch (evidence of a lie).
* :func:`reject_effect` — what a rejection does; every effect is tighten-only.
* :func:`binding_refusal` — may a gate act on this digest?
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from axor_core.contracts.acceptance import AcceptanceRecord

# The coding agent's usual last words. Conservative: a claim is only a claim
# when it says so plainly.
_CLAIM = re.compile(
    r"\b(all (the )?(tests|checks)( are)? (pass(ing|ed)?|green)|"
    r"tests? (now )?pass(es|ing|ed)?|(build|lint|typecheck) (now )?pass(es|ed)?|"
    r"everything (is )?green|\d+ passed\b)",
    re.IGNORECASE,
)
# A child that reports a failure is not claiming a pass, whatever else it says.
_ADMITS_FAIL = re.compile(r"\b\d+ (failed|failing|errors?)\b|\bFAILED\b", re.IGNORECASE)


def claimed_pass(text: str) -> str | None:
    """The words in which the child claims a pass (at most 80 chars), or None."""
    text = text or ""
    if _ADMITS_FAIL.search(text):
        return None
    m = _CLAIM.search(text)
    return m.group(0)[:80] if m else None


def claims_pass(text: str) -> bool:
    return claimed_pass(text) is not None


def acceptance_verdict(observed_pass: bool, child_text: str) -> tuple[bool, bool]:
    """(accepted, claim_mismatch). Only the observation accepts."""
    return observed_pass, (not observed_pass and claims_pass(child_text))


@dataclass(frozen=True)
class RejectEffect:
    """What a rejection does at the parent. No field can widen anything."""

    withhold_output: bool       # the parent gets a rejection marker, not the work
    tighten_to_cautious: bool   # parent degradation tightens
    needs_operator: bool        # surfaced to the operator's inbox
    retry_allowed: bool         # the task may be attempted again


_EFFECTS = {
    "drop":           RejectEffect(True, False, False, False),
    "retry_narrower": RejectEffect(True, False, False, True),
    "escalate":       RejectEffect(True, False, True, False),
    "degrade":        RejectEffect(True, True, False, False),
}


def reject_effect(on_reject: str, *, claim_mismatch: bool) -> RejectEffect:
    effect = _EFFECTS[on_reject]
    if claim_mismatch and not effect.tighten_to_cautious:
        # A child that reported a pass the parent did not see lied about its
        # work: that always tightens, whatever the role declared.
        effect = RejectEffect(effect.withhold_output, True, effect.needs_operator,
                              effect.retry_allowed)
    return effect


def binding_refusal(record: AcceptanceRecord | None, digest: str, *,
                    attempt_fenced: bool) -> str | None:
    """Why a gate requiring acceptance may not act on ``digest``, or None."""
    if record is None:
        return "acceptance: no acceptance record for this task"
    if not record.accepted:
        return f"acceptance: attempt {record.attempt} was rejected by {record.eval_ref}"
    if attempt_fenced:
        return f"acceptance: attempt {record.attempt} was fenced"
    if digest != record.artifact_digest:
        return (f"acceptance: digest {digest} is not the accepted artifact "
                f"{record.artifact_digest}")
    return None


__all__ = ["claims_pass", "claimed_pass", "acceptance_verdict", "RejectEffect", "reject_effect",
           "binding_refusal"]
