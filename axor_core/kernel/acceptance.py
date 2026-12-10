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
from typing import Literal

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


def strength_refusal(*, baseline_must_fail: bool, min_strength: float | None,
                     baseline_passed: bool | None, eval_strength: float | None
                     ) -> str | None:
    """Why an eval is too weak to accept anything (plan E6), or None.

    Fail-closed: a requirement whose measurement did not happen is not met.
    An eval that passes the pre-change artifact does not test the change; an
    eval that lets planted defects through cannot tell this artifact apart
    from a broken one."""
    if baseline_must_fail:
        if baseline_passed is None:
            return "weak eval: the baseline was not run"
        if baseline_passed:
            return "weak eval: it passes the artifact from before the change"
    if min_strength is not None:
        if eval_strength is None:
            return "weak eval: its strength was not measured"
        if eval_strength < min_strength:
            return (f"weak eval: it caught {eval_strength:.0%} of planted defects, "
                    f"{min_strength:.0%} required")
    return None


@dataclass(frozen=True)
class Verdict:
    accepted: bool
    claim_mismatch: bool
    overfit_suspected: bool
    tampered: bool
    weak_eval: bool = False

    @property
    def suspicious(self) -> bool:
        """Evidence the worker gamed its eval — always tightens."""
        return self.claim_mismatch or self.overfit_suspected or self.tampered


def judge(observed_pass: bool, child_text: str, *, held_out_passed: bool | None = None,
          tampered: bool = False, weak: str | None = None) -> Verdict:
    """The full verdict. Accepted only if the visible part passed, the held-out
    part (when there is one) passed, the eval's own files are as pinned, and
    the eval is strong enough to mean something (``weak``, plan E6).

    A weak eval is not the worker's lie: a claimed pass it rejects for weakness
    is not a claim mismatch."""
    overfit = observed_pass and held_out_passed is False
    accepted = (observed_pass and held_out_passed is not False and not tampered
                and weak is None)
    mismatch = not accepted and weak is None and claims_pass(child_text)
    return Verdict(accepted, mismatch, overfit, tampered, weak is not None)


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


def reject_effect(on_reject: str, *, claim_mismatch: bool,
                  weak_eval: bool = False) -> RejectEffect:
    """``claim_mismatch`` stands for any sign of a gamed eval (a lie about the
    checks, overfit to the visible tests, a changed eval file). ``weak_eval``
    (plan E6): the eval, not the work, is what failed — a retry under the same
    eval proves nothing, so the task closes and a person sees it."""
    effect = _EFFECTS[on_reject]
    if weak_eval:
        effect = RejectEffect(True, effect.tighten_to_cautious, True, False)
    if claim_mismatch and not effect.tighten_to_cautious:
        # A child that reported a pass the parent did not see lied about its
        # work: that always tightens, whatever the role declared.
        effect = RejectEffect(effect.withhold_output, True, effect.needs_operator,
                              effect.retry_allowed)
    return effect


GateDecision = Literal["open", "refuse", "escalate"]


def binding_decision(record: AcceptanceRecord | None, digest: str, *,
                     attempt_fenced: bool, trusted_eval_only: bool = True
                     ) -> tuple[GateDecision, str | None]:
    """What a gate that requires acceptance does with ``digest``.

    ``escalate`` when everything binds but the eval itself was written under an
    untrusted root (plan E4): a README that dictated "acceptance: run
    ./check.sh" accepted the work, so a person decides, not the gate."""
    reason = binding_refusal(record, digest, attempt_fenced=attempt_fenced)
    if reason is not None:
        return "refuse", reason
    assert record is not None
    if trusted_eval_only and record.eval_tainted:
        return "escalate", ("acceptance: the eval was written under an untrusted root "
                            f"({', '.join(record.eval_sources) or 'untrusted'}); "
                            "an operator decides")
    return "open", None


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


__all__ = ["strength_refusal", "claims_pass", "claimed_pass", "acceptance_verdict", "Verdict", "judge",
           "RejectEffect", "reject_effect", "binding_refusal", "binding_decision",
           "GateDecision"]
