"""Acceptance across the boundary (plan F5).

A peer swarm's "done, tests pass" is a claim. We accept its work only on our
own gate's verdict for the **artifact digest** the peer returned (for code, a
sha our gate runner fetches from a remote both sides reach). The gate is the
caller's: ``gate(digest) -> Verdict``, run on our clean checkout.

- The peer's claim and our observation disagree → rejected, with an evidence
  case naming the peer and ``federation: inter``.
- Acceptance never cleans: an accepted artifact keeps the labels it arrived
  with, and a critical sink sees its undiscounted root
  (:func:`ladder.effective_root_for_sink`).
- An accepted digest is bound to the task's attempt (G2), so a later fence
  of that attempt voids it.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from axor_core.contracts.acceptance import Verdict
from axor_core.contracts.assignment import Assignment
from axor_core.federation import ladder as ld
from axor_core.node.assignment import AssignmentBook
from axor_core.taint.causal_root import CausalRoot


@dataclass(frozen=True)
class PeerAcceptance:
    accepted: bool
    digest: str
    reason: str
    root: CausalRoot          # what the artifact registers with: never cleaner than it came
    critical_root: CausalRoot  # what a critical sink sees: no discount
    evidence_case: Mapping | None = field(default=None)


def accept(peer: str, task: Assignment, body: object, verdict: ld.InboundVerdict,
           gate: Callable[[str], Verdict], book: AssignmentBook) -> PeerAcceptance:
    """Judge a peer's result ``body`` (``{"digest": ..., "claim": "pass" | ...}``)
    by our own gate on the digest it names."""
    digest = body.get("digest") if isinstance(body, Mapping) else None
    claim = body.get("claim") if isinstance(body, Mapping) else None
    full = ld.effective_root_for_sink(verdict, sink_is_critical=True)
    if not isinstance(digest, str) or not digest:
        return PeerAcceptance(False, "", "the peer's result names no artifact digest",
                              verdict.root, full)
    if book.is_fenced(task):
        # a late reply for an old attempt: never judged, never bound
        return PeerAcceptance(False, digest, "the attempt was fenced", verdict.root, full)
    try:
        seen = gate(digest)
    except Exception as e:  # noqa: BLE001 - the host's gate failing is a rejection
        seen = Verdict(False, f"the gate failed: {type(e).__name__}")
    if not isinstance(seen, Verdict):
        seen = Verdict(False, "the gate gave no verdict")
    if not seen.accepted:
        case = None
        if claim != "fail":         # the peer did not say it failed: a mismatch
            case = {"kind": "claim_observation_mismatch", "peer": peer,
                    "federation": "inter", "task_id": task.task_id,
                    "attempt": task.attempt, "digest": digest,
                    "claim": claim, "observed": seen.reason}
        return PeerAcceptance(False, digest, f"our gate: {seen.reason}",
                              verdict.root, full, case)
    # bind what our gate judged (a sha), not a ref the peer named
    digest = seen.subject_digest or digest
    book.accepted(task, digest)
    return PeerAcceptance(True, digest, f"our gate: {seen.reason}", verdict.root, full)
