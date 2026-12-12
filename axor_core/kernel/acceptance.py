"""Pure acceptance verdicts (plan G2): the built-in kinds, and the binding rule.

``findings`` and ``schema`` are decided here, from the artifact alone.
``command`` and ``judge`` are the host's (it runs the command on a clean
checkout, or asks the judge); core only records their verdict.
"""
from __future__ import annotations

import hashlib
import json

from axor_core.contracts.acceptance import Verdict


def artifact_digest(text: str) -> str:
    """The digest acceptance records for an answer: sha256 of its UTF-8 bytes.
    A host binding to it computes the same thing."""
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def findings_verdict(checked: dict | None) -> Verdict:
    """Accept a findings answer only if it has findings and every one was
    verified against a file the child actually read."""
    if not checked:
        return Verdict(False, "no findings answer to check")
    verified, unverified = int(checked.get("verified", 0)), int(checked.get("unverified", 0))
    if verified == 0:
        return Verdict(False, "no verified findings")
    if unverified:
        return Verdict(False, f"{unverified} finding(s) name files the child never read")
    return Verdict(True, f"{verified} finding(s), all verified")


def schema_verdict(artifact: str, required: tuple[str, ...]) -> Verdict:
    try:
        obj = json.loads(artifact)
    except (TypeError, ValueError):
        return Verdict(False, "the answer is not JSON")
    if not isinstance(obj, dict):
        return Verdict(False, "the answer is not a JSON object")
    missing = [k for k in required if k not in obj]
    if missing:
        return Verdict(False, f"missing required keys: {', '.join(missing)}")
    return Verdict(True, "all required keys present")


def binding_holds(accepted_digest: str | None, acted_on_digest: str, fenced: bool) -> bool:
    """A gate that requires acceptance acts only on the exact artifact that was
    accepted, from an attempt that was not fenced."""
    return bool(accepted_digest) and not fenced and accepted_digest == acted_on_digest
