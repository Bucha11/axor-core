"""Declassification (plan T1): a signed operator attestation over one value.

Taint is never cleaned by anything automatic — not acceptance (G2), not a hop,
not time. The one release is an operator's, signed under the org root (O1)
with ``declassify`` in its certificate's scopes, naming exactly what it
releases:

* ``value_digest``: ``sha256:<hex>`` of the value's UTF-8 bytes, or
* ``path`` + ``at_sha`` + ``blob``: a file as it is at a commit — ``blob`` its
  git blob id, which the caller checks against the bytes it read.

The release is :meth:`TaintEngine.declassify_value`: that value leaves the
per-value ledger (an intra sink carrying it is clean), the floor for that
exact secret lifts — and nothing more: egress stays judged by the context,
the value is not made trusted. Traced as ``taint_cleared``; a refused attempt
as ``taint_clearance_attempted``.

Only a person's key releases: an operator or org admin whose certificate's
scopes list ``declassify``, never a service. It is checked at use against a
CRL the machine holds (none is a refusal), within the namespace that owns
the engine, under the signer's certificate constraints, once per engine.

Residual: a secret re-encoded (base64, split) is a different value — per value
it is clean on an intra sink, and the reader's floor is not armed by it.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

from axor_core.contracts.degradation import GovernanceAuthority
from axor_core.kernel.org import Authority, Refusal, RootState, Verify, chain_valid

# who may release: a person's key, never a service's
RELEASERS = frozenset({"operator", "org_admin"})


def value_digest(content: str | bytes) -> str:
    data = content.encode("utf-8") if isinstance(content, str) else bytes(content)
    return "sha256:" + hashlib.sha256(data).hexdigest()


def blob_id(content: str | bytes) -> str:
    """git's blob id of ``content``: what a file at a commit is named by."""
    data = content.encode("utf-8") if isinstance(content, str) else bytes(content)
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def names(statement: Mapping, content: str | bytes, path: str = "", at_sha: str = "") -> bool:
    """Whether the statement names exactly this value (or this file at this
    commit, with these bytes)."""
    body = statement.get("body") or {}
    if (body.get("value_digest") is not None) == (body.get("blob") is not None):
        return False                                   # exactly one form
    if body.get("value_digest") is not None:
        return body.get("value_digest") == value_digest(content)
    if body.get("blob") is not None:
        return (bool(path) and body.get("path") == path and bool(at_sha)
                and body.get("at_sha") == at_sha and body.get("blob") == blob_id(content))
    return False


def declassify(engine: object, root: RootState, chain: Sequence[Mapping], statement: Mapping,
               now: int, crl: Mapping | None, verify: Verify, content: str,
               *, owner: str, labels: Mapping[str, str] | None = None,
               path: str = "", at_sha: str = "") -> int | Refusal:
    """Release ``content`` in ``engine`` on a valid signed declassification;
    the fragments released, or why not (traced either way). ``owner`` is the
    namespace whose engine this is (``operator/ada``, ``program/p1``);
    ``labels`` the engine's (program, swarm …) for the signer's constraints."""
    body = statement.get("body") if isinstance(statement, Mapping) else None

    def refuse(reason: str) -> Refusal:
        engine.refuse_clearance(f"declassify: {reason}")  # type: ignore[attr-defined]
        return Refusal(reason)

    if not isinstance(body, Mapping) or body.get("kind") != "declassify":
        return refuse("not a declassification")
    if not isinstance(content, str):
        return refuse("no value to release")       # the ledger keys text
    if not body.get("doc_id") or body.get("seq") is None:
        return refuse("it names no document and sequence")
    if crl is None:
        return refuse("no CRL held: a release is checked against revocations")
    try:
        authority = chain_valid(root, chain, statement, now, crl, verify)
        named = names(statement, content, path, at_sha)
    except Exception as exc:  # noqa: BLE001 - malformed input is refused, and traced
        return refuse(f"malformed: {type(exc).__name__}")
    if isinstance(authority, Refusal):
        return refuse(authority.reason)
    if not isinstance(authority, Authority) or "declassify" not in authority.scopes \
            or authority.role not in RELEASERS:
        return refuse("its signer may not declassify")
    if not (authority.namespace == "org" or owner == authority.namespace
            or owner.startswith(authority.namespace + "/")):
        return refuse("the value is outside its signer's namespace")
    have = dict(labels or {})
    if any(have.get(k) != v for k, v in dict(authority.constraints).items()):
        return refuse("the value is outside its signer's constraints")
    if not named:
        return refuse("it names another value")
    if not engine.released_once(  # type: ignore[attr-defined]
            (str(body.get("doc_id")), str(body.get("seq")), authority.serial)):
        return refuse("already released here")
    release = GovernanceAuthority(
        authority_id=authority.signer, authority_type="human_operator",
        reason_code="declassify",
        audit_id=f"{body.get('doc_id')}:{body.get('seq')}:{authority.serial}")
    return engine.declassify_value(content, release)  # type: ignore[attr-defined]
