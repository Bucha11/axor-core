"""The organization above federations (spec v2 Ch.7; plan O1–O5).

The org is not a federation. It certifies which federation belongs to which
seat or team, sets ceilings every node's local config is intersected with,
and may narrow — stop, pause, budget down, revoke, fence — never widen, inject
or spawn. Everything here is the pure half of that, shared by the adapter that
enforces it and by replay:

* :func:`certificate_refusal` — O1, is a federation certificate good now;
* :func:`intersect` — O2, effective posture = local config ∩ every ceiling;
* :func:`org_command_refusal` / :func:`quorum_refusal` — O3, the closed
  narrowing command set and the blast-radius quorum;
* :func:`org_peer_level` / :func:`shared_entry_sources` — O4, a certified
  colleague is ``org_peer`` (L1, L2 at best), and what another federation
  wrote to a shared store is foreign when read back;
* :func:`content_refusal` — O5, content is not the org's by default, and no
  content flows until the remote-sessions channel is end-to-end encrypted.

Signature checks live in :mod:`axor_core.federation.org`; this module only
decides. Pure and stdlib-only (Rule 0).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase

# ── O1: certificates ──────────────────────────────────────────────────────────

FEDERATION_KINDS = ("seat", "production")
CERT_ROLES = ("federation", "org_admin")
DEFAULT_REVOCATION_FRESHNESS = 24 * 3600.0


def certificate_refusal(cert: Mapping, now: float, *, revoked: Iterable[str],
                        revocations_issued: float | None,
                        freshness: float = DEFAULT_REVOCATION_FRESHNESS) -> str | None:
    """Why a certificate (already verified against the pinned root) does not
    hold now, or None. ``now`` and the times are epoch seconds from the
    caller; a revocation list older than ``freshness`` — or none at all —
    leaves every other federation uncertified (fail closed for trust between
    federations, never for the node's own work)."""
    if cert.get("kind") not in FEDERATION_KINDS and cert.get("role") != "org_admin":
        return f"certificate: unknown kind {cert.get('kind')!r}"
    if cert.get("role", "federation") not in CERT_ROLES:
        return f"certificate: unknown role {cert.get('role')!r}"
    not_after = cert.get("not_after")
    # integer epoch seconds: signed documents carry no floats (JCS here)
    if not isinstance(not_after, int) or isinstance(not_after, bool) or now >= not_after:
        return "certificate: expired"
    if revocations_issued is None or now - revocations_issued > freshness:
        return "certificate: no fresh revocation list — other federations are uncertified"
    if str(cert.get("pubkey", "")).lower() in {str(r).lower() for r in revoked}:
        return "certificate: revoked"
    return None


# ── O2: ceilings ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Posture:
    """What a node may do. ``None`` on a set = no restriction on that key."""

    tools: frozenset[str] | None = None
    models: frozenset[str] | None = None
    budget_cap_calls: int | None = None
    remote_spawn_hosts: tuple[str, ...] | None = None
    lease_required: bool = False
    require_attestation: bool = False
    revoked: frozenset[str] = field(default_factory=frozenset)


def _meet_set(local: frozenset[str] | None, ceiling: frozenset[str] | None,
              key: str, widened: list[str]) -> frozenset[str] | None:
    if ceiling is None:
        return local
    if local is None:
        return ceiling
    if ceiling - local:
        widened.append(f"{key}: {sorted(ceiling - local)}")
    return local & ceiling


def intersect(local: Posture, ceilings: Sequence[Posture]) -> tuple[Posture, tuple[str, ...]]:
    """Effective posture = local config ∩ every applicable ceiling, and what
    the ceilings asked that would have widened the local config (each a no-op,
    reported ``rejected_widening``). A ceiling only subtracts."""
    out = local
    widened: list[str] = []
    for c in ceilings:
        cap = out.budget_cap_calls
        if c.budget_cap_calls is not None:
            if cap is not None and c.budget_cap_calls > cap:
                widened.append(f"budget_cap_calls: {c.budget_cap_calls} > {cap}")
            cap = c.budget_cap_calls if cap is None else min(cap, c.budget_cap_calls)
        hosts = out.remote_spawn_hosts
        if c.remote_spawn_hosts is not None:
            if hosts is None:
                hosts = ()            # the local config places nothing elsewhere
                if c.remote_spawn_hosts:
                    widened.append(f"remote_spawn_hosts: {list(c.remote_spawn_hosts)}")
            else:
                # a local selector survives only inside one the ceiling allows
                hosts = tuple(h for h in hosts
                              if any(fnmatchcase(h, sel) for sel in c.remote_spawn_hosts))
        out = replace(
            out,
            tools=_meet_set(out.tools, c.tools, "tools", widened),
            models=_meet_set(out.models, c.models, "models", widened),
            budget_cap_calls=cap,
            remote_spawn_hosts=hosts,
            lease_required=out.lease_required or c.lease_required,
            require_attestation=out.require_attestation or c.require_attestation,
            revoked=out.revoked | c.revoked,
        )
    return out, tuple(widened)


def tool_refusal(posture: Posture, tool: str) -> str | None:
    name = tool.lower()
    if name in {t.lower() for t in posture.revoked}:
        return f"org: capability '{tool}' was revoked"
    if posture.tools is not None and name not in {t.lower() for t in posture.tools}:
        return f"org: '{tool}' is outside the org ceiling"
    return None


def selector_matches(selector: Mapping, node: Mapping) -> bool:
    """Which nodes a policy or command reaches. Every key given must match:
    ``all``, ``kind`` (seat | production), ``team``, ``federation``, ``node``
    (a glob over node ids)."""
    if not selector:
        return False
    if selector.get("all") is True and len(selector) == 1:
        return True
    for key in ("kind", "team", "federation"):
        if key in selector and selector[key] != node.get(key):
            return False
    if "node" in selector and not fnmatchcase(str(node.get("node_id", "")),
                                              str(selector["node"])):
        return False
    return any(k in selector for k in ("all", "kind", "team", "federation", "node"))


# ── O3: org commands ──────────────────────────────────────────────────────────

ORG_COMMANDS = frozenset({"stop", "pause", "budget_cap", "revoke_capability", "policy",
                          "fence"})
DEFAULT_QUORUM_NODES = 10


def org_command_refusal(delta: Mapping) -> str | None:
    """An org key moves a node only within the closed narrowing set. Anything
    else — injection, excision, spawn, resume, budget up, breaker reset — is
    ``sig_role_insufficient``. Whether ``budget_cap`` lowers is the adapter's
    lattice (decrease-only); here it must at least be a number."""
    extra = sorted(set(delta) - ORG_COMMANDS)
    if extra:
        return f"sig_role_insufficient: an org key cannot send {extra}"
    if "stop" in delta and delta["stop"] is not True:
        return "sig_role_insufficient: an org key cannot resume a node"
    if "pause" in delta and delta["pause"] is not True:
        return "sig_role_insufficient: an org key cannot resume a node"
    if "budget_cap" in delta and not isinstance(delta["budget_cap"], int):
        return "org: budget_cap must be a number of calls"
    if "revoke_capability" in delta and not isinstance(delta["revoke_capability"], str):
        return "org: revoke_capability names one tool"
    return None


def quorum_needed(federations: int, nodes: int,
                  threshold_nodes: int = DEFAULT_QUORUM_NODES) -> int:
    """A command reaching more than one federation, or more than the
    threshold of nodes, needs two distinct org admins."""
    return 2 if federations > 1 or nodes > threshold_nodes else 1


def quorum_refusal(signers: Iterable[str], federations: int, nodes: int,
                   threshold_nodes: int = DEFAULT_QUORUM_NODES) -> str | None:
    distinct = {s for s in signers if s}
    need = quorum_needed(federations, nodes, threshold_nodes)
    if len(distinct) < need:
        return (f"quorum: this command reaches {federations} federation(s), {nodes} "
                f"node(s) and needs {need} distinct org admins, has {len(distinct)}")
    return None


# ── O4: between seats ─────────────────────────────────────────────────────────

ORG_PEER = "org_peer"


def org_peer_level(*, certified: bool, attested: bool, discount_named: bool) -> str:
    """The ladder level (federation/ladder.py) a colleague's federation gets:
    uncertified is L0; certified is L1 — identity, so reputation accrues; L2
    only with a governance attestation AND an org policy naming the discount.
    Never label authority."""
    if not certified:
        return "l0"
    if attested and discount_named:
        return "l2"
    return "l1"


def shared_entry_sources(*, origin: str, reader: str, labels: Iterable[str],
                         critical: bool = False) -> tuple[frozenset[str], bool]:
    """What an entry in a shared org store carries when ``reader`` reads it:
    (sources, discountable). Written by the reader's own federation: its labels
    as they were. Written by another: its labels plus ``memory`` — foreign
    content, re-derived by the reader, never cleaner for having passed through
    "the org". Skills and other critical inputs are never discountable."""
    sources = frozenset(labels)
    if origin == reader:
        return sources, not critical
    return sources | {"memory"}, not critical


# ── O5: content ───────────────────────────────────────────────────────────────

def content_refusal(*, policy_allows: bool, e2e: bool) -> str | None:
    """The org sees governance, not content. A content policy turns it on per
    selector — and no content flows over a channel the plane can read."""
    if not policy_allows:
        return "org: content is the seat's — no content-visibility policy covers it"
    if not e2e:
        return ("org: content visibility waits for end-to-end encrypted remote "
                "sessions — the relay can read this channel")
    return None


__all__ = ["FEDERATION_KINDS", "CERT_ROLES", "DEFAULT_REVOCATION_FRESHNESS",
           "certificate_refusal", "Posture", "intersect", "tool_refusal",
           "selector_matches", "ORG_COMMANDS", "DEFAULT_QUORUM_NODES",
           "org_command_refusal", "quorum_needed", "quorum_refusal", "ORG_PEER",
           "org_peer_level", "shared_entry_sources", "content_refusal"]
