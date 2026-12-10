"""Effect leases and remote spawn (spec v2 Ch.4 §3, §4c, §4d; plan L4).

A lease is a grant of effect authority from a parent to a child along the spawn
edge: ``{node_id, task_id, attempt, ttl}``. Effect-bearing calls need a lease
that has not run out; reads do not. The child counts the TTL down on its own
monotonic clock from receipt; the parent treats the lease as gone at
``last_send + ttl + grace``. After that point a silent attempt can no longer
cause effects, so the parent may fence it and start another without two agents
acting on one task — the only automatic recovery §4d allows.

Durations, never timestamps: callers pass readings of their own monotonic
clock. Pure and stdlib-only (Rule 0).
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

# Calls that read or reason. Everything else — writes, shells, fetches, sends,
# spawns, and every tool this list does not name — bears an effect.
READ_ONLY_TOOLS = frozenset({
    "read", "view", "cat", "read_file", "glob", "grep", "search", "ls", "list",
    "list_files", "escalate", "escalate_policy",
})

DEFAULT_REMOTE_TTL = 300.0     # a remote_spawn edge is lease-bound by default
DEFAULT_GRACE = 60.0


def is_effect(tool: str) -> bool:
    """Fail-closed: an unknown tool bears an effect."""
    return tool.lower() not in READ_ONLY_TOOLS


@dataclass(frozen=True)
class HeldLease:
    """The child's side: what it was granted and when it heard (its clock)."""

    task_id: str
    attempt: int
    ttl: float
    received: float

    def remaining(self, now: float) -> float:
        return max(0.0, self.ttl - (now - self.received))

    def renewed(self, ttl: float, now: float) -> HeldLease:
        return HeldLease(self.task_id, self.attempt, ttl, now)


def lease_denial(lease: HeldLease | None, bound: bool, tool: str, now: float) -> str | None:
    """Why a lease-bound node may not make this call, or None. A node that is
    not lease-bound needs none (the single-host default)."""
    if not bound or not is_effect(tool):
        return None
    if lease is None:
        return (f"effect lease: '{tool}' bears an effect and this node holds no lease "
                "— reads and reasoning only")
    if lease.remaining(now) <= 0:
        return (f"effect lease expired: '{tool}' bears an effect and the parent has "
                "not renewed this node's lease — reads and reasoning only, report "
                "what you have")
    return None


def child_ttl(requested: float, own: HeldLease | None, bound: bool, now: float) -> float:
    """A lease never outlives its grantor's: a child gets at most what the
    parent has left (§4c: leases narrow down the tree)."""
    if not bound:
        return max(0.0, requested)
    if own is None:
        return 0.0
    return max(0.0, min(requested, own.remaining(now)))


@dataclass(frozen=True)
class GrantedLease:
    """The parent's side of one attempt's lease (its clock)."""

    task_id: str
    attempt: int
    ttl: float
    last_sent: float
    grace: float = DEFAULT_GRACE

    def expiry(self) -> float:
        return self.last_sent + self.ttl + self.grace


def renewal_refusal(*, fenced: bool, stopped: bool, budget_exhausted: bool) -> str | None:
    """Why the parent does not renew (§4c): each is a reason the child should
    lose effect authority, never gain it."""
    if fenced:
        return "attempt fenced"
    if stopped:
        return "stopped"
    if budget_exhausted:
        return "subtree budget exhausted"
    return None


def silent_fence_refusal(lease: GrantedLease | None, now: float, *,
                         operator: bool) -> str | None:
    """May the parent fence a silent attempt (§4d)? Automatically only when it
    was lease-bound and the parent's expiry point has passed; otherwise only an
    operator, who records that they accepted the risk the old attempt is still
    acting."""
    if operator:
        return None
    if lease is None:
        return ("fence_refused: the attempt holds no lease, so it may still be "
                "acting — fencing it needs an operator")
    if now < lease.expiry():
        return (f"fence_refused: the attempt's lease runs until "
                f"{lease.expiry() - now:.0f}s from now (ttl + grace)")
    return None


def remote_spawn_refusal(host: str, allowed: Iterable[str] | None) -> str | None:
    """``remote_spawn(host_selector)`` (§3): a spawn edge whose child runs on
    another host needs this node to hold the capability for a selector naming
    that host. None = the node does not hold it (the default: it is not
    delegable)."""
    if allowed is None:
        return ("remote_spawn: this node may not place work on another host "
                "(not delegated to its role)")
    if not any(fnmatchcase(host, sel) for sel in allowed):
        return f"remote_spawn: host {host!r} matches none of {sorted(allowed)}"
    return None


__all__ = ["READ_ONLY_TOOLS", "DEFAULT_REMOTE_TTL", "DEFAULT_GRACE", "is_effect",
           "HeldLease", "GrantedLease", "lease_denial", "child_ttl", "renewal_refusal",
           "silent_fence_refusal", "remote_spawn_refusal"]
