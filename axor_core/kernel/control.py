"""Control over a tree (plan phase 4): the coordinates an operator or the
kernel can move, and the rule that no automatic path loosens them.

A node's control point is ``(stopped, paused, budget_cap, level_floor,
broken_tasks)``. Every signal the kernel raises on its own — a sibling
breaker, a retry breaker, a lower cap, a raised floor — is folded with
:func:`narrow`, the lattice join toward "more restricted". Loosening exists
(resume, a higher cap, a lower floor, a breaker reset) but only as a signed
operator fact, applied by the adapter, never through :func:`narrow`.

Also here, because the runtime and the plane must agree on them:
- :func:`floor_for` / :func:`floor_denial` — G7, an operator level floor
  scoped to a subtree root;
- :func:`sibling_trip` — G8, k-of-n rejected siblings stop a stage;
- :func:`subtree_stop_status` — L3, a subtree's stop phase is its slowest
  node's, and ``unknown`` while any node is stale.

Pure and stdlib-only (Rule 0).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from axor_core.contracts.degradation import DegradationLevel

# what a LOCKED node may still call (mirrors the degradation engine's set)
LOCKED_ALLOWED = frozenset({"read", "escalate", "escalate_policy"})
_BASH = frozenset({"bash", "shell", "execute", "run"})
_WRITE = frozenset({"write", "edit", "multiedit", "apply_patch", "notebookedit"})


@dataclass(frozen=True)
class Control:
    stopped: bool = False
    paused: bool = False
    budget_cap: int | None = None          # None = no cap
    level_floor: int = int(DegradationLevel.NORMAL)
    broken: frozenset[str] = field(default_factory=frozenset)


def _min_cap(a: int | None, b: int | None) -> int | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def narrow(a: Control, b: Control) -> Control:
    """The join toward restriction: the result is at least as narrow as both."""
    return Control(
        stopped=a.stopped or b.stopped,
        paused=a.paused or b.paused,
        budget_cap=_min_cap(a.budget_cap, b.budget_cap),
        level_floor=max(a.level_floor, b.level_floor),
        broken=a.broken | b.broken,
    )


def at_least_as_narrow(a: Control, b: Control) -> bool:
    """Is ``a`` at least as restricted as ``b`` on every coordinate?"""
    cap_ok = b.budget_cap is None or (a.budget_cap is not None and a.budget_cap <= b.budget_cap)
    return ((a.stopped or not b.stopped) and (a.paused or not b.paused) and cap_ok
            and a.level_floor >= b.level_floor and a.broken >= b.broken)


# ── G7: subtree level floor ──────────────────────────────────────────────────


def floor_for(floors: Mapping[str, int], path: Sequence[str]) -> int:
    """The floor in force for the node at the end of ``path`` (root → node):
    the highest floor set on any node of the path — a floor on a subtree root
    binds every node under it, and no node can sit below its ancestor's."""
    return max((int(floors[n]) for n in path if n in floors),
               default=int(DegradationLevel.NORMAL))


def raise_floor(current: int, requested: int) -> tuple[int, bool]:
    """``(new floor, refused)``. Narrowing-only at the adapter, like the call
    cap: a request below the floor in force is refused, not applied."""
    if requested < current:
        return current, True
    return requested, False


def floor_denial(floor: int, tool: str) -> str | None:
    """What an operator floor forbids, independent of quarantined sources: at
    LOCKED or above everything but read/escalate; at RESTRICTED bash and
    writes. CAUTIOUS narrows no tool."""
    name = tool.lower()
    level = DegradationLevel(min(int(floor), int(DegradationLevel.TERMINAL)))
    if level >= DegradationLevel.LOCKED and name not in LOCKED_ALLOWED:
        return (f"degradation enforcement: operator level floor {level.name} on this "
                f"subtree — tool '{tool}' is not permitted (only read/escalate)")
    if level == DegradationLevel.RESTRICTED and (name in _BASH or name in _WRITE):
        return (f"degradation enforcement: operator level floor RESTRICTED on this "
                f"subtree — tool '{tool}' is restricted")
    return None


# ── G9: budget slices ────────────────────────────────────────────────────────


def child_slice(cap: int | None, spent: int, siblings: int = 1,
                requested: int | None = None) -> int | None:
    """The calls a child is allocated at spawn: an even share of what the
    parent has left among the siblings starting together, or less if the spawn
    asks for less. None when the parent has no call cap (nothing to slice)."""
    if cap is None:
        return None
    remaining = max(0, cap - spent)
    share = remaining // max(1, siblings)
    if requested is not None and requested >= 0:
        share = min(share, requested)
    return share


def slice_refund(reserved: int, used: int | None) -> int:
    """What returns to the parent when the child ends: the unspent part of
    its slice. A child whose use is unknown (it crashed) returns nothing."""
    if used is None:
        return 0
    return max(0, reserved - max(0, used))


# ── G8: sibling breaker ──────────────────────────────────────────────────────


def sibling_trip(outcomes: Iterable[str], k: int | None) -> bool:
    """Do ``k`` rejected siblings stop the stage? ``outcomes`` are the stage's
    finished children: ``rejected`` (the parent's check refused the work) or
    ``restricted`` (the child reached RESTRICTED or above) count."""
    if not k or k <= 0:
        return False
    return sum(1 for o in outcomes if o in ("rejected", "restricted")) >= k


# ── L3: stop phases ──────────────────────────────────────────────────────────

STOP_PHASES = ("running", "applied", "drained", "exited")


def subtree_stop_status(nodes: Mapping[str, tuple[str, float]], now: float,
                        stale_after: float) -> str:
    """A subtree's stop status: the least advanced phase of its nodes
    (``applied`` < ``drained``; ``running`` if any has not applied the stop),
    and ``unknown`` while any node's last heartbeat is older than
    ``stale_after`` — an unreachable node may still be acting.

    ``exited`` (plan L5) comes only from a supervisor that saw the process
    end; such a node is silent by nature, so its silence is not staleness.

    ``nodes`` maps node id → (stop_phase, last heartbeat time)."""
    if not nodes:
        return "unknown"
    rank = {p: i for i, p in enumerate(STOP_PHASES)}
    worst = len(STOP_PHASES) - 1
    for phase, seen in nodes.values():
        if phase not in rank or (phase != "exited" and now - seen > stale_after):
            return "unknown"
        worst = min(worst, rank[phase])
    return STOP_PHASES[worst]


def endings(*, settled: bool, drained: bool, exit_observed: bool) -> dict[str, bool]:
    """Spec v2 Ch.4 §4b: three facts with different evidence, never folded
    into one "died". settled — the parent's trace has an outcome for the task;
    ended — the node said it drained; destroyed — a supervisor saw the exit."""
    return {"settled": settled, "ended": drained or exit_observed,
            "destroyed": exit_observed}


__all__ = ["Control", "narrow", "at_least_as_narrow", "floor_for", "raise_floor",
           "floor_denial", "sibling_trip", "child_slice", "slice_refund", "subtree_stop_status", "STOP_PHASES", "endings",
           "LOCKED_ALLOWED"]
