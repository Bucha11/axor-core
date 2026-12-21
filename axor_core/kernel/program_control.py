"""Reviews across members and program-wide control (plan PG6, PG7), pure.

- **PG6.** A reviewer is picked program-wide, by hash over the live slots,
  preferring another member and then another family (five Codex swarms
  reviewing only each other is monoculture). A program of one member (a
  single swarm) has nobody else: its reviewer is another slot of its own,
  another lane and family first. A review counts only when its
  reviewer's swarm is a member's in the program, and, when the program says
  so, from another member or family.
- **PG7.** The owner's commands are the closed narrowing set signed under
  the program-owner certificate (or an ops_delegate under it), over
  selectors that may name ``member`` and ``workstream``. They select program
  work only: an agent without the program's label is never theirs. Per
  member breakers quarantine that member's program channel; lifting needs
  the owner's signature.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from axor_core.kernel import org as ko
from axor_core.kernel import swarm as sw
from axor_core.kernel.program import Program

# ── PG6 ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Slot:
    member: str
    slot: str
    family: str           # the runtime or provider family (claude-code, codex, ...)


def pick_reviewer(program: Program, author: Slot, live: Sequence[Slot], key: str
                  ) -> Slot | None:
    """The reviewer of ``key`` (a PR, a head): by hash among the live slots,
    never the author's slot; another member first, then another family. When
    the program requires cross-member or cross-family review, a slot that
    does not give it is never picked."""
    def rank(s: Slot) -> tuple:
        h = hashlib.sha256(f"{key}\0{s.member}\0{s.slot}".encode()).hexdigest()
        return (s.member == author.member, s.family == author.family, h)
    out = sorted((s for s in live if (s.member, s.slot) != (author.member, author.slot) and
                  _gives(program, author, s.member, s.family)), key=rank)
    if not out and len(program.members) == 1 and not program.ceiling.cross_family_review \
            and author in live:
        return author        # one member, one lane: another run of it reviews
    return out[0] if out else None


def _gives(program: Program, author: Slot, member: str, family: str) -> bool:
    c = program.ceiling
    # a family not known (a lane mixing runtimes) never gives another family
    return not (c.cross_member_review and len(program.members) > 1
                and member == author.member) and \
        not (c.cross_family_review and (not family or family == author.family))


def review_counts(program: Program, author: Slot, reviewer_swarm: str,
                  reviewer_labels: Mapping[str, str], members_by_swarm: Mapping[str, str],
                  family_of: Mapping[str, str] | None = None) -> str | None:
    """Why a review (its reviewer host signed it with its spawn labels) does
    not count (None: it counts)."""
    member = members_by_swarm.get(reviewer_swarm)
    if member is None:
        return f"{reviewer_swarm} is no member's swarm in the program"
    if reviewer_labels.get("slot") == author.slot and member == author.member:
        return "the author does not review itself"
    family = (family_of or {}).get(reviewer_labels.get("variant", ""),
                                   reviewer_labels.get("runtime", ""))
    if not family or not reviewer_labels.get("slot"):
        return "a review names the slot and the runtime it came from"
    if not _gives(program, author, member, family):
        return "the program needs a review from another member or family"
    return None


# ── PG7: the owner's commands ───────────────────────────────────────────────

PROGRAM_SELECTOR_KEYS = sw.SELECTOR_KEYS | {"member", "workstream"}


def owner_command(program: Program, statement: Mapping, authority: object
                  ) -> Mapping | ko.Refusal:
    """The command body, when it is the program owner's (or an ops
    delegate's under it), for this program, and narrowing; a refusal
    otherwise. ``authority`` is what :func:`org.chain_valid` returned."""
    if not isinstance(authority, ko.Authority) or \
            authority.role not in ("program_owner", "service:ops_delegate") or \
            authority.namespace != f"program/{program.id}":
        return ko.Refusal("a program command is signed under the program owner's certificate")
    if statement.get("kind") != "command" or statement.get("program") != program.id:
        return ko.Refusal("not a command for this program")
    if statement.get("action") not in ko.NARROWING_ACTIONS - {"floor"}:
        return ko.Refusal(f"{statement.get('action')!r} is not in the closed narrowing set")
    sel = statement.get("selector")
    if not isinstance(sel, Mapping) or set(sel) - PROGRAM_SELECTOR_KEYS or \
            not all(isinstance(v, str) and v for v in sel.values()):
        return ko.Refusal(f"a selector names only {sorted(PROGRAM_SELECTOR_KEYS)}")
    return statement


def selects(program: Program, command: Mapping, labels: Mapping[str, str]) -> bool:
    """Whether a verified owner command holds this agent: program work only
    (its ``program`` label), then every selector key."""
    if labels.get("program") != program.id:
        return False
    return sw.matches(command.get("selector") or {}, labels)


# ── PG7: breakers per member ────────────────────────────────────────────────

WINDOW_S = 3600.0
REFUSAL_RATE, MIN_GATED = 0.5, 4
MAX_FALSE_CLAIMS, MAX_ORPHANS = 3, 5


@dataclass
class MemberBreaker:
    member: str
    usd_per_hour: float | None = None
    events: list[tuple[float, str, float]] = field(default_factory=list)  # (t, kind, value)
    tripped: str | None = None
    tripped_at: float | None = None

    def record(self, now: float, kind: str, value: float = 1.0) -> list[dict] | None:
        """``kind``: gate_pass, gate_refused, false_claim, orphan, spend (USD).
        Returns the two inbox entries (owner's, member's) when this trips it."""
        self.events = [e for e in self.events if e[0] > now - WINDOW_S]
        self.events.append((now, kind, value))
        if self.tripped:
            return None
        why = self._why()
        if why is None:
            return None
        self.tripped, self.tripped_at = why, now
        entry = {"kind": "program_breaker", "member": self.member, "why": why, "at": now}
        return [{**entry, "to": "owner"}, {**entry, "to": self.member}]

    def _why(self) -> str | None:
        n = {k: sum(v for _, kk, v in self.events if kk == k)
             for k in ("gate_pass", "gate_refused", "false_claim", "orphan", "spend")}
        gated = n["gate_pass"] + n["gate_refused"]
        if gated >= MIN_GATED and n["gate_refused"] / gated >= REFUSAL_RATE:
            return f"{n['gate_refused']:g} of {gated:g} gate runs refused in an hour"
        if n["false_claim"] >= MAX_FALSE_CLAIMS:
            return f"{n['false_claim']:g} false claims in an hour"
        if n["orphan"] >= MAX_ORPHANS:
            return f"{n['orphan']:g} orphan results in an hour"
        if self.usd_per_hour is not None and n["spend"] > self.usd_per_hour:
            return f"spent {n['spend']:g} USD in an hour (cap {self.usd_per_hour:g})"
        return None

    def lift(self, program: Program, statement: Mapping, authority: object
             ) -> ko.Refusal | None:
        """Lifting widens: only the owner's own signature (no delegate), for
        this trip (``at``: when it tripped), so an old lift lifts nothing new.
        ``statement`` is the body of the document ``authority`` checked."""
        if not isinstance(authority, ko.Authority) or authority.role != "program_owner" or \
                authority.namespace != f"program/{program.id}":
            return ko.Refusal("a breaker is lifted by the program owner")
        if statement.get("kind") != "lift" or statement.get("member") != self.member or \
                self.tripped is None or statement.get("at") != self.tripped_at:
            return ko.Refusal("not a lift of this member's breaker as it tripped")
        self.tripped, self.tripped_at, self.events = None, None, []
        return None


def quarantined(breakers: Iterable[MemberBreaker]) -> set[str]:
    return {b.member for b in breakers if b.tripped}
