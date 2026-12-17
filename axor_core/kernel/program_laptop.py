"""The laptop profile of a program (plan PG0), pure.

Every member is a laptop with its owner's seat. What laptops change:

- **Sleep is normal.** A member not heard from but within its lease is
  *asleep*, not failed; only a lapsed lease moves work (PG8).
- **No single laptop holds the program up.** A member's head is gated on
  **another** member's awake gate laptop (one holding the program's
  ``service: gate`` cert); with none awake, integration waits.
- **Containment.** A laptop that does not attest the runtime's own sandbox
  runs no unattended program slots.
- **Seats are their owner's.** A host runs only its operator's agents: a
  member's spec placing a lane on another operator's host is refused.
- **Capacity** is seats and their windows, not dollars.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping

from axor_core.kernel import org as ko
from axor_core.kernel.program import Program

WORKING, ASLEEP, GONE = "working", "asleep", "gone"


def member_state(last_seen: float | None, lease_until: float | None, now: float,
                 *, awake_s: float = 300.0) -> str:
    """How the program view shows a member: working (heard from lately),
    asleep (quiet but within its lease), gone (its lease lapsed)."""
    if last_seen is not None and now - last_seen <= awake_s:
        return WORKING
    if lease_until is None or now < lease_until:
        return ASLEEP
    return GONE


def gate_laptop(author: str, gates: Iterable[str], awake: Mapping[str, bool],
                key: str = "") -> str | None:
    """The member whose laptop gates ``author``'s head: another member that
    holds a gate cert and is awake, the same one for the same ``key`` (the
    leg's id, never something the author picks, like its head) while the set
    does not change. None: integration waits."""
    ready = sorted(g for g in set(gates) if g != author and awake.get(g))
    if not ready:
        return None
    return ready[int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(ready)]


def unattended_slots(program: Program, member: str, host_fact: Mapping) -> int:
    """How many unattended program agents a laptop may run: none without an
    attested runtime sandbox when the program requires it (it does by
    default); else the member's ``max_sessions``."""
    if program.ceiling.sandbox and host_fact.get("sandbox") is not True:
        return 0
    m = program.members.get(member)
    return int(m.caps.get("max_sessions", 1)) if m is not None else 0


def seat_holds(host: object, operator: str) -> ko.Refusal | None:
    """A member's agents run only on its own operator's hosts (its seat):
    ``host`` is the host certificate's authority (``service:host``)."""
    if not isinstance(host, ko.Authority) or host.role != "service:host":
        return ko.Refusal("a host is known by its host certificate")
    mine = operator if operator.startswith("operator/") else f"operator/{operator}"
    if host.namespace != mine and not host.namespace.startswith(mine + "/"):
        return ko.Refusal(f"{host.signer} is not {operator}'s: their seat runs only "
                          "their agents")
    return None


def capacity(member: str, sessions: int, window_left: float | None,
             window_h: float = 5.0) -> str:
    """A member's capacity in seats and windows, as the program view says it."""
    out = f"{member}: {sessions} session{'s' if sessions != 1 else ''}"
    if window_left is not None:
        out += f", ~{round(window_left * 100)}% of the {window_h:g}-hour window left"
    return out
