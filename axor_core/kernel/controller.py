"""The swarm controller's reconcile step (plans M2, M3).

The controller is one process with no model. Each round it compares the spec
in force (``swarm.Effective``) with what the hosts report (slots, heartbeats,
host capacity) and returns trace events.

* ``slot_spawn``: a slot's next attempt starts. Either the lane needs another
  slot, or the slot's agent is dead, stale or expired and was fenced.
* ``slot_fence``: an attempt may no longer act, because its lease or heartbeat
  lapsed, the lane shrank, or the lane was stopped.
* ``slot_recycle``: a live attempt reached its lifetime, or a ``recycle``
  command selected it. The slot then starts a fresh attempt.

A slot outlives its agents (M3). Its next attempt goes back to the host the
last one ran on, when that host has room: the host itself ends the attempt
before, where any other host waits until that one's lease is over. Otherwise
placement goes to the host in the spec's pools with the most free capacity,
never to a gate host nor to one where a command holds it. A slot held where it
ran does not move to another host. A decision is a pure
function of its inputs, so replaying a run's inputs reproduces every
``slot_*`` event. The controller decides; it signs nothing. Every effect is an
order that the client's signer checks against the spec (M13).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from axor_core.kernel.swarm import Effective, SwarmSpec, holds, matches

# the actions that keep a slot from running at all (quarantine lets it run:
# no new PRs, no bus writes — the agent's own side enforces that)
_NOT_RUNNING = frozenset({"stop", "pause", "drain"})


def slot_name(lane: str, variant: str, n: int) -> str:
    """A slot's id. '/' is in no lane or variant name, so two lanes never
    make the same id."""
    return f"{lane}/{variant}/{n}"


@dataclass(frozen=True)
class Slot:
    """A slot's attempt. Its identity (slot, lane, variant, attempt, host,
    cohort, started) is the controller's own spawn trace, never a host's
    report (M4: labels come from spawn); hosts report only its heartbeat,
    lease, turns and tokens."""
    slot: str
    lane: str
    variant: str
    attempt: int
    host: str
    lease_until: float                 # the attempt's lease (L4): past it, fenced
    heartbeat: float                   # its last heartbeat
    turns: int = 0
    tokens: int = 0
    started: float = 0.0
    cohort: str = ""


@dataclass(frozen=True)
class Host:
    host: str
    pool: str
    free: int                          # agent slots it can still take
    gate: bool = False                 # a gate_pool host runs no agents


@dataclass
class Round:
    events: list[dict] = field(default_factory=list)
    unplaced: list[dict] = field(default_factory=list)   # wanted, no host had room


def _labels(spec: SwarmSpec, slot: str, lane: str, variant: str, host: str,
            attempt: int, cohort: str = "") -> dict[str, str]:
    """What the controller writes into the spawn event (M4): the labels every
    selector is matched against, with the variant's runtime, provider, model
    and account class (H1) when the spec declares them."""
    return {"lane": lane, "variant": variant, "slot": slot, "host": host,
            "template": f"{spec.template['id']}@{spec.template['version']}",
            "cohort": cohort, "attempt": str(attempt), **spec.variants.get(variant, {})}


def reconcile(eff: Effective, slots: list[Slot], hosts: list[Host], now: float, *,
              stale_after: float = 300.0) -> Round:
    """One round: what to fence, recycle and spawn. Deterministic: the same
    inputs give the same events in the same order."""
    out = Round()
    spec = eff.spec
    free = {h.host: h.free for h in hosts if h.pool in spec.pools and not h.gate}
    life = spec.lifetime

    def spawn(slot: str, lane: str, variant: str, attempt: int, cohort: str = "",
              back_to: str = "", in_place: bool = False) -> None:
        """``back_to``: the host its last attempt ran on; ``in_place``: that
        one still runs there, so its own place is the next one's."""
        labels = {h: _labels(spec, slot, lane, variant, h, attempt, cohort) for h in free}
        # a command that holds it on one host leaves the others: a paused
        # host is passed over and never stands for the whole pool
        may = [h for h in free if not holds(eff, labels[h]) & _NOT_RUNNING]
        room = [h for h in may if free[h] > 0 or (in_place and h == back_to)]
        if not room:
            out.unplaced.append({"slot": slot, "lane": lane, "variant": variant,
                                 "attempt": attempt,
                                 **({"held": True} if free and not may else {})})
            return
        host = back_to if back_to in room else min(room, key=lambda h: (-free[h], h))
        if not (in_place and host == back_to):
            free[host] -= 1
        out.events.append({"kind": "slot_spawn", "slot": slot, "lane": lane,
                           "variant": variant, "attempt": attempt, "host": host,
                           "labels": labels[host]})

    # one attempt per slot: the newest; an older one still reporting is fenced
    newest: dict[str, Slot] = {}
    for s in sorted(slots, key=lambda s: (s.slot, s.attempt, s.host)):
        if s.slot in newest:
            old = newest[s.slot]
            out.events.append({"kind": "slot_fence", "slot": old.slot, "lane": old.lane,
                               "attempt": old.attempt, "reason": "superseded"})
        newest[s.slot] = s
    by_lane: dict[tuple[str, str], list[Slot]] = {}
    for s in sorted(newest.values(), key=lambda s: s.slot):
        if s.lane not in eff.lanes or s.variant not in eff.lanes[s.lane].replicas:
            # the spec version in force has no such lane or variant
            out.events.append({"kind": "slot_fence", "slot": s.slot, "lane": s.lane,
                               "attempt": s.attempt, "reason": "not_in_spec"})
            continue
        by_lane.setdefault((s.lane, s.variant), []).append(s)

    for lane_name in sorted(eff.lanes):
        state = eff.lanes[lane_name]
        for variant in sorted(state.replicas):
            stopped = "stop" in state.held
            want = 0 if stopped else state.replicas[variant]
            live = by_lane.get((lane_name, variant), [])
            # a lane that shrank (or stopped) fences its last slots first
            keep, extra = live[:want], live[want:]
            for s in extra:
                out.events.append({"kind": "slot_fence", "slot": s.slot, "lane": lane_name,
                                   "attempt": s.attempt,
                                   "reason": "stopped" if stopped else "scale_down"})
            for s in keep:
                labels = _labels(spec, s.slot, lane_name, variant, s.host,
                                 s.attempt, s.cohort)
                held = holds(eff, labels)
                if "stop" in held:
                    out.events.append({"kind": "slot_fence", "slot": s.slot,
                                       "lane": lane_name, "attempt": s.attempt,
                                       "reason": "stopped"})
                    continue
                dead = now > s.lease_until or now - s.heartbeat > stale_after
                # a lifetime of 0 is no limit
                expired = (life.get("turns") and s.turns >= life["turns"]) or \
                    (life.get("tokens") and s.tokens >= life["tokens"]) or \
                    (life.get("hours") and s.started > 0
                     and now - s.started >= life["hours"] * 3600)
                # a recycle command takes the attempts started before it, once
                # (an attempt with no known start is never recycled by a command:
                # it would be recycled again every round)
                recycled = any(matches(sel, labels) and 0 < s.started < at
                               for sel, at in eff.recycle)
                if dead:
                    out.events.append({"kind": "slot_fence", "slot": s.slot,
                                       "lane": lane_name, "attempt": s.attempt,
                                       "reason": "lease" if now > s.lease_until else "stale"})
                elif expired or recycled:
                    out.events.append({"kind": "slot_recycle", "slot": s.slot,
                                       "lane": lane_name, "attempt": s.attempt,
                                       "reason": "lifetime" if expired else "command"})
                else:
                    continue
                # The slot's next attempt: not while it is paused or draining
                # where it ran. One that never ran there (its order was not
                # signed) has nothing to stay for: spawn looks at each host.
                never_ran = dead and not s.started
                if never_ran or not held & _NOT_RUNNING:
                    spawn(s.slot, lane_name, variant, s.attempt + 1, s.cohort,
                          back_to="" if never_ran else s.host, in_place=not dead)
            if state.held & _NOT_RUNNING:
                continue
            taken = {s.slot for s in live}
            n = 0
            for _ in range(max(0, want - len(live))):
                while slot_name(lane_name, variant, n) in taken:
                    n += 1
                name = slot_name(lane_name, variant, n)
                taken.add(name)
                spawn(name, lane_name, variant, 1)
    return out
