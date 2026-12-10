"""The swarm controller (plan M2, M3, M5, M6, M9, M12): one process, no model.

It parents lane controllers in the spec's sense, but holds nothing an agent
could not check: it has no federation key (every effect it wants is an order
the client's :class:`~axor_core.federation.swarm.SwarmSigner` signs or
refuses), it cannot forge a command (agents verify operator signatures) and it
cannot widen (the lattice is enforced at the agent and in
:func:`~axor_core.kernel.swarm.apply_command`).

Every decision goes through :func:`~axor_core.kernel.swarm.reconcile` and is
recorded with the inputs it was made from, so :func:`replay` reproduces each
``slot_*`` event from the trace alone.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace

from axor_core.contracts.trace import TraceEventKind as K
from axor_core.federation.swarm import SwarmTrust
from axor_core.kernel.swarm import (
    Decision,
    Overrides,
    Slot,
    SwarmSpec,
    agent_spawn_refusal,
    apply_command,
    apply_decisions,
    breaker_trips,
    observe,
    parse_spec,
    proposal,
    reconcile,
    spec_transition_refusal,
)

DEFAULT_GRACE = 60


class SwarmController:
    def __init__(self, trust: SwarmTrust, signed_spec: Mapping, *, grace: int = DEFAULT_GRACE) -> None:
        spec = trust.spec(signed_spec)
        if spec is None:
            raise ValueError("swarm spec: not signed by a pinned operator")
        self.trust, self.spec, self.grace = trust, spec, grace
        self.overrides = Overrides()
        self.slots: list[Slot] = []
        self.events: list[dict] = []
        self.inbox: list[dict] = []
        self.tripped: set[tuple[str, str]] = set()
        self._record(K.SWARM_SPEC_APPLIED, version=spec.version,
                     by=str(signed_spec.get("pubkey", "")), doc=signed_spec.get("doc"))

    def _record(self, kind: K, **payload: object) -> None:
        self.events.append({"kind": kind.value, "payload": payload})

    # ── what operators and agents send ───────────────────────────────────────

    def apply_spec(self, signed: Mapping) -> str | None:
        """M1: a signed spec version is config and may widen."""
        spec = self.trust.spec(signed)
        if spec is None:
            return "spec: not signed by a pinned operator"
        refusal = spec_transition_refusal(self.spec, spec)
        if refusal is None:
            self.spec = spec
            self._record(K.SWARM_SPEC_APPLIED, version=spec.version,
                         by=str(signed.get("pubkey", "")), doc=signed.get("doc"))
        return refusal

    def command(self, signed: Mapping) -> str | None:
        """M5: a signed narrowing command. Widening is refused here, and again
        at each agent."""
        cmd = self.trust.command(signed)
        if cmd is None:
            return "swarm command: not signed by a pinned operator"
        overrides, refusal = apply_command(self.spec, self.overrides, cmd)
        if refusal is None:
            self.overrides = overrides
            self._record(K.SWARM_COMMAND_APPLIED, command=cmd, by=str(signed.get("pubkey", "")))
        return refusal

    def lift_breaker(self, signed: Mapping) -> str | None:
        """M9: lifting a breaker is a human action — a signed command."""
        cmd = self.trust.command(signed)
        if cmd is None or cmd.get("command") != "lift_breaker":
            return "lift_breaker: an operator signs it"
        key = (str(cmd.get("lane")), str(cmd.get("breaker")))
        if key not in self.tripped:
            return "lift_breaker: that breaker is not tripped"
        self.tripped.discard(key)
        self._record(K.SWARM_COMMAND_APPLIED, command=cmd, by=str(signed.get("pubkey", "")))
        return None

    def recycle_slot(self, slot: str, reason: str) -> str | None:
        """M6: early recycle on a sampled stale-picture answer. Narrowing, so
        the controller may decide it; recorded like a command (``by`` names the
        reason), so replay reconciles it the same way."""
        cmd = {"command": "recycle", "selector": {"slot": slot}}
        overrides, refusal = apply_command(self.spec, self.overrides, cmd)
        if refusal is None:
            self.overrides = overrides
            self._record(K.SWARM_COMMAND_APPLIED, command=cmd, by=f"controller: {reason}")
        return refusal

    def agent_spawn(self, labels: Mapping, count: int, *, reason: str = "") -> str:
        """M2: an agent's spawn request never spawns. It is refused, and the
        same request lands in the inbox as a proposal that changes nothing
        until an operator signs a spec version."""
        lane = str(labels.get("lane", ""))
        current = self.spec.lane(lane)
        diff = {"lanes": {lane: {"replicas": (current.replicas if current else 0) + count}}}
        self.inbox.append(proposal(diff, labels, reason or f"asked for {count} more agents"))
        return agent_spawn_refusal(count)

    # ── the reconcile loop ───────────────────────────────────────────────────

    def tick(self, now: int, heartbeats: Mapping[str, Mapping] | None = None, *,
             down_hosts: Iterable[str] = (), lane_stats: Mapping[str, Mapping[str, int]] | None = None,
             spent_last_hour: int = 0, spent_total: int = 0) -> list[Decision]:
        beats = {k: dict(v) for k, v in (heartbeats or {}).items()}
        for lane, breaker, value, limit in breaker_trips(self.spec, lane_stats or {}, self.tripped):
            self.tripped.add((lane, breaker))
            # one inbox entry per trip, not one per refused PR
            self.inbox.append({"kind": "breaker", "lane": lane, "breaker": breaker,
                               "value": value, "threshold": limit})
            self._record(K.SWARM_BREAKER_TRIPPED, lane=lane, breaker=breaker, value=value,
                         threshold=limit)
        tripped = sorted({lane for lane, _ in self.tripped})
        down = sorted(set(down_hosts))
        self._record(K.SWARM_TICK, now=now, spec_version=self.spec.version, heartbeats=beats,
                     down_hosts=down, tripped=tripped, spent_last_hour=spent_last_hour,
                     spent_total=spent_total)
        self.slots, decisions = _step(self.spec, self.overrides, self.slots, now=now,
                                      beats=beats, down=down, tripped=tripped, grace=self.grace,
                                      spent_last_hour=spent_last_hour, spent_total=spent_total)
        for d in decisions:
            self._record(K(d.kind), **d.to_payload())
        # a recycle command is spent once it has been reconciled
        if self.overrides.recycle:
            self.overrides = replace(self.overrides, recycle=())
        return decisions

    def labels(self, lane: str, index: int) -> dict:
        slot = next(s for s in self.slots if s.lane == lane and s.index == index)
        return slot.labels(self.spec)


def _step(spec: SwarmSpec, ov: Overrides, slots: Sequence[Slot], *, now: int,
          beats: Mapping[str, Mapping], down: Sequence[str], tripped: Sequence[str],
          grace: int, spent_last_hour: int, spent_total: int) -> tuple[list[Slot], list[Decision]]:
    slots = observe(slots, beats, now=now, ttl=spec.lease_ttl)
    decisions = reconcile(spec, ov, slots, now=now, grace=grace, down_hosts=down,
                          tripped=tripped, spent_last_hour=spent_last_hour,
                          spent_total=spent_total)
    return apply_decisions(slots, decisions, now=now, ttl=spec.lease_ttl), decisions


_SLOT_KINDS = {K.SLOT_SPAWN.value, K.SLOT_RECYCLE.value, K.SLOT_FENCE.value}


def replay(events: Sequence[Mapping], *, grace: int = DEFAULT_GRACE) -> list[str]:
    """Rebuild the controller from its trace and re-decide every tick. Returns
    the mismatches (empty: every ``slot_*`` event is reproduced, in order)."""
    spec: SwarmSpec | None = None
    ov = Overrides()
    slots: list[Slot] = []
    expected: list[dict] = []
    recorded: list[dict] = []
    for ev in events:
        kind, p = ev.get("kind"), ev.get("payload") or {}
        if kind == K.SWARM_SPEC_APPLIED.value:
            spec = parse_spec(p["doc"])
        elif kind == K.SWARM_COMMAND_APPLIED.value and spec is not None:
            if p["command"].get("command") != "lift_breaker":
                ov, _ = apply_command(spec, ov, p["command"])
        elif kind == K.SWARM_TICK.value and spec is not None:
            slots, decisions = _step(spec, ov, slots, now=p["now"], beats=p["heartbeats"],
                                     down=p["down_hosts"], tripped=p["tripped"], grace=grace,
                                     spent_last_hour=p["spent_last_hour"],
                                     spent_total=p["spent_total"])
            expected.extend({"kind": d.kind, "payload": d.to_payload()} for d in decisions)
            if ov.recycle:
                    ov = replace(ov, recycle=())
        elif kind in _SLOT_KINDS:
            recorded.append({"kind": kind, "payload": dict(p)})
    out = []
    for i in range(max(len(expected), len(recorded))):
        a = expected[i] if i < len(expected) else None
        b = recorded[i] if i < len(recorded) else None
        if a != b:
            out.append(f"#{i}: replay decided {a}, trace says {b}")
    return out


__all__ = ["SwarmController", "replay"]
