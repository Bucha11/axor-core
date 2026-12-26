"""The program gateway (plan PG2): where a member's swarm joins a program.

A colleague's swarm presents its card (F1), its **full signed spec** and its
swarm certificate chain. Inside one org the program may read a member's spec.
The gateway checks, in order:

- the spec is signed under an ``operator`` certificate chaining to our org
  root, and that operator is a member of the program;
- the swarm certificate is a ``service: swarm`` of **that same operator**,
  for the key the card is signed with;
- the card attests exactly that spec (its config hash is the spec's digest);
- the spec fits the program's ceiling and the member's caps, key by key
  (:func:`program.fits`). Every key that exceeds is named.

Admitted, the member's swarm is a peer of the program gateway at org-peer
level (L2, governance attested: labels are claims), its admitted spec digest
recorded (work from a spec not admitted is refused at the gate, PG4). A
member re-presents to change its spec; nothing the owner signs widens a
member by itself, and a member cannot exceed the ceiling.
"""
from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from axor_core.contracts.assignment import Assignment
from axor_core.federation import org_peer as op
from axor_core.federation import swarm_card as sc
from axor_core.federation.swarm_gateway import SwarmGateway
from axor_core.kernel import org as ko
from axor_core.kernel import program as pg
from axor_core.kernel import swarm as sw

PROGRAM_LANE = "program"
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Admission:
    member: str
    swarm: str
    key: str
    spec_digest: str
    spec_seq: int


@dataclass(frozen=True)
class JoinRefused:
    reasons: tuple[str, ...]


def program_spec(program: pg.Program) -> sw.SwarmSpec:
    """The program gateway as a swarm of its own: one lane, its members
    peers once admitted."""
    return sw.SwarmSpec(swarm=f"program-{program.id}", seq=program.seq,
                        lanes={PROGRAM_LANE: sw.Lane(name=PROGRAM_LANE, replicas={"default": 0},
                                                     focus="", open_prs=0,
                                                     open_prs_per_agent=1)},
                        template={"id": "program", "version": str(program.seq)},
                        pools=(), usd_total=0.0, usd_per_hour=0.0, lifetime={})


# submit(swarm, lane, text) -> the task's assignment on our side (F3/F4)
Submit = Callable[[str, str, str], Assignment]

LIVE, FENCED, DONE = "live", "fenced", "done"


@dataclass
class Leg:
    """A workstream assigned to a member (PG8): the program sees this, not
    the member's slots."""
    workstream: str
    member: str
    attempt: int
    task: Assignment
    lease_until: float
    status: str = LIVE
    history: list = field(default_factory=list)   # (member, attempt, why it ended)


def _swarm_of(requests: Mapping, member: str) -> str:
    try:
        return str(requests[member]["spec"]["doc"]["body"]["swarm"])
    except (KeyError, TypeError):
        return ""


class ProgramGateway:
    def __init__(self, program: pg.Program, private_hex: str, org: op.OrgContext) -> None:
        # members are org peers whoever runs the gateway: no operator's namespace,
        # no promotion makes a member intra here
        org = dataclasses.replace(org, namespace=f"program/{program.id}", promotions=())
        self.program, self.org = program, org
        self.gateway = SwarmGateway(program_spec(program), private_hex, org=org)
        self.members: dict[str, Admission] = {}
        self.legs: dict[str, Leg] = {}
        self.requests: dict[str, Any] = {}     # member -> the join it was admitted on
        self.check = ""                        # the command the gate runs, told with each task

    def join(self, request: Any, *, now: int) -> Admission | JoinRefused:
        try:
            card, spec_env, chain = (request["card"], request["spec"], request["swarm_chain"])
            spec_doc, spec_chain = spec_env["doc"], spec_env["chain"]
            body = spec_doc["body"]
            key = str(card["body"]["public_key"])
            seq = int(body["seq"])
        except (TypeError, KeyError, ValueError, AttributeError):
            return JoinRefused(("a join presents card, spec {doc, chain} and swarm_chain",))
        try:
            auth = ko.chain_valid(self.org.root, spec_chain, spec_doc, now, self.org.crl,
                                  self.org.verify)
        except (TypeError, KeyError, ValueError, AttributeError) as e:
            return JoinRefused((f"the spec does not hold: malformed ({type(e).__name__})",))
        if isinstance(auth, ko.Refusal):
            return JoinRefused((f"the spec does not hold: {auth.reason}",))
        if auth.role != "operator" or body.get("kind") != "spec":
            return JoinRefused(("a member's spec is signed by its operator",))
        member = self.program.member_of(auth.namespace)
        if member is None:
            return JoinRefused((f"{auth.namespace} is not a member of the program",))
        swarm_ns = op.swarm_operator(self.org, chain, key, now)
        if isinstance(swarm_ns, ko.Refusal):
            return JoinRefused((f"the swarm's certificate does not hold: {swarm_ns.reason}",))
        if swarm_ns != auth.namespace:
            return JoinRefused(("the swarm is not the spec's operator's",))
        spec = sw.parse_signed_spec(body, seq)
        if isinstance(spec, sw.Refusal):
            return JoinRefused((spec.reason,))
        digest = ko.digest(body)
        why = sc.card_refused(card, spec.swarm, key, now)
        if why is not None:
            return JoinRefused((f"the card does not hold: {why}",))
        att = card["body"].get("attestation")
        if not isinstance(att, Mapping) or att.get("config_hash") != digest:
            return JoinRefused(("the card does not attest the spec presented",))
        holder = next((m for m, a in self.members.items() if a.swarm == spec.swarm), None)
        if spec.swarm == self.gateway.swarm or holder not in (None, member.id):
            return JoinRefused((f"swarm {spec.swarm} is another's in this program",))
        over = pg.fits(spec, self.program, member)
        if over:
            return JoinRefused(tuple(over))
        admitted = Admission(member.id, spec.swarm, key, digest, seq)
        self.requests[member.id] = request
        old = self.members.get(member.id)
        if old is not None and old.swarm != spec.swarm:
            self.gateway.remove_peer(old.swarm)
        self.members[member.id] = admitted
        self.gateway.add_peer(spec.swarm, {
            "level": "L2", "public_key": key, "governance_attested": True,
            "discount_classes": [], "send_lanes": [PROGRAM_LANE],
            "receive_lanes": [PROGRAM_LANE]})
        self.gateway.open(spec.swarm, card, now=now, chain=chain)
        return admitted

    def leave(self, member: str, *, now: float, submit: Submit | None = None) -> list[Leg]:
        """A member left (stop, revocation): its channel closes, its legs are
        fenced and go to their fallback members, as a lapsed lease does."""
        moved = [leg for leg in self.legs.values() if leg.member == member and
                 leg.status == LIVE]
        for leg in moved:
            self._fence(leg, "member_left")
        admitted = self.members.pop(member, None)
        self.requests.pop(member, None)
        if admitted is not None:
            self.gateway.remove_peer(admitted.swarm)
        return [self._fallback(leg, now, submit) for leg in moved] if submit else moved

    # ── a restart ────────────────────────────────────────────────────────────

    def snapshot(self) -> dict:
        """What a restart needs: the joins members were admitted on, and the legs."""
        return {"requests": dict(self.requests),
                "legs": [{"workstream": leg.workstream, "member": leg.member,
                          "attempt": leg.attempt, "task": leg.task.as_dict(),
                          "lease_until": leg.lease_until, "status": leg.status,
                          "history": [list(h) for h in leg.history]}
                         for leg in self.legs.values()]}

    def restore(self, state: Mapping, *, now: int) -> list[str]:
        """Take a snapshot back: each join is checked again now (one that no
        longer holds is dropped; its member joins again), and the legs come
        back, their live tasks adopted so replies are taken once the member
        is in again; a member that does not return loses them when its lease
        lapses. Returns the members that must join again."""
        lost = []
        for member, request in dict(state.get("requests") or {}).items():
            if not isinstance(self.join(request, now=now), Admission):
                lost.append(str(member))
        for raw in state.get("legs") or []:
            try:
                task = Assignment.from_dict(raw["task"])
                leg = Leg(str(raw["workstream"]), str(raw["member"]), int(raw["attempt"]),
                          task, float(raw["lease_until"]), str(raw["status"]),
                          [tuple(h) for h in raw.get("history") or []])
            except (KeyError, TypeError, ValueError):
                continue
            if leg.workstream not in self.program.workstreams:
                continue
            self.legs[leg.workstream] = leg
            swarm = _swarm_of(state.get("requests") or {}, leg.member)
            if leg.status == LIVE and swarm:
                # its member may join again first: the lease, not the restart, decides
                self.gateway.adopt(task, swarm)
        return lost

    # ── PG8: legs ────────────────────────────────────────────────────────────

    def assign(self, workstream: str, *, now: float, submit: Submit,
               member: str | None = None, previous: Mapping | None = None) -> Leg | JoinRefused:
        """Open a leg: the workstream to ``member`` (or the first of its
        members admitted), as a task to the member's swarm. ``previous``: the
        head that did not go in and why, so the next attempt starts from it."""
        ws = self.program.workstreams.get(workstream)
        if ws is None:
            return JoinRefused((f"no workstream {workstream}",))
        held = self.legs.get(workstream)
        if held is not None and held.status == LIVE:
            return JoinRefused((f"{workstream} is {held.member}'s (attempt {held.attempt})",))
        who = member or next((m for m in ws.members if m in self.members), None)
        if who is None or who not in self.members or (
                member is not None and member not in (*ws.members, ws.fallback_member)):
            return JoinRefused((f"no admitted member may take {workstream}",))
        return self._open(ws, who, (held.attempt + 1) if held else 1, now, submit,
                          held.history if held else [], previous)

    def renew(self, workstream: str, task: Assignment, *, now: float) -> bool:
        """The member answered for the leg's own ``task``: the lease runs on,
        also when it had lapsed and nobody moved the work yet (a laptop that
        slept). A late word from a fenced attempt renews nothing."""
        leg = self.legs.get(workstream)
        if leg is None or leg.status != LIVE or leg.task != task:
            return False
        lease = self.program.members[leg.member].lease_hours * 3600
        leg.lease_until = max(leg.lease_until, now + lease)
        return True

    def expire(self, *, now: float, submit: Submit) -> list[Leg]:
        """Legs whose lease lapsed: fenced (a late result is an orphan), and
        the workstream goes to its fallback member as the next attempt. This,
        and a member leaving, is the only automatic move."""
        out = []
        for leg in list(self.legs.values()):
            if leg.status == LIVE and now >= leg.lease_until:
                self._fence(leg, "lease_lapsed")
                out.append(self._fallback(leg, now, submit))
            elif leg.status == FENCED and self._fallback_ready(leg):
                # it waited: its fallback joined since, or sending failed before
                out.append(self._fallback(leg, now, submit))
        return out

    def next_member(self, leg: Leg) -> str | None:
        """Who takes a fenced leg: its fallback, else back to one of its
        members (after the fallback lapsed too); the one that lapsed only
        when nobody else may take it."""
        ws = self.program.workstreams[leg.workstream]
        other = next((m for m in (ws.fallback_member, *ws.members)
                      if m and m != leg.member and m in self.members), None)
        # no fallback declared (a single swarm): back to its own member, if still in
        return other or (leg.member if not ws.fallback_member and leg.member in ws.members
                         and leg.member in self.members else None)

    def _fallback_ready(self, leg: Leg) -> bool:
        return self.next_member(leg) is not None

    def finished(self, workstream: str, task: Assignment) -> bool:
        """The leg's member delivered (its result settled): True if ``task``
        is the leg's live attempt."""
        leg = self.legs.get(workstream)
        if leg is None or leg.status != LIVE or leg.task != task:
            return False
        leg.status = DONE
        return True

    def holder(self, workstream: str) -> str | None:
        """Whose work on ``workstream`` the program takes now (PG4/PG5 gate):
        the live or finished leg's member; nobody's when fenced."""
        leg = self.legs.get(workstream)
        return leg.member if leg is not None and leg.status in (LIVE, DONE) \
            and leg.member in self.members else None

    def _fence(self, leg: Leg, why: str) -> None:
        self.gateway.fence(leg.task, why)
        leg.status = FENCED
        leg.history.append((leg.member, leg.attempt, why))

    def _fallback(self, leg: Leg, now: float, submit: Submit) -> Leg:
        if not self._fallback_ready(leg):
            return leg                       # waits: nobody to move it to
        fb = self.next_member(leg)
        try:
            got = self._open(self.program.workstreams[leg.workstream], fb, leg.attempt + 1,
                             now, submit, leg.history)
        except Exception:
            log.exception("moving %s to %s failed", leg.workstream, fb)
            return leg
        return got if isinstance(got, Leg) else leg

    def _open(self, ws: pg.Workstream, member: str, attempt: int, now: float,
              submit: Submit, history: list, previous: Mapping | None = None
              ) -> Leg | JoinRefused:
        swarm = self.members[member].swarm
        lanes = self.gateway.entry_lanes(swarm)
        if not lanes:
            return JoinRefused((f"{member}'s swarm offers no lane for program work",))
        # for the member's host to ask after the work: the questions, no answer
        asks = [c.question for g in ws.gates for c in self.program.route.gate(g).context]
        text = json.dumps({"program": self.program.id, "member": member, "workstream": ws.id,
                           "feature": self.program.feature,
                           **({"check": self.check} if self.check else {}),
                           **({"asks": asks} if asks else {}),
                           "attempt": attempt, "paths": list(ws.paths),
                           "interfaces": list(ws.interfaces), "gates": list(ws.gates),
                           "branch": f"{self.program.integration_branch}-{member}/{ws.id}",
                           **({"previous": dict(previous)} if previous else {})},
                          sort_keys=True)
        task = submit(swarm, lanes[0], text)
        leg = Leg(ws.id, member, attempt, task,
                  now + self.program.members[member].lease_hours * 3600, LIVE, list(history))
        self.legs[ws.id] = leg
        return leg
