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
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from axor_core.federation import org_peer as op
from axor_core.federation import swarm_card as sc
from axor_core.federation.swarm_gateway import SwarmGateway
from axor_core.kernel import org as ko
from axor_core.kernel import program as pg
from axor_core.kernel import swarm as sw

PROGRAM_LANE = "program"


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


class ProgramGateway:
    def __init__(self, program: pg.Program, private_hex: str, org: op.OrgContext) -> None:
        # members are org peers whoever runs the gateway: no operator's namespace,
        # no promotion makes a member intra here
        org = dataclasses.replace(org, namespace=f"program/{program.id}", promotions=())
        self.program, self.org = program, org
        self.gateway = SwarmGateway(program_spec(program), private_hex, org=org)
        self.members: dict[str, Admission] = {}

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
        # the signed body carries the document's own keys beside the spec's
        spec = sw.parse_spec({k: v for k, v in body.items() if k in sw._SPEC_KEYS}, seq)
        if isinstance(spec, sw.Refusal):
            return JoinRefused((spec.reason,))
        digest = ko.digest(body)
        why = sc._card_holds(card, spec.swarm, key, now)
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
        old = self.members.get(member.id)
        if old is not None and old.swarm != spec.swarm:
            self.gateway.remove_peer(old.swarm)
        self.members[member.id] = admitted
        self.gateway.add_peer(spec.swarm, {
            "level": "L2", "public_key": key, "governance_attested": True,
            "discount_classes": [], "send_lanes": [PROGRAM_LANE],
            "receive_lanes": [PROGRAM_LANE], "usd_per_hour": 0.0})
        self.gateway.open(spec.swarm, card, now=now, chain=chain)
        return admitted

    def leave(self, member: str) -> None:
        """A member left (stop, revocation): its channel closes (PG8 fences)."""
        admitted = self.members.pop(member, None)
        if admitted is not None:
            self.gateway.remove_peer(admitted.swarm)
