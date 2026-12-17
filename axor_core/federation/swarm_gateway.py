"""A swarm's gateway (plan F2): deterministic, no model, the only place where
traffic between swarms enters and leaves.

- **Channels.** The gateway opens a channel to a peer from the card the peer
  presented, as our spec's ``peers`` declares it (:func:`swarm_card.channel`).
  Agents never open channels and never hold the key.
- **Inbound tasks** arrive as envelopes addressed to ``<our swarm>/<lane>``. A
  lane the spec does not list as receiving from that peer refuses them. A
  taken task becomes an assignment in that lane, with the peer's ``task_id``
  and our own attempt and epoch. Its text comes through the trust ladder
  (:func:`ladder.receive_foreign`) at the channel's level, so the lane
  registers it tainted: from an L0 peer it cannot reach an egress sink. A peer
  declared with a key must sign its tasks with it; a channel stands only while
  the card it was opened on is valid.
- **Outbound requests** come from agents as ``send_message`` to
  ``peer:<swarm>/<lane>``. The gateway refuses a peer the spec does not list,
  a lane of ours the spec does not let send to it, a lane the peer's card does
  not offer, and a peer with no open channel. A peer is an export destination:
  a sensitive or tainted value does not leave (confidentiality floor, taint).
  What passes leaves as an envelope the gateway signs.
"""
from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from axor_core.contracts.assignment import Assignment
from axor_core.contracts.degradation import DegradationLevel
from axor_core.contracts.trace import OrphanResultEvent, TraceEventKind
from axor_core.federation import ladder as ld
from axor_core.federation import org as fo
from axor_core.federation import org_peer as op
from axor_core.federation import swarm_card as sc
from axor_core.federation.signing import Ed25519Signer
from axor_core.kernel.assignment import FENCED, SETTLED
from axor_core.kernel.messaging import (
    EDGE_PEER,
    evaluate_message_send,
    fold_carried_root,
)
from axor_core.kernel.swarm import SwarmSpec
from axor_core.node.assignment import AssignmentBook
from axor_core.node.messaging import MessageEnvelope
from axor_core.policy.gates import GateDecision
from axor_core.taint.causal_root import CausalRoot

PEER_PREFIX = "peer:"
MAX_PEER_ATTEMPTS = 3     # L2r: attempts at one task on a peer with no result


@dataclass(frozen=True)
class InboundTask:
    """An outside task taken into an entry lane."""
    peer: str
    lane: str
    assignment: Assignment
    text: object
    verdict: ld.InboundVerdict     # verdict.root is what the lane registers
    origin: Assignment             # the peer's own assignment, which replies name


def _refused(reason: str) -> GateDecision:
    return GateDecision(reason=f"gateway: {reason}", category="federation_gateway")


class SwarmGateway:
    def __init__(self, spec: SwarmSpec, private_hex: str, *, epoch: int = 1,
                 org: op.OrgContext | None = None) -> None:
        self._spec = spec
        self._peers: dict[str, Mapping] = dict(spec.peers)
        self._org = org
        self._standing: dict[str, str] = {}   # F8: peer -> intra | org_peer
        self._signer = Ed25519Signer(bytes.fromhex(private_hex))
        self._epoch = epoch
        self._channels: dict[str, ld.ChannelGrant] = {}
        self._offers: dict[str, tuple[frozenset[str], frozenset[str]]] = {}
        self._expires: dict[str, float] = {}
        self._attempts: dict[tuple[str, str], int] = {}
        self._seen: set[tuple[str, str]] = set()
        # the tasks we sent to peers: cancel fences them on our side (F3, F4)
        self.trace: list = []
        self.book = AssignmentBook()
        self._sent: dict[str, str] = {}      # our task id -> the peer it went to
        self._tries: dict[str, int] = {}     # our task id -> attempts sent (L2r)
        self.book.bind(self.trace, spec.swarm)

    @property
    def swarm(self) -> str:
        return self._spec.swarm

    def add_peer(self, peer: str, declared: Mapping) -> None:
        """Declare a peer after the spec (a program's admitted member, PG2):
        the same shape as the spec's ``peers`` entries."""
        self._peers[peer] = dict(declared)
        self.close(peer)

    def remove_peer(self, peer: str) -> None:
        """Undeclare a peer: nothing from it is taken, nothing goes to it."""
        self._peers.pop(peer, None)
        self.close(peer)

    def open(self, peer: str, signed_card: Any, *, now: float, transport: str = "native",
             chain: Sequence[Mapping] | None = None) -> ld.ChannelGrant:
        """Open (or re-open) the channel to ``peer`` on its card. With our
        org (F8) and the peer's certificate ``chain``, a peer of our org is
        intra or an attested L2 org peer whatever level the spec declared."""
        grant = sc.channel(signed_card, peer, self._peers, now=now, transport=transport)
        self._standing.pop(peer, None)
        if peer in self._peers:
            key = self._peers[peer]["public_key"]
            if (self._org is not None and chain is not None and key
                    and transport == "native" and "card_failed_l0" not in grant.evidence):
                got = op.standing(self._org, chain, key, int(now))
                if isinstance(got, str):
                    self._standing[peer] = got
                    att = signed_card["body"].get("attestation")
                    att = att if isinstance(att, Mapping) else {}
                    grant = replace(grant, level=ld.L2, governance_attested=True,
                                    config_hash=str(att.get("config_hash", "")),
                                    attested_until=int(signed_card["body"]["expires_at"]),
                                    evidence=grant.evidence + (f"org_{got}",))
            self._channels[peer] = grant
            # a card that failed offers nothing: nothing can be sent on it
            body = {} if "card_failed_l0" in grant.evidence else signed_card["body"]
            self._expires[peer] = float(body.get("expires_at", 0))
            entries, classes = body.get("entry_points"), body.get("classes")
            self._offers[peer] = (
                frozenset(entries) if isinstance(entries, Mapping) else frozenset(),
                frozenset(c for c in classes if isinstance(c, str))
                if isinstance(classes, list) else frozenset())
        return grant

    def close(self, peer: str) -> None:
        self._channels.pop(peer, None)
        self._offers.pop(peer, None)
        self._expires.pop(peer, None)
        self._standing.pop(peer, None)

    def standing(self, peer: str) -> str | None:
        return self._standing.get(peer)

    def _open_at(self, peer: str, now: float) -> bool:
        """A channel stands only while the card it was opened on is valid."""
        return peer in self._channels and now < self._expires.get(peer, 0)

    def entry_lanes(self, peer: str) -> tuple[str, ...]:
        """The lanes the peer's card offers for tasks, in name order."""
        return tuple(sorted(self._offers.get(peer, (frozenset(), frozenset()))[0]))

    def channel(self, peer: str) -> ld.ChannelGrant | None:
        return self._channels.get(peer)

    def inbound(self, env: MessageEnvelope, *, now: float) -> InboundTask | GateDecision:
        """An envelope from a peer: a task for one of our entry lanes."""
        peer = env.from_node
        declared = self._peers.get(peer)
        if declared is None:
            return _refused(f"{peer!r} is not a peer of this swarm (undeclared = refused)")
        swarm, _, lane = env.to_node.partition("/")
        if swarm != self._spec.swarm or lane not in declared["receive_lanes"]:
            return _refused(f"lane {env.to_node!r} takes no tasks from {peer!r}")
        if env.assignment is None or not env.assignment.task_id:
            return _refused("an inbound task names its task_id")
        if declared["public_key"] and not self._signed_by(env, declared["public_key"]):
            # a declared key is checked before anything is counted: a stranger
            # writing the peer's name gets nothing, not even a burned msg_id
            return _refused(f"message from {peer!r} is not signed by its declared key")
        if (peer, env.msg_id) in self._seen:
            return _refused(f"message {env.msg_id!r} from {peer!r} was already taken")
        self._seen.add((peer, env.msg_id))
        verdict = self._receive(peer, env, now)
        key = (peer, env.assignment.task_id)
        self._attempts[key] = self._attempts.get(key, 0) + 1
        assignment = Assignment(task_id=f"{peer}:{env.assignment.task_id}",
                                attempt=self._attempts[key], epoch=self._epoch,
                                parent_id=f"{PEER_PREFIX}{peer}")
        return InboundTask(peer, lane, assignment, env.value, verdict, env.assignment)

    def outbound(self, from_lane: str, to: str, value: object, root: CausalRoot, *,
                 now: float,
                 sender_level: DegradationLevel = DegradationLevel.NORMAL,
                 message_class: str = "default",
                 task_id: str | None = None) -> MessageEnvelope | GateDecision:
        """An agent's ``send_message`` to ``peer:<swarm>/<lane>``: a new task,
        or with ``task_id`` the next attempt at one we sent before (F4)."""
        peer, _, lane = to.removeprefix(PEER_PREFIX).partition("/")
        declared = self._peers.get(peer)
        if not to.startswith(PEER_PREFIX) or declared is None:
            return _refused(f"{to!r} is not a peer of this swarm")
        if from_lane not in declared["send_lanes"]:
            return _refused(f"lane {from_lane!r} may not send to {peer!r}")
        if not self._open_at(peer, now):
            return _refused(f"no channel to {peer!r} (none opened, or its card expired)")
        lanes, classes = self._offers[peer]
        if lane not in lanes:
            return _refused(f"{peer!r} offers no entry lane {lane!r}")
        if message_class not in classes:
            return _refused(f"{peer!r} takes no message class {message_class!r}")
        gate = evaluate_message_send(sender_level, root, EDGE_PEER, peer_declared=True)
        if gate is not None:
            return gate
        if root.sensitive:
            return _refused("a sensitive value does not leave for a peer (confidentiality floor)")
        if root.is_tainted and self._standing.get(peer) != op.INTRA:
            # within one operator's federation labels are data: taint rides along
            return _refused("a tainted value does not leave for a peer")
        if task_id is not None:
            if self._sent.get(task_id) != peer:
                return _refused(f"{task_id!r} is no task we sent to {peer!r}")
            if self._tries[task_id] >= MAX_PEER_ATTEMPTS:
                return _refused(f"retry breaker: {MAX_PEER_ATTEMPTS} attempts at "
                                f"{task_id!r} on {peer!r} brought no result")
            if self.book.state(task_id).status == SETTLED:
                return _refused(f"{task_id!r} already has its result")
            why = self.book.refusal(task_id)
            if why is not None:
                return _refused(why)
        task_id = task_id or f"t_{uuid.uuid4().hex}"
        env = MessageEnvelope(
            msg_id=f"msg_{uuid.uuid4().hex[:12]}", from_node=self._spec.swarm,
            to_node=f"{peer}/{lane}", edge_kind=EDGE_PEER, value=value, root=root,
            assignment=self.book.begin(task_id), message_class=message_class)
        self._sent[task_id] = peer
        self._tries[task_id] = self._tries.get(task_id, 0) + 1
        return self._sign(env)

    def adopt(self, task: Assignment, peer: str) -> None:
        """A task we sent ``peer`` before a restart, still live: its reply is
        taken again (and a late one for a fenced attempt is still an orphan)."""
        self.book.adopt(task)
        self._sent.setdefault(task.task_id, peer)
        self._tries.setdefault(task.task_id, task.attempt)

    def fence(self, task: Assignment, reason: str) -> bool:
        """End our side of a task sent to a peer (cancel, timeout): nothing the
        peer sends for that attempt later settles it."""
        return self.book.fence_attempt(task, reason)

    def stop(self, reason: str = "our_stop") -> int:
        """Our side stops: every task we sent and still wait on is fenced."""
        return sum(self.book.fence(t, reason) for t in list(self._sent))

    def reply(self, task: InboundTask, value: object,
              root: CausalRoot) -> MessageEnvelope | GateDecision:
        """Our answer to a task a peer sent us (accepted, status, an update,
        the result), naming the peer's own assignment. It goes back only to
        that peer, so the task's own taint may ride along; a sensitive value
        still does not leave."""
        if root.sensitive:
            return _refused("a sensitive value does not leave for a peer (confidentiality floor)")
        return self._sign(MessageEnvelope(
            msg_id=f"msg_{uuid.uuid4().hex[:12]}", from_node=self._spec.swarm,
            to_node=task.peer, edge_kind=EDGE_PEER, value=value, root=root,
            assignment=task.origin))

    def accept_reply(self, env: MessageEnvelope, *,
                     now: float) -> tuple[object, ld.InboundVerdict] | GateDecision:
        """A peer's answer to a task we sent it: from the peer we sent it to,
        signed by its declared key, for an attempt we have not fenced. The value
        comes through the ladder like any value from a peer."""
        peer = env.from_node
        declared = self._peers.get(peer)
        a = env.assignment
        if declared is None or env.to_node != self._spec.swarm:
            return _refused(f"a reply from {peer!r} to {env.to_node!r} is not ours to take")
        if declared["public_key"] and not self._signed_by(env, declared["public_key"]):
            return _refused(f"reply from {peer!r} is not signed by its declared key")
        state = self.book.state(a.task_id) if a is not None else None
        if a is None or state is None or self._sent.get(a.task_id) != peer:
            return _refused(f"a reply names no task we sent to {peer!r}")
        if a.attempt > state.attempt or a.epoch > state.epoch:
            return _refused(f"a reply names an attempt of {a.task_id!r} we did not send")
        if state.status == FENCED or self.book.is_fenced(a):
            # a late reply settles nothing and its content goes to no one; a
            # late result is recorded as an orphan
            v = env.value
            if not (isinstance(v, Mapping) and v.get("kind") == "result"):
                return _refused(f"task {a.task_id!r} attempt {a.attempt} was fenced on our side")
            self.trace.append(OrphanResultEvent(
                kind=TraceEventKind.ORPHAN_RESULT, node_id=self._spec.swarm,
                sequence=len(self.trace), task_id=a.task_id, attempt=a.attempt,
                child_node_id=f"{PEER_PREFIX}{peer}"))
            return GateDecision(reason=f"gateway: task {a.task_id!r} attempt {a.attempt} "
                                       "was fenced on our side (orphan result)",
                                category="orphan_result")
        if a != state.assignment:
            return _refused(f"a reply names an attempt of {a.task_id!r} we did not send")
        return env.value, self._receive(peer, env, now)

    def _sign(self, env: MessageEnvelope) -> MessageEnvelope:
        return replace(env, signature=self._signer.sign(env.signed_payload()),
                       algorithm=self._signer.algorithm)

    def _receive(self, peer: str, env: MessageEnvelope, now: float) -> ld.InboundVerdict:
        """The value's root here: carried as is from an intra peer whose
        channel stands (labels are data), through the ladder otherwise."""
        if self._standing.get(peer) == op.INTRA and self._open_at(peer, now) \
                and self._signed_by(env, self._peers[peer]["public_key"]):
            root = fold_carried_root(env.root)
            return ld.InboundVerdict(root, root, op.INTRA, False, ("intra_labels_are_data",))
        return ld.receive_foreign(False, self._declaration(peer, now), self._assertion(env))

    def _declaration(self, peer: str, now: float) -> ld.PeerDeclaration:
        """The declared peer, at no more than its channel's level now: with no
        open channel, or a card that failed, it is L0."""
        decl = sc.declaration(peer, self._peers[peer])
        grant = self._channels.get(peer) if self._open_at(peer, now) else None
        level = grant.level if grant is not None else ld.L0
        return replace(decl, level=level,
                       governance_attested=grant is not None and grant.attested_at(now))

    @staticmethod
    def _signed_by(env: MessageEnvelope, key: str) -> bool:
        return bool(env.signature) and fo.verify(key, env.signed_payload(), env.signature.hex())

    @staticmethod
    def _assertion(env: MessageEnvelope) -> ld.LabelAssertion | None:
        if not env.signature:
            return None
        return ld.LabelAssertion(
            peer_id=env.from_node, message_class=env.message_class,
            sources=tuple(sorted(s.value for s in env.root.sources)),
            sensitive=env.root.sensitive, payload=env.signed_payload(),
            signature=env.signature)
