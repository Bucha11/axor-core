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
- **A task passed on** (``because``: the task from a peer it is a part of)
  carries where it has been and how often it may still be sent, signed: a
  gateway it was already at refuses it, so a circle ends at the first one that
  keeps to this, and so does one that may not send it on. It has no more time
  than the task it is a part of, and is cancelled with it. Who strips or resets
  a route can only be a peer on the way, about its own message.
"""
from __future__ import annotations

import hashlib
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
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
HOPS = 4                  # how many times one task is sent on its way down, at most
LEASE_S = 900             # how long a task stands after its sender was last heard


def key_id(public_hex: str) -> str:
    """A gateway in a task's path: by its key. Two operators may both have a
    swarm of one name, and a name is not told to those further down."""
    return hashlib.sha256(bytes.fromhex(public_hex)).hexdigest()[:16]


@dataclass(frozen=True)
class InboundTask:
    """An outside task taken into an entry lane."""
    peer: str
    lane: str
    assignment: Assignment
    text: object
    verdict: ld.InboundVerdict     # verdict.root is what the lane registers
    origin: Assignment             # the peer's own assignment, which replies name
    path: tuple[str, ...] = ()     # the gateways it went through (key ids)
    hops: int = 1                  # as it came; 1: it is not sent on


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
        self._me = key_id(fo.public_of(private_hex))
        self._chains: dict[str, Sequence[Mapping]] = {}
        self._issued: dict[str, float] = {}
        # a task from a peer -> until when it stands (none: no lease was given)
        self._until: dict[tuple[str, Assignment], float] = {}
        self._renewals: dict[tuple[str, Assignment], int] = {}
        self._cancelled: set[tuple[str, Assignment]] = set()
        self._because: dict[str, InboundTask] = {}    # our task id -> what it is a part of
        self._cancels: dict[str, Callable[[], None]] = {}
        self._count = 0
        self._lock = threading.Lock()                 # over what a cancel and a send share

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
        self._chains.pop(peer, None)
        if peer in self._peers:
            key = self._peers[peer]["public_key"]
            if (self._org is not None and chain is not None and key
                    and transport == "native" and "card_failed_l0" not in grant.evidence):
                got = op.standing(self._org, chain, key, int(now))
                if isinstance(got, str):
                    self._standing[peer] = got
                    self._chains[peer] = chain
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
            self._issued[peer] = float(body.get("issued_at", 0))
            entries, classes = body.get("entry_points"), body.get("classes")
            self._offers[peer] = (
                frozenset(entries) if isinstance(entries, Mapping) else frozenset(),
                frozenset(c for c in classes if isinstance(c, str))
                if isinstance(classes, list) else frozenset())
        return grant

    def greet(self, shown: Any, *, now: float) -> str | None:
        """A peer shows its card (``chain`` beside it) to be known here, not
        only to us as we ask it. Why it opens nothing, or None: it did. Anyone
        may send one, so nothing is lost by one that does not hold, is older
        than the last, or says less of its organization than is known."""
        try:
            peer, chain = str(shown["body"]["peer_id"]), shown.get("chain")
        except (TypeError, KeyError, AttributeError):
            return "malformed card"
        declared = self._peers.get(peer)
        if declared is None or not declared["public_key"]:
            return f"{peer!r} is no peer of this swarm with a key"
        why = sc.card_refused(shown, peer, declared["public_key"], now)
        if why is not None:
            return why
        issued = shown["body"]["issued_at"]
        if self._open_at(peer, now) and (issued < self._issued.get(peer, 0) or (
                peer in self._standing and not self._stands(peer, chain, now))):
            return None                      # what is open stays as it is
        self.open(peer, shown, now=now, chain=chain if isinstance(chain, list) else None)
        return None

    def _stands(self, peer: str, chain: Any, now: float) -> bool:
        return self._org is not None and isinstance(chain, list) and isinstance(
            op.standing(self._org, chain, self._peers[peer]["public_key"], int(now)), str)

    def hold(self, org: op.OrgContext | None, *, now: float) -> None:
        """What we hold of our org now (a new revocation list, a promotion): a
        peer whose certificates no longer hold is closed until it opens anew."""
        self._org = org
        for peer, chain in list(self._chains.items()):
            if not self._stands(peer, chain, now):
                self.close(peer)
            else:
                self._standing[peer] = str(op.standing(
                    org, chain, self._peers[peer]["public_key"], int(now)))

    def close(self, peer: str) -> None:
        self._chains.pop(peer, None)
        self._issued.pop(peer, None)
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
        if env.path:
            if declared["public_key"] and not fo.verify(
                    declared["public_key"], env.route_payload(), env.route_signature.hex()):
                return _refused(f"the route of a message from {peer!r} is not signed by its declared key")
            if self._me in env.path:
                return _refused("the task went through this swarm already: it would go in a circle")
            if env.hops < 1:
                return _refused("the task may be sent on no further")
        if (peer, env.msg_id) in self._seen:
            return _refused(f"message {env.msg_id!r} from {peer!r} was already taken")
        self._seen.add((peer, env.msg_id))
        verdict = self._receive(peer, env, now)
        key = (peer, env.assignment.task_id)
        self._attempts[key] = self._attempts.get(key, 0) + 1
        assignment = Assignment(task_id=f"{peer}:{env.assignment.task_id}",
                                attempt=self._attempts[key], epoch=self._epoch,
                                parent_id=f"{PEER_PREFIX}{peer}")
        if env.path and env.lease_s > 0 and declared["public_key"]:    # who has no key renews none
            self._until[(peer, env.assignment)] = now + min(env.lease_s, LEASE_S)
        # one from before routes: it was sent once, and goes no further
        first = (key_id(declared["public_key"]),) if declared["public_key"] else ()
        return InboundTask(peer, lane, assignment, env.value, verdict, env.assignment,
                           path=env.path or first, hops=min(env.hops, HOPS) if env.path else 1)

    # ── a task's time, and its end ───────────────────────────────────────────

    def lease_until(self, task: InboundTask) -> float | None:
        """Until when the peer stands behind its task; None: it gave no lease."""
        return self._until.get((task.peer, task.origin))

    def lapsed(self, task: InboundTask, *, now: float) -> bool:
        """Its sender was not heard in time: nothing goes out for it until it is."""
        until = self.lease_until(task)
        return until is not None and now >= until

    def stands_until(self, task: InboundTask, until: float) -> None:
        """A task's lease as another process here keeps it (the gateway that is renewed)."""
        self._until[(task.peer, task.origin)] = until

    def renewed(self, task: InboundTask, env: MessageEnvelope, *, now: float) -> str | None:
        """The sender's word that it still stands behind its task; or why not."""
        key, v = (task.peer, task.origin), env.value
        declared = self._peers.get(task.peer)
        if key not in self._until or declared is None:
            return "the task has no lease to renew"
        if env.from_node != task.peer or env.to_node != self._spec.swarm or env.assignment != task.origin \
                or not self._signed_by(env, declared["public_key"]):
            return f"the renewal is not {task.peer!r}'s for this task"
        n, lease_s = (v.get("n"), v.get("lease_s")) if isinstance(v, Mapping) and v.get("kind") == "renew" \
            else (None, None)
        if not all(isinstance(x, int) and not isinstance(x, bool) for x in (n, lease_s)):
            return "malformed renewal"
        if n <= self._renewals.get(key, 0):
            return "the renewal was taken already"
        self._renewals[key] = n
        self._until[key] = now + min(max(lease_s, 0), LEASE_S)
        return None

    def renewal(self, task: Assignment, *, now: float) -> MessageEnvelope | GateDecision:
        """Our word that we still stand behind a task we sent: never for longer
        than who gave us the task it is a part of stands behind that."""
        state = self.book.state(task.task_id)
        if state is None or state.assignment != task or state.status in (FENCED, SETTLED):
            return _refused(f"{task.task_id!r} is no task of ours that runs")
        because = self._because.get(task.task_id)
        left = self._left(because, now)
        if because is not None and ((because.peer, because.origin) in self._cancelled or left <= 0):
            return _refused(f"what {task.task_id!r} is a part of does not stand")
        self._count = max(self._count + 1, int(now * 1000))      # past a restart too
        return self._sign(MessageEnvelope(
            msg_id=f"msg_{uuid.uuid4().hex[:12]}", from_node=self._spec.swarm,
            to_node=self._sent[task.task_id], edge_kind=EDGE_PEER,
            value={"kind": "renew", "n": self._count, "lease_s": left},
            root=CausalRoot.constant(), assignment=task))

    def _left(self, because: InboundTask | None, now: float) -> int:
        until = self.lease_until(because) if because is not None else None
        return LEASE_S if until is None else min(LEASE_S, int(until - now))

    def on_cancel(self, task: Assignment, cancel: Callable[[], None]) -> bool:
        """How to tell the peer that a task we sent is over, for when what it
        is a part of is cancelled. False: that has happened already."""
        with self._lock:
            because = self._because.get(task.task_id)
            if because is not None and (because.peer, because.origin) in self._cancelled:
                return False
            if because is not None:
                self._cancels[task.task_id] = cancel
            return True

    def cancel(self, task: InboundTask) -> None:
        """A peer's task is cancelled: so is all we sent on for it. Our side is
        fenced before this returns; the peers are told beside it, and one that
        does not hear it stops when its lease is over."""
        with self._lock:
            key = (task.peer, task.origin)
            self._cancelled.add(key)
            ours = [t for t, b in self._because.items() if (b.peer, b.origin) == key]
            tell = [c for t in ours if (c := self._cancels.pop(t, None)) is not None
                    and self.book.state(t).status not in (FENCED, SETTLED)]
            for t in ours:
                self.book.fence(t, "cancelled")
        for c in tell:
            threading.Thread(target=c, daemon=True).start()

    def outbound(self, from_lane: str, to: str, value: object, root: CausalRoot, *,
                 now: float,
                 sender_level: DegradationLevel = DegradationLevel.NORMAL,
                 message_class: str = "default",
                 task_id: str | None = None,
                 because: InboundTask | None = None) -> MessageEnvelope | GateDecision:
        """An agent's ``send_message`` to ``peer:<swarm>/<lane>``: a new task,
        or with ``task_id`` the next attempt at one we sent before (F4).
        ``because``: the task from a peer that this is a part of."""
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
            return _refused(
                f"a tainted value does not leave for a peer: {peer!r} is not known to be of this swarm's "
                "operator, and what came from outside, another operator's task included, goes on only within "
                "one operator's swarms, or between two an org_admin joined with an intra_promotion")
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
        because = because or self._because.get(task_id or "")
        path, hops = (self._me,), HOPS
        if because is not None:
            if (because.peer, because.origin) in self._cancelled:
                return _refused("the task it is a part of was cancelled")
            if self.lapsed(because, now=now):
                return _refused(f"{because.peer!r}, who gave the task it is a part of, was not heard "
                                "in time: nothing goes out for it")
            path, hops = (*because.path, self._me), because.hops - 1
            if hops < 1:
                return _refused("the task may be sent on no further")
            if declared["public_key"] and key_id(declared["public_key"]) in path:
                return _refused(f"{peer!r} had this task already: it would go in a circle")
        task_id = task_id or f"t_{uuid.uuid4().hex}"
        env = MessageEnvelope(
            msg_id=f"msg_{uuid.uuid4().hex[:12]}", from_node=self._spec.swarm,
            to_node=f"{peer}/{lane}", edge_kind=EDGE_PEER, value=value, root=root,
            assignment=self.book.begin(task_id), message_class=message_class,
            path=path, hops=hops, lease_s=max(1, self._left(because, now)))
        self._sent[task_id] = peer
        if because is not None:
            with self._lock:
                self._because[task_id] = because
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
                       algorithm=self._signer.algorithm,
                       route_signature=self._signer.sign(env.route_payload()) if env.path else b"")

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
