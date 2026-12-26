"""A task that goes down a tree of swarms (Ch.4 §4c): a root, three it asks,
three more under each of them. Where it has been and how far it may go is
signed with it; it ends with what it is a part of, asked for or not."""
from __future__ import annotations

import dataclasses
import itertools
import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from axor_core.contracts.assignment import Assignment
from axor_core.contracts.taint import TaintSource
from axor_core.federation import org as fo
from axor_core.federation import org_peer as op
from axor_core.federation import swarm_card as sc
from axor_core.federation import swarm_gateway as sg
from axor_core.federation.peer_http import (
    HttpPeerTransport,
    PeerRefused,
    PeerTaskServer,
    envelope_from_dict,
    envelope_to_dict,
)
from axor_core.kernel import swarm as sw
from axor_core.policy.gates import GateDecision
from axor_core.taint.causal_root import CausalRoot
from tests.federation.test_org_peer import TwoOperators
from tests.kernel.test_org import NOW

CLEAN, WEB = CausalRoot.constant(), CausalRoot.external_read(TaintSource.WEB)


class Clock:
    def __init__(self) -> None:
        self.now = float(NOW)

    def __call__(self) -> float:
        return self.now


class Node:
    """One swarm: its gateway, its server, and its way to each peer."""

    def __init__(self, net: Net, name: str, operator: str) -> None:
        self.net, self.name, self.operator = net, name, operator
        self.sk, self.pk = fo.new_key()
        self.taken: list[sg.InboundTask] = []
        self.until: dict[str, float | None] = {}
        self.chain = net.org.swarm_chain(operator, self.pk, f"sw-{name}")

    def start(self, peers: list[Node]) -> None:
        spec = sw.parse_spec({
            "swarm": self.name, "lanes": {"work": {"replicas": 1}}, "template": {"id": "worker", "version": "1"},
            "pools": ["laptops"],
            "peers": {p.name: {"level": "L1", "public_key": p.pk, "send_lanes": ["work"], "receive_lanes": ["work"]}
                      for p in peers}}, 1)
        assert isinstance(spec, sw.SwarmSpec), spec
        self.gw = sg.SwarmGateway(spec, self.sk, org=dataclasses.replace(
            self.net.org.context(self.net.promotions), namespace=f"operator/{self.operator}"))
        self.server = PeerTaskServer(self.gw, self.taken.append, clock=self.net.clock, card=self.card,
                                     on_lease=lambda t, until: self.until.update({t.origin.task_id: until}))
        self.server.start()

    def card(self) -> dict:
        return {**sc.card(self.name, self.sk, kernel_version="1", spec_digest="sha256:a", now=int(self.net.clock.now),
                          entry_points={"work": {}}), "chain": self.chain}

    def to(self, peer: Node) -> HttpPeerTransport:
        way = HttpPeerTransport(self.gw, peer.name, peer.server.url, timeout=3, clock=self.net.clock)
        card = way.card()
        self.gw.open(peer.name, card, now=self.net.clock(), chain=card["chain"])
        assert way.greet(self.card(), self.chain)
        return way

    def ask(self, peer: Node, text: str = "do it", root: CausalRoot = CLEAN, **more) -> Assignment:
        return self.to(peer).submit("work", "work", text, root, **more)


class Net:
    def __init__(self) -> None:
        self.org, self.clock, self.nodes, self.promotions = TwoOperators(), Clock(), {}, ()

    def build(self, edges: list[tuple[str, str]], operators: dict[str, str] | None = None) -> Net:
        for name in dict.fromkeys(n for e in edges for n in e):
            self.nodes[name] = Node(self, name, (operators or {}).get(name, "ada"))
        for name, node in self.nodes.items():
            node.start([self.nodes[b if a == name else a] for a, b in edges if name in (a, b)])
        return self

    def __getitem__(self, name: str) -> Node:
        return self.nodes[name]


@pytest.fixture
def net():
    n = Net()
    yield n
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda node: node.server.stop(), n.nodes.values()))


def _soon(true) -> bool:
    end = time.time() + 5
    while not true() and time.time() < end:
        time.sleep(0.01)
    return true()


def _tree(net: Net) -> tuple[list[str], list[str]]:
    mids = [f"m{i}" for i in range(3)]
    leaves = [f"{m}-{i}" for m in mids for i in range(3)]
    net.build([("root", m) for m in mids] + [(leaf.split("-")[0], leaf) for leaf in leaves])
    return mids, leaves


def test_13_swarms_of_one_operator_split_a_task_and_its_answers_come_back_up(net) -> None:
    mids, leaves = _tree(net)
    root, asked = net["root"], {}
    for m in mids:
        asked[m] = root.ask(net[m], f"part {m}")
        [part] = net[m].taken
        assert part.verdict.root == CLEAN and net[m].gw.standing("root") == op.INTRA
        for leaf in [x for x in leaves if x.startswith(m)]:
            sent = net[m].ask(net[leaf], f"{part.text}: {leaf}", part.verdict.root, because=part)
            [task] = net[leaf].taken
            assert (len(task.path), task.hops) == (2, sg.HOPS - 1)
            net[leaf].server.finish(task, f"{leaf} did it", WEB if leaf == "m1-2" else CLEAN)
            body, verdict = net[m].to(net[leaf]).result(sent)
            asked[leaf] = body, verdict.root
        roots = [asked[x][1] for x in leaves if x.startswith(m)]
        net[m].server.finish(part, sorted(asked[x][0] for x in leaves if x.startswith(m)),
                             WEB if WEB in roots else CLEAN)
    got = {m: root.to(net[m]).result(asked[m]) for m in mids}
    assert sum(len(body) for body, _ in got.values()) == 9
    # what one leaf read on the web is still marked at the top, and only that
    assert [got[m][1].root.is_tainted for m in mids] == [False, True, False]


def test_a_cancel_at_the_top_reaches_every_leaf(net) -> None:
    mids, leaves = _tree(net)
    root = net["root"]
    asked = {m: root.ask(net[m]) for m in mids}
    sent = {x: net[x[:2]].ask(net[x], because=net[x[:2]].taken[0]) for x in leaves}
    root.to(net["m0"]).cancel(asked["m0"])
    mine = [x for x in leaves if x.startswith("m0")]
    assert net["m0"].server.cancelled(net["m0"].taken[0])
    assert all(net["m0"].gw.book.is_fenced(sent[x]) for x in mine)
    assert _soon(lambda: all(net[x].server.cancelled(net[x].taken[0]) for x in mine))
    assert not any(net[x].server.cancelled(net[x].taken[0]) for x in leaves if x not in mine)
    with pytest.raises(PeerRefused, match="cancelled"):            # and nothing more is given on for it
        net["m0"].ask(net["m0-1"], because=net["m0"].taken[0])


def test_a_part_sent_while_the_whole_is_cancelled_is_called_back(net) -> None:
    net.build([("a", "b"), ("b", "c")])
    task = net["a"].ask(net["b"])
    way, part = net["b"].to(net["c"]), net["b"].taken[0]
    real = way._call

    def slow(method, path, body=None):
        got = real(method, path, body)
        if path == "/tasks":
            net["a"].to(net["b"]).cancel(task)
        return got
    way._call = slow
    with pytest.raises(PeerRefused, match="cancelled"):
        way.submit("work", "work", "x", CLEAN, because=part)
    assert net["c"].server.cancelled(net["c"].taken[0])


def test_a_circle_ends_where_it_closes(net) -> None:
    net.build([("a", "b"), ("b", "c"), ("c", "a")])
    net["a"].ask(net["b"])
    net["b"].ask(net["c"], because=net["b"].taken[0])
    with pytest.raises(PeerRefused, match="circle"):
        net["c"].ask(net["a"], because=net["c"].taken[0])
    # c does not look: a does
    env = net["c"].gw.outbound("work", "peer:a/work", "x", CLEAN, now=NOW)
    bent = net["c"].gw._sign(dataclasses.replace(env, path=(*net["c"].taken[0].path, net["c"].gw._me)))
    got = net["a"].gw.inbound(bent, now=NOW)
    assert isinstance(got, GateDecision) and "circle" in got.reason and not net["a"].taken


def test_a_task_goes_only_so_far(net) -> None:
    names = [f"n{i}" for i in range(sg.HOPS + 2)]
    net.build(list(itertools.pairwise(names)))
    net["n0"].ask(net["n1"])
    for i in range(1, sg.HOPS):
        net[names[i]].ask(net[names[i + 1]], because=net[names[i]].taken[0])
    last = net[names[sg.HOPS]]
    assert last.taken[0].hops == 1
    with pytest.raises(PeerRefused, match="no further"):
        last.ask(net[names[-1]], because=last.taken[0])


def test_a_route_is_signed_and_one_without_it_goes_no_further(net) -> None:
    net.build([("a", "b"), ("b", "c")])
    net["a"].to(net["b"])
    env = net["a"].gw.outbound("work", "peer:b/work", "x", CLEAN, now=NOW)
    wire = json.loads(json.dumps(envelope_to_dict(env)))
    more = envelope_from_dict({**wire, "route": {**wire["route"], "hops": 99}})
    assert "not signed" in net["b"].gw.inbound(more, now=NOW).reason
    for bad in ({**wire["route"], "path": []}, {**wire["route"], "path": ["x"] * 99}, {"path": ["x"]}, 7):
        with pytest.raises(ValueError, match="malformed"):
            envelope_from_dict({**wire, "route": bad})
    # from a gateway that knows of no routes: taken as before, and not sent on
    wire.pop("route")
    old = net["b"].gw.inbound(envelope_from_dict(wire), now=NOW)
    assert old.hops == 1 and net["b"].gw.lease_until(old) is None and not net["b"].gw.lapsed(old, now=NOW + 10**6)
    with pytest.raises(PeerRefused, match="no further"):
        net["b"].ask(net["c"], because=old)


def test_who_is_not_heard_has_nothing_sent_for_it_until_it_is_heard_again(net) -> None:
    net.build([("a", "b"), ("b", "c")])
    task = net["a"].ask(net["b"])
    part = net["b"].taken[0]
    sent = net["b"].ask(net["c"], because=part)
    leaf = net["c"].taken[0]
    net.clock.now += sg.LEASE_S - 60
    # b has the word of a for 60 seconds more, and gives c no longer than that
    assert net["b"].to(net["c"]).renew(sent)
    assert net["c"].until[sent.task_id] == net.clock.now + 60
    net.clock.now += 61                                    # a fell: b, though it runs, says no more
    assert net["b"].gw.lapsed(part, now=net.clock()) and not net["b"].to(net["c"]).renew(sent)
    assert net["c"].gw.lapsed(leaf, now=net.clock())
    with pytest.raises(PeerRefused, match="not heard"):
        net["b"].ask(net["c"], because=part)
    assert net["a"].to(net["b"]).renew(task)               # it is back: nothing was lost
    assert net["b"].to(net["c"]).renew(sent) and not net["c"].gw.lapsed(leaf, now=net.clock())
    net["b"].gw.stands_until(part, net.clock.now + 5)      # as another process of b's keeps it
    assert net["b"].gw.lease_until(part) == net.clock.now + 5
    net["a"].to(net["b"]).cancel(task)
    assert not net["a"].to(net["b"]).renew(task)


def test_a_renewal_is_the_sender_s_own_and_counts_once(net) -> None:
    net.build([("a", "b"), ("b", "c")])
    task = net["a"].ask(net["b"])
    gw, part = net["b"].gw, net["b"].taken[0]
    env = net["a"].gw.renewal(task, now=net.clock())
    assert "not 'a''s" in gw.renewed(part, dataclasses.replace(env, value={**env.value, "lease_s": 9}), now=NOW)
    assert "not 'a''s" in gw.renewed(part, dataclasses.replace(env, from_node="c"), now=NOW)
    assert gw.renewed(part, env, now=NOW) is None and "already" in gw.renewed(part, env, now=NOW + 500)
    assert gw.lease_until(part) == NOW + sg.LEASE_S
    # a peer from before leases: it takes no renewal, and that is no error
    net["b"].server._gw.renewed = lambda *_a, **_k: "no such route"
    assert net["a"].to(net["b"]).renew(task) is False


def test_the_way_you_bob_you_is_refused_in_words_that_say_what_would_open_it(net) -> None:
    who = {"mine": "ada", "bobs": "bob", "mine-too": "ada"}
    net.build([("mine", "bobs"), ("bobs", "mine-too")], who)
    net["mine"].ask(net["bobs"])
    [part] = net["bobs"].taken
    assert part.verdict.root.is_tainted and net["bobs"].gw.standing("mine") == op.ORG_PEER
    with pytest.raises(PeerRefused, match="'mine-too' is not known to be of this swarm's operator.*intra_promotion"):
        net["bobs"].ask(net["mine-too"], root=part.verdict.root, because=part)


def test_two_operators_an_admin_joined_are_one_for_this(net) -> None:
    net.promotions = (net.org.promotion(["operator/ada", "operator/bob"]),)
    net.build([("mine", "bobs"), ("bobs", "mine-too")], {"bobs": "bob"})
    net["mine"].ask(net["bobs"], root=WEB)
    [part] = net["bobs"].taken
    net["bobs"].ask(net["mine-too"], root=part.verdict.root, because=part)
    assert net["mine-too"].taken[0].verdict.root == WEB               # the mark comes along


def test_a_card_opens_a_channel_only_for_a_peer_whose_it_is(net) -> None:
    net.build([("a", "b")])
    a, b = net["a"], net["b"]
    a.to(b)
    assert b.gw.standing("a") == op.INTRA
    other = fo.new_key()[0]
    forged = sc.card("a", other, kernel_version="1", spec_digest="x", now=NOW, entry_points={})
    assert "not_signed" in b.gw.greet(forged, now=NOW) and "no peer" in b.gw.greet(
        sc.card("z", other, kernel_version="1", spec_digest="x", now=NOW), now=NOW)
    assert b.gw.greet({"body": 1}, now=NOW) == "malformed card"
    # the same card with its certificates left out, or an older one: what is known stays
    bare = {k: v for k, v in a.card().items() if k != "chain"}
    assert b.gw.greet(bare, now=NOW) is None and b.gw.standing("a") == op.INTRA
    # revoked: it is nobody's until it shows something that holds
    crl = net.org.crl([{"serial": "sw-a", "revoked_at": NOW}])
    b.gw.hold(op.OrgContext(net.org.root(), "operator/ada", fo.verify, crl), now=NOW)
    assert b.gw.standing("a") is None and b.gw.channel("a") is None
