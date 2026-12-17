"""Plan F8: swarms of one organization, by their certificate chains."""
from __future__ import annotations

from axor_core.contracts.assignment import Assignment
from axor_core.contracts.taint import TaintSource
from axor_core.federation import ladder as ld
from axor_core.federation import org as fo
from axor_core.federation import org_peer as op
from axor_core.federation import swarm_card as sc
from axor_core.federation.signing import Ed25519Signer
from axor_core.federation.swarm_gateway import InboundTask, SwarmGateway
from axor_core.kernel import swarm as sw
from axor_core.kernel.messaging import EDGE_PEER
from axor_core.node.messaging import MessageEnvelope
from axor_core.taint.causal_root import CausalRoot
from tests.kernel.test_org import DAY, NOW, ORG, Org

OURS, _ = fo.new_key()
THEIRS, THEIRS_PUB = fo.new_key()
WEB = CausalRoot.external_read(TaintSource.WEB)


class TwoOperators(Org):
    """ada and bob, operators of one org; each runs swarms."""

    def __init__(self) -> None:
        super().__init__()
        self.bob_sk, self.bob_pk = fo.new_key()
        self.bob = self.cert("op-2", "bob", self.bob_pk, "operator",
                             issuer=("ada", "admin-1"), key=self.admin_sk)

    def swarm_chain(self, operator: str, key_pub: str, serial: str) -> list:
        op_cert, op_sk = (self.op, self.op_sk) if operator == "ada" else (self.bob, self.bob_sk)
        swarm = self.cert(serial, f"{operator}-swarm", key_pub, "service",
                          issuer=(operator, op_cert["body"]["serial"]), key=op_sk,
                          service_kind="swarm")
        return [self.admin, op_cert, swarm]

    def context(self, promotions=()) -> op.OrgContext:
        return op.OrgContext(self.root(), "operator/ada", fo.verify, None, promotions)

    def promotion(self, operators: list[str]) -> tuple:
        body = {"kind": "intra_promotion", "org": ORG, "doc_id": "intra/ada-bob", "seq": 1,
                "issued_at": NOW - 60, "not_after": NOW + 30 * DAY, "namespace": "org",
                "operators": operators}
        return fo.sign(body, self.admin_sk), [self.admin]


def _spec(level: str = "L0") -> sw.SwarmSpec:
    spec = sw.parse_spec({
        "swarm": "ours", "lanes": {"work": {"replicas": 1}, "intake": {"replicas": 1}},
        "template": {"id": "worker", "version": "1"}, "pools": ["laptops"],
        "peers": {"theirs": {"level": level, "public_key": THEIRS_PUB,
                             "discount_classes": ["default"], "send_lanes": ["work"],
                             "receive_lanes": ["intake"]}}}, 1)
    assert isinstance(spec, sw.SwarmSpec), spec
    return spec


def _gateway(o: TwoOperators, chain, promotions=()) -> SwarmGateway:
    gw = SwarmGateway(_spec(), OURS, org=o.context(promotions))
    card = sc.card("theirs", THEIRS, kernel_version="0.13.4", spec_digest="sha256:aaa",
                   now=NOW - 5, entry_points={"review": {}})
    gw.open("theirs", card, now=NOW, chain=chain)
    return gw


def _task(root: CausalRoot, msg_id: str = "m1") -> MessageEnvelope:
    env = MessageEnvelope(msg_id=msg_id, from_node="theirs", to_node="ours/intake",
                          edge_kind=EDGE_PEER, value="look at the docs page", root=root,
                          assignment=Assignment("t1", 1, 1, "theirs"))
    signer = Ed25519Signer(bytes.fromhex(THEIRS))
    return MessageEnvelope(**{**env.__dict__, "signature": signer.sign(env.signed_payload()),
                              "algorithm": signer.algorithm})


def test_f8_one_operators_swarms_are_intra_labels_are_data() -> None:
    o = TwoOperators()
    gw = _gateway(o, o.swarm_chain("ada", THEIRS_PUB, "sw-2"))
    assert gw.standing("theirs") == op.INTRA
    got = gw.inbound(_task(WEB), now=NOW)
    assert isinstance(got, InboundTask) and got.verdict.root == WEB   # carried, not re-minted
    clean = gw.inbound(_task(CausalRoot.constant(), "m2"), now=NOW)
    assert not clean.verdict.root.is_tainted
    # and taint rides along to an intra peer instead of being refused
    from axor_core.federation.swarm_gateway import MessageEnvelope as Env
    assert isinstance(gw.outbound("work", "peer:theirs/review", "x", WEB, now=NOW), Env)


def test_f8_another_operator_is_an_attested_l2_org_peer_labels_are_claims() -> None:
    o = TwoOperators()
    gw = _gateway(o, o.swarm_chain("bob", THEIRS_PUB, "sw-3"))
    assert gw.standing("theirs") == op.ORG_PEER
    grant = gw.channel("theirs")
    assert grant.level == ld.L2 and grant.attested_at(NOW)     # the spec said L0
    got = gw.inbound(_task(CausalRoot.constant()), now=NOW)
    assert got.verdict.level == ld.L2 and got.verdict.root.is_tainted   # never clean


def test_f8_an_org_admin_may_promote_a_pair_to_intra() -> None:
    o = TwoOperators()
    chain = o.swarm_chain("bob", THEIRS_PUB, "sw-3")
    assert _gateway(o, chain, [o.promotion(["operator/ada", "operator/bob"])]
                    ).standing("theirs") == op.INTRA
    # an operator cannot promote itself, and a promotion of another pair does nothing
    self_signed = fo.sign({**o.promotion(["operator/ada", "operator/bob"])[0]["body"]},
                          o.bob_sk)
    assert _gateway(o, chain, [(self_signed, [o.admin, o.bob])]).standing("theirs") == op.ORG_PEER
    assert _gateway(o, chain, [o.promotion(["operator/ada", "operator/eve"])]
                    ).standing("theirs") == op.ORG_PEER


def test_f8_without_a_chain_that_holds_the_spec_decides() -> None:
    o = TwoOperators()
    other = TwoOperators()                     # another org
    for chain in (None, other.swarm_chain("ada", THEIRS_PUB, "sw-9"),
                  o.swarm_chain("ada", fo.new_key()[1], "sw-4"),   # a cert for another key
                  [o.admin, o.op], [{"body": None}]):
        gw = _gateway(o, chain)
        assert gw.standing("theirs") is None
        assert gw.channel("theirs").level == ld.L0, chain
    revoked = op.OrgContext(o.root(), "operator/ada", fo.verify,
                            o.crl([{"serial": "sw-2", "reason": "compromised"}]))
    assert op.standing(revoked, o.swarm_chain("ada", THEIRS_PUB, "sw-2"), THEIRS_PUB,
                       NOW) != op.INTRA
