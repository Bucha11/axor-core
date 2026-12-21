"""Plan PG2: a member's swarm joins a program only within its ceiling."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("cryptography")

from axor_core.federation import ladder as ld
from axor_core.federation import org as fo
from axor_core.federation import swarm_card as sc
from axor_core.federation.program_gateway import (
    Admission,
    JoinRefused,
    Leg,
    ProgramGateway,
)
from axor_core.federation.signing import Ed25519Signer
from axor_core.kernel import org as ko
from axor_core.kernel import program as pg
from axor_core.kernel import swarm as sw
from axor_core.kernel.messaging import EDGE_PEER
from axor_core.node.messaging import MessageEnvelope
from axor_core.policy.gates import GateDecision
from axor_core.taint.causal_root import CausalRoot
from tests.federation.test_org_peer import TwoOperators
from tests.kernel.test_org import DAY, NOW, ORG
from tests.kernel.test_program import body as program_body

PROGRAM_SK, _ = fo.new_key()
BOB_SWARM_SK, BOB_SWARM_PK = fo.new_key()
LANES = {"ui": {"replicas": {"codex": 2}}}
VARIANTS = {"codex": {"runtime": "codex", "provider": "openai"}}


def _program(**over) -> pg.Program:
    got = pg.parse_program(program_body(**over))
    assert isinstance(got, pg.Program), got
    return got


def _spec(o: TwoOperators, *, operator: str = "bob", seq: int = 1, swarm: str = "bob-swarm",
          **over) -> dict:
    body = {"kind": "spec", "org": ORG, "swarm": swarm, "doc_id": f"spec/{swarm}",
            "seq": seq, "issued_at": NOW - 60, "not_after": NOW + 30 * DAY,
            "namespace": f"operator/{operator}/swarm/{swarm}", "lanes": LANES,
            "variants": VARIANTS, "template": {"id": "worker", "version": "1"},
            "pools": ["laptop"], "egress": ["pypi.org"], **over}
    key, cert = (o.bob_sk, o.bob) if operator == "bob" else (o.op_sk, o.op)
    return {"doc": fo.sign(body, key), "chain": [o.admin, cert]}


def _join(gw: ProgramGateway, o: TwoOperators, spec: dict, *, swarm_of: str = "bob",
          card_body: dict | None = None, swarm: str = "bob-swarm",
          keys: tuple[str, str] = (BOB_SWARM_SK, BOB_SWARM_PK)):
    card = sc.card(swarm, keys[0], kernel_version="0.13.4",
                   spec_digest=ko.digest(card_body or spec["doc"]["body"]), now=NOW - 5,
                   entry_points={"work": {"type": "string"}})
    return gw.join({"card": card, "spec": spec,
                    "swarm_chain": o.swarm_chain(swarm_of, keys[1], f"sw-{swarm}")}, now=NOW)


@pytest.fixture
def setup():
    o = TwoOperators()
    return o, ProgramGateway(_program(), PROGRAM_SK, o.context())


def test_pg2_a_member_spec_within_the_ceiling_joins_at_org_peer_level(setup) -> None:
    o, gw = setup
    got = _join(gw, o, _spec(o))
    assert isinstance(got, Admission), got
    assert got.member == "bob" and got.spec_digest.startswith("sha256:")
    grant = gw.gateway.channel("bob-swarm")
    assert grant.level == ld.L2 and grant.attested_at(NOW)


def test_pg2_1_an_egress_host_outside_the_ceiling_is_refused_naming_it(setup) -> None:
    o, gw = setup
    got = _join(gw, o, _spec(o, egress=["pypi.org", "paste.example"]))
    assert isinstance(got, JoinRefused)
    assert got.reasons == ("egress paste.example is outside the program's",)


def test_pg2_3_a_member_over_its_own_cap_is_refused_every_key_named(setup) -> None:
    o, gw = setup
    got = _join(gw, o, _spec(o, lanes={"ui": {"replicas": {"codex": 4}}},
                             variants={"codex": {"runtime": "codex", "provider": "openai"},
                                       "q": {"runtime": "qwen-code", "provider": "qwen"}}))
    assert isinstance(got, JoinRefused)
    assert any("4 replicas in all, over 3" in r for r in got.reasons)
    assert any("provider qwen" in r for r in got.reasons)


def test_pg2_who_and_what_is_presented_must_hold(setup) -> None:
    o, gw = setup
    # ada is a member, but this is bob's swarm under ada's spec
    assert isinstance(_join(gw, o, _spec(o, operator="ada")), JoinRefused)
    # bob's spec, presented with a swarm certificate of ada's
    assert isinstance(_join(gw, o, _spec(o), swarm_of="ada"), JoinRefused)
    # a card attesting another spec than the one presented
    other = {**_spec(o)["doc"]["body"], "seq": 9}
    assert isinstance(_join(gw, o, _spec(o), card_body=other), JoinRefused)
    # an operator who is no member
    lone = _program(members={"ada": {"operator": "ada", "workstreams": ["api", "ui"]},
                             "carl": {"operator": "carl", "workstreams": []}},
                    workstreams={"api": {"paths": ["s/**"], "gates": ["api"],
                                         "members": ["ada"], "fallback_member": "carl"},
                                 "ui": {"paths": ["w/**"], "gates": ["ui"],
                                        "members": ["ada"], "fallback_member": "carl"}})
    assert isinstance(_join(ProgramGateway(lone, PROGRAM_SK, o.context()), o, _spec(o)),
                      JoinRefused)
    assert isinstance(gw.join({"card": None}, now=NOW), JoinRefused)


def test_pg2_2_the_owner_raising_a_cap_widens_nothing_until_the_member_signs(setup) -> None:
    o, _ = setup
    spec = sw.parse_spec({k: v for k, v in _spec(o)["doc"]["body"].items()
                          if k in sw._SPEC_KEYS}, 1)
    wider = _program(members={**program_body()["members"],
                              "bob": {"operator": "bob", "workstreams": ["ui"],
                                      "caps": {"max_replicas_total": 50}}})
    runs = sw.cap(sw.effective(spec), pg.member_ceiling(wider, wider.members["bob"]))
    assert runs.lanes["ui"].replicas == {"codex": 2}         # what bob signed, no more


def test_pg2_6_a_narrowing_program_version_narrows_a_running_member_at_once(setup) -> None:
    o, _ = setup
    spec = sw.parse_spec({k: v for k, v in _spec(o)["doc"]["body"].items()
                          if k in sw._SPEC_KEYS}, 1)
    narrower = _program(members={**program_body()["members"],
                                 "bob": {"operator": "bob", "workstreams": ["ui"],
                                         "caps": {"max_replicas_total": 1}}})
    runs = sw.cap(sw.effective(spec), pg.member_ceiling(narrower, narrower.members["bob"]))
    assert runs.lanes["ui"].replicas == {"codex": 1} and runs.capped


def test_pg2_leaving_closes_the_member_s_channel(setup) -> None:
    o, gw = setup
    assert isinstance(_join(gw, o, _spec(o)), Admission)
    gw.leave("bob", now=NOW)
    assert gw.gateway.channel("bob-swarm") is None and "bob" not in gw.members


def test_pg2_one_member_cannot_take_another_s_swarm_name(setup) -> None:
    o, gw = setup
    assert isinstance(_join(gw, o, _spec(o)), Admission)
    ada = _spec(o, operator="ada")                       # ada's own, naming bob-swarm
    card = sc.card("bob-swarm", BOB_SWARM_SK, kernel_version="0.13.4",
                   spec_digest=ko.digest(ada["doc"]["body"]), now=NOW - 5)
    got = gw.join({"card": card, "spec": ada,
                   "swarm_chain": o.swarm_chain("ada", BOB_SWARM_PK, "sw-a")}, now=NOW)
    assert isinstance(got, JoinRefused) and "another's" in got.reasons[0]


def test_pg2_a_spec_whose_variants_say_nothing_does_not_fit_a_restricted_ceiling(setup) -> None:
    o, gw = setup
    got = _join(gw, o, _spec(o, variants={}, lanes={"ui": {"replicas": 2}}))
    assert isinstance(got, JoinRefused) and "does not say what runs" in got.reasons[0]


@pytest.mark.parametrize("chain", [["x"], [{"body": 1}]])
def test_pg2_a_malformed_join_is_refused_not_raised(setup, chain) -> None:
    o, gw = setup
    spec = _spec(o)
    assert isinstance(_join(gw, o, {**spec, "chain": chain}), JoinRefused)


def test_pg2_a_member_that_left_is_heard_no_more(setup) -> None:
    o, gw = setup
    _join(gw, o, _spec(o))
    gw.leave("bob", now=NOW)
    assert "bob-swarm" not in gw.gateway._peers


# ── PG8: legs ───────────────────────────────────────────────────────────────

ADA_SWARM_SK, ADA_SWARM_PK = fo.new_key()
HOUR = 3600


def _both(o: TwoOperators, gw: ProgramGateway) -> None:
    assert isinstance(_join(gw, o, _spec(o)), Admission)
    ada = _spec(o, operator="ada", swarm="ada-swarm")
    assert isinstance(_join(gw, o, ada, swarm_of="ada", swarm="ada-swarm",
                            keys=(ADA_SWARM_SK, ADA_SWARM_PK)), Admission)


def _submit(gw: ProgramGateway, sent: list):
    def submit(swarm: str, lane: str, text: str):
        env = gw.gateway.outbound("program", f"peer:{swarm}/{lane}", text,
                                  CausalRoot.constant(), now=NOW)
        assert not isinstance(env, GateDecision), env
        sent.append((swarm, lane, json.loads(text)))
        return env.assignment
    return submit


def test_pg8_a_lid_closed_overnight_moves_nothing_a_lapsed_lease_moves_to_the_fallback(
        setup) -> None:
    o, gw = setup
    _both(o, gw)
    sent: list = []
    leg = gw.assign("ui", now=NOW, submit=_submit(gw, sent))
    assert isinstance(leg, Leg) and leg.member == "bob" and leg.attempt == 1
    assert sent[0][:2] == ("bob-swarm", "work")
    assert sent[0][2]["branch"] == "program/auth-bob/ui"
    assert gw.expire(now=NOW + 6 * HOUR, submit=_submit(gw, sent)) == []
    [moved] = gw.expire(now=NOW + 9 * HOUR, submit=_submit(gw, sent))
    assert (moved.member, moved.attempt) == ("ada", 2)
    assert moved.history == [("bob", 1, "lease_lapsed")]
    assert gw.holder("ui") == "ada"
    # bob's late result for attempt 1 settles nothing
    late = MessageEnvelope(msg_id="late", from_node="bob-swarm", to_node=gw.gateway.swarm,
                           edge_kind=EDGE_PEER, value={"kind": "result", "body": "done"},
                           root=CausalRoot.constant(), assignment=leg.task)
    signer = Ed25519Signer(bytes.fromhex(BOB_SWARM_SK))
    late = MessageEnvelope(**{**late.__dict__, "signature": signer.sign(late.signed_payload()),
                              "algorithm": signer.algorithm})
    got = gw.gateway.accept_reply(late, now=NOW + 9 * HOUR)
    assert isinstance(got, GateDecision) and got.category == "orphan_result"


def test_pg8_a_renewed_lease_holds_and_a_member_leaving_moves_its_work(setup) -> None:
    o, gw = setup
    _both(o, gw)
    sent: list = []
    leg = gw.assign("ui", now=NOW, submit=_submit(gw, sent))
    assert not gw.renew("ui", leg.task.__class__("t_other", 1, 0, "x"), now=NOW + 7 * HOUR)
    assert gw.renew("ui", leg.task, now=NOW + 7 * HOUR)
    assert gw.expire(now=NOW + 9 * HOUR, submit=_submit(gw, sent)) == []
    [moved] = gw.leave("bob", now=NOW + 10 * HOUR, submit=_submit(gw, sent))
    assert moved.member == "ada" and moved.history[-1] == ("bob", 1, "member_left")


def test_pg8_with_no_fallback_admitted_the_work_waits(setup) -> None:
    o, gw = setup
    assert isinstance(_join(gw, o, _spec(o)), Admission)         # ada never joined
    sent: list = []
    gw.assign("ui", now=NOW, submit=_submit(gw, sent))
    [leg] = gw.expire(now=NOW + 9 * HOUR, submit=_submit(gw, sent))
    assert leg.status == "fenced" and gw.holder("ui") is None and len(sent) == 1
    assert isinstance(gw.assign("api", now=NOW, submit=_submit(gw, sent)), JoinRefused)



def test_pg8_waiting_work_moves_once_its_fallback_joins_and_a_left_member_holds_nothing(
        setup) -> None:
    o, gw = setup
    assert isinstance(_join(gw, o, _spec(o)), Admission)
    sent: list = []
    first = gw.assign("ui", now=NOW, submit=_submit(gw, sent))
    gw.expire(now=NOW + 9 * HOUR, submit=_submit(gw, sent))     # waits: no ada yet
    ada = _spec(o, operator="ada", swarm="ada-swarm")
    _join(gw, o, ada, swarm_of="ada", swarm="ada-swarm", keys=(ADA_SWARM_SK, ADA_SWARM_PK))
    [moved] = gw.expire(now=NOW + 10 * HOUR, submit=_submit(gw, sent))
    assert (moved.member, moved.attempt) == ("ada", 2)
    assert first.history == [("bob", 1, "lease_lapsed")]           # its own, unshared
    assert gw.finished("ui", moved.task)
    gw.leave("ada", now=NOW + 11 * HOUR)
    assert gw.holder("ui") is None          # a member who left: its work stays unmerged


def test_pg8_a_restarted_gateway_takes_its_members_and_live_legs_back(setup) -> None:
    o, gw = setup
    _both(o, gw)
    sent: list = []
    leg = gw.assign("ui", now=NOW, submit=_submit(gw, sent))
    state = json.loads(json.dumps(gw.snapshot()))
    again = ProgramGateway(gw.program, PROGRAM_SK, o.context())
    assert again.restore(state, now=NOW + 60) == []
    assert set(again.members) == {"bob", "ada"}
    back = again.legs["ui"]
    assert (back.member, back.attempt, back.task) == ("bob", 1, leg.task)
    # bob's reply for the live attempt is taken by the restarted gateway
    reply = MessageEnvelope(msg_id="r1", from_node="bob-swarm", to_node=again.gateway.swarm,
                            edge_kind=EDGE_PEER, value={"kind": "result", "body": "ok"},
                            root=CausalRoot.constant(), assignment=leg.task)
    signer = Ed25519Signer(bytes.fromhex(BOB_SWARM_SK))
    reply = MessageEnvelope(**{**reply.__dict__, "signature": signer.sign(reply.signed_payload()),
                               "algorithm": signer.algorithm})
    assert not isinstance(again.gateway.accept_reply(reply, now=NOW + 60), GateDecision)


def test_pg8_when_the_fallback_lapses_too_the_work_goes_back_to_its_member(setup) -> None:
    o, gw = setup
    _both(o, gw)
    sent: list = []
    gw.assign("ui", now=NOW, submit=_submit(gw, sent))
    [moved] = gw.expire(now=NOW + 9 * HOUR, submit=_submit(gw, sent))
    assert (moved.member, moved.attempt) == ("ada", 2)
    later = NOW + 9 * HOUR + gw.program.members["ada"].lease_hours * HOUR + 1
    [back] = gw.expire(now=later, submit=_submit(gw, sent))
    assert (back.member, back.attempt) == ("bob", 3)


def test_pg8_a_single_swarm_s_lapsed_leg_goes_back_to_it(setup) -> None:
    o, _ = setup
    body = program_body()
    solo = _program(members={"bob": {**body["members"]["bob"], "workstreams": ["ui"]}},
                    workstreams={"ui": {k: v for k, v in body["workstreams"]["ui"].items()
                                        if k != "fallback_member"}})
    gw = ProgramGateway(solo, PROGRAM_SK, o.context())
    assert isinstance(_join(gw, o, _spec(o)), Admission)
    sent: list = []
    gw.assign("ui", now=NOW, submit=_submit(gw, sent))
    [back] = gw.expire(now=NOW + 9 * HOUR, submit=_submit(gw, sent))
    assert (back.member, back.attempt, back.status) == ("bob", 2, "live")
