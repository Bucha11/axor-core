"""Plan PG2: a member's swarm joins a program only within its ceiling."""
from __future__ import annotations

import pytest

pytest.importorskip("cryptography")

from axor_core.federation import ladder as ld
from axor_core.federation import org as fo
from axor_core.federation import swarm_card as sc
from axor_core.federation.program_gateway import Admission, JoinRefused, ProgramGateway
from axor_core.kernel import org as ko
from axor_core.kernel import program as pg
from axor_core.kernel import swarm as sw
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


def _spec(o: TwoOperators, *, operator: str = "bob", seq: int = 1, **over) -> dict:
    body = {"kind": "spec", "org": ORG, "swarm": "bob-swarm", "doc_id": "spec/bob-swarm",
            "seq": seq, "issued_at": NOW - 60, "not_after": NOW + 30 * DAY,
            "namespace": f"operator/{operator}/swarm/bob-swarm", "lanes": LANES,
            "variants": VARIANTS, "template": {"id": "worker", "version": "1"},
            "pools": ["laptop"], "egress": ["pypi.org"], **over}
    key, cert = (o.bob_sk, o.bob) if operator == "bob" else (o.op_sk, o.op)
    return {"doc": fo.sign(body, key), "chain": [o.admin, cert]}


def _join(gw: ProgramGateway, o: TwoOperators, spec: dict, *, swarm_of: str = "bob",
          card_body: dict | None = None):
    card = sc.card("bob-swarm", BOB_SWARM_SK, kernel_version="0.13.4",
                   spec_digest=ko.digest(card_body or spec["doc"]["body"]), now=NOW - 5)
    return gw.join({"card": card, "spec": spec,
                    "swarm_chain": o.swarm_chain(swarm_of, BOB_SWARM_PK, "sw-b")}, now=NOW)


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
    gw.leave("bob")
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
    gw.leave("bob")
    assert "bob-swarm" not in gw.gateway._peers
