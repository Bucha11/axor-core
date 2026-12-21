"""Plan F1: a swarm's federation identity and card, checked against the key
the receiving swarm's own spec declares."""
from __future__ import annotations

import time

import pytest

from axor_core.federation import ladder as ld
from axor_core.federation import org as fo
from axor_core.federation import swarm_card as sc
from axor_core.kernel import swarm as sw

SK, PUB = fo.new_key()
OTHER, _ = fo.new_key()
SPEC = {"swarm": "ours", "lanes": {"intake": {"replicas": 1}, "work": {"replicas": 2}},
        "template": {"id": "worker", "version": "1"}, "pools": ["laptops"]}


def _peers(**over) -> dict:
    peer = {"level": "L2", "public_key": PUB, "governance_attested": True,
            "discount_classes": ["default"], "send_lanes": ["work"],
            "receive_lanes": ["intake"], **over}
    spec = sw.parse_spec({**SPEC, "peers": {"theirs": peer}}, 1)
    assert isinstance(spec, sw.SwarmSpec), spec
    return spec.peers


def _card(sk: str = SK, **kw) -> dict:
    return sc.card("theirs", sk, kernel_version="0.13.4", spec_digest="sha256:aaa",
                   now=int(time.time()) - 5, entry_points={"intake": {"type": "string"}}, **kw)


def test_f1_peers_in_the_spec_read_strictly() -> None:
    assert _peers()["theirs"]["receive_lanes"] == ["intake"]
    for bad in ({"level": "L3"}, {"public_key": "zz"}, {"send_lanes": ["nope"]},
                {"level": "L1", "public_key": ""}, {"admin": True}):
        got = sw.parse_spec({**SPEC, "peers": {"theirs": {
            "level": "L2", "public_key": PUB, **bad}}}, 1)
        assert isinstance(got, sw.Refusal), bad


def test_f1_a_valid_card_gets_the_declared_level_with_attested_standing() -> None:
    grant = sc.channel(_card(), "theirs", _peers(), now=time.time())
    assert grant.level == ld.L2 and grant.governance_attested
    assert grant.config_hash == "sha256:aaa"


def test_f1_a_card_signed_by_another_key_is_l0_with_evidence() -> None:
    # the card names its own key, but only the key our spec declares counts
    grant = sc.channel(_card(OTHER), "theirs", _peers(), now=time.time())
    assert grant.level == ld.L0 and not grant.governance_attested
    assert "card_not_signed_by_declared_key" in grant.evidence


def test_f1_a_changed_spec_hash_loses_attested_standing_until_re_established() -> None:
    grant = sc.channel(_card(), "theirs", _peers(), now=time.time())
    now = time.time()
    assert grant.attested_at(now, config_hash="sha256:aaa")
    assert not grant.attested_at(now, config_hash="sha256:bbb")


@pytest.mark.parametrize("case", ["undeclared", "expired", "tampered"])
def test_f1_no_standing_without_a_declared_peer_and_a_current_card(case) -> None:
    card, peers = _card(), _peers()
    if case == "undeclared":
        peers = {}
    elif case == "expired":
        card = _card(ttl=1)
    else:
        card = {**card, "body": {**card["body"], "endpoint": "https://elsewhere"}}
    grant = sc.channel(card, "theirs", peers, now=time.time() + (10 if case == "expired" else 0))
    assert grant.level == ld.L0 and not grant.governance_attested


@pytest.mark.parametrize("bad", [None, {"body": [1], "sigs": []}, {"body": {}, "sigs": 5},
                                 {"body": "x", "sigs": []}])
def test_f1_a_malformed_card_is_l0_never_an_exception(bad) -> None:
    grant = sc.channel(bad, "theirs", _peers(), now=time.time())
    assert grant.level == ld.L0 and "card_failed_l0" in grant.evidence
