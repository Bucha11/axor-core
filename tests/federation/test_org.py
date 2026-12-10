"""Plan O1–O5 (spec v2 Ch.7): the org certifies, sets ceilings and narrows —
it never widens, injects, or reads content by default."""
from __future__ import annotations

from axor_core.federation.org import (
    CERT_TAG,
    COMMAND_TAG,
    REVOCATION_TAG,
    OrgTrust,
    signed_bytes,
)
from axor_core.federation.signing import (
    Ed25519Signer,
    Ed25519Verifier,
    generate_ed25519_keypair,
)
from axor_core.kernel.org import (
    Posture,
    content_refusal,
    intersect,
    org_command_refusal,
    org_peer_level,
    quorum_refusal,
    selector_matches,
    shared_entry_sources,
    tool_refusal,
)

NOW = 1_000_000  # signed documents carry integer epoch seconds


def _keys():
    priv, pub = generate_ed25519_keypair()
    return Ed25519Signer(priv), pub.hex()


ROOT, ROOT_PUB = _keys()
ADMIN_A, ADMIN_A_PUB = _keys()
ADMIN_B, ADMIN_B_PUB = _keys()
SEAT, SEAT_PUB = _keys()


def _trust() -> OrgTrust:
    trust = OrgTrust(Ed25519Verifier(bytes.fromhex(ROOT_PUB)),
                     lambda hexkey: Ed25519Verifier(bytes.fromhex(hexkey)))
    assert trust.take_revocations(_revocations([], NOW - 10))
    return trust


def _cert(pubkey, signer=ROOT, **over):
    cert = {"pubkey": pubkey, "kind": "seat", "operator": "dev@team", "machines": ["lap"],
            "role": "federation", "not_after": NOW + 3600, **over}
    return {"cert": cert, "sig": signer.sign(signed_bytes(CERT_TAG, cert)).hex()}


def _revocations(revoked, issued):
    doc = {"revoked": revoked, "issued": issued}
    return {"list": doc, "sig": ROOT.sign(signed_bytes(REVOCATION_TAG, doc)).hex()}


# ── O1 ────────────────────────────────────────────────────────────────────────

def test_a_certificate_chains_to_the_pinned_root_and_expires() -> None:
    trust = _trust()
    cert, why = trust.certificate(_cert(SEAT_PUB), NOW)
    assert why is None and cert["operator"] == "dev@team"
    assert "not signed by the org root" in trust.certificate(_cert(SEAT_PUB, signer=SEAT), NOW)[1]
    assert "expired" in trust.certificate(_cert(SEAT_PUB, not_after=NOW - 1), NOW)[1]


def test_revocation_and_a_stale_list_fail_closed_for_other_federations() -> None:
    trust = _trust()
    assert trust.take_revocations(_revocations([SEAT_PUB], NOW - 5))
    assert "revoked" in trust.certificate(_cert(SEAT_PUB), NOW)[1]
    assert not trust.take_revocations(_revocations([], NOW - 6))     # older: not taken
    later = NOW + 2 * 86400
    assert "no fresh revocation list" in trust.certificate(
        _cert(ADMIN_A_PUB, not_after=later + 1), later)[1]


# ── O2 ────────────────────────────────────────────────────────────────────────

def test_a_ceiling_only_subtracts_and_widening_is_reported() -> None:
    local = Posture(tools=frozenset({"read", "write", "bash"}), budget_cap_calls=100,
                    remote_spawn_hosts=("gpu-1", "cpu-1"))
    org = Posture(tools=frozenset({"read", "write", "webfetch"}), budget_cap_calls=500,
                  remote_spawn_hosts=("gpu-*",), lease_required=True,
                  revoked=frozenset({"write"}))
    eff, widened = intersect(local, [org])
    assert eff.tools == {"read", "write"} and eff.budget_cap_calls == 100
    assert eff.remote_spawn_hosts == ("gpu-1",) and eff.lease_required
    assert any("webfetch" in w for w in widened) and any("budget" in w for w in widened)
    assert tool_refusal(eff, "bash") and "revoked" in tool_refusal(eff, "write")
    assert tool_refusal(eff, "read") is None
    # a node that places nothing elsewhere is not made to by a ceiling
    eff, widened = intersect(Posture(), [Posture(remote_spawn_hosts=("gpu-*",))])
    assert eff.remote_spawn_hosts == () and widened


def test_selectors() -> None:
    node = {"node_id": "seat-a.impl-1", "kind": "seat", "team": "core", "federation": "fa"}
    assert selector_matches({"all": True}, node)
    assert selector_matches({"team": "core", "node": "seat-a.*"}, node)
    assert not selector_matches({"team": "infra"}, node) and not selector_matches({}, node)


# ── O3 ────────────────────────────────────────────────────────────────────────

def test_the_org_command_set_is_closed_and_narrowing() -> None:
    assert org_command_refusal({"stop": True}) is None
    assert org_command_refusal({"budget_cap": 5, "revoke_capability": "bash"}) is None
    for bad in ({"pending_injection": {"text": "x"}}, {"stop": False}, {"pause": False},
                {"breaker_reset": "t"}, {"spawn": {}}):
        assert "sig_role_insufficient" in org_command_refusal(bad)


def test_a_wide_command_needs_two_admins_and_only_certified_ones_count() -> None:
    trust = _trust()
    payload = {"selector": {"all": True}, "delta": {"stop": True}, "seq": 1}
    message = signed_bytes(COMMAND_TAG, payload)
    certs = [_cert(ADMIN_A_PUB, role="org_admin", operator="alice"),
             _cert(ADMIN_B_PUB, role="org_admin", operator="bob")]
    sigs = [{"pubkey": ADMIN_A_PUB, "sig": ADMIN_A.sign(message).hex()},
            {"pubkey": SEAT_PUB, "sig": SEAT.sign(message).hex()}]          # not an admin
    signers = trust.admin_signers(payload, sigs, certs, NOW)
    assert signers == {"alice"}
    assert "needs 2" in quorum_refusal(signers, federations=3, nodes=40)
    assert quorum_refusal(signers, federations=1, nodes=4) is None
    sigs.append({"pubkey": ADMIN_B_PUB, "sig": ADMIN_B.sign(message).hex()})
    assert quorum_refusal(trust.admin_signers(payload, sigs, certs, NOW), 3, 40) is None
    # a signature over another payload signs nothing
    assert trust.admin_signers({**payload, "seq": 2}, sigs, certs, NOW) == set()


# ── O4, O5 ────────────────────────────────────────────────────────────────────

def test_a_colleague_is_org_peer_never_label_authority() -> None:
    assert org_peer_level(certified=False, attested=True, discount_named=True) == "l0"
    assert org_peer_level(certified=True, attested=False, discount_named=True) == "l1"
    assert org_peer_level(certified=True, attested=True, discount_named=True) == "l2"


def test_a_shared_store_is_not_a_laundering_path() -> None:
    own, _ = shared_entry_sources(origin="fa", reader="fa", labels=["web"])
    assert own == {"web"}
    clean_elsewhere, _ = shared_entry_sources(origin="fb", reader="fa", labels=[])
    assert clean_elsewhere == {"memory"}           # foreign, even if it said clean
    _, discountable = shared_entry_sources(origin="fb", reader="fa", labels=[], critical=True)
    assert discountable is False                    # skills: never a discount


def test_content_is_the_seats_until_policy_and_e2e() -> None:
    assert "seat's" in content_refusal(policy_allows=False, e2e=True)
    assert "end-to-end" in content_refusal(policy_allows=True, e2e=False)
    assert content_refusal(policy_allows=True, e2e=True) is None
