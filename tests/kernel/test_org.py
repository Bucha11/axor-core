"""The org root and its certificates (plan O1): the pure verifier, with real
ed25519 signatures. Test numbers follow the plan's "tests that fail today"."""
from __future__ import annotations

import pytest

pytest.importorskip("cryptography")

from axor_core.federation import org as fo  # noqa: E402
from axor_core.kernel import org as ko  # noqa: E402

NOW = 10_000_000
DAY = 86_400
ORG = "acme"


class Org:
    """A single-owner org: genesis (owner key + offline recovery key), the
    owner's org_admin and operator certs, and an operator freshness cert."""

    def __init__(self, crl_max_age: int = 900) -> None:
        self.root_sk, self.root_pk = fo.new_key()
        self.rec_sk, self.rec_pk = fo.new_key()
        self.genesis = fo.sign(fo.genesis_body(ORG, [self.root_pk], [self.rec_pk],
                                               created=NOW - 10 * DAY,
                                               crl_max_age=crl_max_age), self.root_sk)
        self.pinned = ko.fingerprint(self.genesis)
        self.versions = [self.genesis]
        self.admin_sk, self.admin_pk = fo.new_key()
        # what the admin may delegate: the scoped kinds included
        self.admin = self.cert("admin-1", "ada", self.admin_pk, "org_admin",
                               issuer=("root", "root"), key=self.root_sk,
                               scopes=["declassify", "attest_source"])
        self.op_sk, self.op_pk = fo.new_key()
        self.op = self.cert("op-1", "ada", self.op_pk, "operator",
                            issuer=("ada", "admin-1"), key=self.admin_sk,
                            scopes=["declassify"])
        self.fresh_sk, self.fresh_pk = fo.new_key()
        self.fresh = self.cert("fr-1", "ada-laptop", self.fresh_pk, "service",
                               issuer=("ada", "op-1"), key=self.op_sk, service_kind="freshness")
        # the org's own freshness: the admin's machine, for the org namespace
        self.ofresh_sk, self.ofresh_pk = fo.new_key()
        self.ofresh = self.cert("fr-org", "ada-laptop", self.ofresh_pk, "service",
                                issuer=("ada", "admin-1"), key=self.admin_sk,
                                service_kind="freshness")

    def cert(self, serial, subject, pk, role, *, issuer, key, service_kind=None, scopes=None,
             constraints=None, not_before=NOW - DAY, not_after=NOW + 90 * DAY):
        return fo.sign(fo.cert_body(ORG, serial, subject, pk, role, issuer_id=issuer[0],
                                    issuer_serial=issuer[1], not_before=not_before,
                                    not_after=not_after, service_kind=service_kind,
                                    scopes=scopes, constraints=constraints,
                                    root_version=1 if issuer[1] == "root" else None), key)

    def root(self, now=NOW, first_seen=None):
        return ko.root_state(self.versions, self.pinned, now, fo.verify, first_seen or {})

    def doc(self, kind="coding_policy", seq=1, key=None, **more):
        body = {"kind": kind, "org": ORG, "doc_id": f"{kind}/main", "seq": seq,
                "issued_at": NOW - 60, "not_after": NOW + 30 * DAY,
                "namespace": "operator/ada/policy", **more}
        return fo.sign(body, key or self.op_sk)

    def freshness(self, heads, issued_at=NOW - 30, crl_seq=0, root_version=1,
                  namespace="operator/ada", key=None):
        return fo.sign({"kind": "freshness", "org": ORG, "namespace": namespace,
                        "root_version": root_version, "crl_seq": crl_seq, "heads": heads,
                        "issued_at": issued_at}, key or self.fresh_sk)

    def org_freshness(self, crl_seq=0, issued_at=NOW - 30):
        return fo.sign({"kind": "freshness", "org": ORG, "namespace": "org", "root_version": 1,
                        "crl_seq": crl_seq, "heads": {}, "issued_at": issued_at},
                       self.ofresh_sk)

    def crl(self, entries, seq=1):
        return fo.sign({"kind": "crl", "org": ORG, "seq": seq, "entries": entries},
                       self.root_sk)


def widen(o, root, statement, fresh, chain, crl, now, verify, org=None):
    """may_widen with the org's own freshness (fresh, naming the held CRL)."""
    held = crl["body"]["seq"] if crl is not None else 0
    return ko.may_widen(root, statement, fresh, chain,
                        org if org is not None else o.org_freshness(crl_seq=held),
                        [o.admin, o.ofresh], crl, now, verify)


def _ok(got):
    assert isinstance(got, ko.Authority), got
    return got


def test_an_operator_chain_to_the_pinned_root_signs_a_policy() -> None:
    o = Org()
    got = _ok(ko.chain_valid(o.root(), [o.admin, o.op], o.doc(), NOW, None, fo.verify))
    assert (got.role, got.signer, got.chain) == ("operator", "ada", ("admin-1", "op-1"))


def test_1_an_operator_cannot_issue_an_operator() -> None:
    o = Org()
    sk, pk = fo.new_key()
    minted = o.cert("op-2", "mallory", pk, "operator", issuer=("ada", "op-1"), key=o.op_sk)
    got = ko.chain_valid(o.root(), [o.admin, o.op, minted], o.doc(key=sk), NOW, None, fo.verify)
    assert isinstance(got, ko.Refusal) and "may not issue" in got.reason


def test_2_another_orgs_certificate_or_statement_is_refused() -> None:
    o = Org()
    other = fo.sign({**o.op["body"], "org": "globex"}, o.admin_sk)
    assert isinstance(ko.chain_valid(o.root(), [o.admin, other], o.doc(), NOW, None,
                                     fo.verify), ko.Refusal)
    foreign = fo.sign({**o.doc()["body"], "org": "globex"}, o.op_sk)
    assert isinstance(ko.chain_valid(o.root(), [o.admin, o.op], foreign, NOW, None,
                                     fo.verify), ko.Refusal)


def test_3_a_withheld_revocation_ends_in_refused_widening_and_a_stop_still_applies() -> None:
    o = Org()
    policy = o.doc()
    heads = {"coding_policy/main": [1, ko.digest(policy["body"])]}
    root = o.root()
    stale = o.freshness(heads, issued_at=NOW - 3600)     # the plane withholds new ones
    _ok(ko.chain_valid(root, [o.admin, o.op], policy, NOW, None, fo.verify))
    assert "stale" in widen(o, root, policy, stale, [o.admin, o.op, o.fresh], None, NOW,
                                   fo.verify).reason
    assert widen(o, root, policy, o.freshness(heads), [o.admin, o.op, o.fresh], None,
                        NOW, fo.verify) is None
    stop = o.doc("command", action="stop", not_after=NOW + 300)
    _ok(ko.chain_valid(root, [o.admin, o.op], stop, NOW, None, fo.verify))  # narrowing


def test_4_with_stale_freshness_a_root_signed_admin_cert_does_not_widen() -> None:
    o = Org()
    root = o.root()
    stale = o.org_freshness(issued_at=NOW - 7200)
    got = widen(o, root, o.admin, None, [], None, NOW, fo.verify, org=stale)
    assert got is not None and "stale" in got.reason
    assert widen(o, root, o.admin, None, [], None, NOW, fo.verify) is None


def test_5_an_older_validly_signed_wider_policy_is_not_current() -> None:
    o = Org()
    old, new = o.doc(seq=1, allow=["web"]), o.doc(seq=2)
    fresh = o.freshness({"coding_policy/main": [2, ko.digest(new["body"])]})
    chain = [o.admin, o.op, o.fresh]
    _ok(ko.chain_valid(o.root(), [o.admin, o.op], old, NOW, None, fo.verify))
    assert "heads" in widen(o, o.root(), old, fresh, chain, None, NOW, fo.verify).reason
    assert widen(o, o.root(), new, fresh, chain, None, NOW, fo.verify) is None


def test_6_rotation_recovery_and_conflicts() -> None:
    o = Org()
    g = o.genesis["body"]
    parent = ko.digest(g)
    new_sk, new_pk = fo.new_key()
    v2 = {**g, "version": 2, "parent": parent, "keys": [new_pk], "created": NOW - DAY}
    o.versions.append(fo.sign(v2, o.root_sk))
    assert o.root().version == 2 and o.root().keys == (new_pk,)

    # a root-signed version cannot change the recovery keys
    o2 = Org()
    _, other_rec = fo.new_key()
    bad = {**o2.genesis["body"], "version": 2, "parent": ko.digest(o2.genesis["body"]),
           "recovery": {"keys": [other_rec], "threshold": 1, "notice": 0}}
    o2.versions.append(fo.sign(bad, o2.root_sk))
    assert o2.root().version == 1

    # two root-signed versions with one parent: contested, nothing widens
    o3 = Org()
    p3 = ko.digest(o3.genesis["body"])
    for _ in range(2):
        _, pk = fo.new_key()
        o3.versions.append(fo.sign({**o3.genesis["body"], "version": 2, "parent": p3,
                                    "keys": [pk]}, o3.root_sk))
    assert o3.root().contested
    assert "contested" in widen(o, o3.root(), o3.doc(), None, [], None, NOW,
                                       fo.verify).reason

    # a recovery beats root-signed versions from its parent once its notice passed
    o4 = Org()
    p4 = ko.digest(o4.genesis["body"])
    thief_sk, thief_pk = fo.new_key()
    o4.versions.append(fo.sign({**o4.genesis["body"], "version": 2, "parent": p4,
                                "keys": [thief_pk]}, o4.root_sk))
    _, owner_pk = fo.new_key()
    rec = {**o4.genesis["body"], "version": 2, "parent": p4, "keys": [owner_pk],
           "created": NOW - 80 * 3600}
    o4.versions.append(fo.sign(rec, o4.rec_sk))
    seen = {ko.digest(rec): NOW - 80 * 3600}
    assert o4.root(first_seen=seen).keys == (owner_pk,) and not o4.root(first_seen=seen).contested
    # ...not before its notice
    assert o4.root(now=NOW - 79 * 3600, first_seen=seen).pending == (2,)
    # a veto that came during the notice: both key sets claim authority
    veto = fo.sign({"kind": "root_veto", "org": ORG, "recovery": ko.digest(rec)}, o4.root_sk)
    o4.versions.append(veto)
    assert o4.root(first_seen={**seen, ko.digest(veto["body"]): NOW - 79 * 3600}).contested
    # ...one that came after the recovery took effect changes nothing
    assert not o4.root(first_seen=seen).contested


def test_6b_a_rotation_needs_the_threshold() -> None:
    o = Org()
    k2, p2 = fo.new_key()
    k3, p3 = fo.new_key()
    g = {**o.genesis["body"], "keys": [o.root_pk, p2, p3], "threshold": 2}
    genesis = fo.sign(g, o.root_sk, k2)
    _, new = fo.new_key()
    one = fo.sign({**g, "version": 2, "parent": ko.digest(g), "keys": [new]}, o.root_sk)
    st = ko.root_state([genesis, one], ko.fingerprint(genesis), NOW, fo.verify, {})
    assert st.version == 1
    two = fo.sign({**g, "version": 2, "parent": ko.digest(g), "keys": [new]}, o.root_sk, k3)
    assert ko.root_state([genesis, two], ko.fingerprint(genesis), NOW, fo.verify,
                         {}).version == 2


def test_7_one_pinned_fingerprint_trusts_every_chain_and_another_trusts_none() -> None:
    o = Org()
    assert isinstance(o.root(), ko.RootState)
    other = Org()
    assert isinstance(ko.root_state(o.versions, other.pinned, NOW, fo.verify, {}), ko.Refusal)


def test_8_roles_sign_only_what_they_may() -> None:
    o = Org()
    h_sk, h_pk = fo.new_key()
    host = o.cert("h-1", "box", h_pk, "service", issuer=("ada", "op-1"), key=o.op_sk,
                  service_kind="host")
    cmd = o.doc("command", action="resume", key=h_sk, not_after=NOW + 300)
    assert "may not sign" in ko.chain_valid(o.root(), [o.admin, o.op, host], cmd, NOW, None,
                                            fo.verify).reason
    d_sk, d_pk = fo.new_key()
    ops = o.cert("d-1", "ops", d_pk, "service", issuer=("ada", "op-1"), key=o.op_sk,
                 service_kind="ops_delegate")
    resume = o.doc("command", action="resume", key=d_sk, not_after=NOW + 300)
    assert "narrow" in ko.chain_valid(o.root(), [o.admin, o.op, ops], resume, NOW, None,
                                      fo.verify).reason
    _ok(ko.chain_valid(o.root(), [o.admin, o.op, ops],
                       o.doc("command", action="pause", key=d_sk, not_after=NOW + 300),
                       NOW, None, fo.verify))


def test_9_the_verifier_is_pure() -> None:
    o = Org()
    a = ko.chain_valid(o.root(), [o.admin, o.op], o.doc(), NOW, None, fo.verify)
    b = ko.chain_valid(o.root(), [o.admin, o.op], o.doc(), NOW, None, fo.verify)
    assert a == b


def test_10_revoking_an_operator_drops_everything_under_it() -> None:
    o = Org()
    crl = o.crl([{"serial": "op-1", "reason": "compromised", "since": NOW - 3600}])
    assert ko.crl_valid(crl, None, o.root(), [], NOW, fo.verify)
    for statement, chain in ((o.doc(), [o.admin, o.op]),
                             (o.freshness({}), [o.admin, o.op, o.fresh])):
        got = ko.chain_valid(o.root(), chain, statement, NOW, crl, fo.verify)
        assert isinstance(got, ko.Refusal) and "op-1" in got.reason


def test_11_retired_stands_compromised_voids_after_since() -> None:
    o = Org()
    retired = o.crl([{"serial": "op-1", "reason": "retired"}])
    _ok(ko.chain_valid(o.root(), [o.admin, o.op], o.doc(), NOW, retired, fo.verify))
    # retired signs nothing new that is checked at use
    cmd = o.doc("command", action="stop", not_after=NOW + 300)
    assert "retired" in ko.chain_valid(o.root(), [o.admin, o.op], cmd, NOW, retired,
                                       fo.verify).reason
    before = o.crl([{"serial": "op-1", "reason": "compromised", "since": NOW}])
    _ok(ko.chain_valid(o.root(), [o.admin, o.op], o.doc(), NOW, before, fo.verify))
    after = o.crl([{"serial": "op-1", "reason": "compromised", "since": NOW - 3600}])
    assert isinstance(ko.chain_valid(o.root(), [o.admin, o.op], o.doc(), NOW, after,
                                     fo.verify), ko.Refusal)


def test_expired_and_scoped() -> None:
    o = Org()
    old = o.cert("op-9", "ada", o.op_pk, "operator", issuer=("ada", "admin-1"), key=o.admin_sk,
                 not_before=NOW - 200 * DAY, not_after=NOW - 100 * DAY)
    assert "in date" in ko.chain_valid(o.root(), [o.admin, old], o.doc(), NOW, None,
                                       fo.verify).reason
    _ok(ko.chain_valid(o.root(), [o.admin, o.op], o.doc("declassify"), NOW, None, fo.verify))
    wide = o.cert("fr-2", "x", o.fresh_pk, "service", issuer=("ada", "op-1"), key=o.op_sk,
                  service_kind="freshness", scopes=["declassify", "attest_source", "more"])
    assert "widens" in ko.chain_valid(o.root(), [o.admin, o.op, wide], o.freshness({}), NOW,
                                      None, fo.verify).reason


# ── review of O1 ─────────────────────────────────────────────────────────────

def test_an_operator_cannot_widen_outside_its_own_namespace() -> None:
    o = Org()
    ceiling = o.doc("coding_policy", namespace="org/ceiling")
    assert "namespace" in ko.chain_valid(o.root(), [o.admin, o.op], ceiling, NOW, None,
                                         fo.verify).reason
    # its own freshness cert speaking for org/* or another operator: refused
    for ns in ("org", "operator/bob"):
        f = o.freshness({}, namespace=ns)
        assert "namespace" in ko.chain_valid(o.root(), [o.admin, o.op, o.fresh], f, NOW,
                                             None, fo.verify).reason
    bob = o.doc(namespace="operator/bob/policy")
    assert isinstance(ko.chain_valid(o.root(), [o.admin, o.op], bob, NOW, None, fo.verify),
                      ko.Refusal)


def test_a_withheld_crl_stops_widening() -> None:
    o = Org()
    policy = o.doc()
    heads = {"coding_policy/main": [1, ko.digest(policy["body"])]}
    fresh = o.freshness(heads)
    org5 = o.org_freshness(crl_seq=5)
    chain = [o.admin, o.op, o.fresh]
    for held in (None, o.crl([], seq=4)):
        got = widen(o, o.root(), policy, fresh, chain, held, NOW, fo.verify, org=org5)
        assert got is not None and "not arrived" in got.reason
    assert widen(o, o.root(), policy, fresh, chain, o.crl([], seq=5), NOW, fo.verify,
                 org=org5) is None


def test_a_stolen_operator_key_cannot_vouch_for_its_own_freshness() -> None:
    """The thief mints itself a freshness cert and says crl_seq 0; the org's
    own freshness names the CRL that revokes it, which the plane withholds."""
    o = Org()
    t_sk, t_pk = fo.new_key()
    own = o.cert("fr-t", "thief", t_pk, "service", issuer=("ada", "op-1"), key=o.op_sk,
                 service_kind="freshness")
    policy = o.doc(seq=7)
    mine = o.freshness({"coding_policy/main": [7, ko.digest(policy["body"])]}, key=t_sk)
    got = widen(o, o.root(), policy, mine, [o.admin, o.op, own], None, NOW, fo.verify,
                org=o.org_freshness(crl_seq=3))
    assert got is not None and "not arrived" in got.reason
    # nor can an operator's freshness cert stand in for the org's
    got = widen(o, o.root(), policy, mine, [o.admin, o.op, own], None, NOW, fo.verify,
                org=o.freshness({}, key=t_sk))
    assert got is not None


def test_a_crl_may_make_an_entry_stricter() -> None:
    o = Org()
    root = o.root()
    first = o.crl([{"serial": "op-1", "reason": "retired"}], seq=1)
    worse = o.crl([{"serial": "op-1", "reason": "compromised", "since": NOW - 60}], seq=2)
    assert ko.crl_valid(worse, first, root, [], NOW, fo.verify)
    earlier = o.crl([{"serial": "op-1", "reason": "compromised", "since": NOW - 600}], seq=3)
    assert ko.crl_valid(earlier, worse, root, [], NOW, fo.verify)
    assert not ko.crl_valid(worse, earlier, root, [], NOW, fo.verify)       # later since
    assert not ko.crl_valid(o.crl([{"serial": "op-1", "reason": "retired"}], seq=4), worse,
                            root, [], NOW, fo.verify)                       # softer


def test_a_crl_never_drops_an_entry_nor_goes_back() -> None:
    o = Org()
    first = o.crl([{"serial": "admin-1", "reason": "compromised", "since": NOW - 60}], seq=1)
    root = o.root()
    assert ko.crl_valid(first, None, root, [], NOW, fo.verify)
    # the compromised admin signs an empty CRL: it drops an entry, and the admin is revoked
    empty = fo.sign({"kind": "crl", "org": ORG, "seq": 99, "entries": []}, o.admin_sk)
    assert not ko.crl_valid(empty, first, root, [o.admin], NOW, fo.verify)
    same = fo.sign({"kind": "crl", "org": ORG, "seq": 99,
                    "entries": first["body"]["entries"]}, o.admin_sk)
    assert not ko.crl_valid(same, first, root, [o.admin], NOW, fo.verify)   # revoked signer
    assert not ko.crl_valid(o.crl(first["body"]["entries"], seq=1), first, root, [], NOW,
                            fo.verify)                                      # no higher seq


def test_an_unsigned_veto_is_ignored_and_a_recovery_waits_from_first_seen() -> None:
    o = Org()
    p = ko.digest(o.genesis["body"])
    _, pk = fo.new_key()
    rec = {**o.genesis["body"], "version": 2, "parent": p, "keys": [pk],
           "created": NOW - 100 * 3600}                     # backdated by the kit thief
    o.versions.append(fo.sign(rec, o.rec_sk))
    # first seen an hour ago: still in its notice, whatever it says it was made
    assert o.root(first_seen={ko.digest(rec): NOW - 3600}).pending == (2,)
    assert o.root().pending == (2,)                         # never seen: just now
    o.versions.append({"body": {"kind": "root_veto", "org": ORG, "recovery": ko.digest(rec)},
                       "sigs": []})
    st = o.root(first_seen={ko.digest(rec): NOW - 100 * 3600})
    assert not st.contested and st.keys == (pk,)


def test_orders_and_commands_are_checked_at_use() -> None:
    o = Org()
    s_sk, s_pk = fo.new_key()
    signer = o.cert("s-1", "sig", s_pk, "service", issuer=("ada", "op-1"), key=o.op_sk,
                    service_kind="signer", not_after=NOW + 30 * DAY)
    chain = [o.admin, o.op, signer]
    order = o.doc("merge_order", key=s_sk, issued_at=NOW - 7200, not_after=NOW + 600,
                  namespace="operator/ada/swarm")
    _ok(ko.chain_valid(o.root(), chain, order, NOW, None, fo.verify))
    for entry in ({"serial": "s-1", "reason": "compromised", "since": NOW - 3600},
                  {"serial": "s-1", "reason": "retired"}):
        got = ko.chain_valid(o.root(), chain, order, NOW, o.crl([entry]), fo.verify)
        assert "revoked" in got.reason
    old = o.cert("s-2", "sig", s_pk, "service", issuer=("ada", "op-1"), key=o.op_sk,
                 service_kind="signer", not_before=NOW - 60 * DAY, not_after=NOW - DAY)
    assert "in date" in ko.chain_valid(o.root(), [o.admin, o.op, old], order, NOW, None,
                                       fo.verify).reason


def test_a_rotation_keeps_the_certificates_the_old_version_issued() -> None:
    o = Org()
    g = o.genesis["body"]
    # made the ordinary way (cert_body names root version 1)
    v1_admin = o.cert("admin-1", "ada", o.admin_pk, "org_admin", issuer=("root", "root"),
                      key=o.root_sk, scopes=["declassify"])
    new_sk, new_pk = fo.new_key()
    # the rotation names the certificates it carries over
    o.versions.append(fo.sign({**g, "version": 2, "parent": ko.digest(g), "keys": [new_pk],
                                "created": NOW - 3600,
                                "carried": [ko.digest(v1_admin["body"])]}, o.root_sk))
    assert o.root().version == 2
    op = o.cert("op-1", "ada", o.op_pk, "operator", issuer=("ada", "admin-1"), key=o.admin_sk)
    _ok(ko.chain_valid(o.root(), [v1_admin, op], o.doc(), NOW, None, fo.verify))
    # the old key minting another, backdated: not carried, refused
    sk, pk = fo.new_key()
    minted = fo.sign({**v1_admin["body"], "serial": "admin-9",
                      "subject": {"id": "mallory", "pubkey": pk},
                      "not_before": NOW - 100 * DAY}, o.root_sk)
    op9 = o.cert("op-9", "mallory", o.op_pk, "operator", issuer=("mallory", "admin-9"), key=sk)
    assert isinstance(ko.chain_valid(o.root(), [minted, op9], o.doc(), NOW, None, fo.verify),
                      ko.Refusal)


def test_required_fields_and_constraints() -> None:
    o = Org()
    bare = fo.sign({"kind": "command", "org": ORG, "action": "resume"}, o.op_sk)
    assert isinstance(ko.chain_valid(o.root(), [o.admin, o.op], bare, NOW, None, fo.verify),
                      ko.Refusal)
    future = o.doc("command", action="stop", issued_at=NOW + 3600, not_after=NOW + 7200)
    assert "future" in ko.chain_valid(o.root(), [o.admin, o.op], future, NOW, None,
                                      fo.verify).reason
    s_sk, s_pk = fo.new_key()
    signer = o.cert("s-1", "sig", s_pk, "service", issuer=("ada", "op-1"), key=o.op_sk,
                    service_kind="signer", constraints={"swarm": "ada-swarm"})
    chain = [o.admin, o.op, signer]
    loose = o.doc("merge_order", key=s_sk, namespace="operator/ada/swarm",
                  not_after=NOW + 600)
    assert "constraints" in ko.chain_valid(o.root(), chain, loose, NOW, None, fo.verify).reason
    _ok(ko.chain_valid(o.root(), chain,
                       o.doc("merge_order", key=s_sk, namespace="operator/ada/swarm",
                             not_after=NOW + 600, scope={"swarm": "ada-swarm"}),
                       NOW, None, fo.verify))


def test_a_root_issued_certificate_must_name_its_root_version() -> None:
    o = Org()
    body = {**o.admin["body"], "issuer": {"id": "root", "serial": "root"}}
    bare = fo.sign(body, o.root_sk)
    assert "signed by its issuer" in ko.chain_valid(o.root(), [bare, o.op], o.doc(), NOW, None,
                                                    fo.verify).reason
    with pytest.raises(ValueError):
        fo.cert_body(ORG, "a", "ada", o.admin_pk, "org_admin", issuer_id="root",
                     issuer_serial="root", not_before=0, not_after=1)


def test_cert_valid_checks_a_chain_at_use() -> None:
    o = Org()
    got = _ok(ko.cert_valid(o.root(), [o.admin, o.op], NOW, None, fo.verify))
    assert (got.role, got.serial, got.namespace) == ("operator", "op-1", "operator/ada")
    retired = o.crl([{"serial": "op-1", "reason": "retired"}])
    assert "revoked" in ko.cert_valid(o.root(), [o.admin, o.op], NOW, retired, fo.verify).reason
    assert isinstance(ko.cert_valid(o.root(), [o.admin, o.op], NOW + 365 * DAY, None,
                                    fo.verify), ko.Refusal)


def test_revocation_fresh_is_the_orgs_word() -> None:
    o = Org()
    chain = [o.admin, o.ofresh]
    assert ko.revocation_fresh(o.root(), o.org_freshness(), chain, None, NOW, fo.verify) is None
    assert "stale" in ko.revocation_fresh(o.root(), o.org_freshness(issued_at=NOW - 7200),
                                          chain, None, NOW, fo.verify).reason
    assert "not arrived" in ko.revocation_fresh(o.root(), o.org_freshness(crl_seq=2), chain,
                                                o.crl([], seq=1), NOW, fo.verify).reason
    # an operator's freshness is not the org's
    assert ko.revocation_fresh(o.root(), o.freshness({}), [o.admin, o.op, o.fresh], None, NOW,
                               fo.verify) is not None


def test_the_org_brake_narrows_and_never_resumes() -> None:
    o = Org()
    brake = o.doc("command", action="pause", key=o.admin_sk, namespace="org/brake",
                  not_after=NOW + 300)
    _ok(ko.chain_valid(o.root(), [o.admin], brake, NOW, None, fo.verify))
    resume = o.doc("command", action="resume", key=o.admin_sk, namespace="org/brake",
                   not_after=NOW + 300)
    assert "narrow" in ko.chain_valid(o.root(), [o.admin], resume, NOW, None, fo.verify).reason
    # an operator resumes its own
    _ok(ko.chain_valid(o.root(), [o.admin, o.op],
                       o.doc("command", action="resume", not_after=NOW + 300), NOW, None,
                       fo.verify))


def test_a_narrowing_command_replayed_holds_as_signed() -> None:
    o = Org()
    stop = o.doc("command", action="stop", issued_at=NOW - 7200, not_after=NOW - 6900)
    assert "expired" in ko.chain_valid(o.root(), [o.admin, o.op], stop, NOW, None,
                                       fo.verify).reason
    _ok(ko.chain_valid(o.root(), [o.admin, o.op], stop, NOW, None, fo.verify, as_signed=True))
    retired = o.crl([{"serial": "op-1", "reason": "retired"}])
    _ok(ko.chain_valid(o.root(), [o.admin, o.op], stop, NOW, retired, fo.verify,
                       as_signed=True))
    stolen = o.crl([{"serial": "op-1", "reason": "compromised", "since": NOW - 8000}])
    assert isinstance(ko.chain_valid(o.root(), [o.admin, o.op], stop, NOW, stolen, fo.verify,
                                     as_signed=True), ko.Refusal)


def test_an_operator_name_is_one_name_not_a_path_into_anothers_namespace() -> None:
    o = Org()
    sk, pk = fo.new_key()
    nested = o.cert("op-x", "ada/evil", pk, "operator", issuer=("ada", "admin-1"),
                    key=o.admin_sk)
    got = ko.chain_valid(o.root(), [o.admin, nested], o.doc(key=sk), NOW, None, fo.verify)
    assert isinstance(got, ko.Refusal) and "one name" in got.reason
