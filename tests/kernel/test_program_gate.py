"""Plan PG4, PG5: the program gate's rules over what it observed."""
from __future__ import annotations

import pytest

from axor_core.kernel import program as pg
from axor_core.kernel import program_gate as gate
from tests.kernel.test_program import body


def _program() -> pg.Program:
    b = body()
    b["workstreams"]["ui"]["interfaces"] = ["web/api_client.ts"]
    got = pg.parse_program(b)
    assert isinstance(got, pg.Program), got
    return got


@pytest.mark.parametrize(("path", "patterns", "hit"), [
    ("server/a.py", ["server/**"], True), ("server/x/y.py", ["server/**"], True),
    ("serverx/a.py", ["server/**"], False), ("a/b/test_x.py", ["**/test_*.py"], True),
    ("test_x.py", ["**/test_*.py"], True), ("a/b.py", ["*.py"], False),
])
def test_globs(path, patterns, hit) -> None:
    assert gate.matches(path, patterns) is hit


def test_pg5_1_editing_another_workstream_s_file_needs_its_review() -> None:
    p = _program()
    assert gate.ownership(p, "ui", ["web/app.tsx"]) == []
    got = gate.ownership(p, "ui", ["web/app.tsx", "server/db.py"])
    assert got == ["server/db.py is api's: it needs a review from api"]
    assert gate.ownership(p, "ui", ["server/db.py"], reviewed_by=["api"]) == []
    assert gate.ownership(p, "ui", ["README.md"]) == ["README.md is in no workstream"]
    assert gate.ownership(p, "ui", ["tests/ui/test_a.py"]) == \
        ["tests/ui/test_a.py is protected by the program"]


def test_pg5_3_a_declared_interface_needs_both_owners() -> None:
    p = _program()
    # api's own interface: api alone is not enough
    assert gate.ownership(p, "api", ["server/api.py"]) == \
        ["server/api.py is api's interface: it needs both owners"]
    assert gate.ownership(p, "api", ["server/api.py"], reviewed_by=["ui"]) == []
    # ui changing api's interface: api's review makes both
    assert gate.ownership(p, "ui", ["server/api.py"], reviewed_by=["api"]) == []
    assert gate.ownership(p, "ui", ["server/api.py"]) == \
        ["server/api.py is api's: it needs a review from api"]


def _of_ada_alone(**over: object) -> pg.Program:
    b = body()
    for w in b["workstreams"].values():
        w["members"] = ["ada"]
        w.pop("fallback_member", None)
    b["members"] = {"ada": {**b["members"]["ada"], "workstreams": sorted(b["workstreams"])}}
    b["workstreams"].update(over)
    p = pg.parse_program(b)
    assert isinstance(p, pg.Program), p
    return p


def test_in_a_program_of_one_member_no_review_opens_a_piece_to_another() -> None:
    p = _of_ada_alone()
    every = list(p.workstreams)             # the one reviewer is of the member that holds them all
    got = gate.ownership(p, "ui", ["web/app.tsx", "server/db.py"], reviewed_by=every)
    assert got == ["server/db.py is api's: no other piece may change it"]
    assert gate.ownership(p, "ui", ["web/app.tsx"], reviewed_by=every) == []
    # its own interface: nobody else is there to ask
    assert gate.ownership(p, "api", ["server/api.py"]) == []


def test_a_review_counts_for_the_piece_another_member_may_hold() -> None:
    b = body()
    b["workstreams"]["db"] = {**b["workstreams"]["api"], "paths": ["db/**"], "interfaces": [],
                              "members": ["ada"], "gates": b["workstreams"]["api"]["gates"]}
    b["workstreams"]["db"].pop("fallback_member", None)
    b["workstreams"]["api"].update(members=["ada"])
    b["workstreams"]["api"].pop("fallback_member", None)
    b["members"]["ada"]["workstreams"] = ["api", "db"]
    p = pg.parse_program(b)
    assert isinstance(p, pg.Program), p
    # ada wrote it and ada's other agent read it: that is no owner of db saying yes
    assert gate.ownership(p, "api", ["db/a.sql"], reviewed_by=["db"]) == \
        ["db/a.sql is db's: no other piece may change it"]
    assert gate.ownership(p, "ui", ["db/a.sql"], reviewed_by=["db"]) == []


def test_pg2_work_from_a_spec_not_admitted_is_refused() -> None:
    assert gate.spec_admitted("sha256:a", ["sha256:a"]) is None
    assert "not admitted" in gate.spec_admitted("sha256:a", ["sha256:a", "sha256:b"])
    assert gate.spec_admitted("sha256:a", []) is not None


def test_pg4_1_a_claimed_gate_with_red_tests_is_a_case_naming_the_member() -> None:
    case = gate.claim_case("bob", "ui", claimed=True, observed=False, sha="abc",
                           why="3 tests fail")
    assert case["peer"] == "bob" and case["gate"] == "ui"
    assert gate.claim_case("bob", "ui", claimed=True, observed=True, sha="abc", why="") is None


def test_pg4_3_the_program_ends_only_on_its_owner_s_approval_of_the_final_diff() -> None:
    from axor_core.federation import org as fo
    from axor_core.kernel import org as ko
    from axor_core.kernel import route as rt
    from tests.kernel.test_org import NOW, ORG
    from tests.kernel.test_program import Programs

    o = Programs()
    signed = fo.sign(body(), o.owner_sk)
    owner = ko.chain_valid(o.root(), [o.admin, o.owner], signed, NOW, None, fo.verify)
    program = pg.program_from(signed, owner)
    pinned = gate.pin(program, owner, "base0")
    assert isinstance(pinned, rt.Pinned) and pinned.run_id == "program/auth"
    assert isinstance(gate.pin(program, ko.Refusal("x"), "base0"), ko.Refusal)

    # the program's gate runner: a service:gate cert under the program owner
    g_sk, g_pk = fo.new_key()
    g_cert = o.cert("pg-gate", "bob-laptop", g_pk, "service", issuer=("ada", "po-1"),
                    key=o.owner_sk, service_kind="gate", constraints={"program": "auth"})
    reached: dict[str, str] = {}
    for gate_id, after in (("api", {}), ("ui", {"api": "sha1"})):
        rec = {"kind": "gate_result", "org": ORG, "doc_id": f"g/{gate_id}", "seq": 1,
               "issued_at": NOW - 10, "not_after": NOW + 3600, "namespace": "program/auth",
               "scope": {"program": "auth"}, "run_id": "program/auth",
               "route_hash": pinned.hash, "gate": gate_id, "base_sha": "base0",
               "head_sha": "sha1", "after": after, "verdict": "pass", "outputs": {}}
        doc = fo.sign(rec, g_sk)
        auth = ko.chain_valid(o.root(), [o.admin, o.owner, g_cert], doc, NOW, None, fo.verify)
        got = rt.accept_result(pinned, reached, rec, auth)
        assert isinstance(got, dict), got
        reached[gate_id] = got[f"{gate_id}.sha"]
    assert isinstance(rt.may_end(pinned, reached, [], "sha1"), ko.Refusal)
    approval = {"kind": "approval", "org": ORG, "doc_id": "approve/auth", "seq": 1,
                "issued_at": NOW - 5, "not_after": NOW + 3600, "namespace": "program/auth",
                "scope": {"program": "auth"}, "decision": "approve", "run_id": "program/auth",
                "route_hash": pinned.hash, "base_sha": "base0", "head_sha": "sha1"}
    doc = fo.sign(approval, o.owner_sk)
    auth = ko.chain_valid(o.root(), [o.admin, o.owner], doc, NOW, None, fo.verify)
    assert rt.may_end(pinned, reached, [(approval, auth)], "sha1") is None


def test_a_newline_in_a_file_name_does_not_slip_past_a_protected_path() -> None:
    assert gate.matches("tests/ui/a\nb.py", ["tests/**"])
    assert gate.ownership(_program(), "ui", ["tests/ui/a\nb.py"])


def test_overlapping_paths_count_every_owner() -> None:
    b = body()
    b["workstreams"]["ui"]["paths"] = ["web/**", "server/shared/**"]
    p = pg.parse_program(b)
    assert gate.ownership(p, "ui", ["server/shared/x.py"]) == []
    assert gate.ownership(p, "api", ["server/shared/x.py"]) == []
