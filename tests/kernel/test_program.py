"""Plan PG1, PG3: the program spec, signed by the owner of exactly this program."""
from __future__ import annotations

import pytest

pytest.importorskip("cryptography")

from axor_core.federation import org as fo
from axor_core.kernel import org as ko
from axor_core.kernel import program as pg
from tests.kernel.test_org import DAY, NOW, ORG, Org

ROUTE = {"route_id": "auth", "version": 1, "gates": [
    {"id": "api", "world": [{"kind": "tests_pass", "args": {"path": "tests/api"}}]},
    {"id": "ui", "after": ["api"], "world": [{"kind": "tests_pass", "args": {"path": "tests/ui"}}]},
    {"id": "ship", "after": ["api", "ui"],
     "world": [{"kind": "approved_by", "args": {"who": "ada"}}]}]}


def body(**over) -> dict:
    b = {"kind": "program", "org": ORG, "doc_id": "program/auth", "seq": 1,
         "issued_at": NOW - 60, "not_after": NOW + 30 * DAY, "namespace": "program/auth",
         "scope": {"program": "auth"},
         "program": {"id": "auth", "feature": "SSO login", "repo": "acme/app"},
         "route": ROUTE,
         "ceiling": {"max_replicas_total": 6, "providers": ["anthropic", "openai"],
                     "egress": ["github.com", "pypi.org"], "protected_paths": ["tests/**"]},
         "workstreams": {
             "api": {"paths": ["server/**"], "interfaces": ["server/api.py"], "gates": ["api"],
                     "members": ["ada"], "fallback_member": "bob"},
             "ui": {"paths": ["web/**"], "gates": ["ui"], "members": ["bob"],
                    "fallback_member": "ada"}},
         "members": {
             "ada": {"operator": "ada", "workstreams": ["api"], "gate": True,
                     "caps": {"max_replicas_total": 3, "max_sessions": 2}},
             "bob": {"operator": "bob", "workstreams": ["ui"], "gate": True,
                     "caps": {"max_replicas_total": 3}}}}
    b.update(over)
    return b


def test_pg1_a_program_reads_strictly() -> None:
    got = pg.parse_program(body())
    assert isinstance(got, pg.Program), got
    assert got.integration_branch == "program/auth"
    assert got.members["ada"].operator == "operator/ada"
    assert got.members["bob"].lease_hours == pg.DEFAULT_LEASE_HOURS
    assert got.ceiling.egress == {"github.com", "pypi.org"} and got.ceiling.sandbox
    assert got.workstreams["api"].interfaces == ("server/api.py",)
    assert got.member_of("operator/bob").id == "bob"


@pytest.mark.parametrize("bad", [
    {"admin": True},
    {"namespace": "program/other"},
    {"route": {**ROUTE, "gates": ROUTE["gates"][:2]}},       # no approval last
    {"workstreams": {"api": {"paths": ["x/**"], "gates": ["api"], "members": ["ada"],
                             "fallback_member": "bob"}}},       # ui: bob's, gone
    {"ceiling": {"egress": ["Not A Host!"]}},
    {"ceiling": {"protected_paths": ["../etc"]}},
    {"workstreams": {"api": {"paths": [], "members": ["ada"], "fallback_member": "bob"}}},
    {"workstreams": {"api": {"paths": ["x/**"], "gates": ["nope"], "members": ["ada"],
                             "fallback_member": "bob"}}},
    {"workstreams": {"api": {"paths": ["x/**"], "members": ["eve"],
                             "fallback_member": "bob"}}},
    {"workstreams": {"api": {"paths": ["x/**"], "members": ["ada"],
                             "fallback_member": "eve"}}},
    {"members": {"ada": {"operator": "ada", "workstreams": ["nope"]}}},
    {"members": {"ada": {"operator": "ada"}, "bob": {"operator": "ada"}}},
    {"members": {"ada": {"operator": "ada", "mode": "c"}}},
    {"doc_id": "program/other"},
    {"seq": 0}, {"seq": True},
    {"kind": "spec"},
    {"members": {}}, {"workstreams": []},
    {"program": {"id": "auth", "feature": "", "repo": ""}},
    {"program": {"id": 5, "repo": "acme/app"}},
    {"ceiling": {"usd_per_hour": -1}},
    {"ceiling": {"egress": ["*"]}}, {"ceiling": {"egress": ["evil.com\n"]}},
    *({"ceiling": {"protected_paths": [p]}} for p in
      ("/etc", "x/../y", "./tests/**", "a//b", "tests/", "C:/x", "tests\\x")),
    {"workstreams": {"api": {"paths": ["x/**"], "gates": [], "members": ["ada"],
                             "fallback_member": "bob"}}},
    {"workstreams": {"api": {"paths": ["x/**"], "gates": ["api"], "members": ["ada"],
                             "fallback_member": "ada"}}},       # backs up nothing
    {"members": {"ada": {"operator": "ada", "workstreams": ["ui"]},       # not api
                 "bob": {"operator": "bob", "workstreams": ["ui"]}}},
    {"members": {"ada": {"operator": "ada", "workstreams": ["api"], "lease_hours": 0},
                 "bob": {"operator": "bob", "workstreams": ["ui"]}}},
    None, [], {"route": "x"}, {"members": {"ada": []}},
])
def test_pg1_what_does_not_hold_is_refused(bad) -> None:
    got = pg.parse_program(bad if not isinstance(bad, dict) else body(**bad))
    assert isinstance(got, pg.Refusal), bad


class Programs(Org):
    def __init__(self) -> None:
        super().__init__()
        self.owner_sk, self.owner_pk = fo.new_key()
        self.owner = self.cert("po-1", "ada", self.owner_pk, "program_owner",
                               issuer=("ada", "admin-1"), key=self.admin_sk,
                               constraints={"program": "auth"})


def _authority(o: Programs, statement, chain):
    return ko.chain_valid(o.root(), chain, statement, NOW, None, fo.verify)


def test_pg3_only_this_program_s_owner_sets_it() -> None:
    o = Programs()
    signed = fo.sign(body(), o.owner_sk)
    got = pg.program_from(signed, _authority(o, signed, [o.admin, o.owner]))
    assert isinstance(got, pg.Program), got
    # an operator, however trusted, does not set a program
    by_op = fo.sign(body(), o.op_sk)
    assert isinstance(pg.program_from(by_op, _authority(o, by_op, [o.admin, o.op])),
                      pg.Refusal)
    # the owner of program "auth" does not set program "billing"
    other = body(namespace="program/billing", doc_id="program/billing",
                 program={"id": "billing", "feature": "", "repo": "acme/app"})
    signed = fo.sign(other, o.owner_sk)
    assert isinstance(pg.program_from(signed, _authority(o, signed, [o.admin, o.owner])),
                      pg.Refusal)


def test_pg3_a_program_owner_of_no_particular_program_sets_none() -> None:
    o = Programs()
    loose = o.cert("po-2", "auth", o.owner_pk, "program_owner", issuer=("ada", "admin-1"),
                   key=o.admin_sk)          # no program constraint: its subject is "auth"
    signed = fo.sign({k: v for k, v in body().items() if k != "scope"}, o.owner_sk)
    assert isinstance(pg.program_from(signed, _authority(o, signed, [o.admin, loose])),
                      pg.Refusal)
    assert isinstance(pg.program_from(signed, ko.Refusal("no")), pg.Refusal)
    assert isinstance(pg.program_from(None, _authority(o, signed, [o.admin, loose])),
                      pg.Refusal)


def test_pg1_a_single_swarm_is_a_program_of_one_member_with_no_fallback() -> None:
    one = body(workstreams={
        "api": {"paths": ["server/**"], "gates": ["api"], "members": ["ada"]},
        "ui": {"paths": ["web/**"], "gates": ["ui"], "members": ["ada"]}},
        members={"ada": {"operator": "ada", "workstreams": ["api", "ui"], "gate": True}})
    got = pg.parse_program(one)
    assert isinstance(got, pg.Program), got
    assert got.workstreams["api"].fallback_member == ""


def test_pg1_the_console_s_single_swarm_program_holds_and_a_bad_one_says_why() -> None:
    ws = {"api": ["server/**"], "ui": ["web/**"]}
    assert pg.single_swarm_holds("auth", feature="SSO", repo="acme/app", workstreams=ws) is None
    body = pg.single_swarm("ada", "auth", feature="SSO", repo="acme/app", workstreams=ws)
    assert body["members"] == {"ada": {"operator": "ada", "workstreams": ["api", "ui"]}}
    assert [g["id"] for g in body["route"]["gates"]] == ["api", "ui", "ship"]
    assert "repo" in pg.single_swarm_holds("auth", feature="", repo="nope", workstreams=ws)
    assert pg.single_swarm_holds("auth", feature="", repo="a/b", workstreams={"api": []})
    assert "ship" in pg.single_swarm_holds("auth", feature="", repo="a/b",
                                           workstreams={"ship": ["x/**"]})
    with_egress = pg.single_swarm("ada", "auth", feature="", repo="a/b", workstreams=ws,
                                  egress=["pypi.org"])
    assert pg.parse_program({**body, **with_egress, "kind": "program", "org": "o",
                             "doc_id": "program/auth", "seq": 1, "issued_at": 0,
                             "not_after": 1, "namespace": "program/auth",
                             "scope": {"program": "auth"}}).ceiling.egress == {"pypi.org"}


def test_pg1_a_single_swarm_s_workstreams_may_wait_for_others() -> None:
    ws = {"ui": ["web/**"], "api": ["server/**"]}
    say = {"feature": "SSO", "repo": "a/b", "workstreams": ws}
    assert pg.single_swarm_holds("auth", **say, after={"ui": ["api"]}) is None
    gates = pg.single_swarm("ada", "auth", **say, after={"ui": ["api"]})["route"]["gates"]
    assert [(g["id"], g.get("after")) for g in gates] == [
        ("api", None), ("ui", ["api"]), ("ship", ["ui", "api"])]
    assert "each other" in pg.single_swarm_holds("auth", **say, after={"ui": ["api"], "api": ["ui"]})
    assert "each other" in pg.single_swarm_holds("auth", **say, after={"ui": ["ui"]})
    assert "nope" in pg.single_swarm_holds("auth", **say, after={"ui": ["nope"]})
    assert pg.single_swarm_holds("auth", **say, after={"ui": "api"})


def test_pg1_a_workstream_s_own_checks_and_questions_are_signed_in_its_gate() -> None:
    say = {"feature": "SSO", "repo": "a/b", "workstreams": {"api": ["server/**"]}}
    held = {"checks": {"api": ["python -c 'assert 1'"]},
            "asks": {"api": [{"q": "What is 1-1?", "a": "0"}]}}
    assert pg.single_swarm_holds("auth", **say, **held) is None
    gate = pg.single_swarm("ada", "auth", **say, **held)["route"]["gates"][0]
    assert gate["world"][1]["args"] == {"path": "api", "check": "python -c 'assert 1'"}
    assert gate["context"] == [{"q": "What is 1-1?", "a": "0"}]
    for bad, said in (({"checks": {"api": ["echo 'x"]}}, "not a command"),
                      ({"checks": {"api": "true"}}, "a list"),
                      ({"checks": {"api": ["rm x\r\x1b[2K true"]}}, "one line"),
                      ({"asks": {"api": [{"q": "a\nb", "a": "c"}]}}, "one line"),
                      ({"checks": {"ui": ["true"]}}, "no workstream"),
                      ({"asks": {"api": [{"q": "?"}]}}, "'a'"),
                      ({"asks": {"api": [{"q": "?", "a": " "}]}}, "expected answer"),
                      ({"feature": "x" * 24_001}, "24000")):
        assert said in (pg.single_swarm_holds("auth", **{**say, **bad}) or ""), bad
