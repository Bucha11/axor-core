"""Plan PG6, PG7: reviews across members, the owner's commands, breakers."""
from __future__ import annotations

import dataclasses

from axor_core.federation import org as fo
from axor_core.kernel import org as ko
from axor_core.kernel import program as pg
from axor_core.kernel import program_control as pc
from tests.kernel.test_org import NOW, ORG
from tests.kernel.test_program import Programs, body


def _program(**ceiling) -> pg.Program:
    p = pg.parse_program(body())
    assert isinstance(p, pg.Program), p
    return dataclasses.replace(p, ceiling=dataclasses.replace(p.ceiling, **ceiling))


CODEX_BOB = pc.Slot("bob", "ui-0", "codex")
LIVE = [CODEX_BOB, pc.Slot("bob", "ui-1", "codex"), pc.Slot("carol", "c-0", "codex"),
        pc.Slot("ada", "a-0", "claude-code")]


def test_pg6_a_codex_member_s_pr_is_reviewed_by_a_non_codex_slot_while_one_is_live() -> None:
    p = _program(cross_family_review=True)
    for pr in ("pr-1", "pr-2", "pr-3"):
        assert pc.pick_reviewer(p, CODEX_BOB, LIVE, pr) == LIVE[3]
    # without the rule: another member first, by hash
    got = pc.pick_reviewer(_program(), CODEX_BOB, LIVE, "pr-1")
    assert got is not None and got.member != "bob"
    # nobody else live: no reviewer, not the author's own member
    assert pc.pick_reviewer(_program(), CODEX_BOB, LIVE[:2], "pr-1") is None
    assert pc.pick_reviewer(_program(cross_member_review=False), CODEX_BOB, LIVE[:2],
                            "pr-1") == LIVE[1]



def test_pg6_a_program_of_one_member_is_reviewed_by_another_slot_of_its_own() -> None:
    p = _program()
    one = dataclasses.replace(p, members={"bob": p.members["bob"]})
    build = pc.Slot("bob", "s:build", "codex")
    review = pc.Slot("bob", "s:review", "claude-code")
    mixed = pc.Slot("bob", "s:misc", "")
    assert pc.pick_reviewer(one, build, [build, review], "h") == review
    assert pc.pick_reviewer(one, build, [build], "h") == build     # one lane: another run
    family = dataclasses.replace(one, ceiling=dataclasses.replace(
        one.ceiling, cross_family_review=True))
    assert pc.pick_reviewer(family, build, [build, mixed], "h") is None

def test_pg6_a_review_counts_only_from_a_member_swarm_of_the_program() -> None:
    p = _program(cross_family_review=True)
    swarms = {"bob-swarm": "bob", "ada-swarm": "ada"}
    fam = {"claude": "claude-code"}
    assert pc.review_counts(p, CODEX_BOB, "ada-swarm", {"variant": "claude", "slot": "a-0"},
                            swarms, fam) is None
    assert pc.review_counts(p, CODEX_BOB, "ada-swarm", {"slot": "a-0"}, swarms, fam)
    assert "no member's" in pc.review_counts(p, CODEX_BOB, "eve-swarm", {}, swarms, fam)
    assert pc.review_counts(p, CODEX_BOB, "bob-swarm", {"slot": "ui-1",
                                                        "runtime": "codex"}, swarms, fam)


def _command(o: Programs, **over) -> tuple[dict, object]:
    s = {"kind": "command", "org": ORG, "doc_id": "cmd/1", "seq": 1, "issued_at": NOW - 5,
         "not_after": NOW + 3600, "namespace": "program/auth", "scope": {"program": "auth"},
         "program": "auth", "action": "throttle", "selector": {"member": "alice"},
         "params": {"open_prs": 1}, **over}
    return s, fo.sign(s, o.owner_sk)


def test_pg7_1_the_owner_s_throttle_member_alice_holds_alice_s_program_lanes_only() -> None:
    o, p = Programs(), _program()
    statement, doc = _command(o)
    auth = ko.chain_valid(o.root(), [o.admin, o.owner], doc, NOW, None, fo.verify)
    cmd = pc.owner_command(p, statement, auth)
    assert not isinstance(cmd, ko.Refusal), cmd
    assert pc.selects(p, cmd, {"program": "auth", "member": "alice", "lane": "ui"})
    assert not pc.selects(p, cmd, {"program": "auth", "member": "bob", "lane": "ui"})
    assert not pc.selects(p, cmd, {"member": "alice", "lane": "ui"})   # her own work


def test_pg7_3_an_owner_command_without_the_program_owner_s_cert_is_refused() -> None:
    o, p = Programs(), _program()
    statement, _ = _command(o)
    doc = fo.sign(statement, o.op_sk)
    auth = ko.chain_valid(o.root(), [o.admin, o.op], doc, NOW, None, fo.verify)
    assert isinstance(pc.owner_command(p, statement, auth), ko.Refusal)
    s2, doc2 = _command(o, action="resume")
    auth2 = ko.chain_valid(o.root(), [o.admin, o.owner], doc2, NOW, None, fo.verify)
    assert isinstance(pc.owner_command(p, s2, auth2), ko.Refusal)


def test_pg7_2_seventy_percent_refusals_in_an_hour_quarantines_with_two_inbox_entries() -> None:
    o, p = Programs(), _program()
    b = pc.MemberBreaker("bob")
    entries = None
    for i, kind in enumerate(["gate_pass"] * 3 + ["gate_refused"] * 7):
        entries = b.record(NOW + i, kind) or entries
    assert b.tripped and pc.quarantined([b]) == {"bob"}
    assert sorted(e["to"] for e in entries) == ["bob", "owner"]
    lift = {"kind": "lift", "org": ORG, "doc_id": "lift/1", "seq": 1,
            "issued_at": NOW - 5, "not_after": NOW + 60, "namespace": "program/auth",
            "scope": {"program": "auth"}, "member": "bob", "at": b.tripped_at}
    assert isinstance(b.lift(p, lift, ko.Refusal("x")), ko.Refusal) and b.tripped
    doc = fo.sign(lift, o.owner_sk)
    auth = ko.chain_valid(o.root(), [o.admin, o.owner], doc, NOW, None, fo.verify)
    assert b.lift(p, doc["body"], auth) is None and not b.tripped
    for i in range(10):                                   # trips again: the old lift is spent
        b.record(NOW + 20 + i, "gate_refused")
    assert b.tripped and isinstance(b.lift(p, doc["body"], auth), ko.Refusal)


def test_pg7_an_old_refusal_falls_out_of_the_hour() -> None:
    b = pc.MemberBreaker("bob")
    for i in range(3):
        b.record(NOW + i, "gate_refused")
    assert b.record(NOW + 2 * 3600, "gate_pass") is None and not b.tripped
