"""Plan PG12: what stays out of a program."""
from __future__ import annotations

import copy
import dataclasses

import pytest

from axor_core.kernel import program as pg
from axor_core.kernel import program_control as pc
from axor_core.kernel import swarm as sw
from tests.kernel.test_program import body

SPEC = {"swarm": "bob-swarm", "lanes": {"ui": {"replicas": {"codex": 2}}},
        "variants": {"codex": {"runtime": "codex", "provider": "openai"}},
        "template": {"id": "w", "version": "1"}, "pools": ["laptop"],
        "budgets": {"usd_total": 50, "usd_per_hour": 5}}


def _program(**caps) -> pg.Program:
    b = body()
    b["members"]["bob"]["caps"] = caps
    got = pg.parse_program(b)
    assert isinstance(got, pg.Program), got
    return got


@pytest.mark.parametrize("key", ["transfer", "budget_from", "pay", "credentials", "workspace"])
def test_pg12_no_budget_moves_and_no_reach_into_members_is_expressible(key) -> None:
    b = body()
    b["members"]["bob"][key] = "ada"
    assert isinstance(pg.parse_program(b), pg.Refusal)
    b = copy.deepcopy(body())
    b["members"]["bob"]["caps"] = {key: 1}
    assert isinstance(pg.parse_program(b), pg.Refusal)


def test_pg12_a_wider_program_version_widens_no_member() -> None:
    spec = sw.parse_spec(SPEC, 1)
    assert isinstance(spec, sw.SwarmSpec), spec
    narrow, wide = _program(max_replicas_total=1), _program(max_replicas_total=50)
    member = narrow.members["bob"]
    held = sw.cap(sw.effective(spec), pg.member_ceiling(narrow, member))
    assert held.lanes["ui"].replicas == {"codex": 1}
    # the owner widens the program: the member still runs what it signed, no more
    after = sw.cap(sw.effective(spec), pg.member_ceiling(wide, wide.members["bob"]))
    assert after.lanes["ui"].replicas == {"codex": 2}            # its own spec, not 50
    assert after.usd_per_hour <= spec.usd_per_hour


def test_pg12_a_member_s_cap_holds_whatever_the_program_ceiling_says() -> None:
    p = _program(max_replicas_total=1, usd_per_hour=1)
    wide = dataclasses.replace(p.ceiling, swarm=dataclasses.replace(
        p.ceiling.swarm, max_replicas_total=None, usd_per_hour=None))
    c = pg.member_ceiling(dataclasses.replace(p, ceiling=wide), p.members["bob"])
    assert (c.max_replicas_total, c.usd_per_hour) == (1, 1)


def test_pg12_the_owner_s_command_never_reaches_a_member_s_own_work() -> None:
    p = _program()
    cmd = {"selector": {"member": "bob"}}
    assert not pc.selects(p, cmd, {"member": "bob", "lane": "ui"})
    assert not pc.selects(p, cmd, {"program": "other", "member": "bob"})
    assert pc.selects(p, cmd, {"program": "auth", "member": "bob"})
