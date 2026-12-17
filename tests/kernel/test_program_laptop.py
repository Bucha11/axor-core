"""Plan PG0: the laptop profile."""
from __future__ import annotations

from axor_core.federation import org as fo
from axor_core.kernel import org as ko
from axor_core.kernel import program as pg
from axor_core.kernel import program_laptop as pl
from tests.kernel.test_org import NOW, Org
from tests.kernel.test_program import body

HOUR = 3600


def test_pg0_1_a_lid_closed_for_the_night_is_asleep_not_failed() -> None:
    lease = NOW + 8 * HOUR
    assert pl.member_state(NOW - 10, lease, NOW) == pl.WORKING
    assert pl.member_state(NOW, lease, NOW + 6 * HOUR) == pl.ASLEEP
    assert pl.member_state(NOW, lease, NOW + 9 * HOUR) == pl.GONE


def test_pg0_2_bob_s_head_is_gated_on_another_member_s_awake_laptop() -> None:
    gates = ["bob", "carol", "ada", "dave"]
    awake = {"bob": True, "carol": True, "ada": False, "dave": False}
    assert pl.gate_laptop("bob", gates, awake, "sha1") == "carol"
    awake.update(carol=False, dave=True)                 # carol and the owner asleep
    assert pl.gate_laptop("bob", gates, awake, "sha1") == "dave"
    assert pl.gate_laptop("bob", gates, {"bob": True}, "sha1") is None   # never his own


def test_pg0_5_a_laptop_without_a_runtime_sandbox_gets_no_unattended_slots() -> None:
    b = body()
    b["members"]["bob"]["caps"] = {"max_sessions": 3}
    p = pg.parse_program(b)
    assert isinstance(p, pg.Program), p
    assert pl.unattended_slots(p, "bob", {"sandbox": True}) == 3
    assert pl.unattended_slots(p, "bob", {}) == 0
    assert pl.unattended_slots(p, "eve", {"sandbox": True}) == 0


def test_pg0_6_alice_s_seat_never_runs_bob_s_agents() -> None:
    o = Org()
    h_sk, h_pk = fo.new_key()
    host = o.cert("h-1", "ada-laptop", h_pk, "service", issuer=("ada", "op-1"), key=o.op_sk,
                  service_kind="host")
    fact = o.doc("host_fact", key=h_sk, namespace="operator/ada/hosts", not_after=NOW + 300)
    auth = ko.chain_valid(o.root(), [o.admin, o.op, host], fact, NOW, None, fo.verify)
    assert isinstance(auth, ko.Authority), auth
    assert pl.seat_holds(auth, "ada") is None
    assert pl.seat_holds(auth, "operator/ada") is None
    assert "not bob's" in pl.seat_holds(auth, "bob").reason


def test_pg0_capacity_is_seats_and_windows() -> None:
    assert pl.capacity("Alice", 2, 0.4) == "Alice: 2 sessions, ~40% of the 5-hour window left"
