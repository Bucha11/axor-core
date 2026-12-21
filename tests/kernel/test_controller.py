"""Plans M2, M3: the controller reconciles the spec in force with what the
hosts report, in events a replay reproduces."""
from __future__ import annotations

from axor_core.kernel import swarm as sw
from axor_core.kernel.controller import Host, Slot, reconcile

SPEC = {"swarm": "bot", "lanes": {"answers": {"replicas": 3}},
        "template": {"id": "worker", "version": "7"}, "pools": ["laptops"],
        "lifetime": {"turns": 100}}
HOSTS = [Host("h1", "laptops", 2), Host("h2", "laptops", 2),
         Host("g1", "laptops", 10, gate=True), Host("x1", "elsewhere", 10)]


def _eff(spec=SPEC, seq=1):
    return sw.effective(sw.parse_spec(spec, seq))


def _kinds(rnd):
    return [(e["kind"], e["slot"], e.get("attempt"), e.get("host")) for e in rnd.events]


def _running(rnd, now=0.0, lease=60.0):
    return [Slot(e["slot"], e["lane"], e["variant"], e["attempt"], e["host"],
                 lease_until=now + lease, heartbeat=now, started=now)
            for e in rnd.events if e["kind"] == "slot_spawn"]


def test_m2_spawns_to_replicas_in_the_pools_never_on_a_gate_host() -> None:
    rnd = reconcile(_eff(), [], HOSTS, now=0.0)
    hosts = [e["host"] for e in rnd.events]
    assert len(rnd.events) == 3 and set(hosts) <= {"h1", "h2"}
    assert rnd.events[0]["labels"]["template"] == "worker@7"


def test_m2_a_signed_spec_version_raising_replicas_spawns_the_slots() -> None:
    running = _running(reconcile(_eff(), [], HOSTS, now=0.0))
    more = {**SPEC, "lanes": {"answers": {"replicas": 4}}}
    rnd = reconcile(_eff(more, 2), running, HOSTS, now=1.0)
    assert [e["kind"] for e in rnd.events] == ["slot_spawn"]


def test_m3_a_lost_host_s_slots_are_fenced_and_respawn_elsewhere_as_attempt_2() -> None:
    running = _running(reconcile(_eff(), [], HOSTS, now=0.0), lease=60.0)
    lost = {s.slot for s in running if s.host == "h1"}
    # h1 is gone: its slots stop heartbeating; past the lease they are fenced
    beats = [Slot(s.slot, s.lane, s.variant, s.attempt, s.host,
                  lease_until=60.0 if s.host == "h1" else 200.0,
                  heartbeat=0.0 if s.host == "h1" else 100.0, started=0.0) for s in running]
    hosts = [h for h in HOSTS if h.host != "h1"]
    rnd = reconcile(_eff(), beats, hosts, now=120.0)
    fenced = {e["slot"] for e in rnd.events if e["kind"] == "slot_fence"}
    again = [e for e in rnd.events if e["kind"] == "slot_spawn"]
    assert fenced == lost
    assert {e["slot"] for e in again} == lost and all(e["attempt"] == 2 for e in again)
    assert all(e["host"] == "h2" for e in again)


def test_m3_a_paused_lane_starts_nothing_and_a_stopped_one_fences_all() -> None:
    running = _running(reconcile(_eff(), [], HOSTS, now=0.0))
    paused = sw.apply_command(_eff(), {"action": "pause", "swarm": "bot", "spec_seq": 1,
                                       "doc_id": "c1", "selector": {"lane": "answers"}})
    assert reconcile(paused, running[:1], HOSTS, now=1.0).events == []
    stopped = sw.apply_command(_eff(), {"action": "stop", "swarm": "bot", "spec_seq": 1,
                                        "doc_id": "c2", "selector": {"lane": "answers"}})
    rnd = reconcile(stopped, running, HOSTS, now=1.0)
    assert [e["kind"] for e in rnd.events] == ["slot_fence"] * 3


def test_m3_a_slot_past_its_lifetime_is_recycled_into_a_fresh_attempt() -> None:
    running = _running(reconcile(_eff(), [], HOSTS, now=0.0), lease=1e9)
    old = Slot(**{**running[0].__dict__, "turns": 100, "heartbeat": 5.0})
    rnd = reconcile(_eff(), [old, *running[1:]], HOSTS, now=10.0)
    assert [(e["kind"], e["attempt"]) for e in rnd.events] == [("slot_recycle", 1),
                                                               ("slot_spawn", 2)]


def test_m3_no_room_is_reported_not_forced() -> None:
    rnd = reconcile(_eff({**SPEC, "lanes": {"answers": {"replicas": 6}}}), [],
                    HOSTS, now=0.0)
    assert len(rnd.events) == 4 and len(rnd.unplaced) == 2


def test_m2_a_replay_reproduces_every_slot_decision() -> None:
    running = _running(reconcile(_eff(), [], HOSTS, now=0.0))
    first = reconcile(_eff(), running[1:], HOSTS, now=5.0)
    again = reconcile(_eff(), list(reversed(running[1:])), list(reversed(HOSTS)), now=5.0)
    assert _kinds(first) == _kinds(again)


def _cmd(action, selector, doc, **extra):
    return {"action": action, "swarm": "bot", "spec_seq": 1, "doc_id": doc,
            "selector": selector, **extra}


def test_m5_a_recycle_takes_the_attempts_started_before_it_once() -> None:
    running = _running(reconcile(_eff(), [], HOSTS, now=10.0), now=10.0, lease=1e9)
    eff = sw.apply_command(_eff(), _cmd("recycle", {"lane": "answers"}, "r1", issued_at=20))
    first = reconcile(eff, running, HOSTS, now=30.0)
    assert [e["kind"] for e in first.events].count("slot_recycle") == 3
    fresh = [Slot(e["slot"], e["lane"], e["variant"], e["attempt"], e["host"],
                  lease_until=1e9, heartbeat=40.0, started=40.0)
             for e in first.events if e["kind"] == "slot_spawn"]
    assert reconcile(eff, fresh, HOSTS, now=50.0).events == []


def test_m5_a_stopped_slot_does_not_escape_to_another_host() -> None:
    running = _running(reconcile(_eff(), [], HOSTS, now=0.0), lease=1e9)
    target = running[0]
    eff = sw.apply_command(_eff(), _cmd("stop", {"slot": target.slot}, "s1"))
    rnd = reconcile(eff, running, HOSTS, now=1.0)
    assert [(e["kind"], e["slot"]) for e in rnd.events] == [("slot_fence", target.slot)]
    # it stopped, so its heartbeat lapses: it is still not respawned
    gone = [Slot(**{**target.__dict__, "heartbeat": 0.0, "lease_until": 0.0}),
            *(Slot(**{**s.__dict__, "heartbeat": 1000.0}) for s in running[1:])]
    later = reconcile(eff, gone, HOSTS, now=1000.0)
    assert not [e for e in later.events if e["kind"] == "slot_spawn"]


def test_m3_slots_of_a_lane_the_spec_no_longer_has_are_fenced() -> None:
    orphan = Slot("gone/default/0", "gone", "default", 1, "h1", lease_until=1e9,
                  heartbeat=0.0)
    rnd = reconcile(_eff(), [orphan], HOSTS, now=1.0)
    assert ("slot_fence", "gone/default/0") in [(e["kind"], e["slot"]) for e in rnd.events]


def test_m3_an_older_attempt_still_reporting_is_fenced_whatever_the_order() -> None:
    a1 = Slot("answers/default/0", "answers", "default", 1, "h1", lease_until=1e9,
              heartbeat=0.0)
    a2 = Slot("answers/default/0", "answers", "default", 2, "h2", lease_until=1e9,
              heartbeat=0.0)
    one = reconcile(_eff(), [a1, a2], HOSTS, now=1.0)
    two = reconcile(_eff(), [a2, a1], HOSTS, now=1.0)
    assert _kinds(one) == _kinds(two)
    assert ("slot_fence", "answers/default/0", 1, None) in _kinds(one)


def test_h1_a_lane_mix_starts_exactly_its_counts_labelled_with_what_runs() -> None:
    mix = {**SPEC, "lanes": {"answers": {"replicas": {"claude": 2, "gpt": 1}}},
           "variants": {"claude": {"runtime": "claude-code", "provider": "anthropic"},
                        "gpt": {"runtime": "codex", "provider": "openai", "model": "gpt-5"}}}
    hosts = [Host("h1", "laptops", 10)]
    rnd = reconcile(_eff(mix), [], hosts, now=0.0)
    labels = [e["labels"] for e in rnd.events]
    assert sorted(lb["variant"] for lb in labels) == ["claude", "claude", "gpt"]
    gpt = next(lb for lb in labels if lb["variant"] == "gpt")
    assert (gpt["runtime"], gpt["provider"], gpt["model"], gpt["account_class"]) == \
        ("codex", "openai", "gpt-5", "subscription")
    assert reconcile(_eff(mix), [], hosts, now=0.0).events == rnd.events    # replay
    eff = sw.apply_command(_eff(mix), _cmd("pause", {"provider": "openai"}, "p1"))
    assert [e["labels"]["variant"] for e in reconcile(eff, [], hosts, now=0.0).events] == \
        ["claude", "claude"]
