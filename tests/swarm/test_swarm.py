"""Plan phase 7 (M1–M13): spawn by code, control by selector."""
from __future__ import annotations

import pytest

from axor_core.federation.signing import (
    Ed25519Signer,
    Ed25519Verifier,
    generate_ed25519_keypair,
)
from axor_core.federation.swarm import (
    GATE_TAG,
    SPEC_TAG,
    SWARM_COMMAND_TAG,
    SwarmSigner,
    SwarmTrust,
    addressed,
    sign,
)
from axor_core.kernel.swarm import (
    NOT_BEATING,
    Overrides,
    SpecError,
    apply_command,
    breaker_trips,
    cohort_compare,
    cohort_of,
    deck_divergence,
    gate_refusal,
    gate_tally,
    lane_aggregate,
    parse_spec,
    probe_sample,
)
from axor_core.swarm.controller import SwarmController, replay
from axor_core.swarm.merge import MergeQueue


def _keys():
    priv, pub = generate_ed25519_keypair()
    return Ed25519Signer(priv), pub.hex()


OP, OP_PUB = _keys()
GATE, GATE_PUB = _keys()
AGENT_HOST, AGENT_HOST_PUB = _keys()
FED, FED_PUB = _keys()
TRUST = SwarmTrust(operators={OP_PUB: Ed25519Verifier(bytes.fromhex(OP_PUB))},
                   verifier_for=lambda k: Ed25519Verifier(bytes.fromhex(k)))


def _doc(version: int = 1, **over) -> dict:
    doc = {
        "swarm": "bot", "version": version,
        "template": {"name": "coder", "version": "v1"},
        "lanes": [{"name": "answers", "replicas": 4, "open_prs": 8},
                  {"name": "safety", "replicas": 2, "open_prs": 4}],
        "pools": [{"name": "a", "hosts": ["h1", "h2"], "slots_per_host": 6},
                  {"name": "b", "hosts": ["h3"], "slots_per_host": 12}],
        "gate_pool": ["gate1"],
        "usd_total": 100_000, "usd_per_hour": 5_000,
        "lease_ttl": 60, "offline_grace": 600, "gate_key": GATE_PUB,
        "breakers": {"gate_refusal_pct": 70},
    }
    doc.update(over)
    return doc


def _spec(version: int = 1, **over) -> dict:
    return sign(OP, SPEC_TAG, _doc(version, **over), OP_PUB)


def _cmd(**cmd) -> dict:
    return sign(OP, SWARM_COMMAND_TAG, cmd, OP_PUB)


def _beats(ctl: SwarmController, **extra) -> dict:
    return {s.key: {"agent": s.agent, **extra} for s in ctl.slots if s.live}


# ── M1/M2 ─────────────────────────────────────────────────────────────────────

def test_a_template_that_lets_agents_spawn_is_not_a_swarm_spec() -> None:
    with pytest.raises(SpecError):
        parse_spec(_doc(template={"name": "coder", "version": "v1", "allow_spawn": True}))
    with pytest.raises(SpecError):
        parse_spec(_doc(pools=[{"name": "a", "hosts": ["gate1"], "slots_per_host": 2}]))


def test_an_agent_asking_for_50_agents_spawns_none_and_files_a_proposal() -> None:
    ctl = SwarmController(TRUST, _spec())
    ctl.tick(0)
    before = len([s for s in ctl.slots if s.live])
    why = ctl.agent_spawn(ctl.labels("answers", 0), 50)
    assert "cannot spawn" in why
    ctl.tick(1, _beats(ctl))
    assert len([s for s in ctl.slots if s.live]) == before == 6
    [p] = ctl.inbox
    assert p["kind"] == "spec_proposal" and p["applied"] is False
    assert p["diff"] == {"lanes": {"answers": {"replicas": 54}}}
    assert p["proposer"]["slot"] == "answers/0"


def test_a_command_cannot_raise_replicas_but_a_signed_spec_version_can() -> None:
    ctl = SwarmController(TRUST, _spec())
    ctl.tick(0)
    assert "rejected_widening" in ctl.command(
        _cmd(command="scale_down", selector={"lane": "answers"}, replicas=10))
    assert ctl.command(_cmd(command="throttle", selector={"lane": "answers"}, open_prs=20))
    # a spec signed by someone else does nothing
    forged = sign(AGENT_HOST, SPEC_TAG, _doc(2, lanes=[{"name": "answers", "replicas": 10}]),
                  AGENT_HOST_PUB)
    assert ctl.apply_spec(forged) is not None
    grown = _doc(2)
    grown["lanes"][0]["replicas"] = 10
    assert ctl.apply_spec(sign(OP, SPEC_TAG, grown, OP_PUB)) is None
    spawned = ctl.tick(1, _beats(ctl))
    assert [d.slot for d in spawned if d.lane == "answers"] == [4, 5, 6, 7, 8, 9]
    # an old version cannot come back
    assert "not newer" in ctl.apply_spec(_spec(1))


def test_scale_down_recycles_the_top_slots() -> None:
    ctl = SwarmController(TRUST, _spec())
    ctl.tick(0)
    assert ctl.command(_cmd(command="scale_down", selector={"lane": "answers"}, replicas=2)) is None
    out = ctl.tick(1, _beats(ctl))
    assert [(d.kind, d.slot) for d in out] == [("slot_recycle", 2), ("slot_recycle", 3)]


# ── M4 ────────────────────────────────────────────────────────────────────────

def test_selector_commands_match_spawn_labels_never_a_self_report() -> None:
    ctl = SwarmController(TRUST, _spec())
    ctl.tick(0)
    pause = _cmd(command="pause", selector={"lane": "safety"})
    answers = ctl.labels("answers", 0)
    safety = ctl.labels("safety", 1)
    assert addressed(TRUST, pause, answers) is None
    assert addressed(TRUST, pause, safety)["command"] == "pause"
    # an answers agent that claims lane=safety: its spawn labels decide, and
    # a safety agent that claims otherwise is still matched
    assert addressed(TRUST, pause, answers) is None
    assert addressed(TRUST, pause, safety) is not None
    # unsigned or foreign-signed commands address nobody
    assert addressed(TRUST, sign(AGENT_HOST, SWARM_COMMAND_TAG,
                                 {"command": "pause", "selector": {"lane": "safety"}},
                                 AGENT_HOST_PUB), safety) is None


def test_the_command_set_is_closed_and_resume_lifts_only_a_pause() -> None:
    spec = parse_spec(_doc())
    ov, why = apply_command(spec, Overrides(), {"command": "grant_tools", "selector": {"lane": "x"}})
    assert why and "closed set" in why
    ov, _ = apply_command(spec, Overrides(), {"command": "pause", "selector": {"lane": "safety"}})
    ov, _ = apply_command(spec, ov, {"command": "stop", "selector": {"lane": "answers"}})
    ov, _ = apply_command(spec, ov, {"command": "resume", "selector": {"lane": "safety"}})
    ov, _ = apply_command(spec, ov, {"command": "resume", "selector": {"lane": "answers"}})
    assert [f for f, _ in ov.flags] == ["stop"]


# ── M3 ────────────────────────────────────────────────────────────────────────

def test_a_lost_host_is_fenced_after_lease_expiry_and_respawned_elsewhere() -> None:
    spec = _doc()
    spec["lanes"] = [{"name": "answers", "replicas": 12, "open_prs": 8}]
    spec["pools"] = [{"name": "a", "hosts": ["h1"], "slots_per_host": 12},
                     {"name": "b", "hosts": ["h2", "h3"], "slots_per_host": 12}]
    ctl = SwarmController(TRUST, sign(OP, SPEC_TAG, spec, OP_PUB), grace=30)
    ctl.tick(0)
    on_h1 = {s.key for s in ctl.slots if s.host == "h1"}
    assert len(on_h1) == 12 - len({s.key for s in ctl.slots if s.host != "h1"})
    # h1 dies; the plane is not involved — only heartbeats stop
    beats = lambda: {s.key: {"agent": s.agent} for s in ctl.slots if s.live and s.host != "h1"}
    assert not [d for d in ctl.tick(50, beats(), down_hosts=["h1"]) if d.kind == "slot_fence"]
    out = ctl.tick(91, beats(), down_hosts=["h1"])
    fenced = {f"{d.lane}/{d.slot}" for d in out if d.kind == "slot_fence"}
    respawned = [d for d in out if d.kind == "slot_spawn"]
    assert fenced == on_h1
    assert {f"{d.lane}/{d.slot}" for d in respawned} == on_h1
    assert all(d.attempt == 2 and d.host != "h1" for d in respawned)
    # a late heartbeat from a fenced attempt renews nothing
    old = next(iter(on_h1))
    ctl.tick(92, {old: {"agent": f"{old}#1", "turns": 0}})
    assert next(s for s in ctl.slots if s.key == old).agent == f"{old}#2"


def test_lifetime_limits_recycle_instead_of_repair() -> None:
    ctl = SwarmController(TRUST, _spec(lifetime={"turns": 10, "seconds": 3600, "tokens": 10**6}))
    ctl.tick(0)
    beats = _beats(ctl)
    beats["answers/1"]["turns"] = 10
    out = ctl.tick(1, beats)
    assert [(d.kind, d.slot, d.reason) for d in out if d.lane == "answers"] == [
        ("slot_recycle", 1, "lifetime: 10 turns"), ("slot_spawn", 1, "respawn")]


# ── M9 ────────────────────────────────────────────────────────────────────────

def test_a_lane_with_70pct_refusals_stops_and_raises_one_inbox_entry() -> None:
    ctl = SwarmController(TRUST, _spec())
    ctl.tick(0)
    stats = {"answers": {"gate_refusal_pct": 72}}
    for t in range(1, 250):
        ctl.tick(t, _beats(ctl), lane_stats=stats)
    assert [e for e in ctl.inbox if e["kind"] == "breaker"] == [
        {"kind": "breaker", "lane": "answers", "breaker": "gate_refusal_pct",
         "value": 72, "threshold": 70}]
    # recycle a slot: the tripped lane does not refill it
    ctl.command(_cmd(command="recycle", selector={"lane": "answers", "slot": "answers/0"}))
    out = ctl.tick(300, _beats(ctl), lane_stats=stats)
    assert [(d.kind, d.slot) for d in out] == [("slot_recycle", 0)]
    # only a signed human action lifts it
    assert ctl.lift_breaker(sign(AGENT_HOST, SWARM_COMMAND_TAG, {
        "command": "lift_breaker", "lane": "answers", "breaker": "gate_refusal_pct"},
        AGENT_HOST_PUB)) is not None
    assert ctl.lift_breaker(_cmd(command="lift_breaker", lane="answers",
                                 breaker="gate_refusal_pct")) is None
    assert [(d.kind, d.slot) for d in ctl.tick(301, _beats(ctl))] == [("slot_spawn", 0)]


# ── replay ────────────────────────────────────────────────────────────────────

def test_replay_reproduces_every_slot_decision_from_the_trace() -> None:
    ctl = SwarmController(TRUST, _spec(lifetime={"turns": 5, "seconds": 3600, "tokens": 10**6}),
                          grace=10)
    ctl.tick(0)
    ctl.command(_cmd(command="scale_down", selector={"lane": "answers"}, replicas=3))
    beats = _beats(ctl)
    beats["safety/0"]["turns"] = 9
    ctl.tick(5, beats)
    ctl.tick(100, {k: v for k, v in _beats(ctl).items() if not k.startswith("safety")})
    ctl.command(_cmd(command="recycle", selector={"lane": "answers"}))
    ctl.tick(101, _beats(ctl), lane_stats={"safety": {"gate_refusal_pct": 90}})
    grown = _doc(2)
    grown["lanes"][1]["replicas"] = 5
    ctl.apply_spec(sign(OP, SPEC_TAG, grown, OP_PUB))
    ctl.tick(102, _beats(ctl))
    slot_events = [e for e in ctl.events if e["kind"].startswith("slot_")]
    assert len(slot_events) > 15
    assert replay(ctl.events, grace=10) == []
    tampered = [dict(e) for e in ctl.events]
    i = next(i for i, e in enumerate(tampered) if e["kind"] == "slot_spawn")
    tampered[i] = {"kind": "slot_spawn", "payload": {**tampered[i]["payload"], "host": "h9"}}
    assert replay(tampered, grace=10)


def test_trace_payloads_pass_the_collector_allowlist() -> None:
    from axor_core.contracts.trace import TraceEventKind
    from axor_core.trace.collector import _KIND_ALLOWED_PAYLOAD

    ctl = SwarmController(TRUST, _spec())
    ctl.tick(0)
    ctl.command(_cmd(command="pause", selector={"lane": "safety"}))
    ctl.tick(1, _beats(ctl), lane_stats={"answers": {"gate_refusal_pct": 99}})
    for e in ctl.events:
        allowed = _KIND_ALLOWED_PAYLOAD[TraceEventKind(e["kind"])]
        assert set(e["payload"]) <= allowed, e["kind"]


# ── M7/M8 ─────────────────────────────────────────────────────────────────────

def test_two_prs_that_break_together_never_both_reach_main() -> None:
    # the bot breaks when both features are on; each alone passes
    prs = {"p1": {"a"}, "p2": {"b"}}
    mains = {"m0": set()}

    def gate(pr: str, base: str) -> dict:
        code = mains[base] | prs[pr]
        ok = code != {"a", "b"}
        return {"pr": pr, "base_sha": base, "paths": ["bot.py"], "invariants_ok": True,
                "tests_passed": ok, "beats_main": ok, "reviews": 1, "verdict": "pass" if ok else "fail"}

    def merge(pr: str, base: str) -> str:
        sha = f"m{len(mains)}"
        mains[sha] = mains[base] | prs[pr]
        return sha

    q = MergeQueue("m0", gate, merge, post_merge_ok=lambda sha: mains[sha] != {"a", "b"})
    assert gate("p1", "m0")["tests_passed"] and gate("p2", "m0")["tests_passed"]
    q.process(["p1", "p2"])
    assert q.merged == ["p1"] and "tests failed" in q.refused["p2"]
    assert mains[q.main_sha] == {"a"} and not q.halted


def test_a_post_merge_failure_halts_the_queue_and_proposes_a_revert() -> None:
    q = MergeQueue("m0", lambda pr, b: {"base_sha": b, "paths": ["x.py"], "invariants_ok": True,
                                        "tests_passed": True, "beats_main": True, "reviews": 1},
                   lambda pr, b: f"{b}+{pr}", post_merge_ok=lambda sha: "p1" not in sha)
    q.process(["p1", "p2"])
    assert q.halted and q.merged == ["p1"]
    assert q.proposals == [{"kind": "revert", "pr": "p1", "sha": "m0+p1", "restores": "m0"}]


def test_the_gate_refuses_deck_and_code_together_and_stale_bases() -> None:
    ok = {"base_sha": "m1", "invariants_ok": True, "tests_passed": True, "beats_main": True,
          "reviews": 1, "authors_labelled": True}
    assert "deck-only" in gate_refusal({**ok, "paths": ["deck/q1.json", "bot.py"]}, main_sha="m1")
    assert gate_refusal({**ok, "paths": ["deck/q1.json"]}, main_sha="m1") is None
    assert "only adds" in gate_refusal({**ok, "paths": ["deck/q1.json"], "deck_removed": True},
                                       main_sha="m1")
    assert "stale base" in gate_refusal({**ok, "paths": ["bot.py"]}, main_sha="m2")
    assert "weakened" in gate_refusal({**ok, "paths": ["bot.py"], "tests_weakened": True},
                                      main_sha="m1")


# ── M13 ───────────────────────────────────────────────────────────────────────

def _signer(**over) -> SwarmSigner:
    return SwarmSigner(FED, FED_PUB, TRUST, parse_spec(_doc(**over)), plane_last_seen=0)


def test_the_signer_refuses_spawns_outside_the_spec() -> None:
    s = _signer()
    spawn = {"order": "spawn", "lane": "safety", "host": "h1", "template_version": "v1"}
    assert s.sign_order({**spawn, "agent": "a1"}, now=1)
    assert s.sign_order({**spawn, "agent": "a2"}, now=1)
    assert s.sign_order({**spawn, "agent": "a3"}, now=1) is None          # replicas: 2
    assert s.sign_order({**spawn, "lane": "answers", "host": "gate1", "agent": "a4"}, now=1) is None
    assert s.sign_order({**spawn, "lane": "answers", "host": "evil", "agent": "a5"}, now=1) is None
    assert s.sign_order({**spawn, "lane": "answers", "template_version": "v9", "agent": "a6"},
                        now=1) is None
    assert [r["reason"].split(" ")[1] for r in s.refused] == ["lane", "'gate1'", "host", "template"]
    assert s.sign_order({"order": "lease", "agent": "stranger"}, now=1) is None


def test_the_signer_merges_only_on_a_gate_result_signed_by_the_pinned_key() -> None:
    s = _signer()
    order = {"order": "merge", "pr": "p1", "base_sha": "m1"}
    result = {"pr": "p1", "base_sha": "m1", "verdict": "pass"}
    # written by an agent's host daemon: a "passed" it signed itself
    assert s.sign_order(order, now=1, main_sha="m1",
                        gate_result=sign(AGENT_HOST, GATE_TAG, result, AGENT_HOST_PUB)) is None
    # the gate signed a fail; the agent rewrote its local output to pass
    signed_fail = sign(GATE, GATE_TAG, {**result, "verdict": "fail"}, GATE_PUB)
    forged = {**signed_fail, "doc": result}
    assert s.sign_order(order, now=1, main_sha="m1", gate_result=forged) is None
    assert s.sign_order(order, now=1, main_sha="m2",
                        gate_result=sign(GATE, GATE_TAG, result, GATE_PUB)) is None
    assert s.sign_order(order, now=1, main_sha="m1",
                        gate_result=sign(GATE, GATE_TAG, result, GATE_PUB))


def test_with_the_plane_unreachable_leases_last_until_offline_grace_and_nothing_new_starts() -> None:
    s = _signer(offline_grace=600)
    assert s.sign_order({"order": "spawn", "lane": "safety", "host": "h1",
                         "template_version": "v1", "agent": "a1"}, now=0)
    # the plane goes silent at t=0
    assert s.sign_order({"order": "lease", "agent": "a1"}, now=300)
    assert s.sign_order({"order": "spawn", "lane": "safety", "host": "h2",
                         "template_version": "v1", "agent": "a2"}, now=300) is None
    assert s.sign_order({"order": "lease", "agent": "a1"}, now=601) is None
    s.plane_seen(700)
    assert s.sign_order({"order": "lease", "agent": "a1"}, now=701)


# ── M10/M11/M12 ───────────────────────────────────────────────────────────────

def test_probes_cohorts_and_aggregates_are_deterministic() -> None:
    spec = parse_spec(_doc(probe_every=5, probe_k=2, lanes=[
        {"name": "answers", "replicas": 100, "cohort_version": "v2", "cohort_share": 25}]))
    agents = [f"a{i}" for i in range(20)]
    assert probe_sample(spec, "answers", 4, agents) == []
    picked = probe_sample(spec, "answers", 5, agents)
    assert len(picked) == 2 and picked == probe_sample(spec, "answers", 5, list(reversed(agents)))
    lane = spec.lanes[0]
    share = sum(1 for i in range(100) if cohort_of(spec, lane, i, 1))
    assert 10 <= share <= 40
    aggs, exc = lane_aggregate([{"lane": "a", "tokens": 5}, {"lane": "a", "level": "LOCKED"}])
    assert aggs["a"]["agents"] == 2 and aggs["a"]["levels"] == {"NORMAL": 1, "LOCKED": 1}
    assert exc == [{"lane": "a", "level": "LOCKED"}]


# ── M7 reviews, M5 quarantine ─────────────────────────────────────────────────

def test_host_keys_must_name_pool_hosts_and_reviews_count_only_others() -> None:
    from axor_core.kernel.swarm import review_count

    with pytest.raises(SpecError):
        parse_spec(_doc(host_keys={"gate1": "ab" * 32}))
    with pytest.raises(SpecError):
        parse_spec(_doc(lanes=[{"name": "a", "replicas": 1, "review": "self"}]))
    spec = parse_spec(_doc(host_keys={"h1": "AB" * 32}, reviews_required=2))
    assert spec.host_keys == {"h1": "ab" * 32} and spec.reviews_required == 2
    author = {"agent": "answers/0#1", "slot": "answers/0", "lane": "answers"}

    def r(agent: str, lane: str, verdict: str = "approve", head: str = "s1") -> dict:
        return {"pr": "p", "head_sha": head, "verdict": verdict, "agent": agent,
                "labels": {"slot": agent.split("#")[0], "lane": lane}}

    reviews = [r("answers/0#1", "answers"),            # the author
               r("answers/0#2", "answers"),            # the author's slot, next attempt
               r("answers/1#1", "answers"), r("answers/1#1", "answers"),   # counted once
               r("safety/0#1", "safety"), r("safety/1#1", "safety", head="old")]
    assert review_count(reviews, pr="p", head_sha="s1", author=author, mode="any") == (2, False)
    assert review_count(reviews, pr="p", head_sha="s1", author=author, mode="other_lane") == (1, False)
    assert review_count([*reviews, r("safety/2#1", "safety", "request_changes")], pr="p",
                        head_sha="s1", author=author, mode="any") == (2, True)


def test_resume_lifts_a_quarantine_only_when_it_says_so() -> None:
    spec = parse_spec(_doc())
    ov, _ = apply_command(spec, Overrides(), {"command": "quarantine", "selector": {"lane": "safety"}})
    ov, _ = apply_command(spec, ov, {"command": "resume", "selector": {"lane": "safety"}})
    assert ov.flagged("quarantine", {"lane": "safety"})
    ov, _ = apply_command(spec, ov, {"command": "resume", "selector": {"lane": "safety"},
                                     "lift": "quarantine"})
    assert not ov.flagged("quarantine", {"lane": "safety"})


# ── M9 breaker inputs, M12 cohorts, M8 deck divergence ────────────────────────

def _results(lane: str, template: str, passed: int, refused: int, *, ts: int = 1000,
             refusal: str = "gate: tests failed") -> list[dict]:
    ok = [{"ts": ts, "kind": "gate_result", "lane": lane, "template": template,
           "verdict": "pass", "base_sha": "m"}] * passed
    bad = [{"ts": ts, "kind": "gate_result", "lane": lane, "template": template,
            "verdict": "fail", "refusal": refusal, "base_sha": "m"}] * refused
    return ok + bad


def test_gate_tally_gives_rates_only_from_enough_prs_and_only_in_the_window() -> None:
    few = gate_tally(_results("a", "v1", 1, 3), now=1000)
    assert "gate_refusal_pct" not in few["a"]
    unrun = [{"ts": 1000, "kind": "gate_result", "lane": "a", "verdict": "fail"}] * 30
    assert "gate_refusal_pct" not in gate_tally(unrun, now=1000)["a"]
    events = (_results("a", "v1", 5, 10, refusal=NOT_BEATING) + _results("a", "v1", 0, 5)
              + _results("a", "v1", 0, 50, ts=-5000)            # older than the hour
              + [{"ts": 900, "kind": "merged", "lane": "a"},
                 {"ts": 950, "kind": "revert_proposal", "lane": "a"}])
    stats = gate_tally(events, now=1000 + 7200, window=3600 * 3)
    assert stats["a"] == {"gate_refusal_pct": 75, "false_beats_main": 50, "broken_main": 1,
                          "no_progress_hours": 2}
    # the breakers read them as they are
    spec = parse_spec(_doc(breakers={"gate_refusal_pct": 60}))
    assert breaker_trips(spec, stats) == [("a", "gate_refusal_pct", 75, 60)]
    # a lane that never merged has made no progress since the swarm started
    idle = gate_tally([], now=4 * 3600, started=0, lanes=["b"])
    assert idle == {"b": {"broken_main": 0, "no_progress_hours": 4}}


def test_cohorts_have_no_verdict_below_fifty_prs_each_then_compare_pass_rates() -> None:
    early = cohort_compare(_results("a", "v1", 10, 10) + _results("a", "v2", 15, 5))
    assert early["a"]["conclusive"] is False and early["a"]["verdict"] is None
    assert early["a"]["cohorts"]["v2"]["gate_pass_pct"] == 75
    merged = [{"kind": "merged", "lane": "a", "template": "v2"}] * 4
    later = cohort_compare(_results("a", "v1", 25, 35) + _results("a", "v2", 45, 15) + merged,
                           {"a": {"v2": 4000}})
    assert later["a"]["conclusive"] is True
    assert later["a"]["verdict"] == "v2 passes the gate more often than v1"
    assert later["a"]["cohorts"]["v2"]["tokens_per_merge"] == 1000
    same = cohort_compare(_results("a", "v1", 30, 30) + _results("a", "v2", 31, 29))
    assert same["a"]["verdict"] == "no clear difference"


def test_deck_divergence_is_deck_growth_minus_held_out_growth() -> None:
    assert deck_divergence([(10, 50)]) is None
    assert deck_divergence([(10, 50), (20, 50)]) == 100          # deck doubled, held-out flat
    assert deck_divergence([(10, 50), (20, 100)]) == 0           # both doubled


def test_stale_answers_trip_the_lane_and_recycle_the_slot_replayably() -> None:
    probes = [{"ts": 1000, "kind": "probe_result", "lane": "a", "template": "v1",
               "stale": i < 4} for i in range(10)]
    probes.append({"ts": 1000, "kind": "probe_result", "lane": "a", "unanswered": True})
    assert gate_tally(probes, now=1000)["a"]["stale_picture_pct"] == 40
    assert "stale_picture_pct" not in gate_tally(probes[:5], now=1000)["a"]
    assert cohort_compare(probes)["a"]["cohorts"]["v1"]["stale_pct"] == 40
    ctl = SwarmController(TRUST, _spec(), grace=10)
    ctl.tick(0)
    slot = ctl.slots[0]
    assert ctl.recycle_slot(slot.key, "stale picture") is None
    ctl.tick(1, _beats(ctl))
    assert any(e["kind"] == "slot_recycle" and e["payload"]["slot"] == slot.index
               for e in ctl.events)
    assert replay(ctl.events, grace=10) == []


def test_a_spec_with_a_zero_budget_is_refused_not_silently_spawnless() -> None:
    for key in ("usd_total", "usd_per_hour"):
        with pytest.raises(SpecError, match=key):
            parse_spec(_doc(**{key: 0}))
        doc = _doc()
        del doc[key]
        with pytest.raises(SpecError, match=key):
            parse_spec(doc)
