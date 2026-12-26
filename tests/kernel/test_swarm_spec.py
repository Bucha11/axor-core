"""Plans M1, M4 and M5: a swarm's signed spec, and the closed set of commands
that only narrow it."""
from __future__ import annotations

import pytest

from axor_core.kernel import swarm as sw
from axor_core.kernel.org import Refusal

SPEC = {
    "swarm": "bot",
    "lanes": {"answers": {"replicas": {"claude": 40, "gpt": 30}, "focus": "answers",
                          "open_prs": 20},
              "safety": {"replicas": 10, "open_prs": 5}},
    "template": {"id": "worker", "version": "7"},
    "pools": ["laptops"],
    "budgets": {"tokens_total": 500_000, "tokens_per_hour": 20_000},
    "lifetime": {"turns": 200, "hours": 6},
}
# signed by a version that took limits nothing acted on
OLDER = {**SPEC, "budgets": {"usd_total": 500, "usd_per_hour": 20}, "route_mode": "merge_gate",
         "probe_rate": 0.05, "flow": {"any": 1}}


def _eff(seq: int = 3) -> sw.Effective:
    spec = sw.parse_spec(SPEC, seq)
    assert isinstance(spec, sw.SwarmSpec)
    return sw.effective(spec)


def _cmd(action: str, selector=None, params=None, seq: int = 3, doc: str = "c1") -> dict:
    return {"action": action, "swarm": "bot", "spec_seq": seq, "doc_id": doc,
            "selector": selector or {}, "params": params or {}}


def test_m1_a_spec_reads_strictly() -> None:
    eff = _eff()
    assert eff.lanes["answers"].replicas == {"claude": 40, "gpt": 30}
    assert eff.lanes["safety"].replicas == {"default": 10}
    for bad in ({**SPEC, "lanez": {}}, {**SPEC, "lanes": {}},
                {**SPEC, "lanes": {"x": {"replicas": -1}}},
                {**SPEC, "lanes": {"x": {"replicas": 1, "spawn": True}}},
                {**SPEC, "budgets": {"tokens_total": 1.5}}, {**SPEC, "budgets": {"euro": 1}},
                {**SPEC, "pools": []}, {**SPEC, "template": {"id": "w"}}):
        assert isinstance(sw.parse_spec(bad, 1), Refusal)


@pytest.mark.parametrize(("over", "says"), [
    ({"budgets": {"usd_total": 5}}, "usd_total"), ({"budgets": {"usd_per_hour": 5}}, "tokens_per_hour"),
    ({"flow": {}}, "flow"), ({"probe_rate": 0.0}, "probe_rate"), ({"route_mode": "train"}, "route_mode")])
def test_a_limit_nothing_enforces_is_not_signed(over, says) -> None:
    got = sw.parse_spec({**SPEC, **over}, 1)
    assert isinstance(got, Refusal) and says in got.reason


def test_a_spec_signed_with_such_limits_is_still_read() -> None:
    got = sw.parse_signed_spec({**OLDER, "kind": "spec", "org": "o"}, 4)
    assert isinstance(got, sw.SwarmSpec) and got.seq == 4 and got.usd_per_hour == 20
    assert got.tokens_total == got.tokens_per_hour == 0
    assert "usd_total" in sw.not_enforced(OLDER) and not sw.not_enforced(SPEC)


def test_a_lane_that_names_no_pr_limit_has_none() -> None:
    eff = sw.effective(sw.parse_spec({**SPEC, "lanes": {"a": {"replicas": 2}, "b": {"replicas": 1, "open_prs": 0}}}, 3))
    assert eff.lanes["a"].open_prs is eff.lanes["a"].open_prs_per_agent is None
    assert eff.lanes["b"].open_prs == 0
    down = sw.apply_command(eff, _cmd("throttle", {"lane": "a"}, {"open_prs": 3}))
    assert down.lanes["a"].open_prs == 3
    assert isinstance(sw.apply_command(down, _cmd("throttle", {"lane": "a"}, {"open_prs": 4}, doc="c2")), Refusal)


def test_the_hourly_tokens_only_decrease_and_the_ceiling_holds_them() -> None:
    down = sw.apply_command(_eff(), _cmd("throttle", {}, {"tokens_per_hour": 9_000}))
    assert down.tokens_per_hour == 9_000 and _eff().tokens_per_hour == 20_000
    for bad in (20_001, 0, 1.5):
        assert isinstance(sw.apply_command(_eff(), _cmd("throttle", {}, {"tokens_per_hour": bad})), Refusal)
    none = sw.effective(sw.parse_spec({k: v for k, v in SPEC.items() if k != "budgets"}, 3))
    assert sw.apply_command(none, _cmd("throttle", {}, {"tokens_per_hour": 7})).tokens_per_hour == 7
    ceiling = sw.parse_ceiling({"tokens_per_hour": 100, "tokens_total": 900})
    for eff in (_eff(), none):                          # one with no limit of its own gets the org's
        got = sw.cap(eff, ceiling)
        assert (got.tokens_per_hour, got.spec.tokens_total) == (100, 900) and len(got.capped) == 2
    assert sw.cap(_eff(), sw.parse_ceiling({"tokens_total": 10**9})).capped == []
    assert isinstance(sw.parse_ceiling({"tokens_total": 0}), Refusal)


def test_m5_a_command_raising_replicas_is_refused_a_lowering_one_applies() -> None:
    eff = _eff()
    up = sw.apply_command(eff, _cmd("scale_down", {"lane": "answers"},
                                    {"replicas": {"claude": 50}}))
    assert isinstance(up, Refusal) and "only decrease" in up.reason
    down = sw.apply_command(eff, _cmd("scale_down", {"lane": "answers"},
                                      {"replicas": {"claude": 10}}))
    assert down.lanes["answers"].replicas == {"claude": 10, "gpt": 30}
    assert eff.lanes["answers"].replicas["claude"] == 40          # the old state stands


@pytest.mark.parametrize("params", [{"open_prs": 30}, {"tokens_per_hour": 20_001}])
def test_m5_throttle_only_lowers(params) -> None:
    assert isinstance(sw.apply_command(_eff(), _cmd("throttle", {"lane": "safety"}, params)),
                      Refusal)


@pytest.mark.parametrize("action", ["resume", "lift_breaker", "scale_up", "floor"])
def test_m5_what_widens_is_not_a_command(action) -> None:
    assert isinstance(sw.apply_command(_eff(), _cmd(action)), Refusal)


def test_m5_a_command_is_bound_to_its_spec_version_and_taken_once() -> None:
    eff = _eff(3)
    assert isinstance(sw.apply_command(eff, _cmd("pause", {"lane": "safety"}, seq=2)), Refusal)
    once = sw.apply_command(eff, _cmd("pause", {"lane": "safety"}))
    assert isinstance(sw.apply_command(once, _cmd("pause", {"lane": "safety"})), Refusal)
    # a new spec version raising replicas starts from its own word
    newer = sw.parse_spec({**SPEC, "lanes": {**SPEC["lanes"], "safety": {"replicas": 20}}}, 4)
    assert sw.effective(newer).lanes["safety"].replicas == {"default": 20}


def test_m4_an_agent_is_selected_by_its_spawn_labels_never_its_own_word() -> None:
    eff = sw.apply_command(_eff(), _cmd("pause", {"lane": "safety"}))
    spawned_answers = {"lane": "answers", "slot": "answers-3", "host": "h1"}
    assert "pause" not in sw.holds(eff, spawned_answers)
    # it says it is on lane safety; its spawn label still says answers
    claims = {**spawned_answers, "claimed_lane": "safety"}
    assert "pause" not in sw.holds(eff, claims)
    assert "pause" in sw.holds(eff, {"lane": "safety", "slot": "safety-1"})


def test_m5_a_finer_selector_holds_only_the_agents_it_matches() -> None:
    eff = sw.apply_command(_eff(), _cmd("quarantine", {"lane": "answers", "cohort": "c2"}))
    assert sw.holds(eff, {"lane": "answers", "cohort": "c2"}) == {"quarantine"}
    assert sw.holds(eff, {"lane": "answers", "cohort": "c1"}) == set()
    assert isinstance(sw.apply_command(eff, _cmd("pause", {"lane": "nope"}, doc="c2")), Refusal)
    assert isinstance(sw.apply_command(eff, _cmd("pause", {"mood": "x"}, doc="c3")), Refusal)


@pytest.mark.parametrize("command", [
    _cmd("throttle", {}, {"usd_per_hour": float("nan")}),
    {k: v for k, v in _cmd("stop").items() if k != "selector"},
    {**_cmd("stop"), "selector": []},
    _cmd("throttle", {"lane": "answers", "cohort": "c1"}, {"open_prs_per_agent": 0}),
    _cmd("throttle", {"lane": "answers"}, {"usd_per_hour": 1}),
    _cmd("throttle", {"lane": "answers"}, {"tokens_per_hour": 1}),
    _cmd("scale_down", {"lane": "answers"}, {"replicas": {"Claude": 0}}),
    {**_cmd("pause"), "doc_id": ""},
    {**_cmd("pause"), "action": ["pause"]},
])
def test_m5_a_mistaken_command_is_refused_never_the_whole_swarm(command) -> None:
    assert isinstance(sw.apply_command(_eff(), command), Refusal)


def test_m1_two_lanes_never_name_the_same_slot() -> None:
    from axor_core.kernel.controller import Host, reconcile

    spec = {**SPEC, "lanes": {"a": {"replicas": {"v1-x": 1}}, "a-v1": {"replicas": {"x": 1}}}}
    rnd = reconcile(sw.effective(sw.parse_spec(spec, 1)), [], [Host("h", "laptops", 9)], 0.0)
    names = [e["slot"] for e in rnd.events]
    assert len(names) == len(set(names)) == 2


MIX = {**SPEC, "lanes": {"answers": {"replicas": {"claude": 4, "gpt": 3, "qwen": 3}}},
       "variants": {"claude": {"runtime": "claude-code", "provider": "anthropic",
                               "model": "claude-sonnet-5-5"},
                    "gpt": {"runtime": "codex", "provider": "openai", "model": "gpt-5"},
                    "qwen": {"runtime": "qwen-code", "provider": "openrouter",
                             "account_class": "api"}}}


def test_h1_variants_say_what_runs_and_the_lane_names_only_declared_ones() -> None:
    spec = sw.parse_spec(MIX, 1)
    assert isinstance(spec, sw.SwarmSpec)
    assert spec.variants["claude"] == {"runtime": "claude-code", "provider": "anthropic",
                                       "model": "claude-sonnet-5-5",
                                       "account_class": "subscription"}
    assert spec.variants["qwen"]["account_class"] == "api"
    undeclared = {**MIX, "lanes": {"answers": {"replicas": {"claude": 1, "llama": 1}}}}
    assert "no variant" in sw.parse_spec(undeclared, 1).reason


@pytest.mark.parametrize("variant", [
    {"runtime": "codex", "provider": "anthropic"},                 # H2: not in the matrix
    {"runtime": "pi", "provider": "openai"},
    {"runtime": "claude-code", "provider": "anthropic", "account_class": "shared"},
    {"runtime": "claude-code", "provider": "anthropic", "model": "x y"},
    {"runtime": "claude-code", "provider": "anthropic", "key": "sk-…"},
])
def test_h2_a_variant_outside_the_runtime_provider_matrix_is_refused(variant) -> None:
    bad = {**MIX, "variants": {**MIX["variants"], "claude": variant}}
    assert isinstance(sw.parse_spec(bad, 1), Refusal)


def test_h1_scale_down_by_variant_leaves_the_others() -> None:
    eff = sw.effective(sw.parse_spec(MIX, 3))
    down = sw.apply_command(eff, _cmd("scale_down", {"lane": "answers"},
                                      {"replicas": {"gpt": 1}}))
    assert down.lanes["answers"].replicas == {"claude": 4, "gpt": 1, "qwen": 3}



def test_o2_the_org_ceiling_narrows_a_swarm_and_never_widens_it() -> None:
    ceiling = sw.parse_ceiling({"max_replicas_per_lane": 5, "max_replicas_total": 6,
                                "tokens_per_hour": 10, "providers": ["anthropic", "openrouter"]})
    assert isinstance(ceiling, sw.Ceiling)
    eff = sw.effective(sw.parse_spec({**MIX, "lanes": {
        "a": {"replicas": {"claude": 4, "gpt": 3, "qwen": 3}},
        "b": {"replicas": {"claude": 4}}}}, 1))
    got = sw.cap(eff, ceiling)
    assert got.lanes["a"].replicas == {"claude": 4, "gpt": 0, "qwen": 1}  # openai not allowed
    assert got.lanes["b"].replicas == {"claude": 1}                          # 6 in all
    assert got.tokens_per_hour == 10 and any("openai" in c for c in got.capped)
    assert eff.lanes["a"].replicas["gpt"] == 3                              # its input stands
    loose = sw.parse_ceiling({"max_replicas_per_lane": 1000, "tokens_per_hour": 10**9})
    assert sw.cap(eff, loose).lanes == eff.lanes and sw.cap(eff, loose).tokens_per_hour == 20_000
    # a spec with no variants runs nothing under a ceiling that names providers
    plain = sw.cap(sw.effective(sw.parse_spec(SPEC, 1)), ceiling)
    assert all(n == 0 for st in plain.lanes.values() for n in st.replicas.values())


def test_o2_a_command_signed_against_the_spec_still_applies_under_the_ceiling() -> None:
    ceiling = sw.parse_ceiling({"max_replicas_per_lane": 10})
    eff = _eff()                                         # answers: claude 40, gpt 30
    down = sw.apply_command(eff, _cmd("scale_down", {"lane": "answers"},
                                      {"replicas": {"claude": 20}}))
    assert sw.cap(down, ceiling).lanes["answers"].replicas == {"claude": 10, "gpt": 0}


@pytest.mark.parametrize("bad", [{"max_replicas": 3}, {"usd_per_hour": -1},
                                 {"runtimes": "claude-code"}, {"providers": ["Open AI"]}])
def test_o2_a_ceiling_reads_strictly(bad) -> None:
    assert isinstance(sw.parse_ceiling(bad), Refusal)
