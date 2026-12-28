"""Whom a lead may start: the signed lanes, the one admission function, the
commands that narrow it, and its trace made again."""
from __future__ import annotations

import dataclasses
import json

import pytest

from axor_core.kernel import composition as co
from axor_core.kernel import swarm as sw
from axor_core.kernel.org import Refusal

CLAUDE = {"runtime": "claude-code", "provider": "anthropic"}
CODEX = {"runtime": "codex", "provider": "openai"}
SPEC = {
    "swarm": "big", "agents": 20, "run_tokens": 3_000_000, "lead": "claude-lead@v1", "review": "reviewer",
    "templates": {"claude-lead@v1": CLAUDE, "claude-coder@v3": CLAUDE, "codex-coder@v2": CODEX, "reviewer@v2": CLAUDE},
    "lanes": {
        "builder-claude": {"template": "claude-coder@v3", "share": "70%", "tokens": "60%"},
        "builder-codex": {"template": "codex-coder@v2", "share": 30, "tokens": 25, "paths": ["api/**"], "hosts": ["self", "bob-laptop"]},
        "reviewer": {"template": "reviewer@v2", "share": 10, "min": 1, "tokens": 10, "spawn": False},
        "helper": {"template": "claude-lead@v1", "share": 10, "tokens": 5, "max_depth": 1, "spawn_into": ["builder-claude", "builder-codex"]}},
    "assign": [{"paths": ["migrations/**"], "lane": "builder-claude"}],
}


def _with(lane: str | None = None, **over) -> dict:
    if lane is None:
        return {**SPEC, **over}
    return {**SPEC, "lanes": {**SPEC["lanes"], lane: {k: v for k, v in {**SPEC["lanes"][lane], **over}.items() if v is not None}}}


def _spec(body: dict = SPEC) -> co.Composition:
    got = sw.parse_spec(body, 3)
    assert isinstance(got, sw.SwarmSpec), got.reason
    return got.composition


def _why(body: dict) -> str:
    got = sw.parse_spec(body, 3)
    assert isinstance(got, Refusal)
    return got.reason


def _ask(lane: str, *paths: str, parent: str = co.ROOT, of: str = "") -> co.SpawnRequest:
    return co.SpawnRequest(parent, of, lane, paths or (f"{lane}/x.py",), "t")


def _live(n: int, lane: str, path: str = "api/{}/**", **more) -> tuple[co.Live, ...]:
    return tuple(co.Live(**{"id": f"{lane}-{i}", "parent": co.ROOT, "lane": lane, "host": "self", "paths": (path.format(f"{lane}{i}"),),
                            "tokens": 10_000, **more}) for i in range(n))


def _state(*live: co.Live, **more) -> co.CompositionState:
    return co.CompositionState(live=live, spawns=len(live), **more)


def _reason(got: object) -> str:
    assert isinstance(got, co.Refused), got
    return got.reason


# ── what is signed ──

def test_the_document_s_own_example_reads_and_gives_its_numbers() -> None:
    c = _spec()
    assert co.lane_caps(c) == {"builder-claude": 14, "builder-codex": 6, "reviewer": 2, "helper": 2}
    assert (c.spawns_total, co.lane_tokens(c, "builder-claude")) == (120, 1_800_000)
    assert co.body_of(co.parse(co.body_of(c))) == co.body_of(c)
    assert json.loads(json.dumps(co.body_of(c))) == co.body_of(c)


def test_to_the_controller_it_is_the_lead_s_one_slot() -> None:
    spec = sw.parse_spec(SPEC, 3)
    assert {k: dict(v.replicas) for k, v in spec.lanes.items()} == {"lead": {"default": 1}}
    assert (spec.template["id"], spec.variants["default"]["runtime"]) == ("lead", "claude-code")
    assert isinstance(sw.parse_spec({"swarm": "a", "template": {"id": "lead", "version": "1"}, "pools": ["laptop"], "lanes": {"w": {"replicas": 1}}}, 1),
                      Refusal)


def test_a_lane_that_would_vanish_is_an_error_and_a_floor_keeps_it() -> None:
    small = {**_with("reviewer", tokens=10), "agents": 8}
    small["lanes"] = {k: v for k, v in small["lanes"].items() if k != "helper"}
    assert co.lane_caps(_spec(small))["reviewer"] == 1
    small["lanes"] = {**small["lanes"], "reviewer": {**small["lanes"]["reviewer"], "min": 0}}
    assert "lane reviewer: 10% of 8 agents is none" in _why(small)


@pytest.mark.parametrize(("body", "says"), [
    ({k: v for k, v in SPEC.items() if k != "run_tokens"}, "run_tokens is missing"),
    (_with(run_tokens=0), "run_tokens is 10,000 or more"),
    (_with(agents=1), "agents is 2 or more"),
    (_with("builder-codex", tokens=40), "tokens come to 115%"),
    (_with("helper", spawn_into=["nobody"]), "names no lane 'nobody'"),
    (_with("helper", spawn_into=["helper"]), "could start nobody: max_depth 1 is used up"),
    (_with("helper", spawn=False), "one without the other"),
    (_with("builder-claude", max_depth=1), "for a lane that spawns"),
    (_with("builder-claude", model="opus"), "unknown keys ['model']"),
    (_with("builder-claude", template="x@1"), "no template 'x@1'"),
    (_with("builder-claude", share=101), "share"),
    (_with(assign=[{"paths": ["x/**"], "lane": "gone"}]), "no lane 'gone'"),
    (_with(assign=[{"paths": ["web/**"], "lane": "builder-codex"}]), "not within the paths of lane builder-codex"),
    (_with(assign=[{"paths": ["web/**"], "lane": "helper"}]), "write nothing themselves"),
    (_with(lead="nobody@1"), "no template 'nobody@1'"),
    (_with(review="helper"), "review names a lane that starts nobody"),
    (_with(lanes={"lead": SPEC["lanes"]["reviewer"]}), "not lead or root"),
    (_with(budgets={"tokens_total": 5}), "['budgets']"),
    (_with(templates={**SPEC["templates"], "reviewer@v2": {"runtime": "codex", "provider": "anthropic"}}), "cannot drive"),
])
def test_what_does_not_hold_together_is_refused_with_the_reason(body: dict, says: str) -> None:
    assert says in _why(body)


# ── who starts ──

def test_the_lane_says_as_what_where_and_for_how_much() -> None:
    got = co.admit_spawn(_state(), _ask("builder-codex", "api/a.py"), _spec())
    assert got == co.Admit(template="codex-coder@v2", host="self", tokens=125_000)
    assert {f.name for f in dataclasses.fields(co.SpawnRequest)} == {"parent", "parent_lane", "lane", "paths", "task_id", "attempt"}


def test_a_full_lane_starts_nobody_while_the_others_go_on() -> None:
    c, full = _spec(), _state(*_live(6, "builder-codex"))
    got = co.admit_spawn(full, _ask("builder-codex", "api/new.py"), c)
    assert _reason(got) == "lane_cap"
    kinds = [(e["kind"], e.get("cap"), e.get("live")) for e in co.decided(full, _ask("builder-codex", "api/new.py"), c, got)]
    assert kinds == [("SPAWN_REFUSED", 6, 6)]
    assert isinstance(co.admit_spawn(full, _ask("builder-claude", "web/a.py"), c), co.Admit)


def test_all_agents_and_all_starts_have_an_end_and_the_lead_counts() -> None:
    c = _spec({**SPEC, "agents": 10})
    busy = _state(*_live(7, "builder-claude", "a/{}"), *_live(2, "builder-codex"))
    assert _reason(co.admit_spawn(busy, _ask("reviewer"), c)) == "agents"
    assert _reason(co.admit_spawn(co.CompositionState(spawns=60), _ask("builder-claude"), c)) == "spawns_total"


def test_files_stay_in_the_lane_and_nobody_shares_them() -> None:
    c = _spec(_with(assign=[]))
    assert _reason(co.admit_spawn(_state(), _ask("builder-codex", "**"), c)) == "lane_paths"
    assert _reason(co.admit_spawn(_state(), _ask("builder-codex"), c)) == "lane_paths"
    at_work = _state(*_live(1, "builder-claude", "web/**"))
    assert _reason(co.admit_spawn(at_work, _ask("builder-claude", "web/a.py"), c)) == "paths_taken"
    assert isinstance(co.admit_spawn(at_work, _ask("reviewer", "web/a.py"), c), co.Admit)       # it only reads
    assert _reason(co.admit_spawn(co.CompositionState(paths=("src/**",)), _ask("builder-claude", "web/a.py"), c)) == "parent_paths"


def test_the_operator_s_rule_beats_the_lead_s_choice() -> None:
    c = _spec(_with("builder-codex", paths=None))
    assert _reason(co.admit_spawn(_state(), _ask("builder-codex", "migrations/7.sql"), c)) == "assign_rule"
    assert _reason(co.admit_spawn(_state(), _ask("builder-codex", "**"), c)) == "assign_rule"
    assert isinstance(co.admit_spawn(_state(), _ask("builder-claude", "migrations/7.sql"), c), co.Admit)
    # who leads a part writes nothing: the lane it starts others in does
    assert isinstance(co.admit_spawn(_state(), _ask("helper", "migrations/**"), c), co.Admit)


def test_a_lane_out_of_tokens_starts_nobody_and_the_others_go_on() -> None:
    c, spent = _spec(), _state(used={"builder-codex": 745_000})
    got = co.admit_spawn(spent, _ask("builder-codex", "api/a.py"), c)
    assert _reason(got) == "lane_tokens"
    assert [e["kind"] for e in co.decided(spent, _ask("builder-codex", "api/a.py"), c, got)] == ["SPAWN_REFUSED", "LANE_TOKENS_EXHAUSTED"]
    assert isinstance(co.admit_spawn(spent, _ask("builder-claude"), c), co.Admit)
    assert _reason(co.admit_spawn(_state(lead_used=2_995_000), _ask("builder-claude"), c)) == "run_tokens"


def test_what_is_set_aside_never_comes_to_more_than_the_lane_has() -> None:
    c, live = _spec(), []
    while isinstance(got := co.admit_spawn(_state(*live), _ask("builder-claude", f"w/{len(live)}.py"), c), co.Admit):
        live.append(co.Live(str(len(live)), co.ROOT, "builder-claude", got.host, (f"w/{len(live)}.py",), got.tokens))
    assert (len(live), _reason(got)) == (14, "lane_cap")
    assert co.tokens_taken(_state(*live), "builder-claude") <= 1_800_000
    # one that ends gives back what it did not take, and another goes on with a part of that
    one = _state(*live[1:], used={"builder-claude": 1_000})
    assert 0 < co.more_tokens(one, c, "5") < live[0].tokens
    assert co.more_tokens(_state(*live), c, "5").reason == "lane_tokens"


def test_who_leads_a_part_starts_only_in_its_lanes_and_no_deeper() -> None:
    c = _spec()
    helper = _live(1, "helper", "api/**")
    state = _state(*helper)
    ask = {"parent": "helper-0", "of": "helper"}
    assert _reason(co.admit_spawn(state, _ask("reviewer", "api/a.py", **ask), c)) == "spawn_into"
    assert isinstance(co.admit_spawn(state, _ask("builder-codex", "api/a.py", **ask), c), co.Admit)
    assert _reason(co.admit_spawn(state, _ask("builder-claude", "web/a.py", **ask), c)) == "parent_paths"
    assert _reason(co.admit_spawn(state, _ask("builder-codex", "api/a.py", parent="helper-0", of=""), c)) == "parent"     # it says it is the lead
    assert _reason(co.admit_spawn(state, _ask("builder-codex", "api/a.py", parent="gone", of="helper"), c)) == "parent"
    leaf = _live(1, "builder-codex", parent="helper-0")
    assert _reason(co.admit_spawn(_state(*helper, *leaf), _ask("builder-codex", "api/builder-codex0/a.py", parent="builder-codex-0",
                                                             of="builder-codex"), c)) == "spawn_into"


def test_levels_end_where_the_lane_says() -> None:
    two = _with("helper", max_depth=2, spawn_into=["helper", "builder-claude"], share=30)
    c = _spec(two)
    a = co.Live("a", co.ROOT, "helper", "self", ("**",), 10_000)
    b = co.Live("b", "a", "helper", "self", ("x/**",), 10_000)
    assert isinstance(co.admit_spawn(_state(a, b), _ask("builder-claude", "x/1", parent="b", of="helper"), c), co.Admit)
    assert isinstance(co.admit_spawn(_state(a, b), _ask("helper", "x/1", parent="b", of="helper"), c), co.Admit)
    d = co.Live("d", "b", "helper", "self", ("x/y/**",), 10_000)
    assert _reason(co.admit_spawn(_state(a, b, d), _ask("builder-claude", "x/y/1", parent="d", of="helper"), c)) == "depth"


def test_code_picks_the_computer_among_the_lane_s_own() -> None:
    c = _spec(_with("builder-claude", hosts=["self", "bob-laptop"]))
    hosts = {"self": co.Host(0), "bob-laptop": co.Host(3, ("codex",)), "eve-laptop": co.Host(9)}
    assert co.admit_spawn(_state(hosts=hosts), _ask("builder-codex", "api/a.py"), c).host == "bob-laptop"
    assert _reason(co.admit_spawn(_state(hosts=hosts), _ask("builder-claude"), c)) == "no_host"       # eve's is in no lane
    only_claude = {**hosts, "bob-laptop": co.Host(3, ("claude-code",))}
    assert _reason(co.admit_spawn(_state(hosts=only_claude), _ask("builder-codex", "api/a.py"), c)) == "no_host"


def test_a_lane_with_one_computer_is_not_held_back_by_its_size() -> None:
    small = {"self": co.Host(0), "bob-laptop": co.Host(0)}
    assert co.admit_spawn(_state(hosts=small), _ask("builder-claude"), _spec()).host == "self"
    assert _reason(co.admit_spawn(_state(hosts=small), _ask("builder-codex", "api/a.py"), _spec())) == "no_host"


def test_work_that_waits_for_others_keeps_its_files_and_not_its_place() -> None:
    c, six = _spec(), _live(6, "builder-codex")
    waits = dataclasses.replace(six[0], waits=True)
    assert isinstance(co.admit_spawn(_state(waits, *six[1:]), _ask("builder-codex", "api/new.py"), c), co.Admit)
    assert _reason(co.admit_spawn(_state(waits), _ask("builder-codex", "api/builder-codex0/x"), c)) == "paths_taken"


def test_who_leads_on_another_computer_takes_its_places_along() -> None:
    both = _with("helper", hosts=["bob-laptop"])
    c = _spec(both)
    hosts = {"self": co.Host(20), "bob-laptop": co.Host(5)}
    got = co.admit_spawn(_state(hosts=hosts), _ask("helper", "api/**"), c)
    # builder-claude may not run there, whoever leads
    assert (got.host, {k: n for k, (n, _) in got.aside.items()}) == ("bob-laptop", {"builder-codex": 4})
    away = _live(1, "helper", "api/**", host="bob-laptop", aside=got.aside)
    assert co.room(_state(*away, hosts=hosts), c, "builder-codex") == 2
    assert co.tokens_taken(_state(*away), "builder-codex") == got.aside["builder-codex"][1] <= 750_000
    full = _state(*_live(6, "builder-codex", "z/{}"), hosts=hosts)
    assert _reason(co.admit_spawn(full, _ask("helper", "api/**"), c)) == "lane_cap"


def test_lanes_of_a_pool_lend_each_other_what_they_leave() -> None:
    body = _with("builder-codex", pool="build")
    body["lanes"]["builder-claude"] = {**body["lanes"]["builder-claude"], "pool": "build"}
    c, six = _spec(body), _live(6, "builder-codex")
    assert isinstance(co.admit_spawn(_state(*six), _ask("builder-codex", "api/new.py"), c), co.Admit)
    thirteen = _live(13, "builder-claude", "w/{}")
    assert co.room(_state(*six, *thirteen), c, "builder-codex") == 0


# ── commands ──

def _cmd(eff: sw.Effective, action: str, selector=None, **params):
    return sw.apply_command(eff, {"action": action, "swarm": "big", "spec_seq": 3, "doc_id": f"c{len(eff.applied)}", "selector": selector or {},
                                  "params": params})


def test_a_command_only_lowers_and_a_new_version_raises() -> None:
    eff = sw.effective(sw.parse_spec(SPEC, 3))
    codex = {"lane": "builder-codex"}
    for action, sel, params in (("scale_down", {}, {"agents": 10}), ("scale_down", codex, {"share": "20%"}), ("throttle", {}, {"run_tokens": 1_000_000}),
                                ("throttle", codex, {"tokens": 10}), ("scale_down", codex, {"hosts": ["self"]}),
                                ("scale_down", codex, {"paths": ["api/v2/**"]}), ("scale_down", {}, {"spawns_total": 30}),
                                ("scale_down", {"lane": "reviewer"}, {"min": 0})):
        eff = _cmd(eff, action, sel, **params)
        assert isinstance(eff, sw.Effective), eff.reason
    c = eff.composition
    assert (c.agents, c.run_tokens, c.spawns_total, co.lane_caps(c)["builder-codex"], co.lane_tokens(c, "builder-codex")) == (10, 1_000_000, 30, 2, 100_000)
    assert (c.lanes["builder-codex"].hosts, c.lanes["builder-codex"].paths) == (("self",), ("api/v2/**",))
    for action, sel, params in (("scale_down", codex, {"share": 30}), ("scale_down", {}, {"agents": 11}), ("throttle", codex, {"tokens": 25}),
                                ("scale_down", codex, {"hosts": ["self", "bob-laptop"]}), ("scale_down", codex, {"paths": ["api/**"]})):
        got = _cmd(eff, action, sel, **params)
        assert isinstance(got, Refusal) and "rejected_widening" in got.reason, params
    assert isinstance(_cmd(eff, "throttle", codex, share=5), Refusal)             # not what throttle lowers
    more = sw.effective(sw.parse_spec(_with("builder-codex", share=50), 4))
    assert co.lane_caps(more.composition)["builder-codex"] == 10


def test_a_lowered_ceiling_ends_nobody_and_a_narrowed_lane_does() -> None:
    six = _live(6, "builder-codex")
    eff = _cmd(sw.effective(sw.parse_spec(SPEC, 3)), "scale_down", {"lane": "builder-codex"}, share=10)
    assert all(co.stands(_state(*six), eff.composition, x) is None for x in six)
    assert _reason(co.admit_spawn(_state(*six[:2]), _ask("builder-codex", "api/n.py"), eff.composition)) == "lane_cap"
    there = _live(1, "builder-codex", host="bob-laptop")[0]
    assert co.stands(_state(there), eff.composition, there) is None
    eff = _cmd(eff, "scale_down", {"lane": "builder-codex"}, hosts=["self"], paths=["api/v2/**"])
    assert _reason(co.stands(_state(there), eff.composition, there)) == "lane_paths"
    v2 = dataclasses.replace(there, paths=("api/v2/a.py",))
    assert _reason(co.stands(_state(v2), eff.composition, v2)) == "no_host"


def test_a_held_lane_starts_nobody() -> None:
    eff = _cmd(sw.effective(sw.parse_spec(SPEC, 3)), "pause", {"lane": "builder-codex"})
    assert eff.lane_held == {"builder-codex": {"pause"}}
    assert _reason(co.admit_spawn(_state(held=frozenset(eff.lane_held)), _ask("builder-codex", "api/a.py"), eff.composition)) == "lane_held"
    assert isinstance(_cmd(eff, "pause", {"lane": "nobody"}), Refusal)


def test_the_org_s_ceiling_is_over_whom_a_lead_starts() -> None:
    eff = sw.effective(sw.parse_spec(SPEC, 3))
    got = sw.cap(eff, sw.parse_ceiling({"max_replicas_total": 12, "max_replicas_per_lane": 5, "tokens_total": 1_000_000, "runtimes": ["claude-code"]}))
    assert (got.composition.agents, got.composition.run_tokens) == (12, 1_000_000)
    assert co.lane_caps(got.composition) == {"builder-claude": 5, "builder-codex": 0, "reviewer": 1, "helper": 1}
    assert "builder-codex: runtime codex is not allowed" in got.capped
    assert co.lane_caps(eff.composition)["builder-codex"] == 6                    # the spec's own word stays


# ── the trace ──

def test_a_trace_made_again_comes_out_the_same() -> None:
    c, live, events = _spec(), [], []
    asks = [_ask("builder-codex", f"api/{i}.py") for i in range(8)] + [_ask("helper", "docs/**"), _ask("reviewer"), _ask("nobody")]
    asks += [_ask("builder-claude", "docs/a.md", parent="8", of="helper"), _ask("reviewer", parent="8", of="helper"), _ask("builder-claude", "migrations/1")]
    under = sw.cap(_cmd(sw.effective(sw.parse_spec(SPEC, 3)), "scale_down", {"lane": "reviewer"}, share=0, min=0), sw.parse_ceiling({"max_replicas_per_lane": 7}))
    for comp in (c, under.composition):
        for i, ask in enumerate(asks):
            state = _state(*live, hosts={"self": co.Host(20), "bob-laptop": co.Host(2)})
            got = co.admit_spawn(state, ask, comp)
            events += co.decided(state, ask, comp, got)
            if isinstance(got, co.Admit):
                live.append(co.Live(str(i), ask.parent, ask.lane, got.host, ask.paths, got.tokens, got.aside))
        live = []
    events = json.loads(json.dumps(events))
    assert {e["kind"] for e in events} >= {"SPAWN_ADMITTED", "SPAWN_REFUSED", "LANE_CAP_REACHED"}
    assert co.replay(events) == []
    first = next(e for e in events if e["kind"] == "SPAWN_ADMITTED")
    assert len(co.replay([{**first, "host": "bob-laptop"}])) == 1
    refused = next(e for e in events if e["kind"] == "SPAWN_REFUSED")
    assert len(co.replay([{**refused, "kind": "SPAWN_ADMITTED", "host": "self", "template": "x", "slice": 1, "aside": {}}])) == 1
