"""What runs in a lane's slots: agent, provider, model — the lane's, or its cohort's."""
from __future__ import annotations

import pytest

from axor_core.kernel.swarm import SpecError, labels_match, parse_spec


def _doc(**lane) -> dict:
    return {"swarm": "s", "version": 1, "template": {"name": "t", "version": "v1"},
            "lanes": [{"name": "answers", "replicas": 4, **lane}],
            "pools": [{"name": "p", "hosts": ["h1"], "slots_per_host": 4}],
            "usd_total": 100, "usd_per_hour": 10, "gate_key": "00" * 32}


def test_a_lane_names_its_agent_provider_and_model_and_its_cohort_another() -> None:
    spec = parse_spec(_doc(agent="claude-code", provider="qwen", model="qwen3.7-max",
                           cohort_version="v2", cohort_share=50,
                           cohort_provider="openrouter", cohort_model="openai/gpt-x"))
    lane = spec.lanes[0]
    assert (lane.runtime.agent, lane.runtime.provider, lane.runtime.model) == (
        "claude-code", "qwen", "qwen3.7-max")
    # what the cohort does not name it keeps from the lane
    assert lane.cohort_runtime is not None
    assert (lane.cohort_runtime.agent, lane.cohort_runtime.provider,
            lane.cohort_runtime.model) == ("claude-code", "openrouter", "openai/gpt-x")


def test_slot_labels_carry_the_runtime_of_its_cohort_and_selectors_reach_them() -> None:
    from axor_core.kernel.swarm import Slot

    spec = parse_spec(_doc(agent="claude-code", provider="anthropic", model="claude-opus-5-5",
                           cohort_version="v2", cohort_share=50, cohort_agent="qwen-code",
                           cohort_provider="qwen", cohort_model="qwen3.7-plus"))
    base = Slot("answers", 0, 1, "answers/0#1", "h1", "v1").labels(spec)
    other = Slot("answers", 1, 1, "answers/1#1", "h1", "v2", cohort="v2").labels(spec)
    assert (base["agent"], base["provider"], base["model"]) == (
        "claude-code", "anthropic", "claude-opus-5-5")
    assert (other["agent"], other["provider"], other["model"]) == (
        "qwen-code", "qwen", "qwen3.7-plus")
    assert labels_match({"provider": "qwen"}, other) and not labels_match({"provider": "qwen"}, base)
    assert labels_match({"model": "claude-*"}, base)


def test_a_lane_without_a_runtime_leaves_it_to_the_host() -> None:
    lane = parse_spec(_doc()).lanes[0]
    assert (lane.runtime.agent, lane.runtime.provider, lane.runtime.model) == ("", "", "")
    assert lane.cohort_runtime is None


@pytest.mark.parametrize("lane, why", [
    ({"agent": "cursor"}, "agent"),
    ({"agent": "claude-code", "model": "x y"}, "model"),
    ({"agent": "claude-code", "provider": "Qwen!"}, "provider"),
    ({"model": "claude-opus-5-5"}, "need 'agent'"),
    ({"agent": "claude-code", "cohort_model": "m"}, "cohort_version"),
])
def test_a_runtime_that_is_not_one_is_refused(lane: dict, why: str) -> None:
    with pytest.raises(SpecError, match=why):
        parse_spec(_doc(**lane))


def test_the_signer_refuses_a_spawn_whose_runtime_is_not_the_lanes() -> None:
    from axor_core.kernel.swarm import Overrides, order_refusal

    spec = parse_spec(_doc(agent="claude-code", provider="qwen", model="qwen3.7-plus",
                           cohort_version="v2", cohort_share=50, cohort_model="qwen4-max"))

    def refusal(version: str, model: str) -> str | None:
        order = {"order": "spawn", "agent": "answers/0#1", "lane": "answers", "host": "h1",
                 "template_version": version,
                 "labels": {"agent": "claude-code", "provider": "qwen", "model": model}}
        return order_refusal(spec, Overrides(), order, now=100, plane_last_seen=100,
                             spawned={}, main_sha="", gate_signed=False)

    assert refusal("v1", "qwen3.7-plus") is None
    assert refusal("v2", "qwen4-max") is None
    assert "model" in str(refusal("v1", "qwen4-max"))       # the cohort's, on the lane's version
    assert "model" in str(refusal("v1", "claude-fable-5-2"))
