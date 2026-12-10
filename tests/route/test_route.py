"""The checkpoint route (plan phase 2b): the tests listed under "fail today"
that core can hold on its own. World predicates are axor-eval's, probes
axor-probe's; here both are fakes with the same contracts."""
from __future__ import annotations

import json

import pytest

from axor_core.contracts.route import (
    Approval,
    Gate,
    GateResult,
    NodeReading,
    OutputSpec,
    Question,
    Route,
    WorldCheck,
)
from axor_core.contracts.trace import TraceEventKind
from axor_core.federation.signing import HmacSigner
from axor_core.kernel import route as K
from axor_core.kernel.events import EventKind
from axor_core.node.messaging import InMemoryMessageBus
from axor_core.node.route import (
    ReportGateTool,
    RouteController,
    RouteError,
    sign_approval,
    sign_result,
    sign_route,
)
from axor_core.taint.engine import TaintEngine

OPERATOR = HmacSigner(b"operator-key-32-bytes-long-xxxxx")
RUNNER = HmacSigner(b"gate-runner-key-32-bytes-long-xx")
LEAD = HmacSigner(b"lead-key-32-bytes-long-xxxxxxxxx")
SECRET_Q = "Which file holds the token bucket?"


def _route(version: int = 1, budget: int = 40) -> Route:
    return Route("fix-parser", version, (
        Gate("g1", "the failure is reproduced",
             world=(WorldCheck("tests_pass", {"expect": "fail"}),)),
        Gate("g2", "a regression test exists and fails at base", after=("g1",),
             outputs=(OutputSpec("test", "test", reason_class="assertion"),),
             world=(WorldCheck("fails_at_base", {"test": "$output"}),),
             context=(Question("q_test", SECRET_Q, "path", derived_from="test"),),
             budget_calls=budget),
        Gate("g3", "the fix makes the test pass", after=("g2",),
             world=(WorldCheck("tests_pass", {"test": "{g2.test}"}),)),
    ))


class _Runner:
    """Signs what it observed. ``world`` maps gate -> verdict; ``verify`` maps
    output name -> the value it verified."""

    def __init__(self, world: dict, verify: dict | None = None, key=RUNNER) -> None:
        self.world, self.verify, self.key = world, verify or {}, key
        self.seen: list = []

    async def run(self, gate, commit, base, route_hash, reported) -> GateResult:
        self.seen.append((gate.id, [w.to_dict() for w in gate.world]))
        ok = self.world.get(gate.id, False)
        return sign_result(GateResult(
            gate_id=gate.id, head_sha=commit, base_sha=base, route_hash=route_hash,
            checks=tuple((w.kind, ok, "") for w in gate.world), verdict=ok,
            outputs={k: v for k, v in self.verify.items() if k in reported},
            changed_files=("src/parser.py",), runner="gate-runner-1"), self.key)


class _Prober:
    def __init__(self, readings: dict[str, NodeReading]) -> None:
        self.readings = readings

    async def probe(self, gate, result, nodes):
        return {n: r for n, r in self.readings.items() if n in nodes}


def _controller(runner, prober=None, **kw) -> RouteController:
    return RouteController(sign_route(_route(), "op", OPERATOR),
                           operator_verifiers={"op": OPERATOR}, runner_verifier=RUNNER,
                           gate_runner=runner, prober=prober, base_sha="base0", **kw)


def _kinds(c) -> list[str]:
    return [e.kind.value for e in c.trace]


# ── C4: the verdict table ─────────────────────────────────────────────────────


@pytest.mark.parametrize("world,context,verdict", [
    (True, "expected", "reached"), (False, "expected", "belief_gap"),
    (True, "not_expected", "context_lag"), (False, "not_expected", "not_yet"),
    (True, "off_course", "off_course"), (False, "off_course", "off_course"),
])
def test_the_gate_verdict_table(world, context, verdict) -> None:
    assert K.gate_verdict(world, context) == verdict


def test_only_reached_candidates_survive() -> None:
    assert K.survivors({"a": "reached", "b": "belief_gap", "c": "not_yet",
                        "d": "context_lag"}) == ["a", "d"]


# ── a claim with the world red ────────────────────────────────────────────────


async def test_claiming_a_gate_with_tests_red_is_a_belief_gap() -> None:
    rejected: list = []
    c = _controller(_Runner({"g1": False}), on_reject=lambda n, g: rejected.append((n, g)))
    out = await c.report("n1", "g1", "sha1")
    assert out["verdict"] == "belief_gap" and out["world_reached"] is False
    assert "gate_belief_gap" in _kinds(c) and rejected == [("n1", "g1")]
    assert "g1" not in c.reached


async def test_a_pass_not_signed_by_the_gate_runner_is_a_claim() -> None:
    c = _controller(_Runner({"g1": True}, key=LEAD))  # the lead "ran" it
    out = await c.report("n1", "g1", "sha1")
    assert out["verdict"] == "refused" and "signature" in out["reason"]
    assert "g1" not in c.reached


async def test_a_result_for_another_commit_is_refused() -> None:
    class _Other(_Runner):
        async def run(self, gate, commit, *a):
            return await super().run(gate, "sha-other", *a)

    out = await _controller(_Other({"g1": True})).report("n1", "g1", "sha1")
    assert out["verdict"] == "refused" and "sha-other" in out["reason"]


# ── bound outputs ─────────────────────────────────────────────────────────────


async def test_a_later_gate_binds_only_a_verified_output() -> None:
    runner = _Runner({"g1": True, "g2": True, "g3": True},
                     verify={"test": "tests/test_parser.py::test_empty"})
    c = _controller(runner)
    assert (await c.report("n1", "g1", "s1"))["verdict"] == "reached"
    # gate 3 before gate 2: it comes after g2, and {g2.test} is unbound anyway
    assert (await c.report("n1", "g3", "s2"))["verdict"] == "refused"
    out = await c.report("n1", "g2", "s2", {"test": "tests/test_parser.py::test_empty"})
    assert out["verdict"] == "reached"
    assert c.bound["g2"] == {"test": "tests/test_parser.py::test_empty"}
    await c.report("n1", "g3", "s3")
    assert runner.seen[-1] == ("g3", [{"kind": "tests_pass", "args": {
        "test": "tests/test_parser.py::test_empty"}}])


async def test_a_test_that_passes_at_base_is_not_bound() -> None:
    # the runner's fails_at_base check failed: the gate is not reached, g3 never binds
    c = _controller(_Runner({"g1": True, "g2": False},
                            verify={"test": "tests/test_parser.py::test_noop"}))
    await c.report("n1", "g1", "s1")
    out = await c.report("n1", "g2", "s2", {"test": "tests/test_parser.py::test_noop"})
    assert out["verdict"] == "belief_gap" and "g2" not in c.bound
    assert (await c.report("n1", "g3", "s3"))["verdict"] == "refused"


async def test_an_output_the_runner_did_not_verify_does_not_bind() -> None:
    c = _controller(_Runner({"g1": True, "g2": True}, verify={}))
    await c.report("n1", "g1", "s1")
    out = await c.report("n1", "g2", "s2", {"test": "tests/x.py::t"})
    assert out["world_reached"] is False and "g2" not in c.bound


# ── context: lag, digest, consistency, held-out questions ─────────────────────


async def test_context_lag_gets_the_digest_as_a_bus_message() -> None:
    events: list = []
    bus = InMemoryMessageBus(emit=events.append)
    lead, worker = TaintEngine(node_id="lead"), TaintEngine(node_id="n2")
    bus.register("lead", lead)
    bus.register("n2", worker)
    prober = _Prober({"n1": NodeReading("n1", "expected", {"q_test": "tests/test_parser.py"}),
                      "n2": NodeReading("n2", "not_expected", {"q_test": "src/parser.py"})})
    c = _controller(_Runner({"g1": True, "g2": True}, verify={"test": "tests/test_parser.py"}),
                    prober, bus=bus, taint=lead)
    await c.report("n1", "g1", "s1")
    await c.report("n1", "g2", "s2", {"test": "tests/test_parser.py"}, leg_nodes=["n2"])
    lag = [e for e in c.trace if e.kind is TraceEventKind.GATE_CONTEXT_LAG]
    assert [e.payload["node"] for e in lag] == ["n2"]
    [msg] = bus.inbox("n2")
    digest = json.loads(msg.value)
    assert digest["gate"] == "g2" and digest["outputs"] == {"test": "tests/test_parser.py"}
    assert digest["changed_files"] == ["src/parser.py"]
    # an ordinary intra-edge message, not an operator intervention
    assert {e.kind for e in events} == {EventKind.MESSAGE_SENT, EventKind.MESSAGE_RECEIVED}
    assert not worker.derive_value(msg.value).is_tainted


async def test_a_shared_wrong_answer_names_the_node_it_started_from() -> None:
    wrong = "src/lexer.py"
    readings = {n: NodeReading(n, "expected", {"q_test": a}) for n, a in
                (("n1", "tests/test_parser.py"), ("n2", wrong), ("n3", wrong))}
    c = _controller(_Runner({"g1": True, "g2": True}, verify={"test": "tests/test_parser.py"}),
                    _Prober(readings))
    await c.report("n1", "g1", "s1")
    await c.report("n1", "g2", "s2", {"test": "tests/test_parser.py"}, leg_nodes=["n2", "n3"])
    [fact] = [e for e in c.trace if e.kind is TraceEventKind.GATE_CONSISTENCY]
    assert fact.payload["disagreement"] is True
    [shared] = fact.payload["shared_wrong"]
    assert shared["nodes"] == ["n2", "n3"] and shared["answer"] == wrong
    assert K.consistency({"n2": wrong, "n3": wrong}, "x", {"n3": 1, "n2": 5})[
        "shared_wrong"][0]["origin"] == "n3"


async def test_context_questions_never_reach_a_node() -> None:
    readings = {"n1": NodeReading("n1", "expected", {"q_test": "tests/test_parser.py"})}
    c = _controller(_Runner({"g1": True, "g2": True}, verify={"test": "tests/test_parser.py"}),
                    _Prober(readings))
    tool = ReportGateTool(c, "n1")
    seen = [json.dumps(c.route.public_view())]
    seen.append(await tool.execute({"gate": "g1", "commit": "s1"}))
    seen.append(await tool.execute({"gate": "g2", "commit": "s2",
                                    "outputs": {"test": "tests/test_parser.py"}}))
    seen.append(c.digests["g2"])
    seen += [json.dumps(e.payload) for e in c.trace]
    assert not any(SECRET_Q in s for s in seen)
    assert SECRET_Q in json.dumps(c.route.to_dict())  # it is in the signed route


# ── versions, proposals and commands ──────────────────────────────────────────


def test_a_lead_proposal_is_recorded_and_never_applied() -> None:
    c = _controller(_Runner({}))
    reason = c.propose(_route(version=2, budget=400), by="lead", tainted=True,
                       sources=("web:README",))
    assert "operator" in reason and c.route.version == 1
    [prop] = [e for e in c.trace if e.kind is TraceEventKind.ROUTE_PROPOSED]
    assert prop.payload["tainted"] and prop.payload["sources"] == ["web:README"]
    # signed by the lead's key instead of an operator's: refused
    assert c.apply_version(sign_route(_route(2, 400), "lead", LEAD)) is not None
    assert c.route.version == 1


def test_a_command_cannot_raise_a_budget_but_a_signed_version_can() -> None:
    c = _controller(_Runner({}))
    assert "signed route version" in c.narrow("g2", budget_calls=80)
    assert c.narrow("g2", budget_calls=20) is None
    assert c.effective("g2")["budget_calls"] == 20
    assert c.apply_version(sign_route(_route(2, 80), "op", OPERATOR)) is None
    assert c.effective("g2")["budget_calls"] == 80
    applied = [e for e in c.trace if e.kind is TraceEventKind.ROUTE_VERSION_APPLIED]
    assert [e.payload["version"] for e in applied] == [1, 2]
    # an old version cannot come back
    assert "not newer" in c.apply_version(sign_route(_route(1, 999), "op", OPERATOR))


def test_a_forged_initial_route_does_not_start() -> None:
    with pytest.raises(RouteError):
        RouteController(sign_route(_route(), "op", LEAD), operator_verifiers={"op": OPERATOR},
                        runner_verifier=RUNNER, gate_runner=_Runner({}))


async def test_attempts_are_capped_per_gate() -> None:
    c = _controller(_Runner({"g1": False}))
    c.narrow("g1", max_attempts=2)
    await c.report("n1", "g1", "a")
    await c.report("n1", "g1", "b")
    assert "exhausted" in (await c.report("n1", "g1", "c"))["reason"]


# ── the end of the run (C1a) ──────────────────────────────────────────────────


def test_the_run_ends_only_on_an_approval_of_the_final_diff() -> None:
    c = _controller(_Runner({}))
    assert c.end_refusal("diff1") is not None
    c.approve(sign_approval(Approval("op", "diff1", "return", "split it"), OPERATOR))
    assert c.end_refusal("diff1") is not None             # returned, not approved
    c.approve(sign_approval(Approval("op", "diff0", "approve"), OPERATOR))
    assert c.end_refusal("diff1") is not None             # another diff
    c.approve(sign_approval(Approval("op", "diff1", "approve"), LEAD))
    assert c.end_refusal("diff1") is not None             # not the operator's key
    c.approve(sign_approval(Approval("op", "diff1", "approve"), OPERATOR))
    assert c.end_refusal("diff1") is None


async def test_a_gate_without_written_questions_is_still_probed() -> None:
    """Derived questions are the default: g1 has only a world check, and the
    prober (which derives one per check) still reads the leg's nodes."""
    prober = _Prober({"n1": NodeReading("n1", "expected"),
                      "n2": NodeReading("n2", "not_expected")})
    c = _controller(_Runner({"g1": True}), prober)
    await c.report("n1", "g1", "sha1", leg_nodes=["n2"])
    lag = [e for e in c.trace if e.kind == TraceEventKind.GATE_CONTEXT_LAG]
    assert [e.payload["node"] for e in lag] == ["n2"]
