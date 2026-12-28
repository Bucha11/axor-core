"""The checkpoint route (plan C1, C1a): the contract and its pure rules, with
statements verified against a real org root (O1)."""
from __future__ import annotations

import pytest

pytest.importorskip("cryptography")

from axor_core.contracts.route import Ask, Gate, OutputSpec, Predicate, Route  # noqa: E402
from axor_core.federation import org as fo  # noqa: E402
from axor_core.kernel import org as ko  # noqa: E402
from axor_core.kernel import route as kr  # noqa: E402
from tests.kernel.test_org import NOW, ORG, Org  # noqa: E402


def bugfix(version: int = 1, budget: int = 50) -> Route:
    return Route("fix-42", version, (
        Gate("failing", (Predicate("test_fails_at_base", {"test": "{failing.test}"}),),
             outputs=(OutputSpec("test", "test"),), context=(Ask("which test reproduces it?", "tests/t.py::t"),),
             budget_calls=budget),
        Gate("green", (Predicate("tests_pass", {"also": "{failing.test}"}),),
             after=("failing",)),
        Gate("approved", (Predicate("approved_by", {"operator": "ada"}),), after=("green",)),
    ))


class Run(Org):
    def __init__(self) -> None:
        super().__init__()
        self.gate_sk, gate_pk = fo.new_key()
        self.gate = self.cert("gate-1", "runner", gate_pk, "service", issuer=("ada", "op-1"),
                              key=self.op_sk, service_kind="gate")
        self.bob_sk, bob_pk = fo.new_key()
        self.bob = self.cert("op-bob", "bob", bob_pk, "operator", issuer=("ada", "admin-1"),
                             key=self.admin_sk)
        self.bgate_sk, bgate_pk = fo.new_key()
        self.bgate = self.cert("gate-bob", "runner-b", bgate_pk, "service",
                               issuer=("bob", "op-bob"), key=self.bob_sk, service_kind="gate")
        self.lead_sk, lead_pk = fo.new_key()
        self.swarm = self.cert("sw-1", "lead", lead_pk, "service", issuer=("ada", "op-1"),
                               key=self.op_sk, service_kind="swarm")
        self._seq = 0

    def stmt(self, kind, chain, key, **body):
        self._seq += 1
        owner = "bob" if chain[1] is self.bob else "ada"
        doc = fo.sign({"kind": kind, "org": ORG, "doc_id": f"{kind}/{self._seq}",
                       "seq": self._seq, "issued_at": NOW - 60, "not_after": NOW + 3600,
                       "namespace": f"operator/{owner}/run", **body}, key)
        return doc["body"], ko.chain_valid(self.root(), chain, doc, NOW, None, fo.verify)

    def signer(self, by):
        return {"op": ([self.admin, self.op], self.op_sk),
                "lead": ([self.admin, self.op, self.swarm], self.lead_sk),
                "gate": ([self.admin, self.op, self.gate], self.gate_sk),
                "bob": ([self.admin, self.bob], self.bob_sk),
                "bobgate": ([self.admin, self.bob, self.bgate], self.bgate_sk)}[by]

    def route(self, route: Route, by: str = "op", **more):
        return self.stmt("route", *self.signer(by), route=route.body(), **more)

    def revision(self, pinned, route: Route, by="op", run_id=None):
        return self.route(route, by, run_id=run_id or pinned.run_id, previous=pinned.hash)

    def result(self, pinned, gate, sha="c1", verdict="pass", outputs=None, by="gate",
               after=None, run_id=None, base="b0"):
        return self.stmt("gate_result", *self.signer(by), run_id=run_id or pinned.run_id,
                         route_hash=pinned.hash, gate=gate, head_sha=sha, base_sha=base,
                         verdict=verdict, after=after or {},
                         outputs=outputs if outputs is not None else {})

    def approval(self, pinned, sha, by="op", run_id=None, decision="approve"):
        return self.stmt("approval", *self.signer(by), decision=decision,
                         run_id=run_id or pinned.run_id, route_hash=pinned.hash,
                         base_sha=pinned.base_sha, head_sha=sha)


def _pinned(run: Run, route: Route | None = None, run_id="run-1") -> kr.Pinned:
    got = kr.pin(*run.route(route or bugfix()), run_id, "b0")
    assert isinstance(got, kr.Pinned), got
    return got


def test_a_route_ends_in_a_human_approval_and_names_only_earlier_outputs() -> None:
    with pytest.raises(ValueError, match="last gate is a human"):
        Route("r", 1, (Gate("g", (Predicate("tests_pass"),)),))
    with pytest.raises(ValueError, match="and nothing else"):
        Route("r", 1, (Gate("g", (Predicate("tests_pass"),)),
                       Gate("h", (Predicate("approved_by", {"operator": "ada"}),
                                  Predicate("approved_by", {"operator": "bob"})),
                            after=("g",))))
    with pytest.raises(ValueError, match="not a gate before"):
        Route("r", 1, (Gate("g", (Predicate("tests_pass", {"t": "{h.test}"}),)),
                       Gate("h", (Predicate("approved_by"),), after=("g",),
                            outputs=(OutputSpec("test"),))))
    with pytest.raises(ValueError, match="declares no output"):
        Route("r", 1, (Gate("g", (Predicate("tests_pass"),)),
                       Gate("h", (Predicate("approved_by", {"d": "{g.test}"}),),
                            after=("g",))))
    with pytest.raises(ValueError, match="every gate comes before"):
        Route("r", 1, (Gate("g", (Predicate("tests_pass"),)),
                       Gate("h", (Predicate("approved_by"),))))
    assert Route.from_body(bugfix().body()).body() == bugfix().body()


def test_the_route_is_pinned_by_hash_from_the_operators_signed_version() -> None:
    run = Run()
    pinned = _pinned(run)
    assert pinned.hash == kr.route_hash(bugfix()) and pinned.namespace == "operator/ada"
    assert kr.route_hash(bugfix(budget=51)) != pinned.hash


def test_the_lead_proposing_a_route_change_is_refused_without_the_operator() -> None:
    """Plan C1: a lead that read a poisoned README proposes a route change."""
    run = Run()
    pinned = _pinned(run)
    got = kr.revise(pinned, *run.revision(pinned, bugfix(version=2, budget=500), by="lead"))
    assert isinstance(got, ko.Refusal)
    unsigned = kr.revise(pinned, {"kind": "route", "route": bugfix(2, 500).body()}, None)
    assert isinstance(unsigned, ko.Refusal) and "not signed" in unsigned.reason


def test_a_signed_route_version_raises_a_legs_budget() -> None:
    run = Run()
    pinned = _pinned(run)
    got = kr.revise(pinned, *run.revision(pinned, bugfix(version=2, budget=500)))
    assert isinstance(got, kr.Pinned) and got.route.gates[0].budget_calls == 500
    same = kr.revise(got, *run.revision(got, bugfix(version=2, budget=900)))
    assert isinstance(same, ko.Refusal) and "not after" in same.reason


def test_a_gate_is_reached_only_on_the_gate_runners_signed_result() -> None:
    run = Run()
    pinned = _pinned(run)
    claim = kr.accept_result(pinned, {}, *run.result(pinned, "failing",
                                                     outputs={"test": "t::x"}, by="op"))
    assert isinstance(claim, ko.Refusal)
    red = kr.accept_result(pinned, {}, *run.result(pinned, "failing", verdict="fail",
                                                   outputs={"test": "t::x"}))
    assert isinstance(red, ko.Refusal)
    bound = kr.accept_result(pinned, {}, *run.result(pinned, "failing",
                                                     outputs={"test": "t::x"}))
    assert bound == {"failing.sha": "c1", "failing.test": "t::x"}


def test_a_later_gate_binds_only_what_an_earlier_gate_was_reached_with() -> None:
    """Plan C1: gate 3 refers to {gate2.test}; gate 2 never reached, it never binds."""
    run = Run()
    pinned = _pinned(run)
    early = kr.accept_result(pinned, {}, *run.result(pinned, "green"))
    assert isinstance(early, ko.Refusal) and "not open" in early.reason


def test_a_result_for_another_route_version_or_undeclared_outputs_is_refused() -> None:
    run = Run()
    pinned = _pinned(run)
    v2 = kr.revise(pinned, *run.revision(pinned, bugfix(version=2)))
    stale = kr.accept_result(v2, {}, *run.result(pinned, "failing", outputs={"test": "t"}))
    assert isinstance(stale, ko.Refusal) and "another run, route" in stale.reason
    extra = kr.accept_result(pinned, {}, *run.result(pinned, "failing",
                                                     outputs={"test": "t", "x": "y"}))
    assert isinstance(extra, ko.Refusal)


def test_the_run_cannot_end_without_an_approval_of_the_final_diff() -> None:
    """Plan C1a."""
    run = Run()
    pinned = _pinned(run)
    reached = {"failing": "c1", "green": "c2"}
    ok = run.approval(pinned, "c2")
    assert isinstance(kr.may_end(pinned, {"failing": "c1"}, [ok], "c2"), ko.Refusal)
    assert isinstance(kr.may_end(pinned, reached, [], "c2"), ko.Refusal)
    assert isinstance(kr.may_end(pinned, reached, [run.approval(pinned, "c1")], "c2"),
                      ko.Refusal)
    # a commit the gates did not check does not ride along on an approval
    assert isinstance(kr.may_end(pinned, reached, [run.approval(pinned, "c3")], "c3"),
                      ko.Refusal)
    for bad in (run.approval(pinned, "c2", by="lead"), run.approval(pinned, "c2", by="bob"),
                run.approval(pinned, "c2", run_id="run-2"),
                run.approval(pinned, "c2", decision="return")):
        assert isinstance(kr.may_end(pinned, reached, [bad], "c2"), ko.Refusal)
    assert kr.may_end(pinned, reached, [ok], "c2") is None


def test_the_approval_gate_is_never_reached_on_a_gate_result() -> None:
    run = Run()
    pinned = _pinned(run)
    got = kr.accept_result(pinned, {"failing": "c1", "green": "c2"},
                           *run.result(pinned, "approved", sha="c2", after={"green": "c2"}))
    assert isinstance(got, ko.Refusal)


def test_another_operators_gate_runner_never_reaches_this_route() -> None:
    run = Run()
    pinned = _pinned(run)
    got = kr.accept_result(pinned, {}, *run.result(pinned, "failing", outputs={"test": "t"},
                                                   by="bobgate"))
    assert isinstance(got, ko.Refusal) and "not of the route's owner" in got.reason


def test_a_result_names_its_run_base_and_the_gates_before() -> None:
    run = Run()
    pinned = _pinned(run)
    for kw in ({"run_id": "run-2"}, {"base": "b9"}):
        got = kr.accept_result(pinned, {}, *run.result(pinned, "failing",
                                                       outputs={"test": "t"}, **kw))
        assert isinstance(got, ko.Refusal)
    reached = {"failing": "c1"}
    stray = kr.accept_result(pinned, reached, *run.result(pinned, "green", sha="c2",
                                                          after={"failing": "c0"}))
    assert isinstance(stray, ko.Refusal) and "vouch" in stray.reason
    ok = kr.accept_result(pinned, reached, *run.result(pinned, "green", sha="c2",
                                                       after={"failing": "c1"}))
    assert ok == {"green.sha": "c2"}


def test_a_signed_revision_does_not_carry_over_to_another_run() -> None:
    run = Run()
    a, b = _pinned(run, run_id="run-a"), _pinned(run, run_id="run-b")
    for_a = run.revision(a, bugfix(version=2, budget=10**9))
    assert isinstance(kr.revise(a, *for_a), kr.Pinned)
    assert isinstance(kr.revise(b, *for_a), ko.Refusal)


def test_a_malformed_route_body_is_refused_not_raised() -> None:
    run = Run()
    for body in ({**bugfix().body(), "version": True}, {**bugfix().body(), "route_id": None},
                 {**bugfix().body(), "gates": "x"}):
        got = kr.pin({"kind": "route", "route": body}, run.route(bugfix())[1], "r", "b0")
        assert isinstance(got, ko.Refusal), body


def test_an_unknown_field_or_an_unsafe_integer_refuses_the_route() -> None:
    run = Run()
    body = bugfix().body()
    typo = {**body, "gates": [{**body["gates"][0], "budget": 999}, *body["gates"][1:]]}
    for bad in (typo, {**body, "version": 2**80}):
        got = kr.pin({"kind": "route", "route": bad}, run.route(bugfix())[1], "r", "b0")
        assert isinstance(got, ko.Refusal)


@pytest.mark.parametrize("reached,believes,on_course,verdict", [
    (True, True, True, "progress"), (False, True, True, "belief_gap"),
    (True, False, True, "context_lag"), (False, False, True, "not_yet"),
    (True, True, False, "off_course"), (False, False, False, "off_course"),
    (True, None, None, "progress"), (False, None, None, "not_yet")])
def test_c4_the_gate_verdict_sets_the_world_against_the_agent_s_context(
        reached, believes, on_course, verdict):
    assert kr.gate_verdict(reached, believes, on_course) == verdict


def test_bind_puts_bound_values_in_and_refuses_an_unbound_one():
    p = Predicate("tests_pass", {"command": "pytest {repro.test}", "weakening_ok": True})
    got = kr.bind(p, {"repro.test": "tests/test_a.py::test_x"})
    assert dict(got.args) == {"command": "pytest tests/test_a.py::test_x", "weakening_ok": True}
    assert isinstance(kr.bind(p, {}), ko.Refusal)


def test_a_checkpoint_says_its_goal_and_how_its_questions_are_answered_and_old_routes_keep_their_hash() -> None:
    old = bugfix()
    assert "goal" not in old.body()["gates"][0] and set(old.body()["gates"][0]["context"][0]) == {"q", "a"}
    # as a route signed before goals and schemas were written: the same bytes, the same hash
    assert kr.route_hash(Route.from_body(old.body())) == kr.route_hash(old)
    new = Route("fix-42", 2, (
        Gate("rule", (Predicate("tests_pass"),), goal="an order from 100 costs 10% less", context=(
            Ask("Does an order of exactly 100 get it?", "no", "yesno", sure=True),
            Ask("Which rounding?", "down", "enum", ("down", "up", "half"))), max_attempts=3),
        Gate("approved", (Predicate("approved_by", {"operator": "ada"}),), after=("rule",)),
    ))
    body = new.body()
    assert body["gates"][0]["goal"] == "an order from 100 costs 10% less"
    assert body["gates"][0]["context"] == [{"q": "Does an order of exactly 100 get it?", "a": "no", "schema": "yesno", "sure": True},
                                           {"q": "Which rounding?", "a": "down", "schema": "enum", "choices": ["down", "up", "half"]}]
    assert Route.from_body(body).body() == body and kr.route_hash(Route.from_body(body)) == kr.route_hash(new)
    for bad, why in (({"schema": "text"}, "never free text"), ({"schema": "enum"}, "names its choices"),
                     ({"schema": "yesno", "choices": ["a"]}, "names its choices"),
                     ({"schema": "enum", "choices": ["up", "up"]}, "each once"),
                     ({"schema": "enum", "choices": ["up"]}, "one of its choices")):
        with pytest.raises(ValueError, match=why):
            Ask("q?", "down", bad.get("schema", ""), tuple(bad.get("choices", ())))
    with pytest.raises(ValueError, match="one line"):
        Gate("g", (Predicate("tests_pass"),), goal="two\nlines")
    with pytest.raises(ValueError, match="unknown field"):
        Route.from_body({**body, "gates": [{**body["gates"][0], "sure": True}, body["gates"][1]]})
