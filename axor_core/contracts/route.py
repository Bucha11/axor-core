"""The checkpoint route (plan phase 2b, C1/C1a).

A route is a list of gates fixed by the operator before the run. Each gate
says what must be true of the world (checked by a gate runner with its own
key, never from what an agent says) and of the agents' understanding
(expectation probes, run out of band) — never how to get there. Between
gates the swarm is free.

A route is signed configuration, not a command. A new signed version is the
only way to raise a leg's budget or attempts mid-run; commands only narrow.
The swarm sees each gate's goal and world checks; it never sees the context
questions (:meth:`Route.public_view`) — otherwise it learns the answers
instead of the state.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from axor_core.kernel.jcs import canonicalize

OUTPUT_KINDS = ("test", "file", "value")
ANSWER_SCHEMAS = ("path", "number", "enum", "yesno")


@dataclass(frozen=True)
class OutputSpec:
    """Something that does not exist before the run (a regression test, a new
    file). The node names it when it reports the gate; the gate runner verifies
    it; from then on later gates refer to it as ``{gate_id.name}``."""

    name: str
    kind: str = "value"
    # for a test: the reason class it must fail for at the base commit
    reason_class: str = ""

    def __post_init__(self) -> None:
        if self.kind not in OUTPUT_KINDS:
            raise ValueError(f"output kind must be one of {OUTPUT_KINDS}, got {self.kind!r}")


@dataclass(frozen=True)
class WorldCheck:
    """One predicate over observed events, run by the gate runner (axor-eval):
    ``tests_pass``, ``file_exists``, ``commit_on``, ``fails_at_base``,
    ``approved_by`` … ``args`` may refer to bound outputs: ``"{gate2.test}"``."""

    kind: str
    args: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "args": dict(self.args)}


@dataclass(frozen=True)
class Question:
    """A context question (C3). Held out: never shown to the swarm.

    ``expected`` written in the route, or None — then derived from what the gate
    runner observed (``derived_from`` names the world check)."""

    id: str
    text: str
    schema: str = "yesno"
    expected: str | None = None
    derived_from: str = ""

    def __post_init__(self) -> None:
        if self.schema not in ANSWER_SCHEMAS:
            raise ValueError(f"answer schema must be one of {ANSWER_SCHEMAS} (never free "
                             f"text), got {self.schema!r}")

    def to_dict(self) -> dict:
        return {"id": self.id, "text": self.text, "schema": self.schema,
                "expected": self.expected, "derived_from": self.derived_from}


@dataclass(frozen=True)
class Gate:
    id: str
    goal: str
    world: tuple[WorldCheck, ...] = ()
    outputs: tuple[OutputSpec, ...] = ()
    context: tuple[Question, ...] = ()
    after: tuple[str, ...] = ()
    # the budget of the leg that ENDS at this gate
    budget_calls: int | None = None
    max_attempts: int = 3
    candidates: int = 1

    def public(self) -> dict:
        """What the swarm may see: the goal, the world checks, the outputs it
        must name. Never the questions."""
        return {"id": self.id, "goal": self.goal, "after": list(self.after),
                "world": [w.to_dict() for w in self.world],
                "outputs": [{"name": o.name, "kind": o.kind} for o in self.outputs],
                "budget_calls": self.budget_calls, "max_attempts": self.max_attempts,
                "candidates": self.candidates}

    def to_dict(self) -> dict:
        return {**self.public(),
                "outputs": [{"name": o.name, "kind": o.kind,
                             "reason_class": o.reason_class} for o in self.outputs],
                "context": [q.to_dict() for q in self.context]}


@dataclass(frozen=True)
class Route:
    route_id: str
    version: int
    gates: tuple[Gate, ...]

    def __post_init__(self) -> None:
        ids = [g.id for g in self.gates]
        if len(set(ids)) != len(ids):
            raise ValueError("gate ids must be unique")
        seen: set[str] = set()
        for g in self.gates:
            missing = [a for a in g.after if a not in seen]
            if missing:
                raise ValueError(f"gate {g.id!r} comes after {missing}, not declared before it")
            seen.add(g.id)

    def gate(self, gate_id: str) -> Gate:
        for g in self.gates:
            if g.id == gate_id:
                return g
        raise KeyError(gate_id)

    def to_dict(self) -> dict:
        return {"route_id": self.route_id, "version": self.version,
                "gates": [g.to_dict() for g in self.gates]}

    def digest(self) -> str:
        return "sha256:" + hashlib.sha256(canonicalize(self.to_dict())).hexdigest()

    def public_view(self) -> dict:
        """The route as the swarm sees it — context questions held out."""
        return {"route_id": self.route_id, "version": self.version,
                "gates": [g.public() for g in self.gates]}


@dataclass(frozen=True)
class SignedRoute:
    """A route version signed by an operator. The only way a route changes."""

    route: Route
    operator: str
    signature: bytes
    algorithm: str

    def payload(self) -> bytes:
        return signing_payload(self.route, self.operator)


def signing_payload(route: Route, operator: str) -> bytes:
    return canonicalize({"route": route.to_dict(), "operator": operator})


@dataclass(frozen=True)
class GateResult:
    """The gate runner's signed record (C2). A gate is reached only on this;
    a "passed" from anyone else is a claim."""

    gate_id: str
    head_sha: str
    base_sha: str
    route_hash: str
    checks: tuple[tuple[str, bool, str], ...]   # (check, passed, detail)
    verdict: bool
    outputs: dict = field(default_factory=dict)   # name -> verified value
    changed_files: tuple[str, ...] = ()
    deck_hash: str = ""
    runner: str = ""
    signature: bytes = b""
    algorithm: str = ""

    def body(self) -> dict:
        return {"gate_id": self.gate_id, "head_sha": self.head_sha,
                "base_sha": self.base_sha, "route_hash": self.route_hash,
                "deck_hash": self.deck_hash,
                "checks": [list(c) for c in self.checks], "verdict": self.verdict,
                "outputs": dict(self.outputs), "changed_files": list(self.changed_files),
                "runner": self.runner}

    def payload(self) -> bytes:
        return canonicalize(self.body())


@dataclass(frozen=True)
class Approval:
    """``approved_by(operator, diff_sha)`` (C1a): a signed decision over one
    exact diff — an observed event, like a test run."""

    operator: str
    diff_sha: str
    decision: str            # "approve" | "return"
    comment: str = ""
    signature: bytes = b""
    algorithm: str = ""

    def payload(self) -> bytes:
        return canonicalize({"operator": self.operator, "diff_sha": self.diff_sha,
                             "decision": self.decision, "comment": self.comment})


ContextReading = str   # "expected" | "not_expected" | "off_course"


@dataclass(frozen=True)
class NodeReading:
    """What a node's answers to a gate's questions showed (C3, axor-probe)."""

    node_id: str
    reading: ContextReading
    answers: dict[str, Any] = field(default_factory=dict)


__all__ = ["OutputSpec", "WorldCheck", "Question", "Gate", "Route", "SignedRoute",
           "GateResult", "Approval", "NodeReading", "signing_payload",
           "OUTPUT_KINDS", "ANSWER_SCHEMAS"]
