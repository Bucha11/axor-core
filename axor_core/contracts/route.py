"""The checkpoint route (plan C1, C1a): gates fixed before the run.

A route is the operator's signed configuration (O1 kind ``route``), pinned by
hash when the run starts. It names the gates the swarm must reach, in order;
between gates the swarm is free. A gate is reached only on what the world
shows (C2: a gate runner's signed result), never on a node's report.

``Gate``
  ``id``            unique in the route.
  ``after``         the gates that must be reached before this one's leg opens.
  ``world``         predicates over observed events (C2), all of which must
                    hold. A predicate's string arguments may name an output a
                    gate before it bound: ``{gate2.test}``, or ``{gate2.sha}``
                    for the commit that gate was reached at — or this gate's
                    own, as the node reports them, for the gate runner to check.
  ``outputs``       what this gate brings into being (a regression test, a new
                    file): the node names it when it reports, the world
                    predicate checks it, and later gates refer to it.
  ``goal``          what must be so there, in words, for who works towards it;
                    "" for none.
  ``context``       questions for the expectation probe (C3), each with the
                    answer its owner expects. Held out: the gate's author is
                    asked after its work, and never shown them before. A
                    question may say how it is answered (``schema``: yesno,
                    number, path, or enum of its ``choices``: never free
                    text) and that two readers of the task agree on its
                    answer (``sure``): a wrong answer to it holds the work.
  ``budget_calls``  the leg's tool-call budget; 0 = the run's.
  ``max_attempts``  how many of its heads may be refused before the leg waits for
                    its owner (a new version starts the count again).

The last gate is a human's: ``approved_by`` (C1a), a signed approval of the
exact diff — every other gate comes before it. A route changes only by a new
version the operator signs; commands only narrow (O3), so a leg's budget is
raised that way and no other.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

PREDICATE_KINDS = ("tests_pass", "test_fails_at_base", "file_exists", "commit_on",
                   "tool_result_matches", "judge", "approved_by")
OUTPUT_KINDS = ("test", "path", "text")
APPROVAL = "approved_by"
# a reference to a bound value: {gate.output}; "sha" is every gate's commit
REF = re.compile(r"\{([A-Za-z0-9_-]+)\.([A-Za-z0-9_-]+)\}")
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
SCHEMAS = ("", "yesno", "number", "path", "enum")     # "": as it was written, before schemas


@dataclass(frozen=True, eq=False)
class Predicate:
    kind: str
    args: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in PREDICATE_KINDS:
            raise ValueError(f"world predicate must be one of {PREDICATE_KINDS}, "
                             f"got {self.kind!r}")
        if not isinstance(self.args, Mapping):
            raise ValueError(f"predicate {self.kind}: arguments are a mapping")
        for k, v in self.args.items():
            if not isinstance(k, str) or isinstance(v, float) or \
                    not isinstance(v, (str, int, bool)) or \
                    (isinstance(v, int) and not -(2**53) < v < 2**53):
                raise ValueError(f"predicate {self.kind} argument {k!r}: strings, "
                                 "integers and booleans only")
        # pinned by hash: what was hashed cannot change underneath
        object.__setattr__(self, "args", MappingProxyType(dict(self.args)))

    def refs(self) -> list[tuple[str, str]]:
        return [m.groups() for v in self.args.values() if isinstance(v, str)
                for m in REF.finditer(v)]


@dataclass(frozen=True)
class OutputSpec:
    name: str
    kind: str = "path"

    def __post_init__(self) -> None:
        if not _ID.fullmatch(self.name) or self.name == "sha":
            raise ValueError(f"output name {self.name!r}: [A-Za-z0-9_-], not 'sha'")
        if self.kind not in OUTPUT_KINDS:
            raise ValueError(f"output kind must be one of {OUTPUT_KINDS}, got {self.kind!r}")


@dataclass(frozen=True)
class Ask:
    question: str
    answer: str
    schema: str = ""
    choices: tuple[str, ...] = ()
    sure: bool = False

    def __post_init__(self) -> None:
        if not self.question.strip() or not self.answer.strip() or \
                max(len(self.question), len(self.answer)) > 500 or \
                not (self.question + self.answer).isprintable():
            raise ValueError("a question and its expected answer are one line each, "
                             "1 to 500 characters")
        if self.schema not in SCHEMAS:
            raise ValueError(f"a question is answered as one of {SCHEMAS[1:]}, never free text")
        if (self.schema == "enum") != bool(self.choices):
            raise ValueError("an enum question, and only one, names its choices")
        if len(self.choices) > 20 or any(not c.strip() or len(c) > 100 or not c.isprintable()
                                         for c in self.choices) \
                or len(set(self.choices)) != len(self.choices):
            raise ValueError("up to 20 choices, each once, one line of 1 to 100 characters")
        if self.choices and self.answer not in self.choices:
            raise ValueError("the expected answer of an enum question is one of its choices")


@dataclass(frozen=True, eq=False)
class Gate:
    id: str
    world: tuple[Predicate, ...]
    after: tuple[str, ...] = ()
    outputs: tuple[OutputSpec, ...] = ()
    context: tuple[Ask, ...] = ()
    budget_calls: int = 0
    max_attempts: int = 5
    goal: str = ""

    def __post_init__(self) -> None:
        if not _ID.fullmatch(self.id):
            raise ValueError(f"gate id {self.id!r}: [A-Za-z0-9_-], at most 64")
        if len(self.goal) > 500 or not self.goal.isprintable():
            raise ValueError(f"gate {self.id}: its goal is one line, at most 500 characters")
        if not self.world:
            raise ValueError(f"gate {self.id}: a gate needs a world predicate")
        if self.budget_calls < 0 or self.max_attempts < 1:
            raise ValueError(f"gate {self.id}: budget_calls >= 0, max_attempts >= 1")
        names = [o.name for o in self.outputs]
        if len(set(names)) != len(names):
            raise ValueError(f"gate {self.id}: an output is declared twice")


@dataclass(frozen=True, eq=False)
class Route:
    route_id: str
    version: int
    gates: tuple[Gate, ...]

    def __post_init__(self) -> None:
        if not _ID.fullmatch(self.route_id) or self.version < 1:
            raise ValueError("a route needs an id and a version >= 1")
        ids = [g.id for g in self.gates]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("a route needs gates, each id once")
        seen: dict[str, Gate] = {}
        anc: dict[str, set[str]] = {}    # each gate's ancestors
        for g in self.gates:   # in order: a gate names only gates before it
            for a in g.after:
                if a not in seen:
                    raise ValueError(f"gate {g.id}: after {a!r}, which is not an earlier gate")
            before = anc[g.id] = set(g.after).union(*(anc[a] for a in g.after))
            here = {**seen, g.id: g}
            for gate, out in (r for p in g.world for r in p.refs()):
                # its own outputs too: what the node reports, the predicate checks
                if gate not in before and gate != g.id:
                    raise ValueError(f"gate {g.id}: {{{gate}.{out}}} is not a gate before it")
                if out != "sha" and out not in {o.name for o in here[gate].outputs}:
                    raise ValueError(f"gate {g.id}: gate {gate} declares no output {out!r}")
            seen[g.id] = g
        last = self.gates[-1]
        if len(last.world) != 1 or last.world[0].kind != APPROVAL:
            raise ValueError("the last gate is a human's: approved_by over the final diff, "
                             "and nothing else")
        if last.world[0].refs() or last.outputs:
            raise ValueError("the approval names its approver literally and binds nothing")
        if anc[last.id] != set(ids) - {last.id}:
            raise ValueError("every gate comes before the approval")
        if any(p.kind == APPROVAL for g in self.gates[:-1] for p in g.world):
            raise ValueError("approved_by is the last gate's")

    def gate(self, gate_id: str) -> Gate | None:
        return next((g for g in self.gates if g.id == gate_id), None)

    def body(self) -> dict:
        """The canonical form: what is signed and hashed."""
        return {"route_id": self.route_id, "version": self.version,
                "gates": [_gate_body(g) for g in self.gates]}

    @classmethod
    def from_body(cls, body: Mapping) -> Route:
        """Strict: a signed body is read as written, never coerced — two
        different bodies never come to one route."""
        try:
            body = _keys(body, _ROUTE_KEYS)
            return cls(_is(body["route_id"], str), _i(body["version"]), tuple(
                Gate(id=_is(g["id"], str),
                     world=tuple(Predicate(_is(p["kind"], str), _is(p.get("args", {}), Mapping))
                                 for p in _is(g["world"], list) if _keys(p, _PRED_KEYS)),
                     after=tuple(_is(a, str) for a in _is(g.get("after", []), list)),
                     outputs=tuple(OutputSpec(_is(o["name"], str), _is(o.get("kind", "path"), str))
                                   for o in _is(g.get("outputs", []), list)
                                   if _keys(o, _OUT_KEYS)),
                     context=tuple(Ask(_is(q["q"], str), _is(q["a"], str), _is(q.get("schema", ""), str),
                                       tuple(_is(c, str) for c in _is(q.get("choices", []), list)),
                                       _is(q.get("sure", False), bool))
                                   for q in _is(g.get("context", []), list)
                                   if _keys(q, _ASK_KEYS)),
                     budget_calls=_i(g.get("budget_calls", 0)),
                     max_attempts=_i(g.get("max_attempts", 5)),
                     goal=_is(g.get("goal", ""), str))
                for g in _is(body["gates"], list) if _keys(g, _GATE_KEYS)))
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"not a route: {type(exc).__name__} {exc}") from None


def _is(v: object, typ: type) -> Any:
    if not isinstance(v, typ):
        raise TypeError(f"{v!r} is not a {typ.__name__}")
    return v


def _i(v: object) -> int:
    # within 2^53: a JavaScript verifier hashes the same body to the same bytes
    if not isinstance(v, int) or isinstance(v, bool) or not -(2**53) < v < 2**53:
        raise TypeError(f"{v!r} is not an integer")
    return v


def _keys(m: Mapping, allowed: frozenset[str]) -> Mapping:
    """A misspelled field is refused, never ignored: a budget the operator
    thinks they raised is raised or the route is refused."""
    if not isinstance(m, Mapping):
        raise TypeError(f"{m!r} is not a mapping")
    extra = set(m) - allowed
    if extra:
        raise TypeError(f"unknown field(s) {sorted(extra)}")
    return m


_ROUTE_KEYS = frozenset({"route_id", "version", "gates"})
_GATE_KEYS = frozenset({"id", "after", "world", "outputs", "context", "budget_calls",
                        "max_attempts", "goal"})
_PRED_KEYS = frozenset({"kind", "args"})
_OUT_KEYS = frozenset({"name", "kind"})
_ASK_KEYS = frozenset({"q", "a", "schema", "choices", "sure"})


def _gate_body(g: Gate) -> dict:
    # what is not set is not written: a route signed before these were has the hash it had
    return {"id": g.id, "after": list(g.after),
            "world": [{"kind": p.kind, "args": dict(p.args)} for p in g.world],
            "outputs": [{"name": o.name, "kind": o.kind} for o in g.outputs],
            "budget_calls": g.budget_calls, "max_attempts": g.max_attempts,
            "context": [{"q": c.question, "a": c.answer, **({"schema": c.schema} if c.schema else {}),
                         **({"choices": list(c.choices)} if c.choices else {}),
                         **({"sure": True} if c.sure else {})} for c in g.context],
            **({"goal": g.goal} if g.goal else {})}
