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
  ``context``       questions for the expectation probes (C3). Held out: the
                    swarm sees the goals (:meth:`Route.goals`), never these.
  ``budget_calls``  the leg's tool-call budget; 0 = the run's.
  ``max_attempts``  how many times the leg may be retried.

The last gate is a human's: ``approved_by`` (C1a), a signed approval of the
exact diff — every other gate comes before it. A route changes only by a new
version the operator signs; commands only narrow (O3), so a leg's budget is
raised that way and no other.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

PREDICATE_KINDS = ("tests_pass", "test_fails_at_base", "file_exists", "commit_on",
                   "tool_result_matches", "judge", "approved_by")
OUTPUT_KINDS = ("test", "path", "text")
APPROVAL = "approved_by"
# a reference to a bound value: {gate.output}; "sha" is every gate's commit
REF = re.compile(r"\{([A-Za-z0-9_-]+)\.([A-Za-z0-9_-]+)\}")
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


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


@dataclass(frozen=True, eq=False)
class Gate:
    id: str
    world: tuple[Predicate, ...]
    after: tuple[str, ...] = ()
    outputs: tuple[OutputSpec, ...] = ()
    context: tuple[str, ...] = ()
    budget_calls: int = 0
    max_attempts: int = 1

    def __post_init__(self) -> None:
        if not _ID.fullmatch(self.id):
            raise ValueError(f"gate id {self.id!r}: [A-Za-z0-9_-], at most 64")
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
        for g in self.gates:   # in order: a gate names only gates before it
            for a in g.after:
                if a not in seen:
                    raise ValueError(f"gate {g.id}: after {a!r}, which is not an earlier gate")
            before = self.ancestors(g.id, seen)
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
        if self.ancestors(last.id) != set(ids) - {last.id}:
            raise ValueError("every gate comes before the approval")
        if any(p.kind == APPROVAL for g in self.gates[:-1] for p in g.world):
            raise ValueError("approved_by is the last gate's")

    def gate(self, gate_id: str) -> Gate | None:
        return next((g for g in self.gates if g.id == gate_id), None)

    def ancestors(self, gate_id: str, among: Mapping[str, Gate] | None = None) -> set[str]:
        by_id = dict(among) if among is not None else {g.id: g for g in self.gates}
        start = by_id.get(gate_id) or self.gate(gate_id)
        out: set[str] = set()
        todo = list(start.after) if start else []
        while todo:
            a = todo.pop()
            if a not in out:
                out.add(a)
                todo.extend(by_id[a].after)
        return out

    def body(self) -> dict:
        """The canonical form: what is signed and hashed."""
        return {"route_id": self.route_id, "version": self.version,
                "gates": [_gate_body(g, context=True) for g in self.gates]}

    def goals(self) -> dict:
        """What the swarm sees: the route without its context questions."""
        return {"route_id": self.route_id, "version": self.version,
                "gates": [_gate_body(g, context=False) for g in self.gates]}

    @classmethod
    def from_body(cls, body: Mapping) -> Route:
        """Strict: a signed body is read as written, never coerced — two
        different bodies never come to one route."""
        try:
            body = _keys(body, _ROUTE_KEYS)
            return cls(_s(body["route_id"]), _i(body["version"]), tuple(
                Gate(id=_s(g["id"]),
                     world=tuple(Predicate(_s(p["kind"]), _m(p.get("args", {})))
                                 for p in _l(g["world"]) if _keys(p, _PRED_KEYS)),
                     after=tuple(_s(a) for a in _l(g.get("after", []))),
                     outputs=tuple(OutputSpec(_s(o["name"]), _s(o.get("kind", "path")))
                                   for o in _l(g.get("outputs", [])) if _keys(o, _OUT_KEYS)),
                     context=tuple(_s(q) for q in _l(g.get("context", []))),
                     budget_calls=_i(g.get("budget_calls", 0)),
                     max_attempts=_i(g.get("max_attempts", 1)))
                for g in _l(body["gates"]) if _keys(g, _GATE_KEYS)))
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"not a route: {type(exc).__name__} {exc}") from None


def _s(v: object) -> str:
    if not isinstance(v, str):
        raise TypeError(f"{v!r} is not a string")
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
                        "max_attempts"})
_PRED_KEYS = frozenset({"kind", "args"})
_OUT_KEYS = frozenset({"name", "kind"})


def _l(v: object) -> list:
    if not isinstance(v, list):
        raise TypeError(f"{v!r} is not a list")
    return v


def _m(v: object) -> Mapping:
    if not isinstance(v, Mapping):
        raise TypeError(f"{v!r} is not a mapping")
    return v


def _gate_body(g: Gate, *, context: bool) -> dict:
    body = {"id": g.id, "after": list(g.after),
            "world": [{"kind": p.kind, "args": dict(p.args)} for p in g.world],
            "outputs": [{"name": o.name, "kind": o.kind} for o in g.outputs],
            "budget_calls": g.budget_calls, "max_attempts": g.max_attempts}
    if context:
        body["context"] = list(g.context)
    return body
