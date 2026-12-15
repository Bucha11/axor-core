"""The checkpoint route's rules (plan C1, C1a), pure.

The caller verifies every signed document against the org root first
(:func:`axor_core.kernel.org.chain_valid`) and passes what that gave — an
``Authority`` — with the document's body. Nothing here trusts a word a node,
its host or the parent wrote: a gate is reached on a gate runner's signed
result, a route changes on the operator's signed version, a run ends on a
human's signed approval of the exact final commit.

Everything is bound to one run: the route's owner (the namespace of the
operator who signed it), the run's id and the commit it started from. A
signed revision, result or approval names them, so none of them carries over
to another run, another route version or another owner's work.

Statement bodies (beyond O1's common fields):

* route — ``{kind: route, route: <Route.body()>}``, signed by an operator;
  a revision adds ``run_id`` and ``previous`` (the hash it replaces).
* gate result — ``{kind: gate_result, run_id, route_hash, gate, base_sha,
  head_sha, after: {gate: sha}, verdict: pass | fail, outputs: {name: value},
  checks: [...]}``, signed by a ``service:gate`` certificate of the route's
  owner (the gate runner, C2). ``after`` is the runner's word that
  ``head_sha`` descends from the commits the gates before were reached at.
* approval — ``{kind: approval, decision: approve, run_id, route_hash,
  base_sha, head_sha}``, signed by the route's owner (or the approver
  ``approved_by`` names, within it).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Mapping, Sequence

from axor_core.contracts.route import APPROVAL, REF, Predicate, Route
from axor_core.kernel.jcs import canonicalize
from axor_core.kernel.org import Authority, Refusal


def route_hash(route: Route) -> str:
    return "sha256:" + hashlib.sha256(canonicalize(route.body())).hexdigest()


def _within(namespace: str, owner: str) -> bool:
    return namespace == owner or namespace.startswith(owner + "/")


@dataclass(frozen=True)
class Pinned:
    """The route in force for one run: what was signed, its hash, whose it
    is, and the run it is pinned to."""
    route: Route
    hash: str
    namespace: str
    signer: str
    run_id: str
    base_sha: str


def _route_of(statement: Mapping, authority: object) -> Route | Refusal:
    if not isinstance(authority, Authority):
        return Refusal("a route is the operator's signed configuration; this one is not "
                       "signed under the org root")
    if authority.role != "operator" or statement.get("kind") != "route":
        return Refusal(f"a route is signed by an operator, not a {authority.role}")
    try:
        route = Route.from_body(statement.get("route") or {})
        route_hash(route)
    except (ValueError, OverflowError, UnicodeError) as exc:
        return Refusal(f"not a route: {exc}")
    return route


def pin(statement: Mapping, authority: object, run_id: str, base_sha: str) -> Pinned | Refusal:
    """The route a run starts under, pinned by hash in its root spawn event."""
    if not run_id or not base_sha:
        return Refusal("a route is pinned to a run and the commit it starts from")
    route = _route_of(statement, authority)
    if isinstance(route, Refusal):
        return route
    assert isinstance(authority, Authority)
    return Pinned(route, route_hash(route), authority.namespace, authority.signer,
                  run_id, base_sha)


def revise(pinned: Pinned, statement: Mapping, authority: object) -> Pinned | Refusal:
    """A new version of the pinned route, mid-run: only the route's owner
    signs one, for this run and over the version in force (a lead's proposal
    is a request for it, never a route). The only way to raise a leg's budget
    or attempts."""
    route = _route_of(statement, authority)
    if isinstance(route, Refusal):
        return route
    assert isinstance(authority, Authority)
    if authority.namespace != pinned.namespace:
        return Refusal(f"the route is {pinned.namespace}'s, not {authority.namespace}'s")
    if statement.get("run_id") != pinned.run_id or statement.get("previous") != pinned.hash:
        return Refusal("a revision names the run and the version it replaces")
    if route.route_id != pinned.route.route_id:
        return Refusal(f"a version of route {pinned.route.route_id}, not {route.route_id}")
    if route.version <= pinned.route.version:
        return Refusal(f"version {route.version} is not after {pinned.route.version}")
    return Pinned(route, route_hash(route), pinned.namespace, authority.signer,
                  pinned.run_id, pinned.base_sha)


def open_gates(route: Route, reached: Mapping[str, str]) -> list[str]:
    """The gates whose legs are open: every gate before them reached, they not."""
    return [g.id for g in route.gates
            if g.id not in reached and all(a in reached for a in g.after)]


def bind(predicate: Predicate, bound: Mapping[str, str]) -> Predicate | Refusal:
    """The predicate with every ``{gate.output}`` replaced by its bound value.
    An unbound reference refuses: a later gate never matches a name pattern."""
    missing: list[str] = []

    def sub(m: object) -> str:
        key = f"{m.group(1)}.{m.group(2)}"   # type: ignore[attr-defined]
        if key not in bound:
            missing.append(key)
            return ""
        return bound[key]

    args = {k: REF.sub(sub, v) if isinstance(v, str) else v
            for k, v in predicate.args.items()}
    if missing:
        return Refusal(f"{', '.join(sorted(set(missing)))} not bound")
    return Predicate(predicate.kind, args)


def accept_result(pinned: Pinned, reached: Mapping[str, str], record: Mapping,
                  authority: object) -> dict[str, str] | Refusal:
    """A gate runner's result for an open gate: the values it binds
    (``gate.sha`` and ``gate.<output>`` for each declared output) when it
    passed, a refusal otherwise. The record is the only way a gate is
    reached — a "passed" anyone else writes is a claim. ``reached``: gate id
    -> the commit it was reached at."""
    if not isinstance(authority, Authority) or authority.role != "service:gate":
        return Refusal("a gate is reached on the gate runner's signed result only")
    if not _within(authority.namespace, pinned.namespace):
        return Refusal(f"a gate runner of {authority.namespace}, not of the route's "
                       f"owner {pinned.namespace}")
    if record.get("kind") != "gate_result":
        return Refusal("not a gate result")
    if record.get("run_id") != pinned.run_id or record.get("route_hash") != pinned.hash:
        return Refusal("a result for another run, route or version")
    if record.get("base_sha") != pinned.base_sha:
        return Refusal("a result checked against another base")
    gate_id = record.get("gate")
    gate = pinned.route.gate(gate_id) if isinstance(gate_id, str) else None
    if gate is None:
        return Refusal(f"no gate {gate_id!r} in the route")
    if gate_id not in open_gates(pinned.route, reached):
        return Refusal(f"gate {gate_id} is not open")
    if any(p.kind == APPROVAL for p in gate.world):
        return Refusal("the approval gate is reached on a human's approval")
    if record.get("verdict") != "pass":
        return Refusal(f"gate {gate_id}: the world says {record.get('verdict')!r}")
    if record.get("after") != {a: reached[a] for a in gate.after}:
        return Refusal("the runner does not vouch the commit follows the gates before it")
    sha, outputs = record.get("head_sha"), record.get("outputs")
    if not isinstance(sha, str) or not sha or not isinstance(outputs, Mapping):
        return Refusal("a result names its commit and its outputs")
    declared = {o.name for o in gate.outputs}
    if set(outputs) != declared or not all(isinstance(v, str) and v
                                           for v in outputs.values()):
        return Refusal(f"gate {gate_id} declares outputs {sorted(declared)}")
    return {f"{gate_id}.sha": sha, **{f"{gate_id}.{k}": v for k, v in outputs.items()}}


def approval_holds(pinned: Pinned, approvals: Sequence[tuple[Mapping, object]],
                   final_sha: str) -> Refusal | None:
    """The run ends only on a human's signed approval of this run's final
    commit (C1a). "Return with comment" is not one: it reopens the leg before."""
    who = str(pinned.route.gates[-1].world[0].args.get("operator") or "")
    if not final_sha:
        return Refusal("no final commit to approve")
    for statement, authority in approvals:
        if not isinstance(authority, Authority) or \
                authority.role not in ("operator", "program_owner"):
            continue
        if not _within(authority.namespace, pinned.namespace) or \
                (who and authority.signer != who):
            continue
        if statement.get("kind") != "approval" or statement.get("decision") != "approve":
            continue
        if (statement.get("run_id"), statement.get("route_hash"), statement.get("base_sha"),
                statement.get("head_sha")) != (pinned.run_id, pinned.hash, pinned.base_sha,
                                               final_sha):
            continue
        return None
    return Refusal(f"no approval of {final_sha} in this run" + (f" by {who}" if who else ""))


def may_end(pinned: Pinned, reached: Mapping[str, str],
            approvals: Sequence[tuple[Mapping, object]], final_sha: str) -> Refusal | None:
    """Every gate before the approval reached, the final commit the one the
    gates just before the approval were reached at (nothing unchecked rides
    along), and that commit approved. ``reached``: gate id -> its commit."""
    before = [g.id for g in pinned.route.gates[:-1] if g.id not in reached]
    if before:
        return Refusal(f"gates not reached: {', '.join(before)}")
    last = pinned.route.gates[-1]
    if any(reached.get(a) != final_sha for a in last.after):
        return Refusal(f"{final_sha} is not the commit the gates before the approval "
                       "were reached at")
    return approval_holds(pinned, approvals, final_sha)
