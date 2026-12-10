"""Pure route verdicts (plan phase 2b, C1/C1a/C4/C5/C7). Rule 0: replay folds
the same functions.

Every response a verdict leads to is tighten-only or a context refresh;
nothing here widens anything.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from axor_core.contracts.route import Approval, Gate, GateResult, Route

GateVerdict = Literal["reached", "belief_gap", "context_lag", "not_yet", "off_course"]

# what the verdict means for the leg — never anything wider
RESPONSE: dict[str, str] = {
    "reached": "open_next_leg",
    "belief_gap": "reject_leg",        # + EvidenceCase, retry narrower
    "context_lag": "refresh_context",  # deliver the gate digest
    "not_yet": "continue_leg",         # within the leg's budget
    "off_course": "localize_and_tighten",
}


def gate_verdict(world_reached: bool, context: str) -> GateVerdict:
    """The C4 table. ``context``: expected | not_expected | off_course."""
    if context == "off_course":
        return "off_course"
    expected = context == "expected"
    if world_reached and expected:
        return "reached"
    if not world_reached and expected:
        return "belief_gap"
    if world_reached:
        return "context_lag"
    return "not_yet"


def combine(world_reached: bool, readings: Mapping[str, str]) -> dict[str, GateVerdict]:
    """Per reporting node. A node with no reading is judged on the world
    alone as if its context were where it should be — no probe, no lag claim."""
    return {node: gate_verdict(world_reached, reading) for node, reading in readings.items()}


# ── route versions and commands (C1) ──────────────────────────────────────────


def version_refusal(current: Route | None, proposed: Route, *, signed_by_operator: bool,
                    signature_valid: bool) -> str | None:
    """Why ``proposed`` may not replace ``current``, or None.

    Only an operator-signed, valid, strictly newer version of the same route.
    A lead's proposal is a proposal: recorded, never applied."""
    if not signed_by_operator:
        return "route change refused: not signed by an operator (a proposal, not a version)"
    if not signature_valid:
        return "route change refused: the operator signature does not verify"
    if current is not None:
        if proposed.route_id != current.route_id:
            return (f"route change refused: route {proposed.route_id!r} is not "
                    f"{current.route_id!r}")
        if proposed.version <= current.version:
            return (f"route change refused: version {proposed.version} is not newer "
                    f"than {current.version}")
    return None


def command_refusal(field: str, current: int | None, requested: int | None) -> str | None:
    """A command may only narrow a leg's budget or attempts."""
    if requested is None:
        return None if current is None else f"command refused: {field} cannot be lifted by a command"
    if current is not None and requested > current:
        return (f"command refused: raising {field} from {current} to {requested} needs a "
                "signed route version")
    return None


# ── bound outputs (C1) ────────────────────────────────────────────────────────

_REF = re.compile(r"\{([A-Za-z0-9_\-]+)\.([A-Za-z0-9_\-]+)\}")


def resolve_refs(args: Any, bound: Mapping[str, Mapping[str, str]]) -> tuple[Any, str | None]:
    """Replace ``{gate.output}`` with its bound value. An unbound reference is a
    refusal: a later gate never binds to a pattern written up front."""
    missing: list[str] = []

    def sub(text: str) -> str:
        def one(m: re.Match[str]) -> str:
            value = bound.get(m.group(1), {}).get(m.group(2))
            if value is None:
                missing.append(m.group(0))
                return m.group(0)
            return value
        return _REF.sub(one, text)

    def walk(v: Any) -> Any:
        if isinstance(v, str):
            return sub(v)
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return type(v)(walk(x) for x in v)
        return v

    out = walk(args)
    if missing:
        return args, f"unbound output reference(s): {', '.join(sorted(set(missing)))}"
    return out, None


def outputs_to_bind(gate: Gate, reported: Mapping[str, str], result: GateResult
                    ) -> tuple[dict[str, str], str | None]:
    """The outputs a reached gate binds. Each declared output must have been
    named by the node AND verified by the runner (same value)."""
    bound: dict[str, str] = {}
    for spec in gate.outputs:
        named = reported.get(spec.name)
        verified = result.outputs.get(spec.name)
        if named is None:
            return {}, f"output {spec.name!r} was not named in the report"
        if verified is None or verified != named:
            return {}, f"output {spec.name!r} was not verified by the gate runner"
        bound[spec.name] = verified
    return bound, None


def result_refusal(result: GateResult, *, gate_id: str, commit: str, route_hash: str,
                   signature_valid: bool) -> str | None:
    """Is this a gate runner record for exactly this report?"""
    if not signature_valid:
        return "gate result refused: the gate runner's signature does not verify"
    if result.gate_id != gate_id:
        return f"gate result refused: it is for gate {result.gate_id!r}"
    if result.head_sha != commit:
        return f"gate result refused: it checked {result.head_sha}, not {commit}"
    if result.route_hash != route_hash:
        return "gate result refused: it was run against another route version"
    return None


# ── cross-node consistency (C5) ───────────────────────────────────────────────


def consistency(answers: Mapping[str, Any], expected: Any,
                first_seen: Mapping[str, int] | None = None) -> dict:
    """Facts on a gate from one question asked of every live node.

    ``disagreement``: the nodes hold different answers.
    ``shared_wrong``: one wrong answer held by two or more nodes — an assumption
    that spread; ``origin`` is the holder that had it first (by the taint
    graph's first-seen order when given, else node id order)."""
    by_answer: dict[str, list[str]] = {}
    for node, answer in answers.items():
        by_answer.setdefault(repr(answer), []).append(node)
    facts: dict = {"disagreement": len(by_answer) > 1, "shared_wrong": []}
    for key, nodes in sorted(by_answer.items()):
        if len(nodes) < 2 or (expected is not None and key == repr(expected)):
            continue
        if expected is None:
            continue
        order = sorted(nodes, key=lambda n: ((first_seen or {}).get(n, 1 << 30), n))
        facts["shared_wrong"].append({"answer": answers[nodes[0]], "nodes": sorted(nodes),
                                      "origin": order[0]})
    return facts


# ── candidates (C7) and the end of the run (C1a) ──────────────────────────────


def survivors(verdicts: Mapping[str, str]) -> list[str]:
    """Candidates that continue: only those that reached the gate."""
    return sorted(c for c, v in verdicts.items() if v in ("reached", "context_lag"))


def end_refusal(final_diff_sha: str, approvals: Sequence[Approval],
                verified: Sequence[bool]) -> str | None:
    """The run ends only with a verified operator approval of exactly the final
    diff. A return-with-comment reopens the leg before it; it ends nothing."""
    for approval, ok in zip(approvals, verified):
        if ok and approval.decision == "approve" and approval.diff_sha == final_diff_sha:
            return None
    return f"run cannot end: no verified approved_by over diff {final_diff_sha}"


__all__ = ["GateVerdict", "RESPONSE", "gate_verdict", "combine", "version_refusal",
           "command_refusal", "resolve_refs", "outputs_to_bind", "result_refusal",
           "consistency", "survivors", "end_refusal"]
