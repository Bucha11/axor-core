"""Runtime of the checkpoint route (plan phase 2b): orchestration around the
pure verdicts in :mod:`axor_core.kernel.route`; nothing here decides.

* the route is an operator-signed version; only a newer signed version changes
  it — a lead's proposal is recorded, never applied; commands only narrow;
* a node reports a gate with ``report_gate(gate, commit, outputs)`` — a claim;
* the gate runner (its own key, a clean fetch of the commit; axor-eval) returns
  a signed record; only that record says the world reached the gate;
* expectation probes (axor-probe) read each node's context out of band; their
  questions are held out and never reach a node;
* the verdict per node (C4), cross-node facts (C5), surviving candidates (C7);
* a reached gate binds its outputs and sends a digest of deterministic facts to
  the next leg as an ordinary bus message (C6) — not an operator injection;
* the run ends only on a verified ``approved_by`` over the final diff (C1a).
"""
from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Protocol

from axor_core.capability.executor import ToolHandler
from axor_core.contracts.route import (
    Approval,
    Gate,
    GateResult,
    NodeReading,
    Route,
    SignedRoute,
    WorldCheck,
)
from axor_core.contracts.trace import TraceEvent, TraceEventKind
from axor_core.federation.signing import Verifier
from axor_core.kernel import route as K
from axor_core.kernel.jcs import canonicalize


class RouteError(ValueError):
    pass


class GateRunner(Protocol):
    """Runs a gate's world checks on a clean fetch of ``commit`` (axor-eval)."""

    async def run(self, gate: Gate, commit: str, base: str, route_hash: str,
                  reported: Mapping[str, str]) -> GateResult: ...


class Prober(Protocol):
    """Asks each node the gate's held-out questions on a snapshot copy of its
    context and reads the answers structurally (axor-probe, C3)."""

    async def probe(self, gate: Gate, result: GateResult,
                    nodes: list[str]) -> dict[str, NodeReading]: ...


def _verify(verifier: Verifier | None, algorithm: str, payload: bytes, sig: bytes) -> bool:
    return bool(verifier is not None and algorithm == verifier.algorithm
                and sig and verifier.verify(payload, sig))


class RouteController:
    def __init__(
        self,
        signed: SignedRoute,
        *,
        operator_verifiers: Mapping[str, Verifier],
        runner_verifier: Verifier,
        gate_runner: GateRunner,
        prober: Prober | None = None,
        base_sha: str = "",
        node_id: str = "lead",
        trace: list | None = None,
        bus: Any = None,
        taint: Any = None,
        on_reject: Callable[[str, str], Any] | None = None,
    ) -> None:
        self._operators = dict(operator_verifiers)
        self._runner_verifier = runner_verifier
        self._gate_runner = gate_runner
        self._prober = prober
        self.base_sha = base_sha
        self.node_id = node_id
        self.trace = trace if trace is not None else []
        self._bus, self._taint = bus, taint
        self._on_reject = on_reject
        self.route: Route | None = None
        refusal = self.apply_version(signed)
        if refusal is not None:
            raise RouteError(refusal)
        self.bound: dict[str, dict[str, str]] = {}
        self.reached: dict[str, GateResult] = {}
        self.attempts: dict[str, int] = {}
        self._narrowed: dict[str, dict[str, int | None]] = {}
        self.approvals: list[tuple[Approval, bool]] = []
        self.digests: dict[str, str] = {}

    # ── trace ────────────────────────────────────────────────────────────────

    def _emit(self, kind: TraceEventKind, payload: dict) -> None:
        self.trace.append(TraceEvent(kind=kind, node_id=self.node_id,
                                     sequence=len(self.trace), payload=payload))

    @property
    def route_hash(self) -> str:
        assert self.route is not None
        return self.route.digest()

    # ── versions, proposals, commands (C1) ───────────────────────────────────

    def apply_version(self, signed: SignedRoute) -> str | None:
        verifier = self._operators.get(signed.operator)
        valid = _verify(verifier, signed.algorithm, signed.payload(), signed.signature)
        refusal = K.version_refusal(self.route, signed.route,
                                    signed_by_operator=verifier is not None,
                                    signature_valid=valid)
        if refusal is not None:
            self._emit(TraceEventKind.ROUTE_CHANGE_REFUSED,
                       {"route_id": signed.route.route_id, "version": signed.route.version,
                        "by": signed.operator, "reason": refusal})
            return refusal
        previous = self.route
        self.route = signed.route
        # a new version supersedes narrowing commands made under the old one
        if previous is not None:
            self._narrowed = {}
        self._emit(TraceEventKind.ROUTE_VERSION_APPLIED,
                   {"route_id": signed.route.route_id, "version": signed.route.version,
                    "route_hash": signed.route.digest(), "by": signed.operator,
                    "previous_version": previous.version if previous else None})
        return None

    def propose(self, route: Route, *, by: str, tainted: bool,
                sources: tuple[str, ...] = ()) -> str:
        """A lead's replanning: recorded with its labels, never applied. An
        operator signs it into a version, or it stays a proposal."""
        self._emit(TraceEventKind.ROUTE_PROPOSED,
                   {"route_id": route.route_id, "version": route.version, "by": by,
                    "route_hash": route.digest(), "tainted": tainted,
                    "sources": list(sources)})
        return "proposed: needs an operator signature to become a route version"

    def narrow(self, gate_id: str, *, budget_calls: int | None = None,
               max_attempts: int | None = None) -> str | None:
        """A command on a leg: only ever narrower than the current value."""
        gate = self._gate(gate_id)
        current = self.effective(gate_id)
        for field, value in (("budget_calls", budget_calls), ("max_attempts", max_attempts)):
            if value is None:
                continue
            refusal = K.command_refusal(field, current[field], value)
            if refusal is not None:
                self._emit(TraceEventKind.ROUTE_CHANGE_REFUSED,
                           {"gate_id": gate.id, "field": field, "requested": value,
                            "reason": refusal})
                return refusal
            self._narrowed.setdefault(gate_id, {})[field] = value
        return None

    def effective(self, gate_id: str) -> dict[str, int | None]:
        gate = self._gate(gate_id)
        out: dict[str, int | None] = {"budget_calls": gate.budget_calls,
                                      "max_attempts": gate.max_attempts}
        out.update(self._narrowed.get(gate_id, {}))
        return out

    def _gate(self, gate_id: str) -> Gate:
        assert self.route is not None
        try:
            return self.route.gate(gate_id)
        except KeyError:
            raise RouteError(f"unknown gate {gate_id!r}") from None

    # ── reporting a gate ─────────────────────────────────────────────────────

    def _resolved(self, gate: Gate) -> tuple[Gate | None, str | None]:
        world: list[WorldCheck] = []
        for check in gate.world:
            args, missing = K.resolve_refs(check.args, self.bound)
            if missing is not None:
                return None, missing
            world.append(WorldCheck(check.kind, args))
        return Gate(id=gate.id, goal=gate.goal, world=tuple(world), outputs=gate.outputs,
                    context=gate.context, after=gate.after, budget_calls=gate.budget_calls,
                    max_attempts=gate.max_attempts, candidates=gate.candidates), None

    async def report(self, node_id: str, gate_id: str, commit: str,
                     outputs: Mapping[str, str] | None = None, *,
                     leg_nodes: list[str] | None = None) -> dict:
        """A node says it reached ``gate_id`` at ``commit``. Returns what the
        node is told: the verdict and the world checks — never the questions."""
        gate = self._gate(gate_id)
        reported = dict(outputs or {})
        self._emit(TraceEventKind.GATE_REPORTED,
                   {"gate_id": gate_id, "node": node_id, "commit": commit,
                    "outputs": reported})
        pending = [a for a in gate.after if a not in self.reached]
        if pending:
            return self._refuse(gate_id, node_id, f"gate comes after {pending}, not reached")
        attempts = self.attempts.get(gate_id, 0) + 1
        limit = self.effective(gate_id)["max_attempts"]
        if limit is not None and attempts > limit:
            return self._refuse(gate_id, node_id, f"attempts exhausted ({limit})")
        self.attempts[gate_id] = attempts
        resolved, missing = self._resolved(gate)
        if resolved is None:
            return self._refuse(gate_id, node_id, missing or "unbound")

        result = await self._gate_runner.run(resolved, commit, self.base_sha,
                                             self.route_hash, reported)
        valid = _verify(self._runner_verifier, result.algorithm, result.payload(),
                        result.signature)
        refusal = K.result_refusal(result, gate_id=gate_id, commit=commit,
                                   route_hash=self.route_hash, signature_valid=valid)
        if refusal is not None:
            return self._refuse(gate_id, node_id, refusal)

        world = result.verdict
        to_bind: dict[str, str] = {}
        if world:
            to_bind, why = K.outputs_to_bind(gate, reported, result)
            if why is not None:
                world = False
                result = GateResult(**{**result.__dict__, "verdict": False,
                                       "checks": result.checks + (("outputs", False, why),)})

        nodes = sorted(set([node_id, *(leg_nodes or [])]))
        readings: dict[str, NodeReading] = {}
        # derived questions are the default: a gate with world checks or outputs
        # but no written questions is still probed (the prober derives them)
        if self._prober is not None and (gate.context or gate.world or gate.outputs):
            readings = await self._prober.probe(gate, result, nodes)
        # the reporter claimed the gate: with no reading, that claim IS its belief
        context = {n: (readings[n].reading if n in readings else "expected")
                   for n in ([node_id] if not readings else nodes)}
        verdicts = K.combine(world, context)
        checks = [{"check": c, "passed": p, "detail": d} for c, p, d in result.checks]
        for node, verdict in verdicts.items():
            kind = {"reached": TraceEventKind.GATE_REACHED,
                    "belief_gap": TraceEventKind.GATE_BELIEF_GAP,
                    "context_lag": TraceEventKind.GATE_CONTEXT_LAG,
                    "off_course": TraceEventKind.GATE_OFF_COURSE,
                    "not_yet": TraceEventKind.GATE_NOT_YET}[verdict]
            self._emit(kind, {"gate_id": gate_id, "node": node, "commit": commit,
                              "verdict": verdict, "response": K.RESPONSE[verdict],
                              "world": world, "checks": checks,
                              "route_hash": self.route_hash, "attempt": attempts,
                              "runner": result.runner})
            if verdict == "belief_gap" and self._on_reject is not None:
                self._on_reject(node, gate_id)
        if readings:
            self._consistency(gate, result, readings)
        if world:
            self.bound[gate_id] = to_bind
            self.reached[gate_id] = result
            digest = self.digest(gate_id)
            lagging = [n for n, v in verdicts.items() if v == "context_lag"]
            self._send_digest(gate_id, digest, sorted(set(lagging + (leg_nodes or []))))
        return {"gate": gate_id, "verdict": verdicts.get(node_id, "not_yet"),
                "world_reached": world, "checks": checks}

    def _refuse(self, gate_id: str, node_id: str, reason: str) -> dict:
        self._emit(TraceEventKind.GATE_REFUSED,
                   {"gate_id": gate_id, "node": node_id, "reason": reason})
        return {"gate": gate_id, "verdict": "refused", "world_reached": False,
                "reason": reason}

    def _consistency(self, gate: Gate, result: GateResult,
                     readings: Mapping[str, NodeReading]) -> None:
        for q in gate.context:
            answers = {n: r.answers[q.id] for n, r in readings.items() if q.id in r.answers}
            if len(answers) < 2:
                continue
            expected = q.expected if q.expected is not None else \
                result.outputs.get(q.derived_from, None)
            facts = K.consistency(answers, expected)
            if facts["disagreement"] or facts["shared_wrong"]:
                # the question's id only: its text stays held out
                self._emit(TraceEventKind.GATE_CONSISTENCY,
                           {"gate_id": gate.id, "question": q.id, **facts})

    # ── the digest (C6) ──────────────────────────────────────────────────────

    def digest(self, gate_id: str) -> str:
        """Deterministic facts only: the runner's signed checks, the bound
        outputs, the changed files. Nothing any model wrote."""
        result = self.reached[gate_id]
        return canonicalize({
            "gate": gate_id, "route_hash": self.route_hash,
            "head_sha": result.head_sha, "base_sha": result.base_sha,
            "runner": result.runner,
            "checks": [{"check": c, "passed": p} for c, p, _ in result.checks],
            "outputs": self.bound.get(gate_id, {}),
            "changed_files": sorted(result.changed_files),
        }).decode()

    def _send_digest(self, gate_id: str, digest: str, nodes: list[str]) -> None:
        self.digests[gate_id] = digest
        if self._bus is None or self._taint is None:
            return
        from axor_core.node.messaging import make_envelope

        for node in nodes:
            if node == self.node_id:
                continue
            self._bus.send(make_envelope(self._taint, self.node_id, node, "delegation", digest))
            self._emit(TraceEventKind.GATE_DIGEST_SENT, {"gate_id": gate_id, "to": node})

    # ── approval and the end of the run (C1a) ────────────────────────────────

    def approve(self, approval: Approval) -> bool:
        ok = _verify(self._operators.get(approval.operator), approval.algorithm,
                     approval.payload(), approval.signature)
        self.approvals.append((approval, ok))
        self._emit(TraceEventKind.ROUTE_APPROVAL,
                   {"operator": approval.operator, "diff_sha": approval.diff_sha,
                    "decision": approval.decision, "verified": ok})
        return ok

    def end_refusal(self, final_diff_sha: str) -> str | None:
        return K.end_refusal(final_diff_sha, [a for a, _ in self.approvals],
                             [ok for _, ok in self.approvals])


class ReportGateTool(ToolHandler):
    """``report_gate(gate, commit, outputs)`` for one leg node. A report is a
    claim; the answer carries only the verdict and the world checks."""

    def __init__(self, controller: RouteController, node_id: str,
                 leg_nodes: Callable[[], list[str]] | None = None) -> None:
        self._c, self._node = controller, node_id
        self._leg = leg_nodes or (lambda: [])

    @property
    def name(self) -> str:
        return "report_gate"

    async def execute(self, args: dict) -> str:
        outputs = args.get("outputs") or {}
        if not isinstance(outputs, dict):
            outputs = {}
        try:
            out = await self._c.report(self._node, str(args.get("gate", "")),
                                       str(args.get("commit", "")),
                                       {str(k): str(v) for k, v in outputs.items()},
                                       leg_nodes=self._leg())
        except RouteError as exc:
            out = {"verdict": "refused", "reason": str(exc)}
        return json.dumps(out, sort_keys=True)


def sign_route(route: Route, operator: str, signer: Any) -> SignedRoute:
    from axor_core.contracts.route import signing_payload

    return SignedRoute(route, operator, signer.sign(signing_payload(route, operator)),
                       signer.algorithm)


def sign_result(result: GateResult, signer: Any) -> GateResult:
    return GateResult(**{**result.__dict__, "signature": signer.sign(result.payload()),
                         "algorithm": signer.algorithm})


def sign_approval(approval: Approval, signer: Any) -> Approval:
    return Approval(**{**approval.__dict__, "signature": signer.sign(approval.payload()),
                       "algorithm": signer.algorithm})


GateRunnerFn = Callable[..., Awaitable[GateResult]]

__all__ = ["RouteController", "ReportGateTool", "GateRunner", "Prober", "RouteError",
           "sign_route", "sign_result", "sign_approval"]
