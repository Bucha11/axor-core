from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, AsyncIterator, Awaitable, Callable

from axor_core.capability.executor import CapabilityExecutor
from axor_core.contracts.anomaly import NormalizedIntent
from axor_core.contracts.cancel import CancelReason
from axor_core.contracts.envelope import ExecutionEnvelope
from axor_core.contracts.approval import ApprovalRequest
from axor_core.contracts.intent import Intent, IntentKind, ResolvedIntent
from axor_core.kernel.consumption import validate_consumption_contracts
from axor_core.kernel.registration import (
    validate_value_policies,
    validate_egress_allowlists,
    validate_driving_arg_allowlists,
    validate_egress_driving_args,
    validate_record_closure,
)
from axor_core.taint.engine import TaintEngine
from axor_core.policy.sinks import INSTRUCTION_COMPLETE_SINKS
from axor_core.policy.provenance import (
    ValueRefLedger,
    seed_operator_trusted,
)
from axor_core.contracts.result import ExecutorEvent, ExecutorEventKind
from axor_core.contracts.taint import resolve_integrity_origins
from axor_core.policy.normalizer import IntentNormalizer
from axor_core.node.canonicalizer import IntentCanonicalizer
from axor_core.node.call_execution import CallExecution
from axor_core.node.call_gates import CallGates, _ToolCall
from axor_core.node.standing_gates import _write_targets_of  # noqa: F401 - imported from here by others
from axor_core.node.dispatch import (
    SpawnDispatch,
    _classify_denial,  # noqa: F401 - imported from here by others
    )
from axor_core.node.loop_records import LoopRecords, _TokenAccumulator
from axor_core.node.escalation import EscalationManager
from axor_core.kernel.adjudicator import (
    Adjudicator,
    MemoizingAdjudicator,
)

if TYPE_CHECKING:
    from axor_core.contracts.admission import AdmissionController
    from axor_core.contracts.directives import ControlDirectives
    from axor_core.contracts.reputation import ReputationEnricher
    from axor_core.degradation.engine import DegradationEngine
    from axor_core.contracts.provenance import ValueProvenance
    from axor_core.contracts.assignment import Assignment
    from axor_core.node.assignment import AssignmentBook
    from axor_core.node.messaging import InMemoryMessageBus

log = logging.getLogger("axor.intent_loop")

# Optional callback fired after each tool executes.
# Signature: (tool_use_id, tool_name, result, approved) → None
# Used by ClaudeCodeExecutor to push results into ToolResultBus
# without intent_loop knowing about adapter internals.
ToolResultCallback = Callable[[str, str, Any, bool], Awaitable[None]]

# Optional callback for spawn_child intents.
# Signature: (tool_use_id, task, context_hint) → str (child result). A spawn
# naming a role is called with an extra keyword, ``role=<name>``; a host whose
# callback does not take it never sees roles, because the loop only passes one
# when the session declared a roster (see axor_core.contracts.roles).
# Implemented in wrapper.py — intent_loop stays provider-agnostic.
SpawnCallback = Callable[..., Awaitable[str]]

# How many children one batched spawn_child(children=[...]) may start at once.
DEFAULT_MAX_PARALLEL_CHILDREN = 8

# Optional approval callback. It is asked one question — an ApprovalRequest —
# and answers yes/no. The request carries its SCOPE: a class-scoped question
# (this tool, within these bounds, N uses) or an effect-scoped one (this call,
# bound to its effect digest). See axor_core.contracts.approval.
#
# The legacy shape (tool_use_id, tool, paths, max_ops) is still accepted and
# adapted (axor_core.node.escalation.adapt_escalation_callback) with a
# DeprecationWarning; it can only be asked class-scoped questions.
EscalationCallback = Callable[["ApprovalRequest"], Awaitable[bool]]


class IntentLoop(CallGates, CallExecution, SpawnDispatch, LoopRecords):
    """
    Core of governed execution.

    Intercepts every event from the executor stream and processes it
    before anything reaches the outside world.

    For each event:
        tool_use  → convert to Intent → resolve against policy → execute or deny
        text      → pass through (export filter applied later in export.py)
        stop      → finalize token accounting, yield as-is
        error     → yield as-is, let wrapper handle

    The executor never knows it is being intercepted.
    It receives tool results exactly as if it called the tools directly.
    A denied tool returns a structured denial reason as the tool result —
    the executor sees this as a tool response, not a governance event.

    Token accounting happens here — after every tool result,
    running totals are updated and yielded as trace events.
    """

    def __init__(
        self,
        capability_executor: CapabilityExecutor,
        trace_events: list,
        current_depth: int = 0,
        tool_result_callback: ToolResultCallback | None = None,
        spawn_callback: SpawnCallback | None = None,
        escalation_callback: EscalationCallback | None = None,
        taint_engine: "ValueProvenance | None" = None,
        degradation_engine: "DegradationEngine | None" = None,
        reputation_enricher: "ReputationEnricher | None" = None,
        max_intents_per_session: int | None = None,
        max_total_spawns: int | None = None,
        budget_cap_calls: int | None = None,
        budget_cap_cost: float | None = None,
        tool_weights: "dict[str, float] | None" = None,
        default_tool_weight: float = 1.0,
        value_policies: "dict | None" = None,
        consequence_overrides: "dict | None" = None,
        positional_sinks: "frozenset[str] | set[str] | None" = None,
        adjudicator: "Adjudicator | MemoizingAdjudicator | None" = None,
        federation_gateway=None,
        egress_sinks: "frozenset[str] | set[str] | None" = None,
        untrusted_sources: "frozenset[str] | set[str] | None" = None,
        sensitive_sources: "frozenset[str] | set[str] | None" = None,
        imperative_sinks: "frozenset[str] | set[str] | None" = None,
        integrity_sinks: "frozenset[str] | set[str] | None" = None,
        benign_tools: "frozenset[str] | set[str] | None" = None,
        driving_args: "dict[str, list[str]] | None" = None,
        field_contracts: "dict | None" = None,
        consumption_attested: "frozenset[str] | set[str] | None" = None,
        require_egress_allowlist: bool = False,
        require_tool_roles: bool = False,
        integrity_origins: "str | None" = None,
        records: "dict | None" = None,
        trajectory_observers: "list | None" = None,
        invocation_recorder: "Callable[[str, dict, bool], None] | None" = None,
        admission: "AdmissionController | None" = None,
        spawn_inherits_context: bool = False,
        directives: "ControlDirectives | None" = None,
        child_roles: "dict | None" = None,
        max_parallel_children: int = DEFAULT_MAX_PARALLEL_CHILDREN,
        assignments: "AssignmentBook | None" = None,
        assignment: "Assignment | None" = None,
        message_bus: "InMemoryMessageBus | None" = None,
    ) -> None:
        self._executor = capability_executor
        # The parent's tasks (a spawn naming a task with a live attempt is
        # refused), this node's own attempt (carried on the messages it sends),
        # and the bus send_message goes out on. Spec v2 Ch.4 §4a, §2.
        self._assignments = assignments
        self._assignment = assignment
        self._message_bus = message_bus
        # Operator-declared child roles (name → ChildRole). Empty = no roles: a
        # spawn naming one is denied as unknown.
        self._child_roles = dict(child_roles or {})
        # (tool, args) of every call the gates let through and that ran, in order. In memory
        # only: a spawning parent checks a child's findings against it
        # (axor_core.node.findings). Never written to the trace.
        self.approved_calls: list[tuple[str, dict]] = []
        self._max_parallel_children = max(1, int(max_parallel_children))
        # True only when the spawn callback is the kernel's own GovernedNode spawn,
        # which builds the child's engine by inheriting THIS engine (context root,
        # trusted index, mode). A host that wires its own spawn_callback gets no
        # such guarantee, so the default keeps the full spawn carrier gate.
        self._spawn_inherits_context = spawn_inherits_context
        self._trace_events = trace_events
        self._depth = current_depth
        self._tool_result_callback = tool_result_callback
        self._spawn_callback = spawn_callback
        # Escalation grants + capability leases + flood guard live in their own
        # manager; the loop only asks it to resolve/grant/cover.
        self._escalation = EscalationManager(
            escalation_callback=escalation_callback,
            driving_args=driving_args,
            field_contracts=field_contracts,
        )
        # Default to a real engine when none is supplied: the per-value/carrier/
        # taint/floor cascade is guarded on `self._taint_engine is not None`, so a
        # None engine would silently disable the entire data-flow core (fail-open).
        # Constructing a default makes the absence of an engine impossible, so that
        # cascade always runs (fail-closed).
        self._taint_engine = taint_engine if taint_engine is not None else TaintEngine(
            integrity_origins=resolve_integrity_origins(
                integrity_origins, strict=require_egress_allowlist,
            )
        )
        self._degradation_engine = degradation_engine
        self._reputation_enricher = reputation_enricher
        self._normalizer = IntentNormalizer()
        # The value-ref vocabulary the kernel event schema is written in — the
        # same ledger the synchronous governor keeps, so both paths record refs
        # the replay fold and the plane's value graph can resolve.
        self._value_refs = ValueRefLedger()
        self._normalized_of_call: NormalizedIntent | None = None
        self._intent_sequence = 0
        self._token_totals = _TokenAccumulator()
        # DoS guards — opt-in (None = unlimited). GovernedSession sets prod defaults.
        self._max_intents_per_session = max_intents_per_session
        self._max_total_spawns = max_total_spawns
        # Budget: an operator-declared ceiling on APPROVED tool calls per run
        # (spec §15). Enforced HERE at the loop boundary — the same cap the replay
        # kernel checks (axor_core.kernel.replay.evaluate_call, category="budget"),
        # so a run and its counterfactual agree on when the budget is exhausted.
        # Exhaustion is a typed denial (recorded like any gate denial and fed to
        # degradation), never a silent overrun. None = unlimited.
        self._budget_cap_calls = budget_cap_calls
        self._budget_spent_calls = 0
        # Cost budget (spec §15): a cap on the summed per-tool weights of approved
        # calls, the operator-declared deterministic cost model. Same parity as the
        # call cap — the replay kernel (KernelConfig.budget_cap_cost / weight_of)
        # applies the identical would-exceed predicate and weight table.
        self._budget_cap_cost = budget_cap_cost
        self._tool_weights = dict(tool_weights or {})
        self._default_tool_weight = default_tool_weight
        self._budget_spent_cost = 0.0
        self._value_policies = value_policies or {}
        # Registration validator: reject value policies that try to discharge a
        # field requiring rich-syntax (fuzz) checking with a simple decidable
        # predicate — false assurance must fail closed, not be silently accepted.
        _vp_errors = validate_value_policies(self._value_policies)
        if _vp_errors:
            raise ValueError(
                "invalid value_policies: " + "; ".join(_vp_errors)
            )
        self._consequence_overrides = consequence_overrides or {}
        # Positional sinks. These are sinks the operator DECLARES to have an
        # instruction-incomplete input space — i.e. their legitimate input cannot
        # encode an instruction, and the trusted side constrains input to that space
        # (e.g. via constrained decoding). For these sinks, admission flips from the
        # leaky content-derivation DENY-LIST to a sound POSITIONAL ALLOW-LIST: admit
        # only if the driving value's carrier is instruction-incomplete, independent
        # of content. Opt-in/empty by default; sinks that execute their argument can
        # NEVER be declared here (a shell command's input space admits instructions
        # by definition).
        # Advisory adjudicator. Wrap a bare Adjudicator so verdicts are memoized by
        # projection hash; a MemoizingAdjudicator is used as-is. None = off.
        self._canonicalizer = IntentCanonicalizer()
        if adjudicator is None:
            self._adjudicator = None
        elif isinstance(adjudicator, MemoizingAdjudicator):
            self._adjudicator = adjudicator
        else:
            self._adjudicator = MemoizingAdjudicator(adjudicator)
        # Federation gateway (opt-in): decides the provenance of a peer value that
        # arrives wrapped as a FederatedValue. None = federation off.
        self._federation_gateway = federation_gateway
        self._positional_sinks = frozenset(positional_sinks or ())
        # Operator tool taxonomy (complements the normalizer's heuristics): which
        # tools exfiltrate (egress_sinks) and which produce untrusted/secret data
        # (untrusted_sources / sensitive_sources). Empty by default — the normalizer
        # still classifies generic tools; a deployment declares its renamed tools.
        self._egress_sinks = frozenset(egress_sinks or ())
        self._untrusted_sources = frozenset(untrusted_sources or ())
        self._sensitive_sources = frozenset(sensitive_sources or ())
        # Operator-declared instruction-following sinks (renamed spawn/send/exec).
        # Threaded into carrier_gate so a renamed imperative sink is honoured here,
        # matching the synchronous governor (previously this path ignored it).
        self._imperative_sinks = frozenset(imperative_sinks or ())
        # Operator-declared state-changing sinks: integrity check only, no floor.
        self._integrity_sinks = frozenset(integrity_sinks or ())
        # Explicitly-benign reads, kept for the lazy STRICT role check below.
        self._benign_tools = frozenset(benign_tools or ())
        self._require_tool_roles = require_tool_roles
        # STRICT (either obligation): a tool with no explicit consequence class is
        # CATASTROPHIC, admissible only through an escalation grant or lease.
        self._strict = require_egress_allowlist or require_tool_roles
        # Context-default integrity: operator allowlist members are trusted values
        # (the same seeding the synchronous governor does). No-op for a backend
        # that does not implement the context-default contract.
        seed_operator_trusted(self._taint_engine, self._value_policies)
        # Per-sink driving arguments — the fields the taint decision keys on
        # (whole-args by default). Narrows over-blocking of untrusted content sent
        # to a trusted destination.
        self._driving_args = {k: frozenset(v) for k, v in (driving_args or {}).items()}
        # Consumption contracts (kernel/consumption.py): the fields each sink's
        # handler reads and how. Checked against the value predicates here; every
        # call is put into its contract before the first gate, and that prepared
        # set is the one gated, approved and executed.
        self._field_contracts = dict(field_contracts or {})
        self._consumption_attested = frozenset(consumption_attested or ())
        _cc_errors = validate_consumption_contracts(
            self._value_policies, self._field_contracts, self._consumption_attested,
            strict=self._strict,
        )
        if _cc_errors:
            raise ValueError("invalid consumption contracts: " + "; ".join(_cc_errors))
        # Record closure: under STRICT an explicit any-trusted is admitted only
        # with the records it is checked over (kernel/registration).
        if require_egress_allowlist and resolve_integrity_origins(
            integrity_origins, strict=True
        ) == "any-trusted":
            _rc_errors = validate_record_closure(
                benign_tools, integrity_sinks, records,
            )
            if _rc_errors:
                raise ValueError("strict record closure: " + "; ".join(_rc_errors))
        # Stateful, domain-supplied trajectory observers (tighten-only). Shared
        # instances so their state persists across the session's runs.
        self._trajectory_observers = list(trajectory_observers or [])
        # Optional sink-side audit hook: records every resolved tool call (tool, args,
        # executed) for the session's closed-session record. Observe-only; never
        # gates execution. Default None → zero overhead when sentinel is not attached.
        self._invocation_recorder = invocation_recorder
        # Optional control-plane admission (advisory overlay, spec 12.0). None =
        # no plane attached → governance never waits on the network. Polled at
        # the intent boundary only, so pause/stop take effect between intents,
        # never mid-effect.
        self._admission = admission
        # Operator directives (spec 12.0, the same advisory overlay): read here
        # for the call cap only — the operator's cap applies as the LOWER of it
        # and this loop's own, so the plane can tighten a budget, never widen it.
        self._directives = directives
        # STRICT obligation: every egress sink must carry an enum allowlist (the
        # sound, paraphrase-proof destination control). Fail closed at construction.
        if require_egress_allowlist:
            _eg_errors = validate_egress_allowlists(self._egress_sinks, self._value_policies)
            _eg_errors += validate_driving_arg_allowlists(
                self._egress_sinks, self._driving_args, self._value_policies
            )
            if getattr(self._taint_engine, "integrity_default", "clean") == "context":
                _eg_errors += validate_egress_driving_args(
                    self._egress_sinks, self._driving_args, self._integrity_sinks
                )
            if _eg_errors:
                raise ValueError("strict egress allowlist: " + "; ".join(_eg_errors))
        _illegal = {s for s in self._positional_sinks if s.lower() in INSTRUCTION_COMPLETE_SINKS}
        if _illegal:
            raise ValueError(
                "instruction-complete sinks cannot be declared positional: "
                f"{sorted(_illegal)} — their codomain admits instructions by "
                "definition; they must stay on the content-derivation path."
            )
        self._spawn_count = 0

    async def run(
        self,
        stream: AsyncIterator[ExecutorEvent],
        envelope: ExecutionEnvelope,
    ) -> AsyncIterator[ExecutorEvent]:
        """
        Process the executor stream under governance.
        Yields governed events — tool_use events are replaced by their results.
        Checks cancel_token at every event boundary — cooperative cancellation.

        On cancellation or generator-close the underlying executor stream is
        explicitly `aclose()`'d so adapter resources (HTTP connections, SDK
        streaming contexts) are released promptly.
        """
        try:
            async for event in self._run_inner(stream, envelope):
                yield event
        finally:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:
                    log.debug("executor stream aclose() raised", exc_info=True)

    async def _run_inner(
        self,
        stream: AsyncIterator[ExecutorEvent],
        envelope: ExecutionEnvelope,
    ) -> AsyncIterator[ExecutorEvent]:
        async for event in stream:
            # cooperative cancellation — check before every event
            if envelope.cancel_token.is_cancelled():
                self._record_cancellation(envelope)
                return

            # Control-plane admission (advisory overlay). Holds while paused,
            # returns False on stop; a disconnected/absent plane always admits.
            # The plane cannot widen — it can only stop or hold — so this is
            # never part of the allow decision.
            if self._admission is not None and not await self._admission.await_admission(
                envelope.node_id
            ):
                if not envelope.cancel_token.is_cancelled():
                    envelope.cancel_token.cancel(
                        CancelReason.USER_ABORT, "stopped via control plane"
                    )
                self._record_cancellation(envelope)
                return

            match event.kind:
                case ExecutorEventKind.TOOL_USE:
                    answer = await self._on_tool_use(event, envelope)
                    if answer is not None:
                        yield answer

                case ExecutorEventKind.TEXT:
                    # pass through — export.py will filter later
                    yield event

                case ExecutorEventKind.STOP:
                    self._record_token_event(event, envelope)
                    yield event

                case ExecutorEventKind.ERROR:
                    yield event

    async def _on_tool_use(
        self, event: ExecutorEvent, envelope: ExecutionEnvelope
    ) -> ExecutorEvent | None:
        """Resolve one tool_use and deliver its result (see `_deliver`)."""
        tool_name = event.payload.get("tool", "")
        tool_use_id = event.payload.get("tool_use_id", "")

        # escalate_policy — mid-execution capability grant request
        if tool_name == "escalate_policy":
            try:
                result = await self._handle_escalation(event, envelope)
            except Exception as exc:
                log.error(
                    "escalation handling failed (node=%s): %s",
                    envelope.node_id, exc, exc_info=True,
                )
                result = {
                    "error": "escalation_denied",
                    "reason": f"malformed escalation request: {type(exc).__name__}",
                }
            return await self._deliver(tool_use_id, tool_name, result, True, envelope)

        # spawn_child is a special intent — not a regular tool call.
        # One child, or a batch (args.children) started in parallel;
        # every child passes the same gates either way.
        if tool_name == "spawn_child" and self._spawn_callback is not None:
            child_result, approved = await self._dispatch_spawn(
                tool_use_id, tool_name, event.payload, envelope,
            )
            return await self._deliver(
                tool_use_id, tool_name, child_result, approved, envelope)

        if tool_name == "send_message" and self._message_bus is not None:
            sent, approved = self._dispatch_message(event.payload, envelope)
            return await self._deliver(tool_use_id, tool_name, sent, approved, envelope)

        resolved = await self._resolve_tool_intent(event, envelope)

        # Audit hook (observe-only): record the resolved tool call for the
        # closed-session record sentinel consumes. Wrapped so a recorder
        # bug can never disturb the governance path.
        if self._invocation_recorder is not None:
            try:
                self._invocation_recorder(
                    event.payload.get("tool", ""),
                    event.payload.get("args", {}) or {},
                    bool(resolved.approved),
                )
            except Exception:
                log.debug("invocation_recorder raised", exc_info=True)

        return await self._deliver(
            tool_use_id, tool_name, resolved.result, resolved.approved, envelope)

    async def _deliver(
        self, tool_use_id: str, tool_name: str, result: Any, approved: bool,
        envelope: ExecutionEnvelope,
    ) -> ExecutorEvent | None:
        """Hand a tool's result back: through the callback, or as the event to yield."""
        if self._tool_result_callback is not None:
            # adapter-driven path (e.g. ClaudeCodeExecutor + ToolResultBus)
            # callback pushes result into adapter's bus
            # executor reads from bus and injects into conversation itself
            await self._tool_result_callback(tool_use_id, tool_name, result, approved)
            # do NOT yield — executor manages the tool result injection
            return None
        # default path — yield result as TEXT event
        # executor sees it in the stream (mock executors, tests)
        return ExecutorEvent(
            kind=ExecutorEventKind.TEXT,
            payload={"tool_result": result, "approved": approved},
            node_id=envelope.node_id,
        )

    # ── Intent resolution ──────────────────────────────────────────────────────

    async def _resolve_tool_intent(
        self,
        event: ExecutorEvent,
        envelope: ExecutionEnvelope,
    ) -> ResolvedIntent:
        self._intent_sequence += 1

        tool_name = event.payload.get("tool", "")
        tool_args = event.payload.get("args", {})

        intent = Intent(
            kind=IntentKind.TOOL_CALL,
            payload={"tool": tool_name, "args": tool_args},
            node_id=envelope.node_id,
            sequence=self._intent_sequence,
        )
        call = _ToolCall(
            intent=intent, tool_name=tool_name, tool_args=tool_args, envelope=envelope
        )

        # Each step either admits the call (None) or returns the denial.
        for step in (
            self._check_session_intent_cap,
            self._check_contract_and_capability,
            self._check_budget,
            self._normalize_call,
            self._check_tool_roles,
            self._check_consequence_gate,
            self._check_value_policies,
            self._check_degradation,
            self._check_data_flow_gates,
            self._check_adjudicator,
        ):
            denied = step(call)
            if denied is not None:
                return denied

        denied = await self._approve_effect(call)
        if denied is not None:
            return denied

        denied = self._claim_and_commit(call)
        if denied is not None:
            return denied

        return await self._execute_call(call)

    async def _handle_escalation(
        self,
        event: ExecutorEvent,
        envelope: ExecutionEnvelope,
    ) -> dict:
        return await self._escalation.grant_from_intent(
            event, envelope, self._trace_events
        )
