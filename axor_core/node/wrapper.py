from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from axor_core.contracts.admission import AdmissionController
    from axor_core.contracts.degradation import GovernanceAuthority
    from axor_core.contracts.directives import ControlDirectives
    from axor_core.kernel.lease import HeldLease

from axor_core import trace as trace_mod
from axor_core.budget.policy_engine import BudgetPolicyEngine, OptimizationAction
from axor_core.capability.executor import CapabilityExecutor
from axor_core.context.manager import ContextManager
from axor_core.contracts.cancel import CancelToken, make_token
from axor_core.contracts.context import (
    ContextView,
    LineageSummary,
    RawExecutionState,
)
from axor_core.contracts.envelope import ExecutionEnvelope
from axor_core.contracts.extension import ExtensionBundle
from axor_core.contracts.intent import Intent, IntentKind
from axor_core.contracts.invokable import Invokable
from axor_core.contracts.taint import TrustedOrigin, resolve_integrity_origins
from axor_core.contracts.policy import ExecutionPolicy, ExportMode

# Export restrictiveness ordering (least → most leakage-restrictive). Used to narrow
# the export contract toward less leakage without ever widening it.
_EXPORT_RANK = {
    ExportMode.FULL: 0,
    ExportMode.SUMMARY: 1,
    ExportMode.FILTERED: 2,
    ExportMode.RESTRICTED: 3,
}


def _more_restrictive_export(a: "ExportMode | None", b: "ExportMode | None") -> "ExportMode | None":
    """Return whichever export mode leaks less (higher rank). None is treated as
    'no constraint'."""
    if a is None:
        return b
    if b is None:
        return a
    return a if _EXPORT_RANK[a] >= _EXPORT_RANK[b] else b
from axor_core.contracts.result import (
    ExecutionResult,
    ExecutorEventKind,
    TokenUsage,
)
from axor_core.contracts.degradation import DegradationLevel  # noqa: E402 — house pattern: this import block sits mid-file
from axor_core.contracts.trace import TraceConfig, TraceEvent, TraceEventKind
from axor_core.capability.locked import governance_context
from axor_core.taint.engine import TaintEngine
from axor_core.taint.causal_root import CausalRoot
from axor_core.tokens import estimate_tokens
from axor_core.degradation.engine import DegradationEngine
from axor_core.node.envelope import EnvelopeBuilder
from axor_core.node.export import ExportFilter
from axor_core.node.assignments import AssignmentLedger
from axor_core.node.intent_loop import IntentLoop
from axor_core.kernel.assignment import Assignment
from axor_core.contracts.acceptance import AcceptanceRecord
from axor_core.node.spawn import ChildSpawner
from axor_core.policy.analyzer import TaskAnalyzer
from axor_core.policy.composer import PolicyComposer
from axor_core.policy.selector import PolicySelector
from axor_core.trace.collector import TraceCollector


log = logging.getLogger("axor.wrapper")


class GovernedNode:
    """
    The central primitive of Axor.

    A GovernedNode wraps any raw executor and enforces governance.
    The executor never sees raw context, never self-assigns capabilities,
    and never performs privileged actions directly.

    Every execution — flat or federated — is a GovernedNode.
    Federation is just depth > 0. There is no special multi-agent mode.

    Fully wired execution flow:
        raw_state
          → TaskAnalyzer        → TaskSignal
          → PolicySelector      → ExecutionPolicy
          → PolicyComposer      → composed policy (extensions + parent)
          → ContextManager      → ContextView  (shaped, compressed, cached)
          → EnvelopeBuilder     → ExecutionEnvelope
          → BudgetPolicyEngine  → optimization check before execution
          → IntentLoop          → stream interception + intent resolution
              each tool_use     → BudgetPolicyEngine.on_intent_arrived()
              each tool_result  → BudgetPolicyEngine.on_result_arrived()
              spawn_child       → ChildSpawner → child GovernedNode
          → ExportFilter        → governed ExecutionResult
          → TraceCollector      → persist decisions to lineage
          → ContextManager.update() → update context from result
    """

    def __init__(
        self,
        executor: Invokable,
        capability_executor: CapabilityExecutor,
        analyzer: TaskAnalyzer,
        selector: PolicySelector,
        composer: PolicyComposer,
        context_manager: ContextManager | None = None,
        budget_engine: BudgetPolicyEngine | None = None,
        trace_collector: TraceCollector | None = None,
        trace_config: TraceConfig | None = None,
        current_depth: int = 0,
        child_executor: Invokable | None = None,
        escalation_callback=None,
        taint_engine: TaintEngine | None = None,
        degradation_engine: "DegradationEngine | None" = None,
        max_intents_per_session: int | None = 1000,
        max_total_spawns: int | None = 200,
        budget_cap_calls: int | None = None,
        budget_cap_cost: float | None = None,
        tool_weights: "dict[str, float] | None" = None,
        default_tool_weight: float = 1.0,
        consequence_overrides: "dict | None" = None,
        value_policies: "dict | None" = None,
        positional_sinks: "frozenset[str] | set[str] | None" = None,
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
        adjudicator=None,
        federation_gateway=None,
        admission: "AdmissionController | None" = None,
        directives: "ControlDirectives | None" = None,
        context_taps: "Sequence | None" = None,
        agent_id: str = "",
        per_node_degradation: bool = False,
        child_roles: "dict | None" = None,
        max_parallel_children: int | None = None,
        protected_paths: "Sequence[str]" = (),
        sibling_breaker: int | None = None,
        lease: "HeldLease | None" = None,
        lease_bound: bool = False,
        lease_clock: "Callable[[], float] | None" = None,
        lease_grace: float | None = None,
        remote_spawn_hosts: "Sequence[str] | None" = None,
    ) -> None:
        # plan L4 (spec v2 Ch.4 §3, §4c): the effect lease this node holds from
        # its parent, the leases it granted its children (task_id -> lease), and
        # the hosts it may place children on (None = it may not)
        import time as _time

        from axor_core.kernel.lease import DEFAULT_GRACE

        self._lease = lease
        self._lease_bound = lease_bound or lease is not None
        self._lease_clock = lease_clock or _time.monotonic
        self._lease_grace = DEFAULT_GRACE if lease_grace is None else lease_grace
        self._lease_expiry_said = False
        self._granted: dict = {}
        self._remote_spawn_hosts = (tuple(remote_spawn_hosts)
                                    if remote_spawn_hosts is not None else None)
        self._trace_sink: list | None = None
        # plan G8: k rejected (or RESTRICTED) children in one stage stop the stage
        self._sibling_breaker = sibling_breaker
        # tool_use_id -> "ok" | "rejected" | "restricted", for the breaker
        self._child_outcomes: dict[str, str] = {}
        # Files an acceptance check over THIS node's work reads (plan E2): the
        # node may read and run them, never change them. Inherited, widened by
        # every role on the way down that declares its own eval paths.
        from axor_core.policy.protected_paths import normalize_patterns

        self._protected_paths = normalize_patterns(protected_paths)
        # Operator-declared child roles (axor_core.contracts.roles): which agent
        # and model a child spawned under each name runs on. Inherited by every
        # descendant — a child spawns from the same roster, under its own policy.
        self._child_roles = dict(child_roles or {})
        self._max_parallel_children = max_parallel_children
        # Optional live-context taps (hot path) so an external monitor
        # (axor-probe) can build drift snapshots. None/empty → the node-level
        # emit is a no-op, zero overhead. agent_id rides into the emitted view.
        self._context_taps = context_taps
        self._agent_id = agent_id
        self._executor = executor
        self._admission = admission
        self._directives = directives  # operator call cap → IntentLoop; None = no plane
        self._child_executor = child_executor  # None → reuse parent executor
        self._cap_executor = capability_executor
        self._analyzer = analyzer
        self._selector = selector
        self._composer = composer
        self._context_manager = context_manager  # None → stub ContextView
        self._budget_engine = budget_engine  # None → no budget tracking
        self._trace_collector = trace_collector  # None → events not persisted
        self._trace_config = trace_config or TraceConfig()
        self._depth = current_depth
        self._escalation_callback = escalation_callback  # None → auto-deny escalation
        self._integrity_origins = integrity_origins
        self._records = dict(records or {})
        self._taint_engine = taint_engine if taint_engine is not None else TaintEngine(
            integrity_origins=resolve_integrity_origins(
                integrity_origins, strict=require_egress_allowlist,
            )
        )
        self._degradation_engine = degradation_engine
        # Per-node degradation (spec v2 Ch.4 §1/§3): opt-in. False keeps the
        # v0.13 behavior — one engine shared down the subtree. True gives each
        # spawned child its OWN engine seeded at max(parent level, NORMAL):
        # narrow-or-preserve — a CAUTIOUS parent cannot spawn a NORMAL child
        # to escape its own restriction (spawn-laundering closed).
        self._per_node_degradation = per_node_degradation
        self._max_intents_per_session = max_intents_per_session
        self._max_total_spawns = max_total_spawns
        self._budget_cap_calls = budget_cap_calls
        self._budget_cap_cost = budget_cap_cost
        self._tool_weights = dict(tool_weights or {})
        self._default_tool_weight = default_tool_weight
        self._consequence_overrides = consequence_overrides or {}
        self._positional_sinks = frozenset(positional_sinks or ())
        self._egress_sinks = frozenset(egress_sinks or ())
        self._untrusted_sources = frozenset(untrusted_sources or ())
        self._sensitive_sources = frozenset(sensitive_sources or ())
        self._imperative_sinks = frozenset(imperative_sinks or ())
        self._integrity_sinks = frozenset(integrity_sinks or ())
        self._benign_tools = frozenset(benign_tools or ())
        self._driving_args = dict(driving_args or {})
        self._field_contracts = dict(field_contracts or {})
        self._consumption_attested = frozenset(consumption_attested or ())
        self._require_egress_allowlist = require_egress_allowlist
        self._require_tool_roles = require_tool_roles
        self._trajectory_observers = list(trajectory_observers or [])
        self._invocation_recorder = invocation_recorder
        self._adjudicator = adjudicator
        self._federation_gateway = federation_gateway
        self._value_policies = value_policies or {}

        self._envelope_builder = EnvelopeBuilder()
        self._export_filter = ExportFilter()
        self._child_spawner = ChildSpawner()
        # Attempts of the tasks this node delegates (kernel/assignment.py).
        self._assignments = AssignmentLedger()
        # The parent's acceptance verdicts, by task_id (contracts/acceptance.py).
        self._acceptances: dict[str, AcceptanceRecord] = {}

    async def run(
        self,
        raw_state: RawExecutionState,
        extension_bundle: ExtensionBundle | None = None,
        parent_policy: ExecutionPolicy | None = None,
        override_policy: ExecutionPolicy | None = None,
        cancel_token: CancelToken | None = None,
    ) -> ExecutionResult:
        trace_events: list = []
        cancel_token = cancel_token or make_token()

        # ── 1. Policy ──────────────────────────────────────────────────────────
        if override_policy is not None:
            policy = override_policy
        else:
            signal, signal_event = await self._analyzer.analyze(raw_state.task)
            trace_events.append(
                _stamp(signal_event, node_id="pending", sequence=0)
            )
            policy = self._selector.select(signal)

        extension_fragments = (
            list(extension_bundle.fragments) if extension_bundle else []
        )
        policy = self._composer.compose(
            base=policy,
            extensions=extension_fragments,
            parent_policy=parent_policy,
        )

        # When running as a child node, assert the derived policy actually
        # respects the parent ceiling. apply_parent_restrictions in compose()
        # enforces this, but we validate explicitly so any regression is caught
        # immediately rather than silently producing an over-privileged child.
        if parent_policy is not None and self._depth > 0:
            from axor_core.node.spawn import _validate_child_policy
            _validate_child_policy(policy, parent_policy, self._depth)

        # ── 2. Lineage ─────────────────────────────────────────────────────────
        lineage = self._build_lineage(raw_state)

        # Context-default integrity: the task is a trusted value when the user
        # wrote it. A root node's task is the user's (every turn). A child's task
        # is written by the parent's model, so it is trusted only if the context
        # it inherited is clean — otherwise it is model-generated under untrusted
        # influence and must not become a trusted value in the child.
        register_trusted = getattr(self._taint_engine, "register_trusted", None)
        context_root = getattr(self._taint_engine, "context_root", None)
        if register_trusted is not None and (
            self._depth == 0
            or (context_root is not None and not context_root().is_tainted)
        ):
            register_trusted(raw_state.task, TrustedOrigin.TASK)

        # register with trace collector
        if self._trace_collector:
            self._trace_collector.register_node(
                node_id=lineage.node_id,
                parent_id=lineage.parent_id,
                depth=lineage.depth,
                policy_name=policy.name,
            )
            # stamp pending events now that we have node_id
            trace_events = [
                _stamp(e, node_id=lineage.node_id, sequence=i)
                for i, e in enumerate(trace_events)
            ]

        # policy chosen event
        trace_events.append(
            trace_mod.events.policy_chosen(lineage.node_id, policy)
        )

        # ── 3. Context ─────────────────────────────────────────────────────────
        if self._context_manager is not None:
            context = self._context_manager.build(
                raw_state, lineage, policy=policy
            )
        else:
            context = self._stub_context_view(raw_state, policy, lineage)

        # Fire the live-context observation seam (hot path, fail-safe, no-op when
        # no tap is attached). External monitors (axor-probe) build drift
        # snapshots from this; core never imports them. Imported locally, matching
        # this module's existing lazy-import style.
        from axor_core.node.context_observation import emit_context_view

        await emit_context_view(
            self._context_taps, context,
            session_id=raw_state.session_id, agent_id=self._agent_id,
        )

        # ── 4. Envelope ────────────────────────────────────────────────────────
        extension_tools = (
            list(extension_bundle.tools) if extension_bundle else []
        )
        envelope = self._envelope_builder.build(
            task=raw_state.task,
            context=context,
            policy=policy,
            lineage=lineage,
            extension_tools=extension_tools,
            node_id=lineage.node_id,
            parent_metadata={"session_id": raw_state.session_id},
            cancel_token=cancel_token,
        )

        # ── 5. Budget pre-check ────────────────────────────────────────────────
        if self._budget_engine:
            decision = self._budget_engine.on_intent_arrived(
                envelope=envelope,
                tool_count=len(envelope.capabilities.allowed_tools),
            )
            if cancel_token.is_cancelled():
                # budget engine fired hard stop
                return self._partial_result(envelope, "", {}, trace_events)
            if decision.action == OptimizationAction.COMPRESS_CONTEXT:
                log.warning(
                    "budget: context compression recommended (node=%s, reason=%s)",
                    envelope.node_id, decision.reason,
                )

        # ── 6. Intent loop ─────────────────────────────────────────────────────
        # if executor supports ToolResultBus (e.g. ClaudeCodeExecutor),
        # register a callback so intent_loop pushes results into the bus
        # instead of yielding them as TEXT events
        tool_result_callback = None
        if hasattr(self._executor, "get_bus"):
            bus = self._executor.get_bus()
            if bus is not None:

                async def _push_to_bus(
                    tool_use_id: str,
                    tool_name: str,
                    result: object,
                    approved: bool,
                ) -> None:
                    bus.push(tool_use_id, result)

                tool_result_callback = _push_to_bus

        # spawn_callback — routes spawn_child intents to _handle_spawn_child
        # captures closure variables needed for child construction
        _ext_bundle = extension_bundle
        _parent_pol = policy
        _trace_events = trace_events

        self._assignments.bind(trace_events, envelope.node_id)
        self._trace_sink = trace_events

        async def _spawn_child_callback(
            tool_use_id: str, task: str, context_hint: str, role: str | None = None,
            assignment: Assignment | None = None, budget_calls: int | None = None,
            host: str | None = None,
        ) -> str:
            from axor_core.errors.exceptions import (
                ChildNotAllowedError,
                MaxDepthExceededError,
            )

            child_intent = Intent(
                kind=IntentKind.SPAWN_CHILD,
                payload={
                    "task": task,
                    "context_hint": context_hint,
                    "tool_use_id": tool_use_id,
                    "role": role or "",
                    **({"host": host} if host else {}),
                },
                node_id=envelope.node_id,
                sequence=0,
            )
            seen: dict = {}
            try:
                out = await self._handle_spawn_child(
                    intent=child_intent,
                    envelope=envelope,
                    extension_bundle=_ext_bundle,
                    parent_policy=_parent_pol,
                    trace_events=_trace_events,
                    assignment=assignment,
                    seen=seen,
                    budget_calls=budget_calls,
                )
                if budget_calls is not None:
                    intent_loop.return_slice(tool_use_id, budget_calls,
                                             seen.get("spent_calls"))
                self._child_outcomes[tool_use_id] = (
                    "rejected" if str(out).startswith("[child rejected by acceptance")
                    else "restricted" if seen.get("restricted") else "ok")
                return out
            except (ChildNotAllowedError, MaxDepthExceededError) as e:
                self._fence_unrun(assignment, "spawn_denied", envelope.node_id)
                return f"[child spawn denied: {e}]"
            except Exception as e:
                self._fence_unrun(assignment, "spawn_failed", envelope.node_id)
                return f"[child spawn failed: {e}]"

        intent_loop = IntentLoop(
            capability_executor=self._cap_executor,
            trace_events=trace_events,
            current_depth=self._depth,
            tool_result_callback=tool_result_callback,
            spawn_callback=_spawn_child_callback,
            assignment_gate=self._assignments.open,
            sibling_breaker=self._sibling_breaker,
            child_outcome=lambda tid: self._child_outcomes.get(tid, "ok"),
            assignment_fence=lambda a, reason: self._fence_unrun(a, reason,
                                                                 envelope.node_id),
            lease_check=((lambda tool: self._lease_denial(tool, envelope.node_id))
                         if self._lease_bound else None),
            remote_spawn_hosts=self._remote_spawn_hosts,
            # _handle_spawn builds the child's engine by inheriting this one
            # (context root, trusted index, integrity mode), so the loop may judge
            # a spawn on what the task visibly carries — see _spawn_taint_reason.
            spawn_inherits_context=True,
            child_roles=self._child_roles,
            protected_paths=self._protected_paths,
            **({"max_parallel_children": self._max_parallel_children}
               if self._max_parallel_children is not None else {}),
            escalation_callback=self._escalation_callback,
            taint_engine=self._taint_engine,
            degradation_engine=self._degradation_engine,
            max_intents_per_session=self._max_intents_per_session,
            max_total_spawns=self._max_total_spawns,
            budget_cap_calls=self._budget_cap_calls,
            budget_cap_cost=self._budget_cap_cost,
            tool_weights=self._tool_weights,
            default_tool_weight=self._default_tool_weight,
            consequence_overrides=self._consequence_overrides,
            value_policies=self._value_policies,
            positional_sinks=self._positional_sinks,
            egress_sinks=self._egress_sinks,
            untrusted_sources=self._untrusted_sources,
            sensitive_sources=self._sensitive_sources,
            imperative_sinks=self._imperative_sinks,
            integrity_sinks=self._integrity_sinks,
            benign_tools=self._benign_tools,
            driving_args=self._driving_args,
            field_contracts=self._field_contracts,
            consumption_attested=self._consumption_attested,
            require_egress_allowlist=self._require_egress_allowlist,
            require_tool_roles=self._require_tool_roles,
            integrity_origins=self._integrity_origins,
            records=self._records,
            trajectory_observers=self._trajectory_observers,
            invocation_recorder=self._invocation_recorder,
            adjudicator=self._adjudicator,
            federation_gateway=self._federation_gateway,
            admission=self._admission,
            directives=self._directives,
        )

        self._live_loop = intent_loop
        raw_output, raw_payload, budget_export_mode = await self._collect_stream(
            intent_loop=intent_loop,
            envelope=envelope,
            extension_bundle=extension_bundle,
            parent_policy=policy,
            cancel_token=cancel_token,
        )
        # In memory only, for the spawning parent's findings check — never
        # traced (arguments are inputs, and the trace may not persist inputs).
        self.last_approved_calls = list(intent_loop.approved_calls)
        # calls this node spent, its children's slices net of what they gave back
        self.last_spent_calls = intent_loop._budget_spent_calls

        # ── 7. Export filter ───────────────────────────────────────────────────
        # Apply any budget-imposed export narrowing to the contract before the
        # filter runs, so a crossed restrict_export threshold actually narrows what
        # leaves the node.
        export_envelope = envelope
        if budget_export_mode is not None:
            effective_mode = _more_restrictive_export(
                envelope.export_contract.mode, budget_export_mode
            )
            if effective_mode != envelope.export_contract.mode:
                narrowed_contract = dataclasses.replace(
                    envelope.export_contract, mode=effective_mode
                )
                export_envelope = dataclasses.replace(
                    envelope, export_contract=narrowed_contract
                )
        token_usage = self._extract_token_usage(trace_events, context)
        result = self._export_filter.apply(
            raw_output=raw_output,
            raw_payload=raw_payload,
            envelope=export_envelope,
            token_usage=token_usage,
        )

        # ── 8. Flush trace ─────────────────────────────────────────────────────
        if self._trace_collector:
            self._trace_collector.record_many(trace_events)

        # ── 9. Update context ──────────────────────────────────────────────────
        if self._context_manager:
            self._context_manager.update(raw_output, lineage.node_id)

        return result

    # ── Stream collection ──────────────────────────────────────────────────────

    async def _collect_stream(
        self,
        intent_loop: IntentLoop,
        envelope: ExecutionEnvelope,
        extension_bundle: ExtensionBundle | None,
        parent_policy: ExecutionPolicy,
        cancel_token: CancelToken,
    ) -> tuple[str, dict, "ExportMode | None"]:
        output_parts: list[str] = []
        payload: dict = {}
        budget_export_mode: "ExportMode | None" = None  # budget-imposed narrowing

        with governance_context():
            raw_stream = self._executor.stream(envelope)
            async for event in intent_loop.run(raw_stream, envelope):
                match event.kind:
                    case ExecutorEventKind.TEXT:
                        # budget check on result arrival
                        text = event.payload.get("text", "")
                        tool_result = event.payload.get("tool_result")

                        if tool_result and self._budget_engine:
                            estimate = estimate_tokens(tool_result)
                            result_decision = self._budget_engine.on_result_arrived(
                                node_id=envelope.node_id,
                                result_token_estimate=estimate,
                                policy=envelope.policy,
                            )
                            if result_decision.action in (
                                OptimizationAction.COMPRESS_CONTEXT,
                                OptimizationAction.RESTRICT_EXPORT,
                            ):
                                log.warning(
                                    "budget: %s recommended after result (node=%s, reason=%s)",
                                    result_decision.action.value, envelope.node_id, result_decision.reason,
                                )
                            # Actually ENFORCE the export restriction — narrow
                            # the export mode to the more restrictive of the contract
                            # and the budget's suggestion (never widens).
                            if result_decision.action == OptimizationAction.RESTRICT_EXPORT:
                                budget_export_mode = _more_restrictive_export(
                                    budget_export_mode, result_decision.suggested_export
                                )

                        # record file reads into context manager
                        if tool_result and self._context_manager:
                            args = event.payload.get("args", {})
                            path = args.get("path", "")
                            if path and isinstance(tool_result, str):
                                self._context_manager.record_file_read(
                                    path, tool_result
                                )

                        content = text or str(tool_result or "")
                        output_parts.append(content)

                    case ExecutorEventKind.STOP:
                        payload = event.payload

        return "".join(output_parts), payload, budget_export_mode

    # ── Spawn child ────────────────────────────────────────────────────────────

    # ── Assignment fencing ───────────────────────────────────────────────────

    @property
    def assignments(self) -> AssignmentLedger:
        """The attempts this node has delegated, by task_id."""
        return self._assignments

    def fence_assignment(self, task_id: str, *, reason: str, by: str,
                         attempt: int | None = None) -> list[int]:
        """Declare a delegated attempt dead (default: every live attempt of
        ``task_id``). Emits ASSIGNMENT_FENCED; a retry of the task may then be
        spawned, and a later return from the fenced attempt is an orphan."""
        return self._assignments.fence(task_id, reason=reason, by=by, attempt=attempt)

    def acceptance(self, task_id: str) -> AcceptanceRecord | None:
        """The parent's acceptance verdict on ``task_id``'s last judged attempt."""
        return self._acceptances.get(task_id)

    def acceptance_decision(self, task_id: str, digest: str, *,
                            trusted_eval_only: bool = True) -> tuple[str, str | None]:
        """For a gate that needs acceptance: ``open``, ``refuse`` or ``escalate``
        (accepted, but by an eval written under an untrusted root — plan E4)."""
        from axor_core.kernel.acceptance import binding_decision

        record = self._acceptances.get(task_id)
        state = self._assignments.state(task_id)
        fenced = bool(record is not None and state is not None
                      and record.attempt in state.fenced)
        return binding_decision(record, digest, attempt_fenced=fenced,
                                trusted_eval_only=trusted_eval_only)

    def acceptance_refusal(self, task_id: str, digest: str) -> str | None:
        """For a gate that needs acceptance (merge, deploy, hand-off): may it act
        on ``digest``? None = yes. The digest must be the accepted artifact and
        its attempt must not have been fenced since."""
        from axor_core.kernel.acceptance import binding_refusal

        record = self._acceptances.get(task_id)
        state = self._assignments.state(task_id)
        fenced = bool(record is not None and state is not None
                      and record.attempt in state.fenced)
        return binding_refusal(record, digest, attempt_fenced=fenced)

    async def _accept(self, role, assignment: Assignment | None, child_executor,
                      child_id: str, output: str, envelope: ExecutionEnvelope,
                      trace_events: list) -> tuple[AcceptanceRecord, str | None]:
        """Run the role's eval on the child's artifact. Returns the record and,
        on a rejection, the marker the parent is handed instead of the work.
        Labels are not touched: acceptance is a record, never an endorsement."""
        from axor_core.contracts.trace import TraceEvent
        from axor_core.kernel.acceptance import (
            claimed_pass,
            judge,
            reject_effect,
            strength_refusal,
        )
        from axor_core.taint.fingerprint import content_fingerprint

        import inspect

        spec = role.accept
        digest = None
        reported = getattr(child_executor, "artifact_digest", None)
        if callable(reported):
            try:
                digest = reported(child_id)
                if inspect.isawaitable(digest):
                    digest = await digest
            except Exception:  # noqa: BLE001 - no digest = judge the value itself
                log.warning("executor could not report an artifact for %s", child_id,
                            exc_info=True)
        if not digest:
            digest = f"value:{content_fingerprint(output)}"
        held_out: bool | None = None
        tampered = False
        baseline_passed: bool | None = None
        strength: float | None = None
        try:
            seen = await role.acceptor.evaluate(spec, digest, output)
            passed, out_digest, summary = seen.passed, seen.output_digest, seen.summary
            held_out, tampered = seen.held_out_passed, seen.tampered
            baseline_passed = getattr(seen, "baseline_passed", None)
            strength = getattr(seen, "eval_strength", None)
        except Exception as exc:  # noqa: BLE001 - an eval that cannot run accepts nothing
            passed, out_digest = False, ""
            summary = f"eval failed to run: {type(exc).__name__}"
        weak = strength_refusal(
            baseline_must_fail=spec.baseline_must_fail, min_strength=spec.min_strength,
            baseline_passed=baseline_passed, eval_strength=strength,
        ) if passed and not tampered else None
        if weak is not None:
            summary = f"{summary}; {weak}" if summary else weak
        verdict = judge(passed, output, held_out_passed=held_out, tampered=tampered,
                        weak=weak)
        accepted, mismatch = verdict.accepted, verdict.claim_mismatch
        # The eval's own provenance at the parent (plan E4). An eval whose
        # command the parent got from a node that read untrusted content is
        # recorded as such; acceptance by it does not open a trusted gate.
        eval_tainted, eval_sources = False, ()
        if self._taint_engine is None and spec.author_root is not None:
            eval_tainted = bool(spec.author_root.is_tainted)
            eval_sources = tuple(sorted(s.value for s in spec.author_root.sources))
        if self._taint_engine is not None and spec.command:
            # what the command text itself carries in the ledger — the root of the
            # node whose output it came from — not the parent's context root,
            # which any returned child taints and which an operator's config
            # never came through
            eval_root = self._taint_engine.derive_carried(spec.command)
            if spec.author_root is not None:
                eval_root = CausalRoot.mint(eval_root, spec.author_root)
            eval_tainted = bool(eval_root.is_tainted)
            eval_sources = tuple(sorted(s.value for s in eval_root.sources))
        record = AcceptanceRecord(
            eval_ref=spec.eval_ref, artifact_digest=digest,
            task_id=assignment.task_id if assignment else "",
            attempt=assignment.attempt if assignment else 0,
            observed_output_digest=out_digest, accepted=accepted,
            claim_mismatch=mismatch, summary=summary[:200],
            overfit_suspected=verdict.overfit_suspected, eval_tampered=tampered,
            eval_tainted=eval_tainted, eval_sources=eval_sources,
            baseline_failed=(None if baseline_passed is None else not baseline_passed),
            eval_strength=strength, weak_eval=verdict.weak_eval,
        )
        if assignment is not None:
            self._acceptances[assignment.task_id] = record
        payload = {**record.to_payload(), "child_node_id": child_id,
                   "runner": spec.runner}
        marker: str | None = None
        if not accepted:
            effect = reject_effect(spec.on_reject, claim_mismatch=verdict.suspicious,
                                   weak_eval=verdict.weak_eval)
            payload["on_reject"] = spec.on_reject
            payload["needs_operator"] = effect.needs_operator
            payload["tightened"] = effect.tighten_to_cautious
            if mismatch:
                # only the matched words of the claim, never the child's answer
                payload["claim"] = claimed_pass(output) or ""
            if effect.tighten_to_cautious and self._degradation_engine is not None:
                self._degradation_engine.tighten(
                    DegradationLevel.CAUTIOUS,
                    reason=("acceptance: child claimed a pass the parent's eval did "
                            "not see" if mismatch else
                            "acceptance: visible checks pass, held-out checks fail "
                            "(overfit suspected)" if verdict.overfit_suspected else
                            "acceptance: the eval's own files were changed"
                            if tampered else
                            f"acceptance: {spec.eval_ref} rejected {child_id}"),
                    trigger_intent="spawn",
                )
            if assignment is not None and not effect.retry_allowed:
                self._assignments.close_task(assignment.task_id)
            marker = (f"[child rejected by acceptance {spec.eval_ref}: {summary[:160]}]"
                      + (" Retry with a narrower task." if effect.retry_allowed else "")
                      + (" Escalated to the operator." if effect.needs_operator else ""))
        trace_events.append(TraceEvent(
            kind=(TraceEventKind.CHILD_ACCEPTED if accepted
                  else TraceEventKind.CHILD_REJECTED),
            node_id=envelope.node_id, sequence=len(trace_events), payload=payload,
        ))
        return record, marker

    # ── effect lease (plan L4) ────────────────────────────────────────────────

    @staticmethod
    def _requested_ttl(intent: Intent, role) -> float:  # noqa: ANN001
        from axor_core.kernel.lease import DEFAULT_REMOTE_TTL

        if role is not None and role.lease_ttl is not None:
            return float(role.lease_ttl)
        return DEFAULT_REMOTE_TTL

    def _lease_for_child(self, intent: Intent, role, assignment: Assignment | None,  # noqa: ANN001
                         child_id: str, envelope: ExecutionEnvelope,
                         trace_events: list) -> dict:
        """The child's lease and remote_spawn, as GovernedNode kwargs. A child
        is lease-bound when it runs on another host, when its role says so, or
        when this node is lease-bound itself (a lease never outlives its
        grantor's). remote_spawn reaches a child only through its role."""
        from axor_core.kernel.lease import GrantedLease, HeldLease, child_ttl

        out: dict = {"remote_spawn_hosts": (self._remote_spawn_hosts
                                            if role is not None and role.remote_spawn
                                            else None)}
        host = intent.payload.get("host")
        remote = host not in (None, "", "local")
        bound = remote or self._lease_bound or (role is not None and role.lease_ttl is not None)
        if not bound:
            return out
        now = self._lease_clock()
        ttl = child_ttl(self._requested_ttl(intent, role), self._lease, self._lease_bound, now)
        task_id = assignment.task_id if assignment is not None else child_id
        attempt = assignment.attempt if assignment is not None else 0
        out.update(lease=HeldLease(task_id, attempt, ttl, now), lease_bound=True,
                   lease_clock=self._lease_clock, lease_grace=self._lease_grace)
        self._granted[task_id] = GrantedLease(task_id, attempt, ttl, now, self._lease_grace)
        trace_events.append(TraceEvent(
            kind=TraceEventKind.LEASE_GRANTED, node_id=envelope.node_id,
            sequence=len(trace_events),
            payload={"child_node_id": child_id, "task_id": task_id, "attempt": attempt,
                     "ttl": ttl, "host": host if remote else ""}))
        return out

    @staticmethod
    def _record_exit(child_executor, child_id: str, envelope: ExecutionEnvelope,  # noqa: ANN001
                     trace_events: list) -> None:
        """plan L5: ``destroyed`` only from whoever supervised the process and
        saw it exit — the executor that ran it, if it can say. Never inferred
        from a return, a silence or a crash at this end."""
        observed = getattr(child_executor, "exit_observed", None)
        if not callable(observed):
            return
        try:
            seen = observed(child_id)
        except Exception:  # noqa: BLE001 - an exit it cannot report is not claimed
            return
        if not isinstance(seen, dict) or "returncode" not in seen:
            return
        trace_events.append(TraceEvent(
            kind=TraceEventKind.NODE_EXITED, node_id=envelope.node_id,
            sequence=len(trace_events),
            payload={"child_node_id": child_id, "returncode": seen.get("returncode"),
                     "observed_by": str(seen.get("observed_by", "supervisor"))}))

    def lease_remaining(self) -> float | None:
        """Seconds of effect authority left; None = not lease-bound."""
        if not self._lease_bound:
            return None
        return self._lease.remaining(self._lease_clock()) if self._lease else 0.0

    def renew_lease(self, ttl: float) -> None:
        """The parent's renewal: the TTL counts from now, on this node's clock."""
        if self._lease is not None:
            self._lease = self._lease.renewed(ttl, self._lease_clock())
            self._lease_expiry_said = False

    def _lease_denial(self, tool: str, node_id: str) -> str | None:
        from axor_core.kernel.lease import lease_denial

        reason = lease_denial(self._lease, self._lease_bound, tool, self._lease_clock())
        if reason is not None and not self._lease_expiry_said \
                and self._trace_sink is not None:
            # said once per expiry: the node narrowed itself
            self._lease_expiry_said = True
            lease = self._lease
            self._trace_sink.append(TraceEvent(
                kind=TraceEventKind.LEASE_EXPIRED, node_id=node_id,
                sequence=len(self._trace_sink),
                payload={"task_id": lease.task_id if lease else "",
                         "attempt": lease.attempt if lease else 0,
                         "ttl": lease.ttl if lease else 0.0, "tool": tool}))
        return reason

    def fence_silent(self, task_id: str, authority: "GovernanceAuthority | None" = None
                     ) -> str | None:
        """Fence a child attempt that went silent (spec v2 Ch.4 §4d). Without
        an operator, only once its lease has provably run out at this end
        (ttl + grace after the last renewal): then the old attempt can no
        longer act, and a new one cannot make two. Returns the refusal, or
        None when fenced."""
        from axor_core.kernel.lease import silent_fence_refusal

        from axor_core.contracts.degradation import GovernanceAuthority

        operator = (isinstance(authority, GovernanceAuthority)
                    and authority.authority_type == "human_operator"
                    and bool(authority.authority_id) and bool(authority.reason_code))
        state = self._assignments.state(task_id)
        attempt = state.last_attempt if state is not None else 0
        if state is None or attempt not in state.live or attempt in state.fenced \
                or state.settled == attempt:
            return f"fence_refused: no open attempt for task {task_id!r}"
        lease = self._granted.get(task_id)
        if lease is not None and lease.attempt != attempt:
            lease = None
        refusal = silent_fence_refusal(lease, self._lease_clock(), operator=operator)
        if refusal is not None:
            return refusal
        by = getattr(authority, "authority_id", "") if operator else "lease_expired"
        self._assignments.fence(task_id, reason="silent", by=by, attempt=attempt)
        return None

    async def _renew_while_running(self, child: "GovernedNode", task_id: str,
                                   attempt: int, requested: float,
                                   cancel_token) -> None:
        """Renew the child's lease at a third of its TTL while it runs —
        unless its attempt is fenced, this node is stopped, or its budget is
        spent, and never past what this node itself has left."""
        import asyncio

        from axor_core.kernel.lease import GrantedLease, child_ttl, renewal_refusal

        while True:
            granted = self._granted.get(task_id)
            if granted is None or granted.attempt != attempt:
                return
            await asyncio.sleep(max(0.05, granted.ttl / 3))
            state = self._assignments.state(task_id)
            fenced = state is not None and attempt in state.fenced
            cap = self._budget_cap_calls
            loop = getattr(self, "_live_loop", None)
            spent = loop._budget_spent_calls if loop is not None else None
            refusal = renewal_refusal(
                fenced=fenced, stopped=cancel_token.is_cancelled(),
                budget_exhausted=cap is not None and spent is not None and spent >= cap)
            if refusal is not None:
                return
            now = self._lease_clock()
            ttl = child_ttl(requested, self._lease, self._lease_bound, now)
            if ttl <= 0:
                return
            child.renew_lease(ttl)
            self._granted[task_id] = GrantedLease(task_id, attempt, ttl, now,
                                                  self._lease_grace)

    def _fence_unrun(self, assignment: Assignment | None, reason: str, by: str) -> None:
        if assignment is not None:
            self._assignments.fence(assignment.task_id, reason=reason, by=by,
                                    attempt=assignment.attempt)

    async def _handle_spawn_child(
        self,
        intent: Intent,
        envelope: ExecutionEnvelope,
        extension_bundle: ExtensionBundle | None,
        parent_policy: ExecutionPolicy,
        trace_events: list,
        assignment: Assignment | None = None,
        seen: dict | None = None,
        budget_calls: int | None = None,
    ) -> str:
        """
        Handle spawn_child intent — create a child GovernedNode and run it.
        Budget check happens before spawning.

        With an ``assignment``, the child's return is judged by the fence
        (kernel/assignment.py): it settles the task, or — if the attempt was
        fenced meanwhile — it is an orphan, kept as evidence, handed back marked
        and tainted, and settles nothing.
        """
        child_task = intent.payload.get("task", envelope.task)
        # The role was gated in the loop (declared, model switch allowed); here it
        # only resolves to what the operator configured for it.
        role = self._child_roles.get(intent.payload.get("role") or "")
        if role is not None:
            intent = Intent(
                kind=intent.kind,
                payload={**intent.payload, "executor_label": role.label,
                         **({"eval_ref": role.accept.eval_ref}
                            if role.accept is not None else {})},
                node_id=intent.node_id,
                sequence=intent.sequence,
            )

        # budget check before spawn
        if self._budget_engine:
            decision = self._budget_engine.on_child_requested(
                parent_envelope=envelope,
                child_task=child_task,
            )
            if envelope.cancel_token.is_cancelled():
                self._fence_unrun(assignment, "budget_exhausted", envelope.node_id)
                return "[child spawn denied: budget exhausted]"
            if decision.action == OptimizationAction.DENY_CHILD:
                self._fence_unrun(assignment, "budget_denied", envelope.node_id)
                return f"[child spawn denied: {decision.reason}]"
            if decision.action == OptimizationAction.COMPRESS_CONTEXT:
                log.warning(
                    "budget: context compression recommended before child spawn (node=%s, reason=%s)",
                    envelope.node_id, decision.reason,
                )

        child_task_str, child_lineage = (
            self._child_spawner.prepare_child(
                spawn_intent=intent,
                parent_envelope=envelope,
                intent_loop=IntentLoop(
                    self._cap_executor, trace_events, self._depth
                ),
                trace_events=trace_events,
            )
        )

        child_raw_state = RawExecutionState(
            task=child_task_str,
            session_id=envelope.parent_metadata.get("session_id", ""),
            parent_export=envelope.context.working_summary,
            session_state={},
            memory_fragments=[],
            lineage=child_lineage,
        )

        # Build child taint engine before constructing the node so taint
        # inheritance is set atomically via the constructor, not via private field.
        child_taint = TaintEngine(node_id=child_lineage.node_id)
        # Spawn inheritance is PER-VALUE: the child inherits the parent's
        # value-ledger, NOT the coarse session-taint flag (which would re-explode
        # taint over the subtree). Subtree lock-down is via the SHARED degradation
        # engine; lateral protection across the node tree is preserved per-value.
        child_taint.inherit_value_ledger(self._taint_engine)

        # Degradation posture at spawn (spec v2 Ch.4 §3). Default: the v0.13
        # shared engine (subtree lock-down). Opt-in per-node: a FRESH engine
        # seeded at max(parent level, NORMAL) — the child inherits a derived
        # posture, not a blank one; spawn narrows or preserves, never widens.
        child_degradation = self._degradation_engine
        if self._per_node_degradation and self._degradation_engine is not None:
            from axor_core.node.spawn import inherit_degradation

            child_degradation = inherit_degradation(
                self._degradation_engine, child_lineage.node_id
            )

        child_executor = (
            role.executor if role is not None and role.executor is not None
            else self._child_executor or self._executor
        )
        child_node = GovernedNode(
            executor=child_executor,
            capability_executor=self._cap_executor,
            analyzer=self._analyzer,
            selector=self._selector,
            composer=self._composer,
            context_manager=self._context_manager,
            budget_engine=self._budget_engine,
            trace_collector=self._trace_collector,
            trace_config=self._trace_config,
            current_depth=self._depth + 1,
            child_executor=self._child_executor,
            escalation_callback=self._escalation_callback,
            degradation_engine=child_degradation,
            per_node_degradation=self._per_node_degradation,
            max_intents_per_session=self._max_intents_per_session,
            max_total_spawns=self._max_total_spawns,
            # plan G9: the child enforces the slice it was allocated
            budget_cap_calls=min((c for c in (budget_calls, self._budget_cap_calls)
                                  if c is not None), default=None),
            budget_cap_cost=self._budget_cap_cost,
            tool_weights=self._tool_weights,
            default_tool_weight=self._default_tool_weight,
            taint_engine=child_taint,
            consequence_overrides=self._consequence_overrides,
            value_policies=self._value_policies,
            positional_sinks=self._positional_sinks,
            egress_sinks=self._egress_sinks,
            untrusted_sources=self._untrusted_sources,
            sensitive_sources=self._sensitive_sources,
            imperative_sinks=self._imperative_sinks,
            integrity_sinks=self._integrity_sinks,
            benign_tools=self._benign_tools,
            driving_args=self._driving_args,
            field_contracts=self._field_contracts,
            consumption_attested=self._consumption_attested,
            require_egress_allowlist=self._require_egress_allowlist,
            require_tool_roles=self._require_tool_roles,
            integrity_origins=self._integrity_origins,
            records=self._records,
            trajectory_observers=self._trajectory_observers,
            invocation_recorder=self._invocation_recorder,
            adjudicator=self._adjudicator,
            federation_gateway=self._federation_gateway,
            admission=self._admission,  # stop cascades down the subtree (spec 12.2)
            directives=self._directives,
            child_roles=self._child_roles,
            max_parallel_children=self._max_parallel_children,
            # the meet: a child judged by an eval cannot write the eval's files
            protected_paths=(*self._protected_paths,
                             *(role.accept.paths if role is not None
                               and role.accept is not None else ())),
            sibling_breaker=self._sibling_breaker,
            **self._lease_for_child(intent, role, assignment, child_lineage.node_id,
                                    envelope, trace_events),
        )

        child_cancel = envelope.cancel_token.child_token()
        renewing = None
        granted = self._granted.get(assignment.task_id) if assignment is not None else None
        if granted is not None and granted.attempt == assignment.attempt:
            import asyncio as _asyncio

            renewing = _asyncio.ensure_future(self._renew_while_running(
                child_node, assignment.task_id, assignment.attempt,
                self._requested_ttl(intent, role), envelope.cancel_token))
        try:
            child_result = await child_node.run(
                raw_state=child_raw_state,
                extension_bundle=extension_bundle,
                parent_policy=parent_policy,
                # a role's policy is the child's starting point; run() still
                # composes it under parent_policy and validates the result
                override_policy=role.policy if role is not None else None,
                cancel_token=child_cancel,
            )
        except Exception as exc:  # noqa: BLE001 — crash/disappearance path
            # Death by crash (spec v2 Ch.4 §4): a crashed child cannot be
            # treated as having returned clean — absence is a FACT at the
            # parent, folded into the degradation recompute. The audit trail
            # stays intact; cancellation (BaseException) still propagates.
            from axor_core.contracts.trace import ChildStaleEvent

            stale_child = (
                child_raw_state.lineage.node_id
                if child_raw_state.lineage
                else "unknown"
            )
            trace_events.append(
                ChildStaleEvent(
                    kind=TraceEventKind.CHILD_STALE,
                    node_id=envelope.node_id,
                    sequence=len(trace_events),
                    payload={
                        "child_node_id": stale_child,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
            )
            if self._degradation_engine is not None:
                self._degradation_engine.tighten(
                    DegradationLevel.CAUTIOUS,
                    reason=f"node_stale: child {stale_child} died without "
                    f"returning ({type(exc).__name__})",
                    trigger_intent="spawn",
                )
            # A dead attempt is fenced, so the task may be retried; a return
            # that somehow still arrives from it later is an orphan.
            self._fence_unrun(assignment, "node_stale", envelope.node_id)
            return f"[child failed: node_stale ({type(exc).__name__})]"
        finally:
            if renewing is not None:
                renewing.cancel()
            self._record_exit(child_executor, child_lineage.node_id, envelope, trace_events)

        if seen is not None:
            seen["spent_calls"] = getattr(child_node, "last_spent_calls", None)

        # plan G8: a child that ended at RESTRICTED or above is a fact at the
        # parent. Only a child with an engine of its own can be told apart — a
        # shared engine's level is the whole subtree's, not this child's.
        if (child_degradation is not None
                and child_degradation is not self._degradation_engine):
            level = child_degradation.state.level
            if level >= DegradationLevel.RESTRICTED:
                if seen is not None:
                    seen["restricted"] = True
                trace_events.append(TraceEvent(
                    kind=TraceEventKind.CHILD_RESTRICTED, node_id=envelope.node_id,
                    sequence=len(trace_events),
                    payload={"child_node_id": child_lineage.node_id,
                             "level": level.name}))

        # An executor whose tool calls ran OUTSIDE this node's loop — a CLI agent
        # governed by its own hooks — may report them for the node it ran:
        #   executed_calls(node_id)    -> [(tool, args), ...] that actually ran
        #   output_provenance(node_id) -> CausalRoot of what it read, or None
        # Both only ADD: calls back findings, provenance taints the output.
        child_id = child_lineage.node_id
        executed = list(getattr(child_node, "last_approved_calls", []))
        external_root = None
        reported = getattr(child_executor, "executed_calls", None)
        if callable(reported):
            try:
                executed += list(reported(child_id) or [])
            except Exception:  # noqa: BLE001 - a report is evidence, never a crash
                log.warning("executor could not report calls for %s", child_id,
                            exc_info=True)
        provenance = getattr(child_executor, "output_provenance", None)
        if callable(provenance):
            try:
                external_root = provenance(child_id)
            except Exception:  # noqa: BLE001
                # unknown provenance is untrusted provenance
                external_root = CausalRoot.cross_process_in()

        # What the parent is handed. A findings role's answer is checked against
        # the files the child actually read first (axor_core.node.findings): the
        # parent receives the same findings, each marked verified or not.
        returned = child_result.output
        checked: dict | None = None
        if role is not None and role.output == "findings":
            import json as _json

            from axor_core.node.findings import verify_findings

            checked = verify_findings(child_result.output, executed)
            returned = _json.dumps(checked, ensure_ascii=False)

        # The fence decides whether this return counts. An orphan's output is
        # marked as such for the parent, and its provenance below gains an
        # untrusted cross-process root whatever else it carries: a superseded
        # attempt's answer is evidence, never a fact the parent may act on.
        orphan = (assignment is not None
                  and self._assignments.close(assignment) == "orphan")
        if orphan:
            returned = (f"[orphan result: task {assignment.task_id!r} attempt "
                        f"{assignment.attempt} was fenced; this output settles "
                        f"nothing]\n{returned}")

        # Provenance of the child's returned output, registered into the parent's
        # per-value ledger so a parent sink later carrying it is gated. A checked
        # findings answer is a re-encoding of the child's output, so it carries the
        # same root — re-encoding launders nothing.
        if self._taint_engine is not None and child_result.output:
            if self._federation_gateway is not None:
                # Federation on: an in-process child is a same-process, same-kernel
                # peer — trivially compatible — so restore its ACTUAL per-value
                # provenance for the output (read from the child engine) instead of a
                # blanket untrusted re-mint. A clean child output stays clean; an
                # output carrying a secret / web value the child read is registered
                # tainted (and a sensitive one re-arms the parent's egress floor).
                child_root = child_taint.derive_value(child_result.output)
                if external_root is not None:
                    child_root = CausalRoot.mint(child_root, external_root)
                if orphan:
                    child_root = CausalRoot.mint(child_root,
                                                 CausalRoot.cross_process_in())
                self._taint_engine.register_value(child_result.output, child_root)
                if returned is not child_result.output:
                    self._taint_engine.register_value(returned, child_root)
            else:
                # Federation off (conservative default): the child output crosses a
                # trust boundary we do not audit, so re-mint it untrusted. This
                # over-taints a clean child output, but guarantees a child cannot
                # launder a secret / web value it read by returning it.
                remint = CausalRoot.cross_process_in()
                if external_root is not None:
                    remint = CausalRoot.mint(remint, external_root)
                self._taint_engine.register_value(child_result.output, remint)
                if returned is not child_result.output:
                    self._taint_engine.register_value(returned, remint)

        if (orphan and self._taint_engine is not None
                and not child_result.output and returned):
            self._taint_engine.register_value(returned, CausalRoot.cross_process_in())

        # Acceptance: the parent runs the role's eval on the artifact itself. An
        # orphan is not judged — it settled nothing. A rejection hands the parent
        # a marker instead of the work; the marker quotes the eval's own output,
        # which the child's code produced, so it enters untrusted.
        if role is not None and role.accept is not None and not orphan:
            _, marker = await self._accept(
                role, assignment, child_executor, child_id,
                str(child_result.output or ""), envelope, trace_events)
            if marker is not None:
                returned = marker
                if self._taint_engine is not None:
                    self._taint_engine.register_value(
                        marker, CausalRoot.cross_process_in())

        # emit child_completed into parent trace
        from axor_core.contracts.trace import TraceEvent

        trace_events.append(
            TraceEvent(
                kind=TraceEventKind.CHILD_COMPLETED,
                node_id=envelope.node_id,
                sequence=len(trace_events),
                payload={
                    "child_node_id": child_raw_state.lineage.node_id
                    if child_raw_state.lineage
                    else "unknown",
                    "tokens": child_result.token_usage.total,
                    "cancelled": child_result.metadata.get("cancelled", False),
                    **({"findings_verified": checked["verified"],
                        "findings_unverified": checked["unverified"]}
                       if checked is not None else {}),
                },
            )
        )

        # record child tokens in parent budget tracker so total_tokens_spent() is accurate
        if self._budget_engine:
            child_lineage = child_raw_state.lineage
            child_node_id = child_lineage.node_id if child_lineage else "child"
            # Register the child's lineage (parent + depth) before recording, so
            # depth_tokens()/subtree accounting see the real tree, not depth=0/parent=None.
            if child_lineage:
                self._budget_engine.register_node(
                    child_node_id, child_lineage.parent_id, child_lineage.depth
                )
            self._budget_engine.record_child_tokens(
                node_id=child_node_id,
                input_tokens=child_result.token_usage.input_tokens,
                output_tokens=child_result.token_usage.output_tokens,
                tool_tokens=child_result.token_usage.tool_tokens,
                context_tokens=child_result.token_usage.context_tokens,
                cache_creation_input_tokens=(
                    child_result.token_usage.cache_creation_input_tokens
                ),
                cache_read_input_tokens=(
                    child_result.token_usage.cache_read_input_tokens
                ),
            )

        return returned

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _build_lineage(self, raw_state: RawExecutionState) -> LineageSummary:
        if raw_state.lineage is not None:
            return raw_state.lineage
        from axor_core.node.envelope import _new_node_id

        return LineageSummary(
            node_id=_new_node_id(),
            parent_id=None,
            depth=self._depth,
            ancestry_ids=[],
            inherited_restrictions=[],
        )

    def _stub_context_view(
        self,
        raw_state: RawExecutionState,
        policy: ExecutionPolicy,
        lineage: LineageSummary,
    ) -> ContextView:
        """Minimal ContextView when no ContextManager is injected."""
        from axor_core.contracts.context import ContextFragment

        fragments = [
            ContextFragment(
                kind="fact",
                content=raw_state.task,
                token_estimate=estimate_tokens(raw_state.task),
                source="raw_task",
            )
        ]
        if raw_state.parent_export:
            fragments.append(
                ContextFragment(
                    kind="parent_export",
                    content=raw_state.parent_export,
                    token_estimate=estimate_tokens(raw_state.parent_export),
                    source="parent_node",
                )
            )
        total = sum(f.token_estimate for f in fragments)
        return ContextView(
            node_id=lineage.node_id,
            working_summary=raw_state.task,
            visible_fragments=fragments,
            active_constraints=[
                policy.context_mode.value,
                policy.compression_mode.value,
            ],
            lineage=lineage,
            token_count=total,
            compression_ratio=1.0,
        )

    def _extract_token_usage(
        self,
        trace_events: list,
        context: ContextView,
    ) -> TokenUsage:
        from axor_core.contracts.trace import TokensSpentEvent

        spent = next(
            (
                e
                for e in reversed(trace_events)
                if isinstance(e, TokensSpentEvent)
            ),
            None,
        )
        if spent:
            return TokenUsage(
                input_tokens=spent.input_tokens,
                output_tokens=spent.output_tokens,
                tool_tokens=spent.tool_tokens,
                context_tokens=spent.context_tokens,
                cache_creation_input_tokens=spent.cache_creation_input_tokens,
                cache_read_input_tokens=spent.cache_read_input_tokens,
            )
        return TokenUsage(
            input_tokens=0,
            output_tokens=0,
            tool_tokens=0,
            context_tokens=context.token_count,
        )

    def _partial_result(
        self,
        envelope: ExecutionEnvelope,
        output: str,
        payload: dict,
        trace_events: list,
    ) -> ExecutionResult:
        """Return a partial governed result when execution is cancelled."""
        token_usage = self._extract_token_usage(trace_events, envelope.context)
        return ExecutionResult(
            node_id=envelope.node_id,
            output=output or "[cancelled]",
            export_payload={"output": output, "cancelled": True},
            token_usage=token_usage,
            metadata={
                "policy": envelope.policy.name,
                "cancelled": True,
                "cancel_reason": envelope.cancel_token.reason.value
                if envelope.cancel_token.reason
                else "unknown",
            },
        )


def _stamp(event, *, node_id: str, sequence: int):
    return dataclasses.replace(event, node_id=node_id, sequence=sequence)
