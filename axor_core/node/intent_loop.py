from __future__ import annotations

import logging
import os
import re
import copy
import dataclasses
import traceback
from typing import TYPE_CHECKING, Any, AsyncIterator, Awaitable, Callable

from axor_core.capability.executor import CapabilityExecutor
from axor_core.contracts.anomaly import NormalizedIntent
from axor_core.contracts.cancel import CancelReason
from axor_core.contracts.envelope import ExecutionEnvelope
from axor_core.contracts.approval import ApprovalRequest
from axor_core.contracts.intent import Intent, IntentKind, ResolvedIntent
from axor_core.contracts.canonical import ConsequenceClass
from axor_core.contracts.policy import PolicyDecision, PolicyDecisionKind
from axor_core.policy.consequence import consequence_class
from axor_core.policy.value_policy import check_value_policies
from axor_core.policy.gates import (
    consumption_gate,
    carrier_gate,
    consequence_gate,
    integrity_superseded_by_decidable,
    positional_gate,
    ssrf_gate,
    taint_gate,
)
from axor_core.kernel.consumption import validate_consumption_contracts
from axor_core.kernel.registration import (
    validate_value_policies,
    validate_egress_allowlists,
    validate_driving_arg_allowlists,
    validate_egress_driving_args,
    tool_is_classified,
    validate_record_closure,
)
from axor_core.taint.engine import TaintEngine
from axor_core.policy.sinks import INSTRUCTION_COMPLETE_SINKS
from axor_core.policy.provenance import (
    ValueRefLedger,
    call_payload,
    declared_roles,
    derive_driving_root,
    output_root,
    is_trusted_tool,
    result_payload,
    seed_operator_trusted,
    source_tokens,
)
from axor_core.contracts.result import ExecutorEvent, ExecutorEventKind
from axor_core.contracts.taint import TrustedOrigin, resolve_integrity_origins
from axor_core.contracts.trace import (
    CancelledEvent,
    IntentDeniedEvent,
    SinkDensityEvent,
    TaintPropagatedEvent,
    TokensSpentEvent,
    TraceEvent,
    TraceEventKind,
)
from axor_core.contracts.denial import DenialResponse
from axor_core.errors.exceptions import (
    ToolNotAllowedError,
    ToolNotFoundError,
)
from axor_core.capability.lease_validator import (
    extract_path_arg,
    path_matches_allowlist,
)
from axor_core.contracts.degradation import DegradationLevel
from axor_core.degradation.engine import _LOCKED_ALLOWED_TOOLS
from axor_core.policy.normalizer import IntentNormalizer
from axor_core.node.canonicalizer import IntentCanonicalizer
from axor_core.node.escalation import EscalationManager, _PendingConsumption
from axor_core.kernel.adjudicator import (
    Adjudicator,
    MemoizingAdjudicator,
    projection_hash,
)
from axor_core.federation.value import FederatedValue
from axor_core.federation.gateway import FederationError
from axor_core.taint.causal_root import CausalRoot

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

# Exception types from a tool execution that are expected and should be
# converted to a structured denial. Anything outside this set is a real
# programming error that we still convert to a denial (so the user-facing
# conversation continues) but log loudly so the bug isn't invisible.
_KNOWN_TOOL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    ToolNotAllowedError,
    ToolNotFoundError,
    ValueError,
    OSError,
    PermissionError,
    FileNotFoundError,
    TimeoutError,
)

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

_PATCH_FILE = re.compile(r"^\*\*\* (?:Add|Update|Delete|Move) (?:File|to): (.+)$", re.M)


def _write_targets_of(args: dict) -> list[str]:
    """Every path a write-family call names: its path argument, a move's
    source and destination, a list (or newline-joined string) of paths, and
    each file of an apply_patch body."""
    out = [extract_path_arg(args)]
    for key in ("notebook_path", "source", "destination", "new_path", "old_path", "target"):
        if isinstance(args.get(key), str):
            out.append(args[key])
    for key in ("paths", "files"):
        value = args.get(key)
        if isinstance(value, str):
            out += value.split("\n")
        elif isinstance(value, (list, tuple)):
            out += [p for p in value if isinstance(p, str)]
    for key in ("input", "patch", "command", "content"):
        if isinstance(args.get(key), str) and "*** " in args[key]:
            out += [m.strip() for m in _PATCH_FILE.findall(args[key])]
    return [p for p in out if p]


# Tools whose path argument is a file they write (plan E2).
_PATH_WRITE_TOOLS = frozenset({"write", "edit", "multiedit", "notebookedit", "apply_patch",
                               "create_file", "str_replace", "delete", "move", "rename"})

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


# `_deny`'s default: the response names the category the denial was recorded under.
_SAME_CATEGORY: Any = object()


@dataclasses.dataclass
class _ToolCall:
    """State one tool call carries through the steps of `_resolve_tool_intent`."""
    intent: Intent
    tool_name: str
    tool_args: Any
    envelope: ExecutionEnvelope
    decision: Any = None
    pending_consumption: Any = None
    normalized: NormalizedIntent | None = None
    deferred_consequence: str | None = None
    exec_args: Any = None
    escalation_authorised: bool = False


class IntentLoop:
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

    def _call_cap(self) -> int | None:
        """The call cap in force now: this loop's own, lowered by the operator's
        if one is set. Read at every check, so a cap the operator tightens
        mid-run binds the next call — it was applied to the adapter's session
        and never read by the loop that spends the budget."""
        cap = self._budget_cap_calls
        if self._directives is not None:
            plane = self._directives.budget_cap_calls()
            if plane is not None:
                cap = plane if cap is None else min(cap, plane)
        return cap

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
                        if self._tool_result_callback is not None:
                            await self._tool_result_callback(
                                tool_use_id, tool_name, result, True
                            )
                        else:
                            yield ExecutorEvent(
                                kind=ExecutorEventKind.TEXT,
                                payload={
                                    "tool_result": result,
                                    "approved": True,
                                },
                                node_id=envelope.node_id,
                            )
                        continue

                    # spawn_child is a special intent — not a regular tool call.
                    # One child, or a batch (args.children) started in parallel;
                    # every child passes the same gates either way.
                    if (
                        tool_name == "spawn_child"
                        and self._spawn_callback is not None
                    ):
                        child_result, approved = await self._dispatch_spawn(
                            tool_use_id, tool_name, event.payload, envelope,
                        )
                        if self._tool_result_callback is not None:
                            await self._tool_result_callback(
                                tool_use_id, tool_name, child_result, approved
                            )
                        else:
                            yield ExecutorEvent(
                                kind=ExecutorEventKind.TEXT,
                                payload={
                                    "tool_result": child_result,
                                    "approved": approved,
                                },
                                node_id=envelope.node_id,
                            )
                        continue

                    if (
                        tool_name == "send_message"
                        and self._message_bus is not None
                    ):
                        sent, approved = self._dispatch_message(event.payload, envelope)
                        if self._tool_result_callback is not None:
                            await self._tool_result_callback(
                                tool_use_id, tool_name, sent, approved
                            )
                        else:
                            yield ExecutorEvent(
                                kind=ExecutorEventKind.TEXT,
                                payload={"tool_result": sent, "approved": approved},
                                node_id=envelope.node_id,
                            )
                        continue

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

                    if self._tool_result_callback is not None:
                        # adapter-driven path (e.g. ClaudeCodeExecutor + ToolResultBus)
                        # callback pushes result into adapter's bus
                        # executor reads from bus and injects into conversation itself
                        await self._tool_result_callback(
                            event.payload.get("tool_use_id", ""),
                            event.payload.get("tool", ""),
                            resolved.result,
                            resolved.approved,
                        )
                        # do NOT yield — executor manages the tool result injection
                    else:
                        # default path — yield result as TEXT event
                        # executor sees it in the stream (mock executors, tests)
                        yield ExecutorEvent(
                            kind=ExecutorEventKind.TEXT,
                            payload={
                                "tool_result": resolved.result,
                                "approved": resolved.approved,
                            },
                            node_id=envelope.node_id,
                        )

                case ExecutorEventKind.TEXT:
                    # pass through — export.py will filter later
                    yield event

                case ExecutorEventKind.STOP:
                    self._record_token_event(event, envelope)
                    yield event

                case ExecutorEventKind.ERROR:
                    yield event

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

    def _deny(
        self,
        intent: Intent,
        reason: str,
        envelope: ExecutionEnvelope,
        category: str | None,
        *,
        answer: Any = _SAME_CATEGORY,
        signal: bool = True,
        normalized: NormalizedIntent | None = None,
    ) -> ResolvedIntent:
        """Record a denial under `category`, build the response (naming `answer`,
        by default the same category), signal degradation (unless `signal` is
        off; `normalized` rides along when given) and return the ResolvedIntent."""
        self._record_denial(intent, reason, envelope, category)
        denial_resp = _make_denial_response(
            reason, category if answer is _SAME_CATEGORY else answer
        )
        if signal:
            self._record_degradation_signal(intent, denial_resp, normalized)
        return ResolvedIntent(
            intent=intent,
            approved=False,
            reason=reason,
            result=denial_resp.to_tool_result(),
        )

    def _check_session_intent_cap(self, call: _ToolCall) -> ResolvedIntent | None:
        intent, envelope, tool_name = call.intent, call.envelope, call.tool_name
        # Session-level intent cap (DoS guard). Opt-in; None = unlimited.
        if (
            self._max_intents_per_session is not None
            and self._intent_sequence > self._max_intents_per_session
        ):
            reason = (
                f"session intent limit reached ({self._max_intents_per_session})"
            )
            self._record_denial(intent, reason, envelope, "budget")
            return ResolvedIntent(
                intent=intent,
                approved=False,
                reason=reason,
                result=_denial_result(tool_name, reason),
            )
        return None

    def _check_contract_and_capability(self, call: _ToolCall) -> ResolvedIntent | None:
        tool_name, envelope = call.tool_name, call.envelope

        # Consumption contract FIRST: the call is put into the representation its
        # handler consumes (closed field set, declared defaults, declared numeric
        # conversion) before anything reads it. From here on `tool_args` IS that
        # prepared set — the one every gate sees, the approval is bound to, and the
        # executor receives. A call that does not fit is refused outright.
        tool_args, contract_denial = consumption_gate(
            tool_name, call.tool_args, self._field_contracts
        )
        call.tool_args = tool_args
        if contract_denial is not None:
            return self._deny(
                call.intent, contract_denial.reason, envelope, contract_denial.category
            )
        intent = call.intent
        call.intent = intent = Intent(
            kind=intent.kind,
            payload={**intent.payload, "args": tool_args},
            node_id=intent.node_id,
            sequence=intent.sequence,
        )

        decision, pending_consumption = self._evaluate_tool_intent(intent, envelope)
        call.decision = decision
        call.pending_consumption = pending_consumption

        # A TRANSFORM decision rewrites the call. Resolve it HERE, before anything
        # is normalized or gated, and carry the result as the only argument set
        # from this point on: a gate that ran on the pre-transform arguments does
        # not justify executing the post-transform ones. Nothing in core emits
        # TRANSFORM today, so this is the premise made structural rather than a
        # bug being fixed — but the contract admits it and the executor honoured
        # it, which is exactly the shape of an unexamined premise.
        if decision.transformed_payload is not None:
            # A rewritten call is held to the same contract as a proposed one.
            tool_args, contract_denial = consumption_gate(
                tool_name, dict(decision.transformed_payload), self._field_contracts
            )
            call.tool_args = tool_args
            if contract_denial is not None:
                return self._deny(
                    intent, contract_denial.reason, envelope, contract_denial.category
                )
            call.intent = intent = Intent(
                kind=intent.kind,
                payload={**intent.payload, "args": tool_args},
                node_id=intent.node_id,
                sequence=intent.sequence,
            )

        if decision.kind == PolicyDecisionKind.DENY:
            return self._deny(
                intent, decision.reason, envelope, decision.category,
                answer=None, signal=decision.category != "protected",
            )
        return None

    def _check_budget(self, call: _ToolCall) -> ResolvedIntent | None:
        tool_name = call.tool_name
        # Budget cap (spec §15) — enforced at the loop boundary, in replay-parity
        # order (capability passed above; budget before the consequence/value/taint
        # cascade). The N+1th APPROVED call is denied: spent counts only calls that
        # cleared every gate (incremented at the execute site below), so a
        # gate-denied call burns no budget, exactly as the replay kernel folds it.
        # A budget denial is a typed fact (recorded + fed to degradation), so a run
        # that hits its ceiling stops loudly — it never silently overruns.
        budget_reason: str | None = None
        call_cap = self._call_cap()
        if (
            call_cap is not None
            and self._budget_spent_calls >= call_cap
        ):
            budget_reason = (
                f"budget: call cap {call_cap} exhausted "
                f"({self._budget_spent_calls} spent)"
            )
        elif (
            self._budget_cap_cost is not None
            and self._budget_spent_cost + self._tool_weight(tool_name)
            > self._budget_cap_cost
        ):
            budget_reason = (
                f"budget: cost cap {self._budget_cap_cost} exhausted "
                f"({self._budget_spent_cost} spent, "
                f"+{self._tool_weight(tool_name)} for '{tool_name}')"
            )
        if budget_reason is not None:
            return self._deny(call.intent, budget_reason, call.envelope, "budget")
        return None

    def _normalize_call(self, call: _ToolCall) -> None:
        intent = call.intent
        # Normalize early: the consequence gate needs the operation enum to
        # escalate a generic sink whose command is power-state-changing (e.g.
        # `bash shutdown`). Pure structural transform; reputation enrichment stays
        # telemetry-only and never gates.
        needs_normalized = (
            self._taint_engine is not None
            or self._degradation_engine is not None
            or self._reputation_enricher is not None
        )
        normalized: NormalizedIntent | None = None
        if needs_normalized:
            normalized = self._normalizer.normalize(intent)
        if self._reputation_enricher is not None and normalized is not None:
            normalized = self._reputation_enricher.enrich(normalized, intent)
            # Opt-in: a reputation threshold-CROSSING fact may tighten degradation
            # (tightening-only, a decidable fact — not the raw score). No-op unless
            # the degradation engine was given a detection_floor. Detection never
            # returns an allow decision; it can only tighten.
            if self._degradation_engine is not None:
                self._degradation_engine.record_detection(normalized)
                for ev in self._degradation_engine.drain_events():
                    self._trace_events.append(ev)
        # Stashed for `_call_payload`: a denial can be recorded from a dozen
        # places in this method, and threading the projection through every one
        # of them is how one of them ends up recording a call with no
        # `normalized` block — which replay then re-gates as a local no-op.
        self._normalized_of_call = normalized
        call.normalized = normalized

    def _check_tool_roles(self, call: _ToolCall) -> ResolvedIntent | None:
        tool_name = call.tool_name
        # STRICT role completeness (lazy, per call): an unclassified tool fails
        # closed instead of defaulting to a clean benign read. Mirrors the governor;
        # closes the fail-open-on-unknown-tool default on the streaming path too.
        if self._require_tool_roles and tool_name not in _LOCKED_ALLOWED_TOOLS \
                and not tool_is_classified(
                    tool_name,
                    untrusted_sources=self._untrusted_sources,
                    sensitive_sources=self._sensitive_sources,
                    egress_sinks=self._egress_sinks,
                    positional_sinks=self._positional_sinks,
                    benign_tools=self._benign_tools,
                    value_policies=self._value_policies,
                    integrity_sinks=self._integrity_sinks,
                ):
            role_denial = (
                f"tool {tool_name!r} has no declared data-flow role; STRICT mode "
                "refuses an unclassified tool (it would default to a clean read and "
                "arm no floor)"
            )
            return self._deny(
                call.intent, role_denial, call.envelope, "unclassified_tool"
            )
        return None

    def _check_consequence_gate(self, call: _ToolCall) -> ResolvedIntent | None:
        tool_name, envelope, normalized = call.tool_name, call.envelope, call.normalized
        # consequence axis — content-blind structural gate on the action class, part
        # of the pure allow decision. Catches a destructive/irreversible action
        # issued under trusted provenance that the provenance axes cannot see (e.g.
        # a host shutdown or disk wipe). Reads only the sink type + operation enum +
        # policy ceiling.
        consequence_denial = self._check_consequence(
            tool_name, envelope, call.tool_args,
            operation=normalized.operation if normalized is not None else None,
        )
        # Effect approval (opt-in) defers this one denial to the very end: an
        # approver is only ever asked about a call every OTHER gate admits, so the
        # arguments it has to render — untrusted content, necessarily — cannot be
        # used to talk past a gate that would have denied anyway. With the knob
        # off, the denial stands here exactly as before.
        if consequence_denial is not None:
            if envelope.policy.escalation_policy.call_approval:
                call.deferred_consequence = consequence_denial
            else:
                return self._deny(
                    call.intent, consequence_denial, envelope, "consequence_gate"
                )
        return None

    def _check_value_policies(self, call: _ToolCall) -> ResolvedIntent | None:
        # value-policy predicates — operator-registered range/enum predicates over
        # an admissible projection of an argument (e.g. transfer(amount) within
        # bounds). Content-blind: reads only the numeric/enum projection, discharged
        # by decidable decision procedures.
        value_denial = check_value_policies(
            call.tool_name, call.tool_args, self._value_policies
        )
        if value_denial is not None:
            return self._deny(call.intent, value_denial, call.envelope, "value_policy")
        return None

    def _check_degradation(self, call: _ToolCall) -> ResolvedIntent | None:
        tool_name, tool_args, normalized = call.tool_name, call.tool_args, call.normalized
        # normalize intent once — shared by taint, degradation, and reputation

        # ── allow gate (pure) — capability already checked above; here the
        # degradation-narrowed policy gate. Degradation is driven only by
        # structural facts; no probabilistic detector feeds it (ML/judge removed).
        if (self._degradation_engine is not None or self._level_floor() is not None) \
                and normalized is not None:
            # Per-value: hand the driving value's causal_root to the check
            # path so a value-keyed quarantine ("value:<src>") is matched here, not
            # only on the record_signal path. Without it derive_source_id falls back
            # to provenance/"unknown" and the narrowing silently misses.
            check_root = (
                derive_driving_root(
                    self._taint_engine, tool_args, self._driving_args.get(tool_name),
                    integrity_sink=tool_name in self._integrity_sinks,
                )
                if self._taint_engine is not None
                else None
            )
            degradation_denial = self._check_degradation_denial(
                tool_name, normalized, call.envelope, driving_root=check_root
            )
            if degradation_denial is not None:
                return self._deny(
                    call.intent, degradation_denial, call.envelope, "degradation",
                    answer=None, normalized=normalized,
                )
        return None

    # Shared gate denial → ResolvedIntent (records denial + degradation signal).
    def _gate_denial(self, call: _ToolCall, gd) -> ResolvedIntent:
        return self._deny(
            call.intent, gd.reason, call.envelope, gd.category,
            normalized=call.normalized,
        )

    def _check_data_flow_gates(self, call: _ToolCall) -> ResolvedIntent | None:
        normalized = call.normalized

        # SSRF / internal-destination gate — content-blind, always-on, and
        # independent of taint (this is a *destination* concern, not a data-flow
        # one): no agent should reach cloud metadata or the docker socket unless
        # policy explicitly allows it. Decoupling this from taint is what lets the
        # taint gate below be cleanly per-value without regressing SSRF safety.
        if normalized is not None:
            gd = ssrf_gate(call.tool_name, normalized)
            if gd is not None:
                return self._gate_denial(call, gd)
        return self._check_taint_gates(call)

    def _check_taint_gates(self, call: _ToolCall) -> ResolvedIntent | None:
        envelope, normalized = call.envelope, call.normalized
        tool_name, tool_args = call.tool_name, call.tool_args

        # taint enforcement — PER-VALUE. The gate decides on the *driving
        # argument's own* causal_root (content-derivation ledger), NOT a
        # session-wide flag. A clean-valued sink passes even when other values in
        # the session are tainted.
        # Known gap: content-derivation misses paraphrased / re-encoded influence;
        # soundly over-tainting opaque model output would collapse this back to
        # session-sticky tainting and needs a sound per-value interpreter backend.
        if normalized is not None:
            driving_root = derive_driving_root(
                self._taint_engine, tool_args, self._driving_args.get(tool_name),
                integrity_sink=tool_name in self._integrity_sinks,
            )

            # Density telemetry: record, per high-stakes sink firing, the per-value
            # taint (both axes) and the session-sticky shadow, split integrity vs
            # confidentiality so the taint-explosion asymmetry is visible. Uses the
            # same overrides as the enforcement gate so density and enforcement
            # agree on which sinks count.
            sink_consequence = consequence_class(
                tool_name, operation=normalized.operation,
                overrides=self._consequence_overrides, strict=self._strict,
            )
            if sink_consequence >= ConsequenceClass.REVERSIBLE:
                session_tainted, session_sensitive = (
                    self._taint_engine.session_shadow()
                    if hasattr(self._taint_engine, "session_shadow")
                    else (driving_root.is_tainted, driving_root.sensitive)
                )
                self._trace_events.append(SinkDensityEvent(
                    kind=TraceEventKind.SINK_DENSITY,
                    node_id=envelope.node_id,
                    sequence=len(self._trace_events),
                    operation=tool_name,
                    tainted=driving_root.is_tainted,
                    sensitive=driving_root.sensitive,
                    session_tainted=session_tainted,
                    session_sensitive=session_sensitive,
                ))

            # POSITIONAL ADMISSION. For a sink the operator DECLARED
            # instruction-incomplete, admission flips from the (leaky)
            # content-derivation deny-list to a sound positional allow-list: admit
            # ONLY if the driving value's carrier is instruction-incomplete, else
            # fail-closed. It does NOT consult driving_root.is_tainted — a paraphrase
            # that launders the content-derivation label cannot change the value's
            # FORM, and classify_carrier is structural, so admission holds against
            # semantic derivation, content-independently.
            gd = positional_gate(tool_name, tool_args, self._positional_sinks)
            if gd is not None:
                return self._gate_denial(call, gd)

            # Carrier / imperative-channel gate: a tainted FREE_TEXT value reaching
            # an instruction-following sink (spawn a sub-agent, send a message,
            # execute) is the imperative channel. Complements per-value: catches
            # free-text-as-directive the risky-op list below does not.
            gd = carrier_gate(
                tool_name, tool_args, normalized, driving_root, self._imperative_sinks
            )
            if gd is not None:
                return self._gate_denial(call, gd)

            # Per-value taint: integrity (untrusted-derived value into a high-risk
            # operation) + the confidentiality SOUND FLOOR (egress denied while a
            # secret read is outstanding — on the FACT of the read, content-blind, so
            # a paraphrased/re-encoded secret cannot escape; lifted only by
            # governance endorsement). `self._egress_sinks` is the operator's
            # declaration of which tools exfiltrate (complements the normalizer's
            # destination classification).
            # Contract-mandated (ValueProvenance.confidentiality_floor_active): call
            # it directly. The kernel gates confidentiality on the sound floor, never
            # on the leaky per-value `sensitive` derivation; a backend that omits it
            # fails loudly rather than silently downgrading the guarantee.
            floor_active = self._taint_engine.confidentiality_floor_active()
            # A sink whose driving args are fully guarded by satisfied decidable
            # predicates carries its integrity axis there (a stronger, content-blind
            # control), so the content-taint integrity check is superseded; the
            # confidentiality floor still applies.
            gd = taint_gate(
                tool_name, normalized, driving_root, floor_active, self._egress_sinks,
                integrity_superseded=integrity_superseded_by_decidable(
                    tool_name, tool_args, self._driving_args, self._value_policies
                ),
                integrity_sinks=self._integrity_sinks,
            )
            if gd is not None:
                return self._gate_denial(call, gd)
        return None

    def _check_adjudicator(self, call: _ToolCall) -> ResolvedIntent | None:
        tool_name, normalized = call.tool_name, call.normalized
        # approved or transformed — but first consult the advisory adjudicator on
        # the PROJECTION only. We are on the would-approve path: every kernel hard
        # gate has already passed, so the adjudicator can only TIGHTEN (deny), never
        # override a hard deny. Memoized by projection hash: equal projection →
        # equal verdict.
        if self._adjudicator is not None and normalized is not None:
            projection = self._canonicalizer.canonicalize(normalized, call.tool_args)
            if not self._adjudicator.apply(projection, kernel_allowed=True):
                reason = (
                    f"adjudicator (advisory): denied '{tool_name}' on its "
                    f"projection (hash {projection_hash(projection)})"
                )
                return self._deny(
                    call.intent, reason, call.envelope, "budget",
                    answer="adjudicator", normalized=normalized,
                )
        return None

    async def _approve_effect(self, call: _ToolCall) -> ResolvedIntent | None:
        intent, envelope, normalized = call.intent, call.envelope, call.normalized
        tool_name = call.tool_name

        # The exact argument set that will execute, frozen here. Everything from
        # this point — the approval question, the digest it is bound to, the
        # re-check and the handler call — uses THIS object, so what was approved
        # and what runs cannot drift apart. It is the set every gate above ran on,
        # because a TRANSFORM was already resolved before the cascade started.
        exec_args = copy.deepcopy(dict(call.tool_args))
        call.exec_args = exec_args

        # The consequence axis was the only gate left standing: put THIS call to
        # the approver now that everything else has admitted it. An approval is
        # one-shot evidence bound to this call's digest.
        if call.deferred_consequence is not None:
            call_reason = await self._escalation.grant_for_call(
                tool=tool_name,
                tool_args=exec_args,
                envelope=envelope,
                tool_use_id=intent.payload.get("tool_use_id", ""),
                consequence=(
                    normalized.operation if normalized is not None else ""
                ) or "",
                denial_reason=call.deferred_consequence,
                trace_events=self._trace_events,
                scope=envelope.node_id,
            )
            if call_reason is not None:
                return self._deny(
                    intent, call_reason, envelope, "consequence_gate",
                    normalized=normalized,
                )
            # An approval is not a timestamp-free licence: state moved while the
            # approver was deciding (a concurrent read can have armed the
            # confidentiality floor, degradation can have tightened, the budget can
            # have run out, the run can have been cancelled). Re-check what can
            # change, and DISCARD the authorisation if it can no longer be used —
            # an approval that cannot be spent now is not banked for later.
            stale = self._recheck_volatile_state(
                tool_name, exec_args, normalized, envelope
            )
            if stale is not None:
                self._escalation.revoke_call(
                    tool_name, exec_args, scope=envelope.node_id
                )
                return self._deny(
                    intent, stale, envelope, "consequence_gate", normalized=normalized
                )
        return None

    def _claim_and_commit(self, call: _ToolCall) -> ResolvedIntent | None:
        intent, envelope, normalized = call.intent, call.envelope, call.normalized
        tool_name, tool_args, exec_args = call.tool_name, call.tool_args, call.exec_args

        # Is an escalation authority (class grant, lease, or call evidence) what
        # puts this tool in reach? Asked BEFORE the claim below, because claiming
        # spends it. This is A_t: the current rights A₀ plus what an active grant
        # adds — never G, the set of merely grantable tools.
        call.escalation_authorised = self._escalation.covers(
            tool_name, exec_args, scope=envelope.node_id
        )

        # Spend any call authorisation now, atomically with the decision to
        # execute: no await separates the claim from the dispatch below, so of two
        # concurrent calls holding one approval exactly one proceeds. `None` means
        # no call authorisation is involved (class authority or plain policy).
        claimed = self._escalation.claim_call(
            tool_name, exec_args, scope=envelope.node_id
        )
        if claimed is False:
            reason = (
                f"call authorisation for '{tool_name}' has already been spent "
                f"(one approval authorises one call)"
            )
            return self._deny(
                intent, reason, envelope, "consequence_gate", normalized=normalized
            )

        # Every gate (capability, consequence, value-policy, degradation, ssrf,
        # positional, carrier, taint, adjudicator) has passed: the call is approved
        # and about to execute. NOW consume the lease use / grant op — a call denied
        # by any gate above returned earlier and burned nothing.
        if call.pending_consumption is not None:
            call.pending_consumption.commit()

        # Consume one unit of budget for this approved call, mirroring the replay
        # kernel (which counts every non-DENY TOOL_CALL). Counted here — after all
        # gates pass, before execute — so an execution error still counts (it was
        # not a gate denial), keeping runtime and counterfactual budgets identical.
        self._budget_spent_calls += 1
        self._budget_spent_cost += self._tool_weight(tool_name)

        # approved or transformed — emit the appropriate trace event
        is_transform = call.decision.kind == PolicyDecisionKind.TRANSFORM
        self._trace_events.append(
            TraceEvent(
                kind=TraceEventKind.INTENT_TRANSFORMED if is_transform else TraceEventKind.INTENT_APPROVED,
                node_id=envelope.node_id,
                sequence=len(self._trace_events),
                # the SHARED payload builder — the synchronous governor records
                # the identical shape from the identical function, so the two
                # ways of wrapping an agent cannot drift into two vocabularies.
                payload=self._call_payload(tool_name, tool_args),
            )
        )
        return None

    async def _execute_call(self, call: _ToolCall) -> ResolvedIntent:
        intent, envelope, normalized = call.intent, call.envelope, call.normalized
        tool_name, decision = call.tool_name, call.decision

        # The frozen set — identical to what every gate saw, what was approved,
        # and what the post-await re-check re-examined.
        effective_args = call.exec_args
        effective_intent = Intent(
            kind=IntentKind.TOOL_CALL,
            payload={"tool": tool_name, "args": effective_args},
            node_id=envelope.node_id,
            sequence=self._intent_sequence,
        )

        # The executor re-checks capability independently (complete mediation: the
        # gates' verdict is not taken on trust). A grant therefore has to be
        # reflected in the capability set handed to it, or an authorised call to a
        # grantable-but-not-current tool would be refused at the boundary — which
        # is what made capability-on-demand unusable. The extension is per-call and
        # only for the tool the authority names, so A_t ⊆ B still holds: the grant
        # was validated against the delegation ceiling when it was issued.
        exec_caps = envelope.capabilities
        if call.escalation_authorised and tool_name not in exec_caps.allowed_tools:
            exec_caps = dataclasses.replace(
                exec_caps,
                allowed_tools=frozenset(exec_caps.allowed_tools) | {tool_name},
            )

        try:
            result = await self._executor.execute(effective_intent, exec_caps)
            result, fed_root, rejected = self._ingest_federated_result(call, result)
            if rejected is not None:
                return rejected
            # Register the tool output into the PER-VALUE ledger so a later
            # sink whose argument carries this content is gated at the value level.
            # No session-taint propagation — a read taints its produced *value*,
            # not the whole session.
            self._register_value_taint(
                effective_intent, result, normalized, override_root=fed_root
            )
            self._record_degradation_signal(intent, None)
            # Stateful trajectory observers see the executed (tool, args, result).
            # They may only TIGHTEN degradation (observe-only), never authorise — a
            # domain heuristic, not a structural fact.
            self._run_trajectory_observers(tool_name, effective_args, result)
            # recorded once the call RAN: a read that failed (no such file) is
            # not something the child read
            self.approved_calls.append((tool_name, dict(effective_args or {})))
            return ResolvedIntent(
                intent=intent,
                approved=True,
                reason="approved",
                result=result,
                transformed_payload=decision.transformed_payload,
            )
        except _KNOWN_TOOL_EXCEPTIONS as exc:
            reason = str(exc)
            self._record_denial(intent, reason, envelope, "budget")
            return ResolvedIntent(
                intent=intent,
                approved=False,
                reason=reason,
                result=_denial_result(tool_name, reason),
            )
        except Exception as exc:
            # Unexpected exception — likely a programming bug in the handler.
            # Log the full traceback so the bug isn't silent, but still convert
            # to a denial so the conversation continues. The user gets a
            # readable error; the operator gets a stack trace in logs.
            tb = traceback.format_exc()
            log.error(
                "Unhandled exception in tool '%s' (node=%s): %s\n%s",
                tool_name,
                envelope.node_id,
                exc,
                tb,
            )
            reason = f"tool execution failed: {type(exc).__name__}: {exc}"
            self._record_denial(intent, reason, envelope, "budget")
            return ResolvedIntent(
                intent=intent,
                approved=False,
                reason=reason,
                result=_denial_result(tool_name, reason),
            )

    def _ingest_federated_result(
        self, call: _ToolCall, result: Any
    ) -> tuple[Any, Any, ResolvedIntent | None]:
        """Federation ingress → (result, fed_root, rejection)."""
        # Federation ingress: a tool that delegated to a peer agent returns the
        # result wrapped with the peer's provenance receipt. Decide its trust
        # via the gateway BEFORE it is used or registered. A forged / tampered /
        # unknown-peer receipt is an attack — reject the value outright; an
        # authentic receipt either restores the peer's provenance (trusted) or
        # degrades to untrusted. Then unwrap so the agent sees the plain value.
        fed_root = None
        if self._federation_gateway is not None and isinstance(result, FederatedValue):
            try:
                fed_root, _level = self._federation_gateway.receive(
                    result.value, result.receipt, result.peer_id
                )
            except FederationError as exc:
                reason = f"federation: rejected peer value — {exc}"
                return result, fed_root, self._deny(
                    call.intent, reason, call.envelope, "budget",
                    answer="federation_gate", signal=False,
                )
            result = result.value
        return result, fed_root, None

    def _tool_weight(self, tool_name: str) -> float:
        """Operator-declared cost weight of one call to `tool_name` (spec §15).
        Mirrors KernelConfig.weight_of so runtime and replay cost agree."""
        return float(self._tool_weights.get(tool_name, self._default_tool_weight))

    def _evaluate_tool_intent(
        self,
        intent: Intent,
        envelope: ExecutionEnvelope,
    ) -> tuple[PolicyDecision, "_PendingConsumption | None"]:
        """
        Evaluate a tool_call intent against capabilities.

        Returns ``(decision, pending)``. ``pending`` is a not-yet-applied lease/grant
        consumption: the caller commits it only when the whole call is finally
        approved, so a call denied by a later data-flow gate burns no lease use /
        grant op. (Decisions that do not arise from a lease/grant carry ``None``.)

        Resolution order:
        1. Active escalation grant/lease covers the tool?  → approve (consume on commit)
        2. Is the tool in allowed_tools?                   → approve
        3. Is the tool in extra_denied?                    → deny
        4. Not in capabilities at all                      → deny
        """
        tool_name: str = intent.payload.get("tool", "")
        caps = envelope.capabilities
        tool_args = intent.payload.get("args", {})

        # Filesystem ceiling — applies to every path-bearing tool call regardless
        # of how it is later approved (allowed_tools, lease, or escalation grant).
        policy_paths = getattr(envelope.policy, "allowed_paths", ()) or ()
        if policy_paths:
            candidate_path = extract_path_arg(tool_args)
            if candidate_path and not path_matches_allowlist(candidate_path, policy_paths):
                return PolicyDecision(
                    kind=PolicyDecisionKind.DENY,
                    reason=(
                        f"path {candidate_path!r} is outside policy "
                        f"allowed_paths {tuple(policy_paths)!r}"
                    ),
                ), None

        # Protected paths (plan E2): no grant, lease or escalation lifts them.
        # Core sees a write tool's path argument; a shell command's writes are
        # parsed by the host (axor-wrap's sidecar), which knows the commands.
        denied_writes = envelope.policy.denied_write_paths
        if denied_writes and tool_name.lower() in _PATH_WRITE_TOOLS:
            from axor_core.security.paths import write_denied

            # the workspace the policy confines the node to; else where it runs
            root = (policy_paths[0] if policy_paths else "") or os.getcwd()
            for target in _write_targets_of(tool_args):
                hit = write_denied(target, denied_writes, root)
                if hit is not None:
                    return PolicyDecision(
                        kind=PolicyDecisionKind.DENY,
                        reason=(f"path {target!r} is protected ({hit!r}): the eval and "
                                "the repository's machinery are out of a worker's reach"),
                        category="protected",
                    ), None

        # Lease/grant resolution (authoritative — validates TTL + max_uses + path).
        escalation_decision, pending = self._escalation.evaluate(
            tool_name, tool_args, scope=envelope.node_id
        )
        if escalation_decision is not None:
            return escalation_decision, pending

        if tool_name in caps.allowed_tools:
            return PolicyDecision(
                kind=PolicyDecisionKind.APPROVE,
                reason="tool in allowed_tools",
            ), pending

        if tool_name in envelope.policy.tool_policy.extra_denied:
            return PolicyDecision(
                kind=PolicyDecisionKind.DENY,
                reason=f"tool '{tool_name}' is explicitly denied by policy",
            ), pending

        return PolicyDecision(
            kind=PolicyDecisionKind.DENY,
            reason=f"tool '{tool_name}' is not in capabilities for policy '{envelope.policy.name}'",
        ), pending

    async def _handle_escalation(
        self,
        event: ExecutorEvent,
        envelope: ExecutionEnvelope,
    ) -> dict:
        return await self._escalation.grant_from_intent(
            event, envelope, self._trace_events
        )

    # ── Spawn ──────────────────────────────────────────────────────────────────

    async def _dispatch_spawn(
        self,
        tool_use_id: str,
        tool_name: str,
        payload: dict,
        envelope: ExecutionEnvelope,
    ) -> tuple[Any, bool]:
        """Gate and run a spawn_child call. Returns (tool result, approved).

        ``args.children`` (a list of ``{task, role?, context_hint?}``) asks for a
        batch: each child is gated on its own — capability, role, taint, the
        total-spawn cap counting the ones before it — and the approved ones run
        concurrently. One child's denial does not sink its siblings; the result
        lists every child in the order asked, approved or not.
        """
        args = payload.get("args", {}) or {}
        children = args.get("children")
        if children is None:
            reason = self._gate_spawn(args, payload, envelope)
            if reason is not None:
                return _denial_result(tool_name, reason), False
            return await self._run_child(tool_use_id, args), True

        # A batch. Shape first: a malformed batch is denied whole and recorded,
        # before any child counts against a cap.
        shape = None
        if not isinstance(children, list) or not children:
            shape = "spawn_child children must be a non-empty list of {task, role?}"
        elif not all(isinstance(c, dict) for c in children):
            shape = "spawn_child children must be objects ({task, role?, context_hint?})"
        elif len(children) > self._max_parallel_children:
            shape = (f"spawn_child asked for {len(children)} children at once; at most "
                     f"{self._max_parallel_children} run in parallel")
        if shape is not None:
            self._intent_sequence += 1
            self._record_denial(
                Intent(kind=IntentKind.SPAWN_CHILD, payload=payload,
                       node_id=envelope.node_id, sequence=self._intent_sequence),
                shape, envelope, "capability",
            )
            return _denial_result(tool_name, shape), False

        import asyncio

        outcome: list[dict] = []
        runs: list[tuple[int, dict]] = []
        batch_tasks: set[str] = set()
        for index, child_args in enumerate(children):
            task_id = str(child_args.get("task_id") or "")
            if task_id and task_id in batch_tasks:
                # the earlier child in this batch is that task's live attempt
                self._intent_sequence += 1
                reason = (f"unfenced_predecessor: task {task_id!r} already has an "
                          "attempt in this batch")
                self._record_denial(
                    Intent(kind=IntentKind.SPAWN_CHILD,
                           payload={"tool": tool_name, "args": child_args},
                           node_id=envelope.node_id, sequence=self._intent_sequence),
                    reason, envelope, "capability")
                outcome.append({"index": index, "role": child_args.get("role") or "",
                                "status": "denied", "reason": reason})
                continue
            reason = self._gate_spawn(
                child_args, {"tool": tool_name, "args": child_args}, envelope)
            if reason is None and task_id:
                batch_tasks.add(task_id)
            entry: dict = {"index": index, "role": child_args.get("role") or ""}
            if reason is not None:
                entry.update(status="denied", reason=reason)
            else:
                runs.append((index, child_args))
            outcome.append(entry)

        if runs:
            results = await asyncio.gather(*(
                self._run_child(f"{tool_use_id}#{index}", child_args)
                for index, child_args in runs
            ))
            for (index, _), result in zip(runs, results):
                outcome[index].update(status="ok", output=result)
        return {"children": outcome}, any(e["status"] == "ok" for e in outcome)

    def _gate_spawn(self, args: dict, payload: dict, envelope: ExecutionEnvelope
                    ) -> str | None:
        """Every gate one child passes, in order; the first denial is recorded
        and returned. None = approved, and the spawn is counted."""
        self._intent_sequence += 1
        spawn_intent = Intent(
            kind=IntentKind.SPAWN_CHILD,
            payload=payload,
            node_id=envelope.node_id,
            sequence=self._intent_sequence,
        )
        # Capability check BEFORE dispatching to callback — denial must be
        # recorded in the trace regardless of whether the callback would catch
        # the exception.
        decision = self.resolve_spawn_intent(spawn_intent, envelope)
        if decision.kind == PolicyDecisionKind.DENY:
            self._record_denial(spawn_intent, decision.reason, envelope, "capability")
            return decision.reason
        # Which agent/model the child runs on is operator configuration; the
        # spawn may only pick a declared role, and switching models is authority.
        role_reason = self._role_reason(args.get("role"), envelope)
        if role_reason is not None:
            self._record_denial(spawn_intent, role_reason, envelope, "capability")
            return role_reason
        # One live attempt per task (Ch.4 §4a): retrying a task whose previous
        # attempt was neither fenced nor settled is refused.
        task_id = args.get("task_id")
        if task_id and self._assignments is not None:
            attempt_reason = self._assignments.refusal(str(task_id))
            if attempt_reason is not None:
                self._record_denial(spawn_intent, attempt_reason, envelope, "capability")
                return attempt_reason
        # Per-value carrier/taint gate — the capability check above only asks
        # "may this node spawn"; it does not inspect WHAT drives the spawn. A
        # tainted free-text task is prompt injection reaching an
        # instruction-following sink. Naming a role exempts nothing: the task
        # is judged the same with or without one. (The role NAME itself is a
        # short identifier the value ledger does not track; what bounds a role
        # chosen under influence is that it must be declared, that switching
        # models needs authority, and that the parent's policy is its ceiling.)
        taint_reason = self._spawn_taint_reason(args)
        if taint_reason is not None:
            self._record_denial(spawn_intent, taint_reason, envelope, "taint_enforcement")
            return taint_reason
        # Approved — count this spawn once, here.
        self._spawn_count += 1
        return None

    def _role_reason(self, role: object, envelope: ExecutionEnvelope) -> str | None:
        if role is None or role == "":
            return None
        if not isinstance(role, str):
            return "spawn_child role must be the name of a declared child role"
        declared = self._child_roles.get(role)
        if declared is None:
            return (f"unknown child role {role!r}"
                    + (f" (declared: {sorted(self._child_roles)})" if self._child_roles
                       else " (this session declares no child roles)"))
        if declared.executor is not None and not envelope.policy.allow_model_switch:
            return (f"child role {role!r} runs on "
                    f"{declared.label or 'a different executor'}, and policy "
                    f"'{envelope.policy.name}' does not allow a model switch")
        return None

    async def _run_child(self, tool_use_id: str, args: dict) -> Any:
        task = args.get("task", "")
        context_hint = args.get("context_hint", "")
        task_id = str(args["task_id"]) if args.get("task_id") else None
        return await self._spawn_callback(tool_use_id, task, context_hint,
                                          role=args.get("role") or None, task_id=task_id)

    def _dispatch_message(self, payload: dict, envelope: ExecutionEnvelope
                          ) -> tuple[Any, bool]:
        """Gate and send one ``send_message`` call: ``{to, value, edge?}``.

        A message is an intent (Ch.4 §2): the degradation level and the call cap
        apply as to a tool call, then the bus's own send gate (edge, labels).
        The envelope's labels come from this node's ledger and carry this node's
        attempt, if it is one.
        """
        from axor_core.node.messaging import MessageDenied, make_envelope

        args = payload.get("args", {}) or {}
        self._intent_sequence += 1
        intent = Intent(kind=IntentKind.SEND_MESSAGE, payload=payload,
                        node_id=envelope.node_id, sequence=self._intent_sequence)
        from axor_core.kernel.messaging import EDGE_DELEGATION, EDGE_LATERAL

        to, edge = args.get("to"), args.get("edge") or EDGE_LATERAL
        reason = None
        if not isinstance(to, str) or not to or "value" not in args:
            reason = "send_message needs {to: <node id>, value: ...}"
        elif edge not in (EDGE_DELEGATION, EDGE_LATERAL):
            # A peer edge leaves the federation: it needs the outbound ladder and
            # the egress gates a tool call gets, which this path does not run yet.
            # Until it does, a model cannot pick one.
            reason = (f"send_message edge must be 'lateral' or 'delegation' "
                      f"(got {edge!r}); messages to peers are not sent from here")
        if reason is not None:
            self._record_denial(intent, reason, envelope, "capability")
            return _denial_result("send_message", reason), False
        if (
            self._max_intents_per_session is not None
            and self._intent_sequence > self._max_intents_per_session
        ):
            reason = f"session intent limit reached ({self._max_intents_per_session})"
            self._record_denial(intent, reason, envelope, "budget")
            return _denial_result("send_message", reason), False
        floor = self._level_floor()
        if self._degradation_engine is not None or floor is not None:
            if self._degradation_engine is not None:
                reason = self._degradation_engine.tool_denial("send_message", envelope.policy,
                                                              floor=floor)
            else:
                reason = (f"degradation enforcement: the operator holds this node at "
                          f"{floor.name} — send_message is not permitted"
                          if floor >= DegradationLevel.LOCKED else None)
            if reason is not None:
                self._record_denial(intent, reason, envelope, "degradation")
                return _denial_result("send_message", reason), False
        call_cap = self._call_cap()
        if call_cap is not None and self._budget_spent_calls >= call_cap:
            reason = (f"budget: call cap {call_cap} exhausted "
                      f"({self._budget_spent_calls} spent)")
            self._record_denial(intent, reason, envelope, "budget")
            return _denial_result("send_message", reason), False
        env = make_envelope(self._taint_engine, envelope.node_id, to, edge,
                            args["value"], assignment=self._assignment)
        try:
            self._message_bus.send(env)
        except MessageDenied as denied:
            self._record_denial(intent, denied.decision.reason, envelope,
                                denied.decision.category)
            return _denial_result("send_message", denied.decision.reason), False
        self._budget_spent_calls += 1
        return {"sent": env.msg_id}, True

    def resolve_spawn_intent(
        self,
        intent: Intent,
        envelope: ExecutionEnvelope,
    ) -> PolicyDecision:
        """
        Evaluate a spawn_child intent.
        Called by GovernedNode.wrapper when executor requests a child.
        """
        caps = envelope.capabilities
        policy = envelope.policy

        if not caps.allow_children:
            return PolicyDecision(
                kind=PolicyDecisionKind.DENY,
                reason=f"child nodes not allowed by policy '{policy.name}' (child_mode={policy.child_mode})",
            )

        if self._depth >= policy.max_child_depth:
            return PolicyDecision(
                kind=PolicyDecisionKind.DENY,
                reason=f"max child depth reached: current={self._depth}, max={policy.max_child_depth}",
            )

        # Total-spawn cap (DoS guard against wide fan-out). Opt-in; None = unlimited.
        # Read-only here — resolve_spawn_intent may run more than once per spawn
        # (gate + prepare_child), so the counter is incremented at the single
        # dispatch site in _run_inner, not here.
        if (
            self._max_total_spawns is not None
            and self._spawn_count >= self._max_total_spawns
        ):
            return PolicyDecision(
                kind=PolicyDecisionKind.DENY,
                reason=f"session spawn limit reached ({self._max_total_spawns})",
            )

        return PolicyDecision(
            kind=PolicyDecisionKind.APPROVE,
            reason="child node approved",
        )

    # ── Token accounting ───────────────────────────────────────────────────────

    def _record_token_event(
        self,
        stop_event: ExecutorEvent,
        envelope: ExecutionEnvelope,
    ) -> None:
        usage = stop_event.payload.get("usage", {})
        self._token_totals.add(
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            tool_tokens=usage.get("tool_tokens", 0),
            context_tokens=envelope.context.token_count,
            cache_creation_input_tokens=usage.get(
                "cache_creation_input_tokens", 0
            ),
            cache_read_input_tokens=usage.get("cache_read_input_tokens", 0),
        )
        self._trace_events.append(
            TokensSpentEvent(
                kind=TraceEventKind.TOKENS_SPENT,
                node_id=envelope.node_id,
                sequence=len(self._trace_events),
                input_tokens=self._token_totals.input,
                output_tokens=self._token_totals.output,
                tool_tokens=self._token_totals.tool,
                context_tokens=self._token_totals.context,
                cumulative=self._token_totals.total,
                cache_creation_input_tokens=self._token_totals.cache_creation,
                cache_read_input_tokens=self._token_totals.cache_read,
            )
        )

    def _spawn_taint_reason(self, spawn_args: dict) -> str | None:
        """Carrier gate for spawn_child, routed through the SHARED gate predicate so
        the spawn branch and the regular tool path cannot drift. spawn_child is an
        instruction-following sink (in IMPERATIVE_SINKS), so a tainted FREE_TEXT task
        is the imperative channel. The driving root is derived over the WHOLE spawn
        args (spawn is deliberately not narrowed by driving_args). Returns a denial
        reason, or None to allow — structured/sensitive values that are not the
        imperative channel stay gated at the child's own sinks (the child inherits
        this engine's per-value ledger)."""
        if self._taint_engine is None:
            return None
        # Context-default integrity: the task a model writes after reading
        # untrusted data is context-tainted, so the full carrier gate would refuse
        # every free-text spawn. When the child provably inherits this node's
        # context root, that adds nothing: every sink the child reaches is gated
        # on the same context, and its capabilities cannot exceed this node's. So
        # the spawn is judged on what the task visibly carries (the legacy label):
        # a task that copies a registered untrusted fragment is still refused.
        # Not applied to other imperative sinks — a message recipient, a shell or
        # an interpreter does not run under this engine.
        derive_carried = getattr(self._taint_engine, "derive_carried", None)
        if (
            self._spawn_inherits_context
            and derive_carried is not None
            and getattr(self._taint_engine, "integrity_default", "clean") == "context"
        ):
            driving_root = derive_carried(spawn_args)
        else:
            driving_root = self._taint_engine.derive_value(spawn_args)
        gd = carrier_gate(
            "spawn_child", spawn_args, None, driving_root, self._imperative_sinks
        )
        return gd.reason if gd is not None else None

    def _call_payload(self, tool_name: str, args: dict) -> dict:
        """The provenance a verdict was reached on — the SHARED builder, the one
        ``ToolCallGovernor`` uses. Recording only the tool name left every
        consumer re-deriving provenance the kernel had already computed."""
        normalized = self._normalized_of_call
        if normalized is not None and normalized.tool != tool_name:
            # a spawn/message denial recorded while a tool call's projection is
            # still stashed — better no block than another call's.
            normalized = None
        return call_payload(
            tool_name, args, taint=self._taint_engine, driving_args=self._driving_args,
            normalized=normalized, refs=self._value_refs,
            roles=declared_roles(
                tool_name,
                untrusted_sources=self._untrusted_sources,
                sensitive_sources=self._sensitive_sources,
                egress_sinks=self._egress_sinks,
                imperative_sinks=self._imperative_sinks,
                positional_sinks=self._positional_sinks,
                integrity_sinks=self._integrity_sinks,
            ),
        )

    def _record_denial(
        self,
        intent: Intent,
        reason: str,
        envelope: ExecutionEnvelope,
        category: str = "capability",
    ) -> None:
        payload: dict = {}
        if intent.kind is IntentKind.TOOL_CALL and self._taint_engine is not None:
            # a denied call carries the provenance it was denied ON. Without it a
            # consumer can see THAT the kernel refused but not what it refused
            # over — and an operator asking "why" gets nothing.
            body = intent.payload if isinstance(intent.payload, dict) else {}
            payload = self._call_payload(
                str(body.get("tool", "")), dict(body.get("args") or {}),
            )
        # the category NAMES the gate a consumer records. Without it a denial can
        # only be written as "refused, somehow", and trace/v1's `gate` field —
        # which takes a gate name, not a category — has nothing to fill in.
        payload["category"] = category
        self._trace_events.append(
            IntentDeniedEvent(
                kind=TraceEventKind.INTENT_DENIED,
                node_id=envelope.node_id,
                sequence=len(self._trace_events),
                intent_kind=intent.kind.value,
                reason=reason,
                payload=payload,
            )
        )

    def _register_value_taint(
        self,
        effective_intent: Intent,
        result: Any,
        normalized: NormalizedIntent | None,
        override_root: "CausalRoot | None" = None,
    ) -> None:
        """Register a tool's output content in the per-value ledger with the
        causal_root its read introduces. Mirrors the session-taint triggers:
        external/web reads → untrusted; secret/system reads → untrusted + sensitive.

        `override_root` short-circuits the structural derivation — used when the
        federation gateway has already decided the value's provenance (a peer value
        whose receipt was restored or re-minted untrusted).

        An arming read is also RECORDED (see :meth:`_record_taint_propagated`):
        the trace's only statement of where taint entered the run.
        """
        if self._taint_engine is None:
            return
        if override_root is not None:
            self._taint_engine.register_value(result, override_root)
            self._record_taint_propagated(
                effective_intent.node_id,
                str(effective_intent.payload.get("tool", "")), result, override_root,
            )
            return
        tool_name = effective_intent.payload.get("tool", "")
        # Shared arming map (policy.provenance.output_root) — the same mapping the
        # governor registers through, so the streaming and synchronous paths cannot
        # drift on what a tool's output taints. A declared source role wins over the
        # normalizer heuristic; a clean read returns None and arms nothing.
        ni = normalized or self._normalizer.normalize(effective_intent)
        root = output_root(
            tool_name, ni,
            untrusted_sources=self._untrusted_sources,
            sensitive_sources=self._sensitive_sources,
        )
        if root is None:
            # Clean read — no provenance to register. In context mode a trusted
            # tool's output seeds the trusted-origin index, exactly as the
            # synchronous governor's register_output does.
            register_trusted = getattr(self._taint_engine, "register_trusted", None)
            if register_trusted is not None and tool_name and is_trusted_tool(
                str(tool_name), self._benign_tools,
                require_tool_roles=self._require_tool_roles,
            ):
                register_trusted(result, TrustedOrigin.TOOL)
            return
        self._taint_engine.register_value(result, root)
        self._record_taint_propagated(
            effective_intent.node_id, str(tool_name), result, root,
        )

    def _record_taint_propagated(
        self, node_id: str, tool_name: str, result: Any, root: "CausalRoot",
    ) -> None:
        """Record the read that introduced provenance, with its minted value ref.

        This is the trace's SOURCE event. Without it a run is a list of verdicts
        with no origin: the replay fold has nothing to put in ``tainted_refs``,
        so a later ``arg_refs`` binding resolves to nothing, and the Control
        Plane refuses the run ("no untrusted source in the recorded run"). The
        synchronous governor records the identical payload from the identical
        builder — the two paths must not differ on what a source looks like.
        """
        self._trace_events.append(
            TaintPropagatedEvent(
                kind=TraceEventKind.TAINT_PROPAGATED,
                node_id=node_id,
                sequence=len(self._trace_events),
                taint_source=",".join(source_tokens(root.sources)),
                taint_scope="value",
                payload=result_payload(
                    tool_name, self._value_refs.mint(result, root), root,
                ),
            )
        )

    def _recheck_volatile_state(
        self,
        tool_name: str,
        tool_args: dict,
        normalized,
        envelope: ExecutionEnvelope,
    ) -> str | None:
        """Re-run the gates whose inputs are MUTABLE session state. Returns a
        denial reason, or None if the call is still admissible.

        Needed because an approval is an await: between the question and the
        answer a concurrent call can read a secret (arming the confidentiality
        floor), degradation can tighten, the budget can run out, or the run can be
        cancelled. The structural gates are not re-run — their inputs (the sink,
        the argument forms, the destination, the policy on this envelope) do not
        change under an await — and the argument set is frozen by the caller, so
        what is re-checked here is exactly what can have moved.

        Provenance is re-derived rather than reused: the floor is a fact about the
        session at the moment of the check, which is the whole point.
        """
        if envelope.cancel_token.is_cancelled():
            return "cancelled while an approval was outstanding"

        call_cap = self._call_cap()
        if (
            call_cap is not None
            and self._budget_spent_calls >= call_cap
        ):
            return (
                f"budget: call cap {call_cap} exhausted while an "
                f"approval was outstanding ({self._budget_spent_calls} spent)"
            )
        if (
            self._budget_cap_cost is not None
            and self._budget_spent_cost + self._tool_weight(tool_name)
            > self._budget_cap_cost
        ):
            return (
                f"budget: cost cap {self._budget_cap_cost} exhausted while an "
                f"approval was outstanding ({self._budget_spent_cost} spent)"
            )

        if normalized is None:
            return None

        driving_root = (
            derive_driving_root(
                self._taint_engine, tool_args, self._driving_args.get(tool_name),
                integrity_sink=tool_name in self._integrity_sinks,
            )
            if self._taint_engine is not None
            else None
        )

        if self._degradation_engine is not None or self._level_floor() is not None:
            denial = self._check_degradation_denial(
                tool_name, normalized, envelope, driving_root=driving_root
            )
            if denial is not None:
                return f"{denial} (tightened while an approval was outstanding)"

        if self._taint_engine is not None and driving_root is not None:
            gd = taint_gate(
                tool_name, normalized, driving_root,
                self._taint_engine.confidentiality_floor_active(),
                self._egress_sinks,
                integrity_superseded=integrity_superseded_by_decidable(
                    tool_name, tool_args, self._driving_args, self._value_policies
                ),
                integrity_sinks=self._integrity_sinks,
            )
            if gd is not None:
                return f"{gd.reason} (armed while an approval was outstanding)"

        return None

    def _check_consequence(
        self,
        tool_name: str,
        envelope: ExecutionEnvelope,
        tool_args: dict | None = None,
        operation: str | None = None,
    ) -> str | None:
        """Consequence axis gate. Return a denial reason if the sink's
        action class exceeds the policy's unattended ceiling and no governance
        gate is present, else None. Content-blind: reads only the sink type and
        the operation enum (never argument content).

        The governance gate is satisfied by an active escalation grant or
        capability lease for the tool (a human/operator-authorised path).
        """
        ceiling = getattr(
            envelope.policy, "max_unattended_consequence", ConsequenceClass.CONSEQUENTIAL
        )
        # over-ceiling is admissible only through a governance gate (an active
        # escalation grant or capability lease for the tool).
        # An effect-bound grant is a governance gate for ITS call only, so the
        # query carries the arguments.
        has_gate = self._escalation.covers(
            tool_name, tool_args, scope=getattr(envelope, "node_id", "")
        )
        gd = consequence_gate(
            tool_name, operation, ceiling, self._consequence_overrides,
            has_governance_gate=has_gate, strict=self._strict,
        )
        return gd.reason if gd is not None else None

    # ── Detection layer — out-of-band from the allow decision ───────────────────

    def _record_cancellation(self, envelope: ExecutionEnvelope) -> None:
        token = envelope.cancel_token
        self._trace_events.append(
            CancelledEvent(
                kind=TraceEventKind.CANCELLED,
                node_id=envelope.node_id,
                sequence=len(self._trace_events),
                reason=token.reason.value if token.reason else "unknown",
                detail=token.detail,
                completed_intents=self._intent_sequence,
            )
        )

    # ── Degradation helpers ────────────────────────────────────────────────────

    def _record_degradation_signal(
        self,
        intent: Intent,
        denial: "DenialResponse | None",
        normalized: NormalizedIntent | None = None,
    ) -> None:
        """Call record_signal on degradation engine and flush its events into the trace."""
        if self._degradation_engine is None:
            return
        ni = normalized if normalized is not None else self._normalizer.normalize(intent)
        # Per-value: degradation keys on the driving argument's own causal_root,
        # not a session-taint flag.
        driving_root = None
        if self._taint_engine is not None:
            driving_root = self._taint_engine.derive_value(intent.payload.get("args", {}))
        self._degradation_engine.record_signal(ni, denial, driving_root=driving_root)
        for event in self._degradation_engine.drain_events():
            self._trace_events.append(event)

    def _run_trajectory_observers(self, tool: str, args: dict, result: "Any") -> None:
        """Feed each stateful observer the executed (tool, args, result). A returned
        signal tightens degradation (observe-only, never authorises). Observer
        exceptions are swallowed — a buggy domain predicate must not break execution."""
        if not self._trajectory_observers or self._degradation_engine is None:
            return
        for observer in self._trajectory_observers:
            try:
                signal = observer.observe(tool, args, result)
            except Exception:
                log.debug("trajectory observer raised", exc_info=True)
                continue
            if signal is None:
                continue
            self._degradation_engine.tighten(
                signal.target_level,
                reason=signal.reason,
                trigger_intent=tool,
            )
        for event in self._degradation_engine.drain_events():
            self._trace_events.append(event)

    def _check_degradation_denial(
        self,
        tool_name: str,
        normalized: NormalizedIntent,
        envelope: ExecutionEnvelope,
        driving_root: "CausalRoot | None" = None,
    ) -> str | None:
        """
        Return a denial reason string if degradation state forbids this tool call, else None.
        Called before the main cascade — enforces apply_to_policy narrowing.
        """
        floor = self._level_floor()
        if self._degradation_engine is None:
            if floor is not None and floor >= DegradationLevel.RESTRICTED \
                    and tool_name.lower() not in ("read", "escalate", "escalate_policy"):
                # no engine to hold the level: fail closed to read and escalate
                return (f"degradation enforcement: the operator holds this node at "
                        f"{floor.name} — tool '{tool_name}' is not permitted")
            return None
        if floor is not None:
            # raise the session itself, so the trace shows the operator's floor —
            # no higher than RESTRICTED: LOCKED would arm the TTL that turns a
            # "hold read-only" into a terminated session. Above it the floor
            # binds through tool_denial(floor=) alone.
            self._degradation_engine.tighten(
                min(floor, DegradationLevel.RESTRICTED), reason="operator level floor",
                trigger_intent="operator")
        source_id = self._degradation_engine.derive_source_id(normalized, driving_root)
        # The level's rules live with the state they read (DegradationEngine), so
        # this path and the authority probe cannot disagree about what a level
        # permits.
        return self._degradation_engine.tool_denial(
            tool_name, envelope.policy, source_id, floor=floor
        )

    def _level_floor(self) -> "DegradationLevel | None":
        """The operator's level floor, read at every check (plan G7)."""
        # a released adapter may predate the floor: it has none to give
        read = getattr(self._directives, "level_floor", None)
        if read is None:
            return None
        value = read()
        if value is None:
            return None
        return DegradationLevel(max(0, min(int(value), int(DegradationLevel.TERMINAL))))


# ── Helpers ────────────────────────────────────────────────────────────────────


def _denial_result(tool_name: str, reason: str) -> dict:
    """
    Coarse denial returned to executor as tool result.

    Workers receive only category + opaque decision_id.
    Full reason is in the trace (operator-only access).
    """
    return _make_denial_response(reason).to_tool_result()


def _make_denial_response(reason: str, category: str | None = None) -> DenialResponse:
    """Create a DenialResponse for a given reason (used by degradation signal recording)."""
    coarse_category = category if category is not None else _classify_denial(reason)
    return DenialResponse(status="denied", coarse_category=coarse_category)


def _classify_denial(reason: str) -> str:
    reason_lower = reason.lower()
    if "spawn" in reason_lower or "child" in reason_lower:
        return "spawn_denied"
    if "export" in reason_lower:
        return "export_denied"
    if (
        "anomaly" in reason_lower
        or "score" in reason_lower
        or "governance" in reason_lower
        or "auto-denied" in reason_lower
        or "suspicious" in reason_lower
    ):
        return "governance_error"
    return "tool_denied"


class _TokenAccumulator:
    def __init__(self) -> None:
        self.input = 0
        self.output = 0
        self.tool = 0
        self.context = 0
        self.cache_creation = 0
        self.cache_read = 0

    def add(
        self,
        input_tokens: int,
        output_tokens: int,
        tool_tokens: int,
        context_tokens: int,
        cache_creation_input_tokens: int = 0,
        cache_read_input_tokens: int = 0,
    ) -> None:
        self.input += input_tokens
        self.output += output_tokens
        self.tool += tool_tokens
        self.context += context_tokens
        self.cache_creation += cache_creation_input_tokens
        self.cache_read += cache_read_input_tokens

    @property
    def total(self) -> int:
        return self.input + self.cache_creation + self.cache_read + self.output
