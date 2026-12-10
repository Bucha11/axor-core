from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from axor_core.contracts.anomaly import AnomalyClass
from axor_core.contracts.policy import TaskSignal


def _default_trace_dir() -> str:
    return os.environ.get("AXOR_TRACE_DIR", "~/.axor/traces")


class TraceEventKind(str, Enum):
    # policy
    SIGNAL_CHOSEN = "signal_chosen"
    POLICY_CHOSEN = "policy_chosen"
    POLICY_ADJUSTED = "policy_adjusted"

    # intents
    INTENT_APPROVED = "intent_approved"
    INTENT_DENIED = "intent_denied"
    INTENT_TRANSFORMED = "intent_transformed"

    # federation
    CHILD_SPAWNED = "child_spawned"
    CHILD_COMPLETED = "child_completed"
    # Crash/disappearance: the child never returned; absence is a fact at the
    # parent (spec v2 Ch.4 section 4), never a clean return.
    CHILD_STALE = "child_stale"
    # Assignment fencing (kernel/assignment.py): an attempt declared dead, and
    # a return that arrived from one and therefore settled nothing.
    ASSIGNMENT_FENCED = "assignment_fenced"
    TASK_CIRCUIT_BROKEN = "task_circuit_broken"   # plan L2: retry breaker opened
    CHILD_RESTRICTED = "child_restricted"         # plan G8: a child ended >= RESTRICTED
    BUDGET_SLICE = "budget_slice"                 # plan G9: reserved / returned calls
    LEASE_GRANTED = "lease_granted"               # plan L4: effect authority to a child
    LEASE_EXPIRED = "lease_expired"               # plan L4: this node's lease ran out
    NODE_EXITED = "node_exited"                   # plan L5: a supervisor saw the exit
    SWARM_SPEC_APPLIED = "swarm_spec_applied"     # plan M1: a signed spec version
    SWARM_COMMAND_APPLIED = "swarm_command_applied"  # plan M5: a signed narrowing
    SWARM_TICK = "swarm_tick"                     # plan M2: the inputs of one reconcile
    SLOT_SPAWN = "slot_spawn"                     # plan M2/M3: a slot's next attempt
    SLOT_RECYCLE = "slot_recycle"                 # plan M6: an attempt ended on purpose
    SLOT_FENCE = "slot_fence"                     # plan M3: an attempt whose lease ran out
    SWARM_BREAKER_TRIPPED = "swarm_breaker_tripped"  # plan M9: tighten-only
    SWARM_ORDER_REFUSED = "swarm_order_refused"   # plan M13: the signer said no
    SIBLING_BREAKER_TRIPPED = "sibling_breaker_tripped"  # plan G8: a stage was stopped
    TASK_BREAKER_RESET = "task_breaker_reset"     # closed again by an operator
    ORPHAN_RESULT = "orphan_result"
    # Acceptance (contracts/acceptance.py): the parent's own eval of a child's
    # artifact. Records only; labels are never changed by acceptance.
    CHILD_ACCEPTED = "child_accepted"
    CHILD_REJECTED = "child_rejected"
    # Checkpoint route (contracts/route.py, kernel/route.py)
    ROUTE_VERSION_APPLIED = "route_version_applied"
    ROUTE_CHANGE_REFUSED = "route_change_refused"
    ROUTE_PROPOSED = "route_proposed"
    ROUTE_APPROVAL = "route_approval"
    GATE_REPORTED = "gate_reported"
    GATE_REFUSED = "gate_refused"
    GATE_REACHED = "gate_reached"
    GATE_BELIEF_GAP = "gate_belief_gap"
    GATE_CONTEXT_LAG = "gate_context_lag"
    GATE_OFF_COURSE = "gate_off_course"
    GATE_NOT_YET = "gate_not_yet"
    GATE_CONSISTENCY = "gate_consistency"
    GATE_DIGEST_SENT = "gate_digest_sent"

    # context
    CONTEXT_COMPRESSED = "context_compressed"

    # budget
    TOKENS_SPENT = "tokens_spent"

    # commands
    COMMAND_ROUTED = "command_routed"

    # extensions
    EXTENSION_LOADED = "extension_loaded"
    PLUGIN_DENIED = "plugin_denied"

    # policy escalation
    ESCALATION_GRANTED = "escalation_granted"
    ESCALATION_DENIED = "escalation_denied"

    # anomaly detection
    ANOMALY_FLAGGED = "anomaly_flagged"  # intent scored SUSPICIOUS or CRITICAL

    # cancellation
    CANCELLED = "cancelled"

    # ── Adapter observability ─────────────────────────────────────────────────
    # Emitted by adapters that support prefix-caching (e.g. axor-openrouter).
    CACHE_HIT = "cache_hit"  # tokens served from cache
    CACHE_MISS = "cache_miss"  # cache miss — full prompt processed
    CACHE_WRITE = "cache_write"  # breakpoint written to cache

    # Emitted by adapters when a routing decision is made (model, provider, tier).
    ROUTING_DECISION = "routing_decision"

    # Emitted by BudgetPolicyEngine when spend/cap crosses a threshold.
    COST_THRESHOLD = "cost_threshold"

    # ── Taint events ──────────────────────────────────────────────────────────
    TAINT_PROPAGATED = "taint_propagated"
    TAINT_CLEARANCE_ATTEMPTED = "taint_clearance_attempted"
    TAINT_CLEARED = "taint_cleared"

    # ── Degradation events ────────────────────────────────────────────────────
    DEGRADATION_TRANSITION = "degradation_transition"
    SOURCE_QUARANTINED = "source_quarantined"

    # ── Density ──────────────────────────────────────────────────────────────
    # Emitted per high-stakes sink firing: did the driving value carry taint?
    # Aggregated into the per-value density metric.
    SINK_DENSITY = "sink_density"

    # ── Detection-register events ─────────────────────────────────────────────
    # Emitted by the detection layer (reputation / anomaly). Detection NEVER
    # gates `allow` directly; it records telemetry and may feed degradation as a
    # tightening-only threshold-crossing fact.
    DETECTION_SIGNAL = "detection_signal"


@dataclass(frozen=True)
class TraceEvent:
    """Base for all trace events."""

    kind: TraceEventKind
    node_id: str
    sequence: int
    payload: dict[str, Any] = field(default_factory=dict)


# ── Typed events ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SignalChosenEvent(TraceEvent):
    raw_input: str = ""
    signal: TaskSignal | None = None
    confidence: float = 0.0
    classifier: str = "heuristic"
    scores: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicyAdjustedEvent(TraceEvent):
    original_signal: TaskSignal | None = None
    adjusted_signal: TaskSignal | None = None
    reason: str = ""
    tokens_spent_before_adjustment: int = 0


@dataclass(frozen=True)
class IntentDeniedEvent(TraceEvent):
    intent_kind: str = ""
    reason: str = ""


@dataclass(frozen=True)
class ChildSpawnedEvent(TraceEvent):
    child_node_id: str = ""
    child_depth: int = 0
    context_fraction: float = 0.0
    # the operator-declared role the child was spawned under, and the executor
    # it runs on ("codex/luna") — empty for a plain spawn on the default executor
    role: str = ""
    executor_label: str = ""
    # content hash of the eval that will judge this child, pinned at spawn
    eval_ref: str = ""


@dataclass(frozen=True)
class ChildStaleEvent(TraceEvent):
    """The parent's pending receive on a spawn edge ended without a result
    (crash, disappearance). Bridged to a kernel FACT ``node_stale`` — a
    crashed child cannot silently be treated as having returned clean."""

    child_node_id: str = ""


@dataclass(frozen=True)
class TokensSpentEvent(TraceEvent):
    input_tokens: int = 0
    output_tokens: int = 0
    tool_tokens: int = 0
    context_tokens: int = 0
    cumulative: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


@dataclass(frozen=True)
class CommandRoutedEvent(TraceEvent):
    command_name: str = ""
    command_class: str = ""
    allowed: bool = True


@dataclass(frozen=True)
class PluginDeniedEvent(TraceEvent):
    plugin_name: str = ""
    denied_item: str = ""
    reason: str = ""


@dataclass(frozen=True)
class SuspiciousIntentEvent(TraceEvent):
    """
    Emitted when an intent scores SUSPICIOUS or CRITICAL.

    SUSPICIOUS: intent was allowed but flagged.
    CRITICAL:   intent was denied by the anomaly detector.
    """

    tool: str = ""
    score: float = 0.0
    anomaly_class: AnomalyClass = AnomalyClass.NORMAL
    reasons: tuple[str, ...] = field(default_factory=tuple)
    policy_action: str = ""  # "flagged" | "denied"
    provenance: str = ""  # NormalizedIntent.provenance value


@dataclass(frozen=True)
class CancelledEvent(TraceEvent):
    reason: str = ""
    detail: str = ""
    completed_intents: int = 0


@dataclass(frozen=True)
class EscalationDeniedEvent(TraceEvent):
    tool: str = ""
    reason: str = ""


@dataclass(frozen=True)
class EscalationGrantedEvent(TraceEvent):
    tool: str = ""
    paths: tuple[str, ...] = field(default_factory=tuple)
    max_ops: int = 0
    reason: str = ""
    auto_approved: bool = True
    # "class" (the tool within bounds, max_ops uses) or "effect" (one call, bound
    # to call_digest). See axor_core.contracts.approval.AuthorityScope.
    scope: str = "class"
    call_digest: str = ""


# ── Adapter observability events ───────────────────────────────────────────────


@dataclass(frozen=True)
class CacheEvent(TraceEvent):
    """
    Emitted by caching-aware adapters (e.g. axor-openrouter) to record
    whether a prefix-cache was hit, missed, or written.

    hit=True  → tokens were served from cache (CACHE_HIT kind)
    hit=False → cache miss or write (CACHE_MISS / CACHE_WRITE kind)

    Pairs of CACHE_WRITE followed by CACHE_HIT events across turns allow
    downstream tools to compute cache efficiency and guide TTL tuning.
    """

    hit: bool = True
    tokens: int = 0  # tokens involved in this cache event
    ttl: int = 0  # TTL in seconds (0 = provider default)
    breakpoint_block: str = ""  # "system" | "tools" | "context_top_k"


@dataclass(frozen=True)
class RoutingEvent(TraceEvent):
    """
    Emitted by routing-aware adapters when a model/provider is selected.

    Enables post-session analysis of:
    - which tier handled each depth
    - how often fallbacks were triggered
    - whether sort strategy correlated with cost savings
    """

    provider: str = ""
    model: str = ""
    tier: int = 0  # 0 = root/best, higher = cheaper
    sort_strategy: str = ""  # "price" | "throughput" | "latency" | ""
    fallback_index: int = 0  # 0 = primary, 1+ = Nth fallback used


@dataclass(frozen=True)
class CostThresholdEvent(TraceEvent):
    """
    Emitted by BudgetPolicyEngine when the spend/cap ratio crosses a threshold.

    Enables the adaptive router to shift tier down (or back up) in real time.
    Recorded in trace for post-session budget analysis.
    """

    spent: int = 0
    cap: int = 0
    ratio: float = 0.0
    threshold_name: str = ""  # "compress" | "deny_child" | "restrict_export"
    tier_shift: int = (
        0  # -1 = shifted to cheaper tier, 0 = hold, 1 = shifted up
    )


@dataclass(frozen=True)
class TaintPropagatedEvent(TraceEvent):
    """Emitted when taint is propagated from an external read."""
    taint_source: str = ""
    taint_scope: str = ""


@dataclass(frozen=True)
class TaintClearanceAttemptedEvent(TraceEvent):
    """Emitted when worker attempts to clear taint (always denied)."""
    attempted_by: str = "worker"


@dataclass(frozen=True)
class TaintClearedEvent(TraceEvent):
    """Emitted when governance clears taint."""
    cleared_by: str = ""
    authority_type: str = ""
    reason_code: str = ""
    audit_id: str = ""


@dataclass(frozen=True)
class DegradationTransitionEvent(TraceEvent):
    """Emitted when DegradationEngine changes the session level."""
    previous_level: str = ""
    new_level: str = ""
    trigger_source_id: str = ""
    trigger_intent: str = ""
    reason: str = ""


@dataclass(frozen=True)
class SourceQuarantinedEvent(TraceEvent):
    """Emitted when a source is quarantined by DegradationEngine."""
    source_id: str = ""
    quarantined_at: float = 0.0
    reason: str = ""


@dataclass(frozen=True)
class SinkDensityEvent(TraceEvent):
    """Emitted when a high-stakes sink fires — records, per axis, whether the
    driving value (tracked per value) and the session (the session-sticky
    shadow) were tainted. Aggregated into per-value vs session-sticky density.

    `tainted` is the per-value INTEGRITY label (kept as the primary field name for
    back-compat); `sensitive` is the per-value CONFIDENTIALITY label. The
    `session_*` fields are the observe-only session-sticky shadow — never an
    enforcement input.
    """
    operation: str = ""
    tainted: bool = False
    sensitive: bool = False
    session_tainted: bool = False
    session_sensitive: bool = False


@dataclass(frozen=True)
class DetectionSignalEvent(TraceEvent):
    """Emitted by the detection layer (reputation / anomaly).

    Detection is out-of-band from the allow/deny decision: it never returns a
    decision itself. A "crossing" verdict is a decidable threshold-crossing fact
    that may feed degradation in the tightening direction only; a "flagged" or
    "error" verdict is telemetry only. `fed_degradation` records whether this
    signal tightened degradation.
    """
    detector: str = ""        # "reputation" | "anomaly"
    verdict: str = ""         # "crossing" | "flagged" | "error"
    score: float = 0.0
    tool: str = ""
    fed_degradation: bool = False
    reason: str = ""


# ── Telemetry contracts ───────────────────────────────────────────────────────


@runtime_checkable
class Embedder(Protocol):
    @property
    def kind(self) -> str: ...
    def embed(self, text: str) -> list[float]: ...


class TelemetrySink(ABC):
    @abstractmethod
    async def send(self, records: list["AnonymizedTraceRecord"]) -> None: ...
    @abstractmethod
    async def flush(self) -> None: ...
    async def aclose(self) -> None:
        await self.flush()


@dataclass(frozen=True)
class AnonymizedTraceRecord:
    signal_chosen: TaskSignal
    classifier_used: str
    confidence: float
    tokens_spent: int
    policy_adjusted: bool
    input_embedding: list[float] | None = None
    fingerprint_kind: str = ""


@dataclass(frozen=True)
class TraceConfig:
    local_only: bool = True
    persist_inputs: bool = False
    persist_to_disk: bool = True
    training_opt_in: bool = False
    trace_dir: str = field(default_factory=_default_trace_dir)
    retention_days: int = 30
    audit_required: bool = False  # if True, trace write failure terminates session


@dataclass
class DecisionTrace:
    node_id: str
    parent_id: str | None
    depth: int
    policy_name: str
    events: list[TraceEvent] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        spent = [e for e in self.events if isinstance(e, TokensSpentEvent)]
        return sum(
            e.input_tokens
            + e.cache_creation_input_tokens
            + e.cache_read_input_tokens
            + e.output_tokens
            for e in spent
        )

    @property
    def had_policy_adjustment(self) -> bool:
        return any(
            e.kind == TraceEventKind.POLICY_ADJUSTED for e in self.events
        )
