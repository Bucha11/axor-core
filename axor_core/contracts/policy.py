from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum

from axor_core.contracts.canonical import ConsequenceClass


# ── Task Classification ────────────────────────────────────────────────────────

class TaskComplexity(str, Enum):
    FOCUSED   = "focused"    # write a test, fix a bug, explain a function
    MODERATE  = "moderate"   # add a feature, refactor a module
    EXPANSIVE = "expansive"  # rewrite repo, migrate stack, architectural refactor


class TaskNature(str, Enum):
    READONLY   = "readonly"    # analyze, explain, search
    GENERATIVE = "generative"  # write test, create file, generate code
    MUTATIVE   = "mutative"    # refactor, migrate, rewrite existing code


@dataclass(frozen=True)
class TaskSignal:
    """
    Normalized signal derived from raw input.
    This is what policy selection operates on — never raw text.
    """
    raw_input: str
    complexity: TaskComplexity
    nature: TaskNature
    estimated_scope: int           # approximate number of files/modules affected
    requires_children: bool        # agent will likely want to spawn child nodes
    requires_mutation: bool        # agent will write or modify files
    domain: str = "general"        # AgentDomain.value — str to avoid circular import
    language: str = "unknown"      # BCP-47-style tag detected from raw_input script


# ── Classifier Contract ────────────────────────────────────────────────────────

class SignalClassifier(ABC):
    """
    Pluggable classifier contract.

    Core ships with HeuristicClassifier (rule-based, free, in core).
    External packages implement this to provide ML-based classification:
        axor-classifier-local   — trained on user's own traces
        axor-classifier-cloud   — trained on anonymized traces from all users

    Core never imports external classifiers.
    They are injected at GovernedSession construction time.
    """

    @abstractmethod
    async def classify(self, raw_input: str) -> tuple[TaskSignal, float]:
        """
        Returns (TaskSignal, confidence).
        confidence is 0.0–1.0.
        Analyzer uses confidence to decide whether to escalate to next classifier.
        """
        ...

    async def classify_with_scores(
        self, raw_input: str
    ) -> tuple[TaskSignal, float, dict[str, float]]:
        """
        Extension of classify() that also returns a distribution over labels.

        Default returns an empty dict — classifiers that can produce a proper
        distribution (heuristic marginals, ML softmax) should override.
        Keys are namespaced: `complexity.focused`, `nature.readonly`, etc.
        """
        signal, confidence = await self.classify(raw_input)
        return signal, confidence, {}


# ── Policy Modes ───────────────────────────────────────────────────────────────

class ContextMode(str, Enum):
    MINIMAL  = "minimal"   # only directly relevant fragments
    MODERATE = "moderate"  # relevant + immediate surroundings
    BROAD    = "broad"     # wide context — for expansive tasks


class CompressionMode(str, Enum):
    AGGRESSIVE = "aggressive"  # maximum compression, facts preserved
    BALANCED   = "balanced"    # facts + necessary context
    LIGHT      = "light"       # minimal compression


class ExportMode(str, Enum):
    FULL       = "full"        # full executor output leaves node
    SUMMARY    = "summary"     # summarized output only
    FILTERED   = "filtered"    # output passes through export filter
    RESTRICTED = "restricted"  # no intermediate export


class ChildMode(str, Enum):
    DENIED  = "denied"   # spawn_child always denied
    SHALLOW = "shallow"  # allowed but max_depth=1
    ALLOWED = "allowed"  # allowed up to max_child_depth


# ── Escalation Policy ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EscalationPolicy:
    """
    Governs mid-execution capability escalation via ESCALATE_POLICY intent.

    When an agent encounters a task requiring tools outside its current policy,
    it may surface an ESCALATE_POLICY intent. This policy defines whether such
    requests are allowed and under what constraints.

    allow_escalation:  master switch — False means all escalation requests denied
    grantable_tools:   which tools may be escalated to (empty = none)
    max_escalations:   max number of grants per execution
    max_ops_per_grant: how many tool operations a single grant covers
    require_human:     True = escalation_callback must approve; False = auto-approve
                       when within policy bounds
    call_approval:   opt-in. When True, a call the consequence gate would deny
                       for lack of a governance gate is put to the approver as an
                       EFFECT-scoped request (after every other gate has passed),
                       and an approval mints a one-shot grant bound to that call's
                       effect digest. Default False because it turns a denial into
                       a question: strictly narrower than the class grant the agent
                       could already request, but a posture change nonetheless, so
                       the operator opts in.
    """
    allow_escalation:   bool            = False
    grantable_tools:    tuple[str, ...] = field(default_factory=tuple)
    max_escalations:    int             = 3
    max_ops_per_grant:  int             = 10
    require_human:      bool            = True
    call_approval:    bool            = False


# ── Tool Policy ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ToolPolicy:
    """
    Defines which tools are available in the execution envelope.

    Capabilities are derived from this — agents never see tools
    outside what ToolPolicy allows.
    """
    allow_read:    bool = True
    allow_write:   bool = False
    allow_bash:    bool = False
    allow_search:  bool = False
    allow_spawn:   bool = False

    extra_allowed: tuple[str, ...] = field(default_factory=tuple)  # additional tool names
    extra_denied:  tuple[str, ...] = field(default_factory=tuple)  # override to deny specific tools


# ── Execution Policy ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ExecutionPolicy:
    """
    Single semantic authority for one execution.

    Policy meaning lives only in core.
    Adapters never define or modify policy semantics.

    Selected by policy/selector.py based on TaskSignal.
    May be composed with skill overrides and parent restrictions
    by policy/composer.py.
    """
    name: str                  = "default"
    derived_from: TaskComplexity = TaskComplexity.FOCUSED

    # context
    context_mode:     ContextMode     = ContextMode.MINIMAL
    compression_mode: CompressionMode = CompressionMode.AGGRESSIVE

    # children
    child_mode:      ChildMode = ChildMode.DENIED
    max_child_depth: int       = 0

    # tools
    tool_policy: ToolPolicy = field(default_factory=ToolPolicy)

    # filesystem ceiling — empty tuple means "no path restriction"; when set,
    # every path-bearing tool call must resolve to within one of these roots.
    allowed_paths: tuple[str, ...] = field(default_factory=tuple)

    # paths no call may write (plan E2): the eval a child is judged by, the
    # repository's machinery. Only grows down the tree. Same entry rules as
    # axor_core.security.paths.write_denied.
    denied_write_paths: tuple[str, ...] = field(default_factory=tuple)

    # export
    export_mode: ExportMode = ExportMode.SUMMARY

    # child context — how much of parent context flows to children
    child_context_fraction: float = 0.0   # 0.0 = no inheritance, 1.0 = full

    # consequence ceiling — the most irreversible action class the operator
    # permits *unattended* (without a governance/human gate). Default
    # CONSEQUENTIAL: only CATASTROPHIC sinks (shutdown, restart, …) are gated by
    # default. Lower it (e.g. REVERSIBLE) for a fail-closed deployment.
    max_unattended_consequence: ConsequenceClass = ConsequenceClass.CONSEQUENTIAL

    # mid-execution capability escalation
    escalation_policy: EscalationPolicy = field(default_factory=EscalationPolicy)

    # pass-through slash commands allowed beyond governance class
    allowed_passthrough_commands: tuple[str, ...] = field(default_factory=tuple)
    allow_model_switch: bool = False


# ── Policy Decision ────────────────────────────────────────────────────────────

class PolicyDecisionKind(str, Enum):
    APPROVE          = "approve"
    DENY             = "deny"
    TRANSFORM        = "transform"   # approved but with modified payload
    PARTIALLY_APPROVE = "partially_approve"


@dataclass(frozen=True)
class PolicyDecision:
    """
    Result of resolving an Intent against policy.
    Produced by node/intent_loop.py for each intercepted intent.
    """
    kind: PolicyDecisionKind
    reason: str
    transformed_payload: dict | None = None  # populated when kind=TRANSFORM
    # what kind of refusal a DENY is: "protected" (plan E2) is a standing
    # fact of the policy, not pressure — it does not count toward degradation
    category: str = "capability"
