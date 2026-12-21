"""The gates one tool call passes, in the order ``IntentLoop._resolve_tool_intent``
lists them. Each step admits the call (None) or returns its denial."""
from __future__ import annotations

import dataclasses
from typing import Any

from axor_core.contracts.anomaly import NormalizedIntent
from axor_core.contracts.envelope import ExecutionEnvelope
from axor_core.contracts.intent import Intent, ResolvedIntent
from axor_core.contracts.canonical import ConsequenceClass
from axor_core.contracts.policy import PolicyDecisionKind
from axor_core.policy.consequence import consequence_class
from axor_core.policy.value_policy import check_value_policies
from axor_core.policy.gates import (
    consumption_gate,
    carrier_gate,
    integrity_superseded_by_decidable,
    positional_gate,
    ssrf_gate,
    taint_gate,
)
from axor_core.kernel.registration import (
    tool_is_classified,
)
from axor_core.policy.provenance import (
    derive_driving_root,
)
from axor_core.contracts.trace import (
    SinkDensityEvent,
    TraceEventKind,
)
from axor_core.degradation.engine import _LOCKED_ALLOWED_TOOLS
from axor_core.node.dispatch import (
    _denial_result,
    _make_denial_response,
)
from axor_core.kernel.adjudicator import (
    projection_hash,
)
from axor_core.node.standing_gates import StandingGates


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


class CallGates(StandingGates):
    """A base class of IntentLoop: reads the loop's own state through ``self``."""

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
