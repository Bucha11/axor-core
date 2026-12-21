from __future__ import annotations

import logging
from typing import Any

from axor_core.contracts.anomaly import NormalizedIntent
from axor_core.contracts.denial import DenialResponse
from axor_core.contracts.envelope import ExecutionEnvelope
from axor_core.contracts.intent import Intent, IntentKind
from axor_core.contracts.result import ExecutorEvent
from axor_core.contracts.taint import TrustedOrigin
from axor_core.contracts.trace import (
    CancelledEvent,
    IntentDeniedEvent,
    TaintPropagatedEvent,
    TokensSpentEvent,
    TraceEventKind,
)
from axor_core.policy.provenance import (
    call_payload,
    declared_roles,
    is_trusted_tool,
    output_root,
    result_payload,
    source_tokens,
)
from axor_core.taint.causal_root import CausalRoot

log = logging.getLogger("axor.intent_loop")


class LoopRecords:
    """What IntentLoop only records: trace events, token totals, degradation
    signals and value taint. Reads the loop's own state through ``self``; never
    imports ``intent_loop``.
    """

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
