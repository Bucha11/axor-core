"""A tool call every gate admitted: the approval of its effect, the claim of
what it spends, the run, and what comes back."""
from __future__ import annotations

import logging
import copy
import dataclasses
import traceback
from typing import Any

from axor_core.contracts.intent import Intent, IntentKind, ResolvedIntent
from axor_core.contracts.policy import PolicyDecisionKind
from axor_core.contracts.trace import (
    TraceEvent,
    TraceEventKind,
)
from axor_core.errors.exceptions import (
    ToolNotAllowedError,
    ToolNotFoundError,
)
from axor_core.node.dispatch import (
    _denial_result,
)
from axor_core.federation.value import FederatedValue
from axor_core.federation.gateway import FederationError
from axor_core.node.call_gates import _ToolCall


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


class CallExecution:
    """A base class of IntentLoop: reads the loop's own state through ``self``."""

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
