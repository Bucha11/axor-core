"""What a tool call is held to by the policy and the session's state: its
capability and paths, the consequence ceiling, the degradation level, the
budget. Asked by the steps in :mod:`axor_core.node.call_gates`; some are asked
again after an approval."""
from __future__ import annotations

import os
import re

from axor_core.contracts.anomaly import NormalizedIntent
from axor_core.contracts.envelope import ExecutionEnvelope
from axor_core.contracts.intent import Intent
from axor_core.contracts.canonical import ConsequenceClass
from axor_core.contracts.policy import PolicyDecision, PolicyDecisionKind
from axor_core.policy.gates import (
    consequence_gate,
    integrity_superseded_by_decidable,
    taint_gate,
)
from axor_core.policy.provenance import (
    derive_driving_root,
)
from axor_core.capability.lease_validator import (
    extract_path_arg,
    path_matches_allowlist,
)
from axor_core.contracts.degradation import DegradationLevel
from axor_core.node.escalation import _PendingConsumption
from axor_core.taint.causal_root import CausalRoot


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


class StandingGates:
    """A base class of IntentLoop: reads the loop's own state through ``self``."""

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

    def _tool_weight(self, tool_name: str) -> float:
        """Operator-declared cost weight of one call to `tool_name` (spec §15).
        Mirrors KernelConfig.weight_of so runtime and replay cost agree."""
        return float(self._tool_weights.get(tool_name, self._default_tool_weight))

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
