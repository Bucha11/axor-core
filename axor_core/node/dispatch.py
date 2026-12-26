from __future__ import annotations

from typing import Any

from axor_core.contracts.denial import DenialResponse
from axor_core.contracts.envelope import ExecutionEnvelope
from axor_core.contracts.intent import Intent, IntentKind
from axor_core.contracts.policy import PolicyDecision, PolicyDecisionKind
from axor_core.contracts.degradation import DegradationLevel
from axor_core.policy.gates import carrier_gate


class SpawnDispatch:
    """The spawn_child and send_message paths of IntentLoop, as a base class.

    Reads the loop's own state through ``self``; never imports ``intent_loop``.
    """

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
        # named only when asked for: a host's callback may take the three alone
        more = {k: v for k, v in (("role", args.get("role")),
                                  ("task_id", str(args["task_id"]) if args.get("task_id") else ""))
                if v}
        return await self._spawn_callback(tool_use_id, task, context_hint, **more)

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

        # what is LEFT below this node: the composer takes one off per level, so
        # the node's own absolute depth is not counted against it again
        if policy.max_child_depth <= 0:
            return PolicyDecision(
                kind=PolicyDecisionKind.DENY,
                reason=f"max child depth reached: no level left below depth {self._depth}",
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
