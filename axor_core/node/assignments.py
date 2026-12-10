"""Runtime ledger of delegated-task attempts — a thin stateful shell over the
pure fold in :mod:`axor_core.kernel.assignment`.

One ledger per parent node. The intent loop opens an attempt when it admits a
spawn; the spawn handler closes it when the child returns (settle or orphan) or
fences it when the child dies. The operator — or a controller acting for it —
fences a live attempt with :meth:`fence`, which is what lets a retry start.
"""
from __future__ import annotations

from typing import Callable

from axor_core.contracts.trace import TraceEvent, TraceEventKind
from axor_core.kernel.assignment import (
    Assignment,
    ReturnVerdict,
    close_task,
    TaskState,
    evaluate_return,
    fence_attempt,
    open_attempt,
    reset_breaker,
    settle_attempt,
    spawn_refusal,
)


class AssignmentLedger:
    def __init__(self, node_id: str = "") -> None:
        self.node_id = node_id
        self.epoch = 0
        self._tasks: dict[str, TaskState] = {}
        self._sink: list | None = None

    def bind(self, trace_events: list, node_id: str) -> None:
        """Point fence/orphan events at the running session's trace."""
        self._sink = trace_events
        self.node_id = node_id

    def state(self, task_id: str) -> TaskState | None:
        return self._tasks.get(task_id)

    # ── transitions ──────────────────────────────────────────────────────────

    def open(self, task_id: str) -> tuple[Assignment | None, str | None]:
        """(assignment, None) when admitted, (None, refusal) otherwise."""
        state = self._tasks.get(task_id)
        refusal = spawn_refusal(state)
        if refusal is not None:
            return None, refusal
        state, assignment = open_attempt(state, task_id, self.epoch)
        self._tasks[task_id] = state
        return assignment, None

    def fence(self, task_id: str, *, reason: str, by: str,
              attempt: int | None = None) -> list[int]:
        """Fence one attempt (default: every live one) of ``task_id``.
        Returns the attempts fenced."""
        state = self._tasks.get(task_id)
        if state is None:
            return []
        targets = [attempt] if attempt is not None else sorted(state.live - state.fenced)
        done: list[int] = []
        for a in targets:
            if a in state.fenced or state.settled == a or a not in state.live:
                continue
            was_broken = state.broken
            state = fence_attempt(state, a)
            done.append(a)
            self._emit(TraceEventKind.ASSIGNMENT_FENCED,
                       {"task_id": task_id, "attempt": a, "reason": reason, "by": by})
            if state.broken and not was_broken:
                self._emit(TraceEventKind.TASK_CIRCUIT_BROKEN,
                           {"task_id": task_id, "attempts": state.unresulted,
                            "last_attempt": a})
        self._tasks[task_id] = state
        return done

    def close_task(self, task_id: str) -> None:
        """No further attempt of ``task_id`` may start."""
        state = self._tasks.get(task_id)
        if state is not None:
            self._tasks[task_id] = close_task(state)

    def reset_breaker(self, task_id: str, authority: object) -> bool:
        """Close an open breaker — only on a signed operator fact, carried as a
        host-built ``GovernanceAuthority`` of type ``human_operator``."""
        from axor_core.contracts.degradation import GovernanceAuthority

        state = self._tasks.get(task_id)
        if (state is None or not state.broken
                or not isinstance(authority, GovernanceAuthority)
                or authority.authority_type != "human_operator"
                or not authority.authority_id or not authority.reason_code):
            return False
        self._tasks[task_id] = reset_breaker(state)
        self._emit(TraceEventKind.TASK_BREAKER_RESET, {
            "task_id": task_id, "by": authority.authority_id,
            "reason": authority.reason_code, "audit_id": authority.audit_id})
        return True

    def fence_all(self, *, reason: str, by: str) -> None:
        """New epoch: every live attempt everywhere is fenced (lead takeover)."""
        for task_id in list(self._tasks):
            self.fence(task_id, reason=reason, by=by)
        self.epoch += 1

    def close(self, assignment: Assignment) -> ReturnVerdict:
        """A return arrived. Settles it, or records it as an orphan."""
        state = self._tasks.get(assignment.task_id)
        verdict = evaluate_return(state, assignment)
        if verdict == "settle" and state is not None:
            self._tasks[assignment.task_id] = settle_attempt(state, assignment.attempt)
        else:
            self._emit(TraceEventKind.ORPHAN_RESULT, {
                "task_id": assignment.task_id, "attempt": assignment.attempt,
                "epoch": assignment.epoch,
            })
        return verdict

    def _emit(self, kind: TraceEventKind, payload: dict) -> None:
        if self._sink is None:
            return
        self._sink.append(TraceEvent(kind=kind, node_id=self.node_id,
                                     sequence=len(self._sink), payload=payload))


AssignmentGate = Callable[[str], tuple[Assignment | None, str | None]]

__all__ = ["AssignmentLedger", "AssignmentGate"]
