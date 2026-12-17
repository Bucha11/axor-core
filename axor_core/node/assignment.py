"""A parent's tasks and their attempts (spec v2 Ch.4 §4a), at runtime.

One ``AssignmentBook`` per parent: it holds a ``TaskState`` per task, asks the
pure verdicts in ``axor_core.kernel.assignment`` for every change, records each
fence in the parent's trace, and cancels the fenced child's token so in-process
work stops too.
"""
from __future__ import annotations

from typing import Any

from axor_core.contracts.assignment import Assignment
from axor_core.contracts.cancel import CancelReason
from axor_core.contracts.trace import AssignmentFencedEvent, TraceEventKind
from axor_core.errors.exceptions import ChildNotAllowedError
from axor_core.kernel import assignment as verdicts
from axor_core.kernel.assignment import TaskState


class AssignmentBook:
    def __init__(self) -> None:
        self._tasks: dict[str, TaskState] = {}
        self._tokens: dict[str, Any] = {}
        self._accepted: dict[str, tuple[Assignment, str]] = {}
        self._trace: list | None = None
        self._node_id = ""

    def bind(self, trace_events: list, node_id: str) -> None:
        """Where fences are recorded: the parent's trace for the current run."""
        self._trace, self._node_id = trace_events, node_id

    def state(self, task_id: str) -> TaskState | None:
        return self._tasks.get(task_id)

    def refusal(self, task_id: str) -> str | None:
        """Why a new attempt at ``task_id`` would be refused now, or None."""
        nxt = verdicts.begin_attempt(self._tasks.get(task_id), task_id)
        return nxt if isinstance(nxt, str) else None

    def begin(self, task_id: str) -> Assignment:
        nxt = verdicts.begin_attempt(self._tasks.get(task_id), task_id, self._node_id)
        if isinstance(nxt, str):
            raise ChildNotAllowedError(reason=nxt)
        self._tasks[task_id] = nxt
        self._tokens.pop(task_id, None)
        return nxt.assignment

    def adopt(self, assignment: Assignment) -> None:
        """Take back a live attempt this book began before a restart (its
        state was kept outside). Only where none is known."""
        if assignment.task_id not in self._tasks:
            self._tasks[assignment.task_id] = TaskState(
                assignment.task_id, assignment.attempt, assignment.epoch, verdicts.LIVE,
                assignment.parent_id)

    def attach(self, task_id: str, cancel_token: Any) -> None:
        self._tokens[task_id] = cancel_token

    def fence(self, task_id: str, reason: str) -> bool:
        """End the live attempt of ``task_id``. False if there is none."""
        state = self._tasks.get(task_id)
        if state is None or state.status != verdicts.LIVE:
            return False
        fenced = verdicts.fence(state)
        self._tasks[task_id] = fenced
        if self._trace is not None:
            self._trace.append(AssignmentFencedEvent(
                kind=TraceEventKind.ASSIGNMENT_FENCED,
                node_id=self._node_id,
                sequence=len(self._trace),
                task_id=task_id, attempt=fenced.attempt, epoch=fenced.epoch,
                reason=reason,
            ))
        token = self._tokens.pop(task_id, None)
        if token is not None:
            token.cancel(CancelReason.PARENT_CANCELLED, f"attempt fenced: {reason}")
        return True

    def fence_attempt(self, assignment: Assignment, reason: str) -> bool:
        """Fence ``assignment`` only if it is still the task's live attempt —
        never a later attempt that has replaced it."""
        state = self._tasks.get(assignment.task_id)
        if state is None or state.assignment != assignment:
            return False
        return self.fence(assignment.task_id, reason)

    def returned(self, assignment: Assignment) -> str:
        """``"settle"`` (and settle the task) or ``"orphan"``."""
        state = self._tasks.get(assignment.task_id)
        verdict = verdicts.evaluate_return(state, assignment)
        if verdict == "settle":
            self._tasks[assignment.task_id] = verdicts.settle(state)
            self._tokens.pop(assignment.task_id, None)
        return verdict

    def rejected(self, assignment: Assignment, on_reject: str) -> None:
        """The result of ``assignment`` was rejected: hold or close the task as
        the role declared (only ``retry_narrower`` leaves it open to retry)."""
        state = self._tasks.get(assignment.task_id)
        if state is not None and state.assignment == assignment:
            self._tasks[assignment.task_id] = verdicts.after_rejection(state, on_reject)

    def release(self, task_id: str) -> bool:
        """An operator released a held task: it may be retried. False if it
        was not held."""
        state = self._tasks.get(task_id)
        if state is None or state.status != verdicts.HELD:
            return False
        self._tasks[task_id] = verdicts.release(state)
        return True

    def accepted(self, assignment: Assignment, digest: str) -> None:
        """Record that ``assignment``'s artifact ``digest`` passed acceptance."""
        self._accepted[assignment.task_id] = (assignment, digest)

    def accepted_digest(self, task_id: str) -> str | None:
        """The accepted artifact's digest for ``task_id``, or None when there is
        none or its attempt has since been fenced (plan G2 binding)."""
        entry = self._accepted.get(task_id)
        if entry is None:
            return None
        assignment, digest = entry
        return None if self.is_fenced(assignment) else digest

    def binding_holds(self, task_id: str, acted_on_digest: str) -> bool:
        from axor_core.kernel.acceptance import binding_holds

        entry = self._accepted.get(task_id)
        if entry is None:
            return False
        assignment, digest = entry
        return binding_holds(digest, acted_on_digest, self.is_fenced(assignment))

    def is_fenced(self, assignment: Assignment) -> bool:
        return verdicts.is_fenced(self._tasks.get(assignment.task_id), assignment)
