"""Assignment fencing: which return of a delegated task counts (spec v2 Ch.4).

Every delegation carries an :class:`Assignment` — ``(task_id, attempt, epoch)``.
A task may be retried, but only after its previous attempt is *settled* (its
return was accepted) or *fenced* (declared dead: crashed, timed out, superseded
by the operator). A return is accepted at most once, and only from the attempt
that is live in the current epoch; anything else is an **orphan**: it is kept
as evidence, never settles the task, and enters the parent tainted.

Pure and stdlib-only (Rule 0): the runtime ledger (``axor_core.node.assignments``)
and the replay engine fold the same functions, so they cannot disagree about
which result counted.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

ReturnVerdict = Literal["settle", "orphan"]

UNFENCED_PREDECESSOR = "unfenced_predecessor"


@dataclass(frozen=True)
class Assignment:
    """The identity of one attempt at one delegated task."""

    task_id: str
    attempt: int
    epoch: int = 0

    def canonical(self) -> str:
        """Stable text form, bound into a signed envelope's payload."""
        return f"{self.task_id}\x1e{self.attempt}\x1e{self.epoch}"

    def to_dict(self) -> dict:
        return {"task_id": self.task_id, "attempt": self.attempt, "epoch": self.epoch}


@dataclass(frozen=True)
class TaskState:
    """What the parent knows about one task_id. Immutable; every transition
    returns a new state."""

    task_id: str
    epoch: int = 0
    last_attempt: int = 0
    live: frozenset[int] = field(default_factory=frozenset)
    fenced: frozenset[int] = field(default_factory=frozenset)
    settled: int | None = None
    # closed by the parent (e.g. its acceptance rejected the work and the role
    # allows no retry): no further attempt may start
    closed: bool = False


def spawn_refusal(state: TaskState | None) -> str | None:
    """Why a new attempt may not start, or None.

    Refused while an earlier attempt is neither settled nor fenced: two live
    attempts at one task is exactly the double-write the fence exists to stop.
    """
    if state is None:
        return None
    if state.closed:
        return f"spawn_refused: task_closed (task {state.task_id!r} takes no more attempts)"
    pending = sorted(state.live - state.fenced)
    if pending:
        return (f"spawn_refused: {UNFENCED_PREDECESSOR} (task {state.task_id!r} "
                f"attempt {pending[-1]} is neither settled nor fenced)")
    return None


def open_attempt(state: TaskState | None, task_id: str, epoch: int
                 ) -> tuple[TaskState, Assignment]:
    """Start the next attempt. Caller must have checked :func:`spawn_refusal`."""
    if state is None:
        state = TaskState(task_id=task_id, epoch=epoch)
    attempt = state.last_attempt + 1
    # A new attempt reopens the task: its return is judged on its own. An
    # earlier attempt cannot return into it — it is no longer live.
    new = replace(state, epoch=epoch, last_attempt=attempt,
                  live=state.live | {attempt}, settled=None)
    return new, Assignment(task_id=task_id, attempt=attempt, epoch=epoch)


def fence_attempt(state: TaskState, attempt: int) -> TaskState:
    """Declare an attempt dead. Fencing a settled attempt changes nothing: a
    result already accepted is not un-accepted."""
    if state.settled == attempt:
        return state
    return replace(state, live=state.live - {attempt},
                   fenced=state.fenced | {attempt})


def evaluate_return(state: TaskState | None, assignment: Assignment) -> ReturnVerdict:
    """Does this return settle its task, or is it an orphan?

    It settles iff the attempt is live, unfenced, from the current epoch, and
    the task has not already settled. Everything else — a fenced attempt, a
    stale epoch, an unknown task, a second return — is an orphan.
    """
    if state is None or state.task_id != assignment.task_id:
        return "orphan"
    if state.settled is not None:
        return "orphan"
    if assignment.epoch != state.epoch:
        return "orphan"
    if assignment.attempt in state.fenced or assignment.attempt not in state.live:
        return "orphan"
    return "settle"


def settle_attempt(state: TaskState, attempt: int) -> TaskState:
    return replace(state, live=state.live - {attempt}, settled=attempt)


def close_task(state: TaskState) -> TaskState:
    return replace(state, closed=True)


__all__ = [
    "Assignment", "TaskState", "ReturnVerdict", "UNFENCED_PREDECESSOR",
    "spawn_refusal", "open_attempt", "fence_attempt", "evaluate_return",
    "settle_attempt", "close_task",
]
