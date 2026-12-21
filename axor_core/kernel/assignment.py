"""Pure verdicts for tasks and attempts (spec v2 Ch.4 §4a).

The runtime keeps one ``TaskState`` per task at the parent
(``axor_core.node.assignment.AssignmentBook``); every decision about it is a
function here, so it stays deterministic and replayable.

- One live attempt per task: a new attempt is refused while the previous one is
  neither fenced nor settled (``unfenced_predecessor``).
- A fence ends an attempt and raises the epoch.
- A return settles the task only if it comes from the live attempt at the
  current epoch; anything else is an orphan.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from axor_core.contracts.assignment import Assignment

LIVE = "live"
FENCED = "fenced"
SETTLED = "settled"
HELD = "held"        # rejected, escalated: no new attempt until released
CLOSED = "closed"    # rejected, dropped: no new attempt

UNFENCED_PREDECESSOR = "unfenced_predecessor"


@dataclass(frozen=True)
class TaskState:
    task_id: str
    attempt: int
    epoch: int
    status: str  # LIVE | FENCED | SETTLED
    parent_id: str = ""

    @property
    def assignment(self) -> Assignment:
        return Assignment(self.task_id, self.attempt, self.epoch, self.parent_id)


def begin_attempt(state: TaskState | None, task_id: str,
                  parent_id: str = "") -> TaskState | str:
    """The next attempt's state, or the reason it is refused."""
    if state is None:
        return TaskState(task_id, 1, 0, LIVE, parent_id)
    if state.status == LIVE:
        return (
            f"{UNFENCED_PREDECESSOR}: task {task_id!r} attempt {state.attempt} "
            "is still live; fence it before starting another"
        )
    if state.status == HELD:
        return (f"task {task_id!r} is held for an operator after its result was "
                "rejected; it can be retried once released")
    if state.status == CLOSED:
        return f"task {task_id!r} was closed when its result was rejected (drop)"
    # the parent assigning THIS attempt (a session's root changes id each turn)
    return TaskState(task_id, state.attempt + 1, state.epoch, LIVE, parent_id)


def fence(state: TaskState) -> TaskState:
    """End the live attempt. Fencing an already ended attempt changes nothing."""
    if state.status != LIVE:
        return state
    return replace(state, status=FENCED, epoch=state.epoch + 1)


def evaluate_return(state: TaskState | None,
                    assignment: Assignment) -> Literal["settle", "orphan"]:
    if (
        state is not None
        and state.status == LIVE
        and state.attempt == assignment.attempt
        and state.epoch == assignment.epoch
    ):
        return "settle"
    return "orphan"


def settle(state: TaskState) -> TaskState:
    return replace(state, status=SETTLED)


def after_rejection(state: TaskState, on_reject: str) -> TaskState:
    """Where a settled task goes when its result was rejected."""
    if on_reject == "escalate":
        return replace(state, status=HELD)
    if on_reject in ("drop", "degrade"):
        return replace(state, status=CLOSED)
    return state                      # retry_narrower: settled, may be retried


def release(state: TaskState) -> TaskState:
    """An operator's decision on a held task: it may be retried."""
    return replace(state, status=SETTLED) if state.status == HELD else state


def is_fenced(state: TaskState | None, assignment: Assignment) -> bool:
    """Whether ``assignment`` is an attempt the parent has ended by a fence (or
    replaced). A settled attempt is not fenced: its late messages are just late."""
    if state is None:
        return False
    if assignment.attempt < state.attempt:
        return True
    return assignment.attempt == state.attempt and (
        state.status == FENCED or assignment.epoch < state.epoch
    )
