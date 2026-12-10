"""Pure fold for assignment fencing (spec v2 Ch.4): which return counts."""
from __future__ import annotations

from axor_core.kernel.assignment import (
    Assignment,
    evaluate_return,
    fence_attempt,
    open_attempt,
    settle_attempt,
    spawn_refusal,
)


def test_first_attempt_is_admitted_and_numbered_one() -> None:
    assert spawn_refusal(None) is None
    state, a = open_attempt(None, "t", epoch=0)
    assert a == Assignment("t", 1, 0)
    assert state.live == {1}


def test_second_attempt_while_first_is_live_is_refused() -> None:
    state, _ = open_attempt(None, "t", epoch=0)
    reason = spawn_refusal(state)
    assert reason is not None and "unfenced_predecessor" in reason


def test_fenced_or_settled_predecessor_admits_a_retry() -> None:
    state, a1 = open_attempt(None, "t", epoch=0)
    assert spawn_refusal(fence_attempt(state, a1.attempt)) is None
    assert spawn_refusal(settle_attempt(state, a1.attempt)) is None


def test_live_attempt_settles_once() -> None:
    state, a1 = open_attempt(None, "t", epoch=0)
    assert evaluate_return(state, a1) == "settle"
    state = settle_attempt(state, a1.attempt)
    assert evaluate_return(state, a1) == "orphan"  # a second return settles nothing


def test_fenced_attempt_returns_an_orphan_even_after_a_retry() -> None:
    state, a1 = open_attempt(None, "t", epoch=0)
    state = fence_attempt(state, a1.attempt)
    state, a2 = open_attempt(state, "t", epoch=0)
    assert a2.attempt == 2
    assert evaluate_return(state, a1) == "orphan"
    assert evaluate_return(state, a2) == "settle"


def test_stale_epoch_and_unknown_task_are_orphans() -> None:
    state, a1 = open_attempt(None, "t", epoch=1)
    assert evaluate_return(state, Assignment("t", 1, 0)) == "orphan"
    assert evaluate_return(None, a1) == "orphan"
    assert evaluate_return(state, Assignment("other", 1, 1)) == "orphan"


def test_fencing_a_settled_attempt_does_not_unsettle_it() -> None:
    state, a1 = open_attempt(None, "t", epoch=0)
    state = settle_attempt(state, a1.attempt)
    assert fence_attempt(state, a1.attempt) == state


def test_a_retry_after_a_settled_attempt_settles_on_its_own() -> None:
    state, a1 = open_attempt(None, "t", epoch=0)
    state = settle_attempt(state, a1.attempt)
    state, a2 = open_attempt(state, "t", epoch=0)
    assert evaluate_return(state, a1) == "orphan"
    assert evaluate_return(state, a2) == "settle"
