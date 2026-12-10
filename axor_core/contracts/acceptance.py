"""Acceptance of a child's work, run by the parent (plan G2 + E1/E3/E7).

A role may declare how its children's work is accepted. The parent runs the
eval itself, after the child returns, on the artifact the child returned (a
commit SHA for code, a value hash otherwise). It never reads the child's own
report of a run: "all tests pass" from the child is a claim, the parent's run
is the observation.

Acceptance produces a RECORD and nothing else. It never changes the
artifact's labels — an accepted value that read the web is still tainted at
an egress sink. A gate that needs acceptance (merge, deploy, hand-off) checks
the record: same digest, attempt not fenced (kernel/acceptance.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

ACCEPT_KINDS = ("findings", "command", "schema", "judge")
REJECT_ACTIONS = ("retry_narrower", "escalate", "drop", "degrade")


@dataclass(frozen=True)
class AcceptanceSpec:
    """How a role's output is accepted. Operator configuration, like the role.

    ``kind``      findings · command (tests, build, linter) · schema · judge
    ``eval_ref``  content hash of the eval (command, files it reads, runner
                  image). Pinned at spawn into ``ChildSpawnedEvent``, so the
                  eval that judged the work is the one declared before it ran.
    ``runner``    who runs it: ``parent`` (default) or a named sandbox.
    ``on_reject`` what a rejection does. Every action is tighten-only.
    ``command``   for ``kind="command"``: what the runner executes.
    """

    kind: str
    eval_ref: str
    runner: str = "parent"
    on_reject: str = "drop"
    command: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ACCEPT_KINDS:
            raise ValueError(f"acceptance kind must be one of {ACCEPT_KINDS}, got {self.kind!r}")
        if self.on_reject not in REJECT_ACTIONS:
            raise ValueError(
                f"on_reject must be one of {REJECT_ACTIONS}, got {self.on_reject!r}")
        if not self.eval_ref:
            raise ValueError("acceptance needs an eval_ref (content hash of the eval)")
        if self.kind == "command" and not self.command:
            raise ValueError("a command acceptance needs a command")


@dataclass(frozen=True)
class Observation:
    """What the parent's own run of the eval saw."""

    passed: bool
    output_digest: str
    summary: str = ""


@runtime_checkable
class Acceptor(Protocol):
    """Runs an eval on an artifact. Lives with the operator's runner (axor-wrap
    runs ``command`` evals in a clean checkout of the child's commit)."""

    async def evaluate(self, spec: AcceptanceSpec, artifact_digest: str,
                       output: str) -> Observation: ...


@dataclass(frozen=True)
class AcceptanceRecord:
    """The parent's verdict on one attempt's artifact."""

    eval_ref: str
    artifact_digest: str
    task_id: str
    attempt: int
    observed_output_digest: str
    accepted: bool
    claim_mismatch: bool = False
    summary: str = ""

    def to_payload(self) -> dict:
        return {
            "eval_ref": self.eval_ref,
            "artifact_digest": self.artifact_digest,
            "task_id": self.task_id,
            "attempt": self.attempt,
            "observed_output_digest": self.observed_output_digest,
            "claim_mismatch": self.claim_mismatch,
            "summary": self.summary,
        }


__all__ = ["AcceptanceSpec", "Observation", "Acceptor", "AcceptanceRecord",
           "ACCEPT_KINDS", "REJECT_ACTIONS"]
