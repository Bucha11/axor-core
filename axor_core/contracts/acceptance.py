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
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from axor_core.taint.causal_root import CausalRoot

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
    ``paths``     the files the eval reads (globs: ``tests/**``, ``conftest.py``,
                  ``pytest.ini``). The worker it judges may read and run them,
                  never change them (policy/protected_paths.py, plan E2).
    ``held_out``  a part of the eval kept only by the parent's runner — never in
                  a child's context or workspace (plan E5). Its description; the
                  content is pinned in ``eval_ref`` by whoever built the spec.
    ``author_root`` the root of the node that WROTE this eval (plan E4): its
                  context root at write time. None = operator configuration.
                  Whoever builds a spec from a node's output must set it.
    ``baseline_must_fail`` the task claims a behaviour change (plan E6): the
                  eval must reject the artifact as it was before the change,
                  or it does not test the change at all.
    ``min_strength`` the share of planted defects the eval must catch (plan
                  E6), 0..1. None = no minimum; the kill rate is still recorded
                  when the runner measures it.
    """

    kind: str
    eval_ref: str
    runner: str = "parent"
    on_reject: str = "drop"
    command: str = ""
    paths: tuple[str, ...] = ()
    held_out: str = ""
    author_root: "CausalRoot | None" = None
    baseline_must_fail: bool = False
    min_strength: float | None = None

    def __post_init__(self) -> None:
        if self.min_strength is not None and not 0.0 <= self.min_strength <= 1.0:
            raise ValueError(f"min_strength is a share 0..1, got {self.min_strength!r}")
        if self.kind not in ACCEPT_KINDS:
            raise ValueError(f"acceptance kind must be one of {ACCEPT_KINDS}, got {self.kind!r}")
        if self.on_reject not in REJECT_ACTIONS:
            raise ValueError(
                f"on_reject must be one of {REJECT_ACTIONS}, got {self.on_reject!r}")
        if not self.eval_ref:
            raise ValueError("acceptance needs an eval_ref (content hash of the eval)")
        if self.kind == "command" and not self.command:
            raise ValueError("a command acceptance needs a command")
        from axor_core.policy.protected_paths import normalize_patterns

        object.__setattr__(self, "paths", normalize_patterns(self.paths))


@dataclass(frozen=True)
class Observation:
    """What the parent's own run of the eval saw."""

    passed: bool
    output_digest: str
    summary: str = ""
    # the held-out part's result; None = the spec has none, or it was not run
    held_out_passed: bool | None = None
    # the runner found the eval's own files changed in the artifact (plan E1)
    tampered: bool = False
    # plan E6: the eval's verdict on the pre-change artifact (None = not run)
    baseline_passed: bool | None = None
    # plan E6: share of planted defects the eval caught (None = not measured)
    eval_strength: float | None = None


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
    # visible part passed, held-out part failed: the work fits the tests, not the task
    overfit_suspected: bool = False
    eval_tampered: bool = False
    # provenance of the eval itself at the parent (plan E4): an eval written
    # under an untrusted root accepts nothing a trusted gate will act on alone
    eval_tainted: bool = False
    eval_sources: tuple[str, ...] = ()
    # plan E6: how much the eval can tell. None = not measured.
    baseline_failed: bool | None = None
    eval_strength: float | None = None
    weak_eval: bool = False

    def to_payload(self) -> dict:
        return {
            "baseline_failed": self.baseline_failed,
            "eval_strength": self.eval_strength,
            "weak_eval": self.weak_eval,
            "overfit_suspected": self.overfit_suspected,
            "eval_tampered": self.eval_tampered,
            "eval_tainted": self.eval_tainted,
            "eval_sources": list(self.eval_sources),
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
