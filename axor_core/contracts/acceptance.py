"""Acceptance — the parent's own check of a child's result (plan G2).

A child saying "all tests pass" is a claim. A role may declare how its result
is accepted, and the parent runs that check itself, on the artifact, after the
child has returned:

``kind``      ``findings`` — every finding verified against the files the child
              actually read, and at least one; ``schema`` — the answer is a JSON
              object with the ``required`` keys; ``command`` / ``judge`` — an
              ``evaluate(artifact, subject)`` callable the host supplies (a test
              run on a clean checkout, a judge model). Core never runs a command
              itself. ``subject`` says which child and attempt this is, so the
              host looks up what the child produced (its commit) itself instead
              of trusting what the child's text says it produced.
``eval_ref``  a content hash of what the check is (command, files it reads,
              runner image), pinned into the spawn event, so a check cannot be
              swapped after the child was given its task. Required for
              ``command`` and ``judge``; derived from the spec otherwise.
``runner``    ``parent`` (default) or the name of a sandbox the host runs it in.
``on_reject`` what a rejection does, and nothing wider:
              ``retry_narrower`` — the task settles as failed and may be retried
              (how much narrower is the parent's call; core does not measure it);
              ``escalate`` — the task is held: no new attempt until the host
              releases it (``AssignmentBook.release``); ``drop`` — the result is
              discarded and the task is closed; ``degrade`` — discarded, and the
              parent's degradation engine rises to CAUTIOUS (that engine is shared
              by the whole session unless ``per_node_degradation`` is on).
``paths``     what the check reads (tests, conftest, fixtures): the child may
              not write them (plan E2) — added to its policy's
              ``denied_write_paths``.
``timeout_s`` how long a host check may run before it counts as a rejection.
              A synchronous check runs in a thread, which cannot be cancelled:
              the host bounds or kills the command it starts itself.

Acceptance never changes a value's labels: an accepted value read from the web
is still a value read from the web.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Union

KINDS = ("findings", "command", "schema", "judge")
ON_REJECT = ("retry_narrower", "escalate", "drop", "degrade")


@dataclass(frozen=True)
class Verdict:
    """What an evaluator saw: ``observed`` is its own output (a test log, a
    judge's answer) — digested into the trace, never shown as the artifact."""

    accepted: bool
    reason: str = ""
    observed: str = ""
    # what the check actually judged, when it is not the answer text: e.g.
    # "git:<sha>" for a commit checked out by the host. Acceptance binds to it.
    subject_digest: str = ""


@dataclass(frozen=True)
class Subject:
    """Which result is being judged: the child, and the attempt it was."""

    child_id: str
    task_id: str
    attempt: int


Evaluator = Callable[[str, Subject], Union[Verdict, Awaitable[Verdict]]]


@dataclass(frozen=True, eq=False)
class AcceptanceSpec:
    kind: str
    on_reject: str = "retry_narrower"
    eval_ref: str = ""
    runner: str = "parent"
    required: tuple[str, ...] = ()
    evaluate: Evaluator | None = field(default=None, repr=False)
    timeout_s: float = 600.0
    paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"acceptance kind must be one of {KINDS}, got {self.kind!r}")
        if self.on_reject not in ON_REJECT:
            raise ValueError(
                f"acceptance on_reject must be one of {ON_REJECT}, got {self.on_reject!r}")
        if self.kind in ("command", "judge") and self.evaluate is None:
            raise ValueError(f"a {self.kind!r} acceptance needs an evaluate callable")
        if self.kind in ("command", "judge") and not self.eval_ref:
            # a callable cannot be hashed: the host pins what it runs
            raise ValueError(f"a {self.kind!r} acceptance needs its eval_ref "
                             "(a hash of the command or judge, the files it reads, "
                             "and the runner)")
        if self.kind == "schema" and not self.required:
            raise ValueError("a 'schema' acceptance needs its required keys")

    @property
    def ref(self) -> str:
        if self.eval_ref:
            return self.eval_ref
        body = json.dumps([self.kind, self.runner, list(self.required), list(self.paths)])
        return "sha256:" + hashlib.sha256(body.encode()).hexdigest()
