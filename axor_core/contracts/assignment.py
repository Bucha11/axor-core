"""Assignment — which try of which task a child is (spec v2 Ch.4 §4a).

A task is delegated work with a stable ``task_id``; each try at it is an
``attempt`` (1, 2, …). ``epoch`` is the parent's counter for that task, raised
on every fence, so a result or a message from an attempt the parent gave up on
can be told apart from the current one. A single node has none of these.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Assignment:
    task_id: str
    attempt: int
    epoch: int
    # the node that assigned the task: task ids are its names, not global ones
    parent_id: str = ""

    def as_dict(self) -> dict:
        return {"task_id": self.task_id, "attempt": self.attempt, "epoch": self.epoch,
                "parent_id": self.parent_id}

    @classmethod
    def from_dict(cls, d: Mapping) -> Assignment:
        return cls(task_id=str(d["task_id"]), attempt=int(d["attempt"]),
                   epoch=int(d["epoch"]), parent_id=str(d.get("parent_id", "")))
