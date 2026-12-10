"""The continuous route's merge queue (plan M7, M8).

The gate runner is the only holder of push rights to main. It merges one PR at
a time, each gated on the commit it would actually produce — the PR rebased
onto *current* main, fetched by sha — so two PRs that pass alone but break
together never both land: the second is gated after the first merged, on the
combined code. A failure after a merge halts the queue and proposes a revert;
resuming is an operator's act.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from axor_core.kernel.swarm import DECK_PREFIXES, gate_refusal

# (pr, base_sha) -> the gate runner's result on the post-rebase commit
GateFn = Callable[[str, str], Mapping]
# (pr, base_sha) -> new main sha
MergeFn = Callable[[str, str], str]
# (main_sha) -> whether main is healthy after a merge
CheckFn = Callable[[str], bool]


@dataclass
class MergeQueue:
    main_sha: str
    gate: GateFn
    merge: MergeFn
    post_merge_ok: CheckFn
    deck_prefixes: Sequence[str] = DECK_PREFIXES
    halted: bool = False
    merged: list[str] = field(default_factory=list)
    refused: dict[str, str] = field(default_factory=dict)
    proposals: list[dict] = field(default_factory=list)

    def process(self, prs: Sequence[str]) -> None:
        for pr in prs:
            if self.halted:
                return
            result = self.gate(pr, self.main_sha)
            refusal = gate_refusal(result, main_sha=self.main_sha,
                                   deck_prefixes=self.deck_prefixes)
            if refusal is not None:
                self.refused[pr] = refusal
                continue
            before = self.main_sha
            self.main_sha = self.merge(pr, before)
            self.merged.append(pr)
            if not self.post_merge_ok(self.main_sha):
                self.halted = True
                self.proposals.append({"kind": "revert", "pr": pr, "sha": self.main_sha,
                                       "restores": before})


__all__ = ["MergeQueue"]
