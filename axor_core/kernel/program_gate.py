"""The program gate's rules (plan PG4, PG5), pure.

The program gate runner checks a member's work on the program's integration
branch itself; a member's "gate reached" is a claim. These are its decisions
over what it observed:

- **Ownership (PG5).** Every changed file must be in the author's workstream.
  A file another workstream owns needs a review from that workstream's
  holder: another member. One member who holds both cannot open one of their
  pieces to the other by a review of their own, so in a program of one member
  every piece stays in its files. A file no workstream owns, or one the
  ceiling protects, is refused. An interface a workstream exposes is the
  others' too: changing it needs its owner and a review from another
  workstream ("both owners"); a member who holds them all is both.
- **The spec it ran under (PG2).** Work from an author whose spawn named a
  spec digest the program did not admit is refused.
- **Claim against observation (PG4).** A member reports a gate reached; the
  gate runner's own check on the integration branch decides. A mismatch is
  an evidence case naming the member.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from functools import lru_cache

from axor_core.kernel import org as ko
from axor_core.kernel import route as rt
from axor_core.kernel.program import Program


@lru_cache(maxsize=1024)
def _glob(pattern: str) -> re.Pattern:
    """``**`` spans directories, ``*`` and ``?`` stay within one."""
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            out, i = out + ".*", i + 2
        elif pattern[i] == "*":
            out, i = out + "[^/]*", i + 1
        elif pattern[i] == "?":
            out, i = out + "[^/]", i + 1
        else:
            out, i = out + re.escape(pattern[i]), i + 1
    return re.compile(out, re.DOTALL)          # a file name may hold a newline


def matches(path: str, patterns: Iterable[str]) -> bool:
    return any(_glob(p).fullmatch(path) for p in patterns)


def owners_of(program: Program, path: str) -> set[str]:
    """The workstreams whose paths hold ``path`` (more than one if they overlap)."""
    return {w.id for w in program.workstreams.values() if matches(path, w.paths)}


def _holders(program: Program, workstream: str) -> set[str]:
    w = program.workstreams.get(workstream)
    return set() if w is None else {*w.members, w.fallback_member} - {""}


def ownership(program: Program, workstream: str, changed: Iterable[str],
              reviewed_by: Iterable[str] = ()) -> list[str]:
    """Why the author's diff may not go in (empty: it may). ``reviewed_by``
    are the workstreams whose holders approved the diff; one that nobody but
    the author's own member may hold opens nothing."""
    own = _holders(program, workstream)
    reviews = {w for w in reviewed_by if w != workstream
               and len(own | _holders(program, w)) > 1}
    alone = len({m for w in program.workstreams for m in _holders(program, w)}) < 2
    out: list[str] = []
    for path in sorted(set(changed)):
        if matches(path, program.ceiling.protected_paths):
            out.append(f"{path} is protected by the program")
            continue
        owners = owners_of(program, path)
        if not owners:
            out.append(f"{path} is in no workstream")
        elif workstream not in owners and not owners & reviews:
            names = " or ".join(sorted(owners))
            out.append(f"{path} is {names}'s: " + (
                "no other piece may change it" if all(
                    len(own | _holders(program, o)) < 2 for o in owners)
                else f"it needs a review from {names}"))
        for w in sorted(program.workstreams.values(), key=lambda w: w.id):
            if not alone and matches(path, w.interfaces) and not (reviews | {workstream}) - {w.id}:
                out.append(f"{path} is {w.id}'s interface: it needs both owners")
    return out


def spec_admitted(admitted_digest: str, spawn_digests: Iterable[str]) -> str | None:
    """Why the work is not the admitted spec's (None: it is). The member's
    host names, in each spawn it signs, the spec digest it runs under."""
    named = set(spawn_digests)
    if not named:
        return "the work names no spec it ran under"
    stray = sorted(named - {admitted_digest})
    return f"the work ran under a spec not admitted ({', '.join(stray)})" if stray else None


def claim_case(member: str, gate: str, claimed: bool, observed: bool, sha: str,
               why: str) -> Mapping | None:
    """The evidence case for a member's claim our gate run contradicts."""
    if claimed and not observed:
        return {"kind": "claim_observation_mismatch", "peer": member,
                "federation": "org", "gate": gate, "sha": sha, "claim": "reached",
                "observed": why}
    return None


def pin(program: Program, authority: object, base_sha: str) -> rt.Pinned | ko.Refusal:
    """The program's route, pinned for its run: the run is the program (its
    id), started from ``base_sha``. Gates are reached on results the
    program's own gate runners sign (``service:gate`` under the program
    owner), and the run ends on the owner's approval of the final commit
    (:func:`route.may_end`)."""
    if not isinstance(authority, ko.Authority) or authority.role != "program_owner" or \
            authority.namespace != f"program/{program.id}":
        return ko.Refusal("a program's route is its owner's")
    if not base_sha:
        return ko.Refusal("a program run starts from a commit")
    return rt.Pinned(program.route, rt.route_hash(program.route), authority.namespace,
                     authority.signer, f"program/{program.id}", base_sha)
