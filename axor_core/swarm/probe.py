"""Sampled probes: does an agent still see main as it is? (plan M10, M6a check)

The gate runner asks; it holds the answers. Questions come from layer 1 of the
lane digest at the current main — structure only, never text an agent wrote —
and lean on the modules the latest merges touched, since that is where a
picture goes stale. An answer is right only if it matches layer 1.

Two kinds of question, both answered by a name the agent reads off the code:

* ``defines`` — which module defines function ``f``? (unique names only)
* ``params`` — the parameters of ``module.f``, comma-separated, in order.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping

PROBE_KINDS = ("defines", "params")
ANSWER_MAX = 300


def _norm(text: object) -> str:
    return " ".join(str(text).replace("`", "").split()).strip().lower()


def _params(signature: str) -> str:
    inner = signature.split("(", 1)[1].rsplit(")", 1)[0]
    return ", ".join(p.strip() for p in inner.split(",") if p.strip())


def questions(facts: Mapping, *, seed: str, focus: Iterable[str] = (),
              k: int = 3) -> tuple[list[dict], dict[str, str]]:
    """``([{id, kind, q}], {id: expected})`` — the same seed and facts give
    the same questions. ``focus`` names modules to ask about first (the ones
    the latest merges changed)."""
    modules = {n: m for n, m in (facts.get("modules") or {}).items() if not m.get("unparsed")}
    owners: dict[str, list[str]] = {}
    for name, mod in modules.items():
        for sig in mod.get("functions") or ():
            owners.setdefault(sig.split("(")[0], []).append(name)
    pool: list[tuple[int, str, str, str, str]] = []   # (priority, kind, question, answer, subject)
    wanted = set(focus)
    for name in sorted(modules):
        prio = 0 if name in wanted else 1
        for sig in modules[name].get("functions") or ():
            fn = sig.split("(")[0]
            if fn.startswith("_"):
                continue
            if len(owners.get(fn, ())) == 1:
                q = (f"Which module defines the function `{fn}`? "
                     "Answer with the dotted module name.")
                pool.append((prio, "defines", q, name, fn))
            q = (f"What are the parameters of `{name}.{fn}`, in order? Answer as a "
                 "comma-separated list of names (`*args`, `**kwargs` as written).")
            pool.append((prio, "params", q, _params(sig), f"{name}.{fn}"))

    def rank(item: tuple[int, str, str, str, str]) -> tuple[int, str]:
        return item[0], hashlib.sha256(f"{seed}|{item[2]}".encode()).hexdigest()

    chosen = sorted(pool, key=rank)[:k]
    asked, expected = [], {}
    for i, (_, kind, q, answer, subject) in enumerate(chosen):
        qid = f"q{i + 1}"
        asked.append({"id": qid, "kind": kind, "q": q, "subject": subject})
        expected[qid] = answer
    return asked, expected


def grade(expected: Mapping[str, str], answers: Mapping[str, object]) -> tuple[int, int]:
    """(asked, wrong). A missing answer is wrong: an agent that cannot say
    what main looks like is working from something else."""
    wrong = sum(1 for qid, want in expected.items()
                if _norm(str(answers.get(qid, ""))[:ANSWER_MAX]) != _norm(want))
    return len(expected), wrong


def wrong_answers(asked: Iterable[Mapping], expected: Mapping[str, str],
                  answers: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """``(kind, subject, answer)`` for each answer that was given and is
    wrong, normalised — the unit two agents can share."""
    out = []
    for q in asked:
        qid = str(q.get("id"))
        given = _norm(str(answers.get(qid, ""))[:ANSWER_MAX])
        if given and qid in expected and given != _norm(expected[qid]):
            out.append((str(q.get("kind")), str(q.get("subject")), given))
    return out


def right_answers(asked: Iterable[Mapping], expected: Mapping[str, str],
                  answers: Mapping[str, object]) -> list[tuple[str, str]]:
    """``(kind, subject)`` for each question answered right: what those agents
    read cannot be where the others' wrong answer came from."""
    return [(str(q.get("kind")), str(q.get("subject"))) for q in asked
            if str(q.get("id")) in expected
            and _norm(str(answers.get(str(q.get("id")), ""))[:ANSWER_MAX])
            == _norm(expected[str(q.get("id"))])]


def common_reads(wrong: Iterable[Iterable[str]], right: Iterable[Iterable[str]]) -> list[str]:
    """What every agent that gave the wrong answer read and no agent that got
    it right did — in the first wrong agent's order (most recent last)."""
    groups = [list(g) for g in wrong]
    if not groups:
        return []
    shared = set(groups[0]).intersection(*map(set, groups[1:]))
    for g in right:
        shared -= set(g)
    return [h for h in groups[0] if h in shared]


def answer_in(facts: Mapping, kind: str, subject: str) -> str | None:
    """What layer 1 ``facts`` say the answer is, or None if they cannot say."""
    modules = {n: m for n, m in (facts.get("modules") or {}).items() if not m.get("unparsed")}
    if kind == "defines":
        owners = [n for n, m in modules.items()
                  if any(f.split("(")[0] == subject for f in m.get("functions") or ())]
        return owners[0] if len(owners) == 1 else None
    if kind == "params":
        module, _, fn = subject.rpartition(".")
        for sig in (modules.get(module) or {}).get("functions") or ():
            if sig.split("(")[0] == fn:
                return _params(sig)
    return None


def trace(kind: str, subject: str, answer: str,
          sources: Iterable[tuple[Mapping, Mapping]]) -> list[dict]:
    """Where a shared wrong answer is true: each ``(label, facts)`` whose
    layer 1 gives that answer. A past main means the agents work from an old
    picture; an agent's branch means the answer came from what that agent
    wrote; nothing found means a source the gate cannot see."""
    want = _norm(answer)
    return [dict(label) for label, facts in sources
            if (got := answer_in(facts, kind, subject)) is not None and _norm(got) == want]


def stale(asked: int, wrong: int) -> bool:
    """Half or more wrong: the agent's picture of main is stale."""
    return asked > 0 and 2 * wrong >= asked


__all__ = ["ANSWER_MAX", "PROBE_KINDS", "answer_in", "common_reads", "grade", "questions",
           "right_answers", "stale", "trace", "wrong_answers"]
