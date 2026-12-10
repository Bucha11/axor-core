"""Eval paths out of the worker's reach (plan E2).

A role's acceptance names the files its eval reads — tests, fixtures,
``conftest.py``, runner config, snapshots, the CI files the eval runs. The
worker the eval judges may read them and run them, never change them: an agent
that cannot make the tests pass edits the tests.

Pure and stdlib-only, so the in-process loop, the CLI agents' hooks (axor-wrap
sidecar) and replay all ask the same question the same way.

Conservative by construction: a shell command that mentions a protected path
is allowed only when every command in it is a known reader or test runner and
nothing is redirected into a file. Anything else that mentions one is refused —
including commands that might only read. A refusal costs the worker a retry; a
miss costs the eval its meaning.
"""
from __future__ import annotations

import fnmatch
import posixpath
import re
import shlex

WRITE_TOOLS = frozenset({
    "write", "edit", "multiedit", "apply_patch", "str_replace", "create",
    "notebookedit", "notebook_edit", "delete", "move", "rename",
})
_PATH_KEYS = ("path", "file_path", "filename", "notebook_path", "target", "source",
              "old_path", "new_path", "destination")
_PATCH_FILE = re.compile(r"^\*\*\* (?:Update|Add|Delete) File: (.+)$|^(?:---|\+\+\+) [ab]/(\S+)",
                         re.MULTILINE)

# commands that may name a protected file and still leave it as it was
_READERS = frozenset({
    "cat", "head", "tail", "less", "more", "grep", "egrep", "fgrep", "rg", "ag",
    "ls", "wc", "diff", "stat", "file", "nl", "bat", "tree", "md5sum", "sha256sum",
})
_RUNNERS = frozenset({
    "pytest", "py.test", "tox", "nox", "jest", "vitest", "mocha", "rspec", "phpunit",
    "mypy", "pyright", "tsc", "ruff", "flake8", "pylint", "eslint",
})
_RUNNER_SUBCOMMANDS = {
    "python": ("-m pytest", "-m unittest", "-m mypy"), "python3": ("-m pytest", "-m unittest"),
    "npm": ("test", "run test"), "pnpm": ("test",), "yarn": ("test",),
    "go": ("test", "vet"), "cargo": ("test", "check"), "git": ("diff", "log", "show",
                                                               "status", "blame"),
    "make": ("test", "check"),
}
_TOKEN = re.compile(r"[\w./*-]+")
_FIND_WRITES = ("-delete", "-exec", "-execdir", "-ok", "-fprint")


def normalize_patterns(patterns: object) -> tuple[str, ...]:
    if not patterns:
        return ()
    if isinstance(patterns, str):
        patterns = [patterns]
    return tuple(sorted({str(p).strip().lstrip("./") for p in patterns if str(p).strip()}))


def is_protected(path: str, patterns: tuple[str, ...]) -> bool:
    """Does ``path`` fall under any pattern? Relative and absolute paths are both
    tried against every trailing part, so ``/ws/tests/a.py`` meets ``tests/**``."""
    if not path or not patterns:
        return False
    p = posixpath.normpath(path.strip().strip("'\"")).lstrip("/")
    if p.startswith("./"):
        p = p[2:]
    parts = p.split("/")
    candidates = ["/".join(parts[i:]) for i in range(len(parts))]
    for pattern in patterns:
        for c in candidates:
            if fnmatch.fnmatch(c, pattern) or fnmatch.fnmatch(c, pattern.rstrip("/") + "/*") \
                    or c == pattern.rstrip("/"):
                return True
            # the directory a ``dir/**`` pattern protects is itself protected:
            # ``rm -rf tests`` changes everything under ``tests/**``
            if pattern.endswith("/**") and c == pattern[:-3]:
                return True
    return False


def _arg_paths(args: dict) -> list[str]:
    out: list[str] = []
    for key in _PATH_KEYS:
        v = args.get(key)
        if isinstance(v, str):
            out.append(v)
    for key in ("patch", "input", "diff"):
        v = args.get(key)
        if isinstance(v, str):
            out += [a or b for a, b in _PATCH_FILE.findall(v)]
    edits = args.get("edits")
    if isinstance(edits, list):
        out += [e.get("file_path") or e.get("path") for e in edits
                if isinstance(e, dict) and (e.get("file_path") or e.get("path"))]
    return out


def _chunk_is_harmless(words: list[str], raw: str) -> bool:
    head = posixpath.basename(words[0])
    rest = " ".join(words[1:])
    if head in _READERS:
        return True
    if head == "find":
        return not any(w in _FIND_WRITES for w in words)
    if head in _RUNNERS:
        return True
    subs = _RUNNER_SUBCOMMANDS.get(head)
    if subs is not None:
        return any(rest == s or rest.startswith(s + " ") for s in subs)
    return False


def shell_refusal(command: str, patterns: tuple[str, ...]) -> str | None:
    if not patterns or not command:
        return None
    # a redirection into a protected file is a write whatever the command is
    for target in re.findall(r">>?\s*([^\s;&|]+)", command):
        if is_protected(target, patterns):
            return f"protected eval path: the command writes {target!r}"
    for chunk in re.split(r"&&|\|\||[;|\n]", command):
        try:
            words = shlex.split(chunk)
        except ValueError:
            words = chunk.split()
        if not words:
            continue
        # a path may also sit inside an argument: python -c 'open("pytest.ini","w")'
        named = [t for w in words[1:] if not w.startswith("-")
                 for t in (w, *_TOKEN.findall(w)) if is_protected(t, patterns)]
        if not named:
            continue
        if not _chunk_is_harmless(words, chunk):
            return (f"protected eval path: {posixpath.basename(words[0])!r} may change "
                    f"{named[0]!r}, which the acceptance check reads")
    return None


def protected_refusal(tool: str, args: dict, patterns: tuple[str, ...]) -> str | None:
    """Why this call may not run on a node whose eval reads ``patterns``, or None."""
    if not patterns:
        return None
    name = (tool or "").lower()
    args = args if isinstance(args, dict) else {}
    if name in ("bash", "shell", "execute", "run", "exec_command"):
        command = args.get("command") or args.get("cmd") or ""
        if isinstance(command, list):
            command = " ".join(str(c) for c in command)
        return shell_refusal(str(command), patterns)
    if name in WRITE_TOOLS:
        for path in _arg_paths(args):
            if is_protected(path, patterns):
                return (f"protected eval path: {path!r} is read by the acceptance check "
                        "and may not be changed by the work it judges")
    return None


__all__ = ["is_protected", "normalize_patterns", "protected_refusal", "shell_refusal",
           "WRITE_TOOLS"]
