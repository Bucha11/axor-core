"""Path patterns: what two have in common, and what stays within others."""
from __future__ import annotations

import pytest

from axor_core.kernel.paths import inside, meet
from axor_core.kernel.program_gate import matches


def test_two_pieces_never_name_one_file() -> None:
    for p, q, one in (
            ("src/**", "src/a.py", True), ("src/*.py", "src/a/b.py", False), ("src/**/*.py", "src/a.py", True),
            ("**/test_*.py", "tests/a/test_b.py", True), ("**/test_*.py", "tests/a/b.py", False), ("*", "a/b", False),
            ("a?.py", "ab.py", True), ("a?.py", "a/.py", False), ("**", "x", True), ("a/**", "b/**", False),
            ("**/a/*.ts", "web/**/index.ts", True), ("**/b", "ab", False), ("a/**/b", "a/xb", False), ("a**", "a/b/c", True),
            ("*.py", "*.ts", False), ("*a", "b*", True), ("a/*/c", "a/b/*", True), ("**/", "a/", True)):
        assert meet(p, q) is one is meet(q, p), (p, q)
    # they meet nowhere the gate would not say so too
    names = ["a", "b", "ab", "a/b", "a/b/c", "a/bb", "b/a", "a/x/b", "x/a/b", "abc"]
    globs = ["a", "*", "**", "a/*", "a/**", "**/b", "a/**/b", "?b", "*b", "**/a/*", "a*", "a/b*"]
    for p in globs:
        for q in globs:
            assert meet(p, q) or not any(matches(n, [p]) and matches(n, [q]) for n in names), (p, q)


@pytest.mark.parametrize(("path", "within", "yes"), [
    ("src/a.py", ["src/**"], True), ("src/**", ["src/a.py"], False), ("src/**", ["src/*"], False), ("**/*.py", ["src/**"], False),
    ("src/x*", ["src/x", "src/x?*"], True), ("a/b/*", ["a/*/*"], True), ("src/**", ["src/a/**", "src/b/**"], False),
    ("tests/**", ["src/**", "tests/**"], True), ("src/a?c", ["src/abc"], False)])
def test_whether_a_pattern_stays_within_others(path: str, within: list[str], yes: bool) -> None:
    assert inside(path, within) is yes
