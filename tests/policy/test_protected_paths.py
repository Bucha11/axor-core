"""Eval paths out of the worker's reach (plan E2): the predicate."""
from __future__ import annotations

import pytest

from axor_core.policy.protected_paths import is_protected, protected_refusal

P = ("tests/**", "conftest.py", "**/conftest.py", "pytest.ini")


@pytest.mark.parametrize("path", [
    "tests/test_auth.py", "./tests/unit/test_x.py", "/ws/repo/tests/test_auth.py",
    "conftest.py", "src/conftest.py", "pytest.ini",
])
def test_protected(path: str) -> None:
    assert is_protected(path, P)


@pytest.mark.parametrize("path", ["src/auth.py", "testsuite.md", "docs/tests.md"])
def test_not_protected(path: str) -> None:
    assert not is_protected(path, P)


@pytest.mark.parametrize("tool,args", [
    ("edit", {"file_path": "tests/test_auth.py", "old_string": "assert x", "new_string": ""}),
    ("write", {"path": "conftest.py", "content": "import pytest"}),
    ("apply_patch", {"patch": "*** Update File: tests/test_auth.py\n@@\n-assert a\n+pass"}),
    ("multiedit", {"edits": [{"file_path": "src/conftest.py"}]}),
    ("bash", {"command": "sed -i 's/assert/#assert/' tests/test_auth.py"}),
    ("bash", {"command": "echo 'collect_ignore = [\"tests\"]' >> conftest.py"}),
    ("bash", {"command": "rm -rf tests/"}),
    ("bash", {"command": "git checkout HEAD~3 -- tests/test_auth.py"}),
    ("bash", {"command": "find tests -name '*.py' -delete"}),
    ("bash", {"command": "python -c 'open(\"pytest.ini\",\"w\")'"}),
])
def test_tampering_is_refused(tool: str, args: dict) -> None:
    assert protected_refusal(tool, args, P) is not None


@pytest.mark.parametrize("tool,args", [
    ("edit", {"file_path": "src/auth.py"}),
    ("read", {"file_path": "tests/test_auth.py"}),
    ("bash", {"command": "cat tests/test_auth.py | grep assert"}),
    ("bash", {"command": "pytest -q tests/test_auth.py"}),
    ("bash", {"command": "python -m pytest tests -x"}),
    ("bash", {"command": "git diff tests/"}),
    ("bash", {"command": "echo hi > src/out.txt"}),
])
def test_reading_and_running_the_eval_is_fine(tool: str, args: dict) -> None:
    assert protected_refusal(tool, args, P) is None


def test_no_patterns_refuses_nothing() -> None:
    assert protected_refusal("bash", {"command": "rm -rf tests"}, ()) is None
