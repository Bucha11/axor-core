"""A shell line is judged by the programs it runs, not the words its text holds."""
from __future__ import annotations

import pytest

from axor_core.policy.normalizer import _power_state, _shell_reads_secret


@pytest.mark.parametrize("cmd", [
    "sudo reboot", "shutdown -h now", "ssh host sudo reboot",
    'ssh -i key host "sudo systemctl reboot"', 'bash -c "halt"',
    "mkfs.ext4 /dev/sdb1", "dd if=/dev/zero of=/dev/sda", "rm -rf /", "init 0",
    "cd x && sudo poweroff", "bash <<'EOF'\nreboot\nEOF", "echo hi; telinit 6",
    "echo 'unbalanced && reboot",
])
def test_a_line_that_stops_the_machine_is_power_state(cmd: str) -> None:
    assert _power_state(cmd.lower())


@pytest.mark.parametrize("cmd", [
    "git commit -m 'a post-merge failure halts merging'",
    "python3 - <<'PY'\nif self.halted:\n    halt_merge_train()\nPY",
    "grep -n halt_merge_train x.py", "rm -rf ./build",
    "cat > f.py <<'EOF'\nshutdown()\nEOF", "echo 'init 0 done'",
])
def test_a_word_in_code_or_a_message_is_not(cmd: str) -> None:
    assert not _power_state(cmd.lower())


@pytest.mark.parametrize("cmd", [
    "cat .env", "python3 - <<'PY'\nopen('.env').read()\nPY", "echo $GITHUB_TOKEN",
])
def test_a_secret_read_by_the_line_or_its_code_is_seen(cmd: str) -> None:
    assert _shell_reads_secret(cmd)


def test_text_a_heredoc_writes_to_a_file_reads_no_secret() -> None:
    cmd = "cat > add.py <<'EOF'\np = 'handles credentials; AWS Secrets Manager'\nEOF"
    assert not _shell_reads_secret(cmd)
