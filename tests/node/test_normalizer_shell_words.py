"""A shell line is judged by the programs it runs, not the words its text holds."""
from __future__ import annotations

import pytest

from axor_core.contracts.intent import Intent, IntentKind
from axor_core.policy.normalizer import (
    IntentNormalizer, NormalizedIntent, _power_state, _shell_reads_secret,
)
from axor_core.policy.provenance import output_root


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
    "cat <<EOF\n$GITHUB_TOKEN\nEOF", "tee -a log <<EOF\n$GITHUB_TOKEN\nEOF",
    "cat .env", "python3 - <<'PY'\nopen('.env').read()\nPY", "echo $GITHUB_TOKEN",
])
def test_a_secret_read_by_the_line_or_its_code_is_seen(cmd: str) -> None:
    assert _shell_reads_secret(cmd)


def test_text_a_heredoc_writes_to_a_file_reads_no_secret() -> None:
    cmd = "cat > add.py <<'EOF'\np = 'handles credentials; AWS Secrets Manager'\nEOF"
    assert not _shell_reads_secret(cmd)


def _bash(cmd: str) -> NormalizedIntent:
    intent = Intent(kind=IntentKind.TOOL_CALL, node_id="n",
                    payload={"tool": "bash", "args": {"command": cmd}})
    return IntentNormalizer().normalize(intent)


@pytest.mark.parametrize("cmd", [
    "cat > favicon.svg <<EOF\n<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>\nEOF",
    "cd site && tee page.css <<'EOF'\n@import url('https://fonts.example.com/a');\nEOF",
    'git add a && git commit -q -m "fix x\n\nSee: https://example.com/s/1"',
    "git commit -q -F - <<'EOF'\nfix x\n\nSee: https://example.com/s/1\nEOF",
    "git tag -a v1 -m 'notes: https://example.com/r'",
    # an edit script's old and new text: a help string naming an address
    "python3 - <<'EOF'\ns = open('cli.py').read()\n"
    "s = s.replace('''old''', '''p.add_argument('--url', help='the gateway, http://host:port')''')\nEOF",
])
def test_a_url_in_text_a_heredoc_writes_to_a_file_is_no_fetch(cmd: str) -> None:
    n = _bash(cmd)
    assert n.operation != "network_request"
    assert n.target_kind != "external_url"
    assert output_root("bash", n, untrusted_sources=frozenset(),
                       sensitive_sources=frozenset()) is None


@pytest.mark.parametrize("cmd", [
    "bash <<'EOF'\ncurl -s https://example.com/x\nEOF",
    "cat <<'EOF' | sh\ncurl -s https://example.com/x\nEOF",
    "cat > f.txt <<EOF\nhi\nEOF\ncurl -s https://example.com/x",
    'git commit -m "$(curl -s https://example.com/x)"',
    'git commit -m "x" && curl -s https://example.com/x',
    # a script's own code, not its quoted text
    "python3 - <<'EOF'\nimport urllib.request\nurllib.request.urlopen('https://example.com/x')\nEOF",
])
def test_a_fetch_the_line_or_its_shell_runs_is_still_one(cmd: str) -> None:
    n = _bash(cmd)
    assert n.operation == "network_request"
    assert n.target_kind == "external_url"
