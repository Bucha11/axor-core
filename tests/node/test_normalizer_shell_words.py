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



@pytest.mark.parametrize("cmd", [
    'curl -s -o /dev/null -w "%{http_code}\\n" --max-time 10 https://example.com/',
    'date -u +%T; curl -sS -o /dev/null -w "before: %{http_code} %{time_total}s" https://example.com/x',
    'for u in a b; do curl -so /dev/null --write-out="$u %{http_code}" "https://$u.example.com/"; done',
    "curl -sI -o /dev/null https://example.com/",
])
def test_a_status_check_brings_none_of_the_remotes_text(cmd: str) -> None:
    n = _bash(cmd)
    # where it went still counts: only what came back is no web text
    assert n.brings_content is False and n.destination_kind == "external_domain"
    assert output_root("bash", n, untrusted_sources=frozenset(),
                       sensitive_sources=frozenset()) is None


@pytest.mark.parametrize("cmd", [
    "curl -s https://example.com/",                                    # the body
    'curl -s -o /dev/null -w "%{redirect_url}" https://example.com/',  # the remote's words
    "curl -s -o /dev/null -D - https://example.com/",                  # its headers
    'curl -s -o /dev/null -w "%{http_code}" https://a.example/; curl -s https://b.example/',
    "curl -s -o out.html https://example.com/ && cat out.html",
])
def test_anything_more_than_a_status_still_reads_the_web(cmd: str) -> None:
    n = _bash(cmd)
    assert n.brings_content is True
    assert output_root("bash", n, untrusted_sources=frozenset(),
                       sensitive_sources=frozenset()) is not None


@pytest.mark.parametrize("cmd", [
    "git fetch -q; git log --oneline --all | head",
    "cd app && git -C ../core fetch -q origin && git status -sb",
    'git add -A && git commit -qm "Tidy up\n\nSee: https://example.com/s/1" && git push',
    "git commit -am 'see https://example.com/s/1'",
    "T=$'\\n\\nSee: https://example.com/s/1'\ngit commit -qm \"One$T\"\ngit commit -qm \"Two${T}\"",
])
def test_git_s_own_fetch_and_a_commit_message_read_no_web(cmd: str) -> None:
    n = _bash(cmd)
    assert n.operation != "network_request" and n.target_kind != "external_url"
    assert output_root("bash", n, untrusted_sources=frozenset(),
                       sensitive_sources=frozenset()) is None


@pytest.mark.parametrize("cmd", [
    "git fetch https://example.com/x.git main",
    "git fetch -q; curl -s https://example.com/",
    "git status; fetch https://example.com/",
    'git commit -qm "$(curl -s https://example.com/)"',
    # a variable in a message that is used elsewhere too, or runs something
    "T='https://example.com/s/1'; git commit -qm \"One $T\"; python3 get.py $T",
    "T='https://example.com/s/1'; git commit -qm \"One $T\"; U=\"$T\"; python3 get.py $U",
    "T='https://example.com/s/1'; git commit -qm \"One $T\"; python3 - <<'E'\nget('T')\nE",
    'T="$(get https://example.com/s/1)"; git commit -qm "One $T"',
    "U='https://example.com/s/1'; python3 get.py $U; git commit -qm 'One'",
])
def test_a_fetch_beside_git_s_own_still_reads_the_web(cmd: str) -> None:
    assert output_root("bash", _bash(cmd), untrusted_sources=frozenset(),
                       sensitive_sources=frozenset()) is not None
