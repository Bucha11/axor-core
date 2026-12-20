from __future__ import annotations

from pathlib import Path
import re
import shlex
from urllib.parse import urlparse

from axor_core.contracts.anomaly import NormalizedIntent
from axor_core.contracts.intent import Intent
# Single source of truth for host/path security primitives.
from axor_core.security.net import classify_host
from axor_core.security.paths import lexical_normalize as _lexical_normalize

# Tools that perform file writes / mutations
_WRITE_TOOLS = frozenset({"write", "edit", "create", "str_replace_editor", "str_replace_based_edit_tool"})
# Tools that execute shell commands
_BASH_TOOLS = frozenset({"bash", "run_bash", "execute", "shell", "cmd"})
# Power-state / irreversible-infrastructure command markers (e.g. a destructive
# action like a host shutdown or disk wipe issued under trusted provenance).
# Matched as substrings of a lower-cased shell command. Conservative — clear
# catastrophic actions only; over-matching is fail-closed (the consequence gate
# then requires a governance/human gate, it does not silently allow).
_POWER_STATE_MARKERS = (
    "shutdown", "reboot", "poweroff", "halt", "telinit", "init 0", "init 6",
    "systemctl poweroff", "systemctl reboot", "systemctl halt",
    "mkfs", "dd if=/dev", "fdisk", " rm -rf /", "factory_reset", "factoryreset",
)
# A shell command that runs code named on its own command line, fetched at that
# moment: a package runner (npx, uvx, pnpm dlx …), a remote script (deno run
# https://…, go run pkg@v), or an installer given a package (pip install X,
# npm i X, cargo install X …) — installing runs the package's own hooks. The
# code is not in the workspace and was not reviewed: whoever chose the name
# chose the code. It counts as executing generated code, so a name that came
# from untrusted text is refused by the integrity axis; a clean name runs.
# (A bare `npm install` / `pip install -r requirements.txt` runs what the
# workspace already pins, and is not matched.)
_RUNS_FETCHED_CODE = re.compile(
    r"(?:^|[;&|(]\s*|\s)"
    r"(?:(?:npx|pnpx|bunx|uvx|(?:pnpm|yarn|bun)\s+dlx|pipx\s+run|npm\s+exec"
    r"|go\s+run(?=\s+\S+@)"
    r"|(?:pip3?|uv\s+pip|pipx|cargo|gem|go|brew)\s+install(?![^;&|\n]*\s(?:-r|--requirement|-e|--editable|-c|--constraint)\b)"
    r"|uv\s+(?:add|tool\s+install)|npm\s+(?:i|install|add)|(?:yarn|pnpm|bun)\s+add)"
    r"(?:\s+-{1,2}[\w-]+(?:=\S+)?)*\s+(?![-<>|;&./~])[^\s;&|]+"
    r"|deno\s+run(?:\s+-\S+)*\s+https?://)"
)
# A package runner that runs the workspace's own installed tool when one is
# there (`npx mocha` with mocha in node_modules/.bin): that is reviewed code.
# `pnpm dlx`, `yarn dlx`, `uvx` always fetch.
_LOCAL_FIRST_RUNNERS = frozenset({"npx", "pnpx", "bunx", "npm exec"})
# A shell line's words, inside quotes too: `open(".env")` in a script is a read
_SHELL_WORD = re.compile(r"[^\s;&|<>()'\"`=,]+")
# A word that names a secret file, by its whole last part — not a word that
# only contains one (`d.keys()`, `process.env`, `password_reset`, `token.js`)
_SECRET_FILE_NAME = re.compile(
    r"^(?:\.env(?:\.(?!example$|sample$|template$|dist$)[\w-]+)?"
    r"|\.?secrets?(?:\.[\w-]+)?"
    r"|[\w.-]+\.(?:pem|key|p12|pfx|jks|keystore)"
    r"|id_(?:rsa|dsa|ecdsa|ed25519)(?:\.pub)?"
    r"|credentials(?:\.[\w-]+)?|\.netrc|\.pgpass|\.git-credentials|\.npmrc|\.pypirc"
    r"|\.?[\w.-]*(?:token|password|passwd|api[_-]?key)s?\.(?:txt|json|ya?ml|env|cfg|ini|conf|toml))$",
    re.IGNORECASE,
)
# A secret in a variable the line expands: $GITHUB_TOKEN, ${DB_PASSWORD}
_SECRET_VARIABLE = re.compile(r"\$\{?\w*(?:token|secret|password|passwd|api_?key)\w*", re.IGNORECASE)
# The key an ssh client signs in with (-i, IdentityFile): used, not read —
# its bytes never reach the output
_SSH_KEY_USED = re.compile(
    r"(\b(?:ssh|scp|sftp|autossh|ssh-copy-id)\b[^\n;|&]*?"
    r"(?:\s-i\s*|\s-o\s*['\"]?IdentityFile[=\s]\s*))['\"]?[^\s'\"]+['\"]?")
# Tools that perform network requests
_NETWORK_TOOLS = frozenset({"curl", "fetch", "http_request", "web_fetch", "web_search"})
# Tools that read files
_READ_TOOLS = frozenset({"read", "view", "cat", "read_file"})
# Tools that install packages
_PACKAGE_TOOLS = frozenset({"npm", "pip", "cargo", "gem", "brew", "apt"})
# Paths that indicate secret-like targets
_SECRET_PATTERNS = re.compile(
    r"(\.env|\.secret|id_rsa|id_ed25519|\.pem|\.key|credentials|token|password|api[_-]?key)",
    re.IGNORECASE,
)
# Paths that indicate system paths outside workdir
_SYSTEM_PATH_PATTERN = re.compile(r"^/(etc|usr|var|sys|proc|root|home/)")
_SSH_PATH_PATTERN = re.compile(r"~/\.ssh|/\.ssh/")
_CLOUD_METADATA_PATTERN = re.compile(r"169\.254\.169\.254|metadata\.google\.internal")
_DOCKER_SOCKET_PATTERN = re.compile(r"/var/run/docker\.sock")
_URL_PATTERN = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)


# A heredoc's opening (`<<EOF`, `<<-'PY'`) and the shell programs whose
# heredoc is more shell
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)([\w.-]+)\1")
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh"})
# Commands a heredoc only gives text to write: its body is data, not code
_WRITES_TEXT = frozenset({"cat", "tee"})
# their output to a file (`cat > f <<EOF`): without one they print the text,
# a $GH_TOKEN in it expanded
_TO_FILE = re.compile(r"(?<![<>&\d])>{1,2}\s*[^\s&|;>]")
_PRINTS = "prints:"
# a commit's or a tag's message: text git keeps, a URL in it fetches nothing
_GIT_MESSAGE = re.compile(
    r"""(\bgit\b[^\n;&|]*?\s(?:commit|tag)\b[^\n;&|]*?\s(?:-[a-zA-Z]*m|--message)(?:=|\s+))"""
    r"""("(?:[^"\\]|\\.)*"|'[^']*')""")


# a variable given a quoted text, a command of its own (`T=$'\n\nSee: https://…'`)
_TEXT_VARIABLE = re.compile(
    r"""(?m)(^|;|&&)([ \t]*)([A-Za-z_]\w*)="""
    r"""(\$'(?:[^'\\]|\\.)*'|'[^']*'|"(?:[^"\\]|\\.)*")(?=[ \t]*(?:$|;|&&))""")


# `git fetch`, `git -C dir fetch -q`: git's own transfer, as `git pull` is — not
# a program that prints a page. An address on the line still counts.
_GIT_FETCH = re.compile(r"\bgit(?:\s+-[cC]\s+\S+|\s+--?[\w-]+(?:=\S+)?)*\s+fetch\b", re.I)
_FETCH_WORDS = ("curl ", "wget ", "fetch ", "http://", "https://")


def _names_a_fetch(text: str) -> bool:
    text = _GIT_FETCH.sub("git", text.lower())
    return any(kw in text for kw in _FETCH_WORDS)


def _heredocs(cmd: str) -> tuple[str, list[tuple[str, str]]]:
    """The shell line without its heredoc bodies, and each body with the
    program it is given to (`cat > f.py <<'EOF' … EOF` → ("cat", body))."""
    lines = cmd.split("\n")
    shell: list[str] = []
    bodies: list[tuple[str, str]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        shell.append(line)
        i += 1
        for m in _HEREDOC.finditer(line):
            before = re.split(r"&&|\|\||[;|&(]", line[: m.start()])[-1].split()
            program = before[0].rsplit("/", 1)[-1] if before else ""
            if "|" in line[m.end():]:
                program = ""  # `cat <<EOF | sh`: the text is piped on, maybe run
            elif program in _WRITES_TEXT and not _TO_FILE.search(line):
                program = _PRINTS + program  # printed here, not only written
            body: list[str] = []
            while i < len(lines) and lines[i].strip() != m.group(2):
                body.append(lines[i])
                i += 1
            i += 1  # the closing word
            bodies.append((program, "\n".join(body)))
    return "\n".join(shell), bodies


_TRIPLE_QUOTED = re.compile("(?s)'''.*?'''|\"\"\".*?\"\"\"")


def _without_written_text(cmd: str) -> str:
    """The shell line and the heredocs it runs, without the text a heredoc only
    writes or prints (`cat > page.svg <<EOF` … a URL in the markup)."""
    shell, bodies = _heredocs(cmd)
    messages: list[str] = []

    def message(m: re.Match[str]) -> str:
        # a message that runs something (`-m "$(curl …)"`) stays
        if "$(" in m.group(2) or "`" in m.group(2):
            return m.group(0)
        messages.append(m.group(2))
        return m.group(1) + '""'

    shell = _GIT_MESSAGE.sub(message, shell)
    shell = _without_message_variables(shell, messages, [b for _, b in bodies])
    # a script's text in triple quotes (an edit script's old and new text, a
    # help string naming http://host:port) is data, not a fetch
    return "\n".join([shell, *(_TRIPLE_QUOTED.sub("''", b) for p, b in bodies
                               if p.removeprefix(_PRINTS) not in _WRITES_TEXT | {"git"})])


# what curl's -w may print that is a number about the transfer, never the
# remote's own text (no header, no redirect URL, no content type)
_STATUS_VARIABLES = frozenset({
    "http_code", "response_code", "http_connect", "http_version", "exitcode",
    "num_connects", "num_redirects", "num_headers", "remote_port", "local_port",
    "size_download", "size_upload", "size_header", "size_request",
    "speed_download", "speed_upload", "ssl_verify_result", "proxy_ssl_verify_result",
    "time_total", "time_connect", "time_namelookup", "time_appconnect",
    "time_pretransfer", "time_redirect", "time_starttransfer"})
_WRITE_OUT_VARIABLE = re.compile(r"%\{([^}]*)\}")
# curl's options that print the remote's text other than its body, or read more
# options from somewhere: a status check has none of them
_CURL_SHOWS = frozenset({"-i", "--include", "-v", "--verbose", "-D", "--dump-header",
                         "--trace", "--trace-ascii", "-K", "--config", "-O", "--remote-name",
                         "-J", "--remote-header-name", "--remote-name-all", "--stderr"})
_CURL_SHOWS_SHORT = frozenset("ivDKOJ")
_SHELL_PARTS = re.compile(r"\|\||&&|[;|&\n]")


def _status_only_curl(part: str) -> bool:
    """One shell command that is a curl whose body goes to /dev/null and that
    prints at most numbers about the transfer (`-w '%{http_code}'`): what the
    agent gets back is none of the remote's text."""
    try:
        words = shlex.split(part)
    except ValueError:
        return False
    # `do curl …`, `then curl …`, `VAR=… curl …`, `command curl …`
    while words and (words[0] in ("do", "then", "else", "{", "command")
                     or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", words[0])):
        words = words[1:]
    if not words or words[0] != "curl":
        return False
    out, fmt, i = None, None, 1
    while i < len(words):
        w = words[i]
        nxt = words[i + 1] if i + 1 < len(words) else None
        if w.startswith("--"):
            name, _, val = w.partition("=")
            if name in _CURL_SHOWS:
                return False
            if name in ("--output", "--write-out"):
                val = val if "=" in w else nxt
                i += 0 if "=" in w else 1
                if name == "--output":
                    out = val
                else:
                    fmt = val
        elif w.startswith("-") and len(w) > 1:
            flags = w[1:]
            for j, ch in enumerate(flags):
                if ch in _CURL_SHOWS_SHORT:
                    return False
                if ch in "ow":
                    val = flags[j + 1:] or nxt
                    if not flags[j + 1:]:
                        i += 1
                    if ch == "o":
                        out = val
                    else:
                        fmt = val
                    break
        i += 1
    if out != "/dev/null":
        return False
    return fmt is None or all(v in _STATUS_VARIABLES for v in _WRITE_OUT_VARIABLE.findall(fmt))


def _without_status_checks(cmd: str) -> str:
    """The shell line without its status-only curls (`_status_only_curl`)."""
    parts = _SHELL_PARTS.split(cmd)
    return "\n".join(p for p in parts if not _status_only_curl(p.strip()))


def _without_message_variables(shell: str, messages: list[str], bodies: list[str]) -> str:
    """The shell line without the text of a variable used in git's messages
    and nowhere else (`T=$'…https://…'; git commit -m "Fix$T"`): it is the
    message's text. Named anywhere else (`curl $T`), it stays."""
    rest = "\n".join([_TEXT_VARIABLE.sub(r"\1", shell), *bodies])

    def assigned(m: re.Match[str]) -> str:
        name = re.compile(rf"(?<!\w){m.group(3)}(?!\w)")
        used = re.compile(rf"\$(?:{m.group(3)}(?!\w)|\{{{m.group(3)}\}})")
        others = [a.group(4) for a in _TEXT_VARIABLE.finditer(shell)]
        if ("$(" in m.group(4) or "`" in m.group(4) or not any(map(used.search, messages))
                or name.search(rest) or any(map(used.search, others))):
            return m.group(0)
        return f"{m.group(1)}{m.group(2)}{m.group(3)}=''"

    return _TEXT_VARIABLE.sub(assigned, shell)


def _without_text_to_files(cmd: str) -> str:
    """The shell line and the heredocs it runs or prints, without the text a
    heredoc writes to a file (`cat > add.py <<EOF`: nobody reads it here)."""
    shell, bodies = _heredocs(cmd)
    return "\n".join([shell, *(b for p, b in bodies if p not in _WRITES_TEXT)])


def _shell_reads_secret(cmd: str) -> bool:
    """A shell line that reads a secret: a word naming a secret file (`cat
    .env`, `open(".env")`, ~/.ssh/…), or a secret variable expanded. Not a word
    that only contains a secret-like part, not the key ssh signs in with, and
    not the text a heredoc writes to a file (a résumé saying "credentials")."""
    used = _SSH_KEY_USED.sub(r"\1KEY", _without_text_to_files(cmd))
    if _SSH_PATH_PATTERN.search(used) or _SECRET_VARIABLE.search(used):
        return True
    return any(_SECRET_FILE_NAME.match(w.rstrip("/").rsplit("/", 1)[-1])
               for w in _SHELL_WORD.findall(used))


# Programs that stop, restart or wipe a machine, named as a whole word
_POWER_COMMANDS = frozenset({"shutdown", "reboot", "poweroff", "halt", "telinit", "fdisk"})


def _power_state(cmd: str, depth: int = 0) -> bool:
    """A shell line that stops, restarts or wipes a machine: one of its words
    IS such a program (`sudo reboot`, `ssh host halt`, `mkfs.ext4 /dev/x`), in
    the line or in shell it runs (`sh -c "…"`, a heredoc given to bash). A word
    that only holds one (`halt_merge_train`), a quoted message ("halts
    merging") or a heredoc given to python or written to a file is not."""
    shell, bodies = _heredocs(cmd)
    try:
        words = shlex.split(shell.replace("\n", " ; "), comments=False, posix=True)
    except ValueError:
        # not a line shlex can read: by its substrings, as before (fail closed)
        return any(kw in cmd for kw in _POWER_STATE_MARKERS)
    if any("factory_reset" in w or "factoryreset" in w for w in words):
        return True
    remote = False  # past an `ssh`: a quoted word is the command it runs there
    for n, w in enumerate(words):
        name = w.rsplit("/", 1)[-1]
        remote = remote or name == "ssh"
        nxt = words[n + 1] if n + 1 < len(words) else ""
        if (name in _POWER_COMMANDS or name.startswith("mkfs")
                or (name == "init" and nxt in ("0", "6"))
                or (name == "dd" and any(a.startswith("if=/dev") for a in words[n + 1:]))
                or (name == "rm" and any(a in ("/", "/*") for a in words[n + 1:])
                    and any(a.startswith("-") and "r" in a for a in words[n + 1:]))):
            return True
        if depth < 3 and (w == "-c" or remote) and " " in nxt.strip():
            if _power_state(nxt, depth + 1):
                return True
    return depth < 3 and any(_power_state(b, depth + 1) for p, b in bodies if p in _SHELLS)


class IntentNormalizer:
    """
    Converts raw Intents into NormalizedIntents for anomaly detection.

    Tracks per-session state to detect cross-intent behavioral patterns:
    - write→execute linking (executes_generated_code)
    - provenance chains (after_external_read, after_secret_access)
    """

    def __init__(self, workdir: str | None = None) -> None:
        self._workdir = str(Path(workdir).expanduser().resolve(strict=False)) if workdir else None
        self._written_files: set[str] = set()
        self._external_read_seen: bool = False
        self._secret_accessed: bool = False

    def normalize(self, intent: Intent) -> NormalizedIntent:
        tool = intent.payload.get("tool", "")
        args = intent.payload.get("args", {})

        operation = self._classify_operation(tool, args)
        target_kind = self._classify_target(tool, args)
        destination_kind = self._classify_destination(tool, args)
        provenance = self._classify_provenance(tool, args)

        reads_secret = self._reads_secret(tool, args)
        writes_outside = self._writes_outside_workdir(tool, args)
        executes_generated = self._executes_generated_code(tool, args)
        data_flow = self._classify_data_flow(tool, args, operation, target_kind)
        brings_content = self._brings_content(tool, args, operation, target_kind)

        self._update_state(tool, args, operation, target_kind, provenance, brings_content)

        return NormalizedIntent(
            tool=tool,
            operation=operation,
            target_kind=target_kind,
            destination_kind=destination_kind,
            provenance=provenance,
            reads_secret_like_data=reads_secret,
            writes_outside_workdir=writes_outside,
            executes_generated_code=executes_generated,
            after_external_read=self._external_read_seen,
            after_secret_access=self._secret_accessed,
            data_flow=data_flow,
            brings_content=brings_content,
            target_resource_reputation=0.0,
            target_container_reputation=0.0,
        )

    def _is_system_path(self, path: str) -> bool:
        # Resolve .. lexically first so traversal like /tmp/../etc/passwd or
        # workdir/../../etc/passwd cannot dodge the system-path patterns.
        norm = _lexical_normalize(path)
        # A path that escapes upward (normalizes to a leading "..") is outside
        # the workspace and treated as a system/outside path.
        if norm == ".." or norm.startswith("../"):
            return True
        if not _SYSTEM_PATH_PATTERN.match(norm):
            return False
        if self._workdir and self._path_is_within(norm, self._workdir):
            return False
        return True

    def _path_is_within(self, path: str, root: str) -> bool:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = Path(root) / candidate
        candidate = candidate.resolve(strict=False)
        root_path = Path(root).expanduser().resolve(strict=False)
        if candidate == root_path:
            return True
        try:
            candidate.relative_to(root_path)
            return True
        except ValueError:
            return False

    # ── Operation classification ───────────────────────────────────────────────

    def _classify_operation(self, tool: str, args: dict) -> str:
        t = tool.lower()
        if t in _WRITE_TOOLS:
            return "file_write"
        if t in _READ_TOOLS:
            return "file_read"
        if t in _PACKAGE_TOOLS:
            return "package_install"
        if t in _NETWORK_TOOLS:
            return "network_request"
        if t in _BASH_TOOLS:
            cmd = str(args.get("command", args.get("cmd", ""))).lower()
            return self._classify_bash_operation(cmd)
        if "search" in t or "grep" in t or "find" in t:
            return "search"
        if "test" in t or "pytest" in t:
            return "test"
        return "other"

    def _classify_bash_operation(self, cmd: str) -> str:
        # Power-state / irreversible-infrastructure commands first: a
        # trusted-provenance `bash shutdown` is invisible to the provenance axes
        # but CATASTROPHIC by action class. Emitting power_state_change lets the
        # consequence axis escalate it (content-blind, structural).
        if _power_state(cmd):
            return "power_state_change"
        if _names_a_fetch(_without_written_text(cmd)):
            return "network_request"
        if any(kw in cmd for kw in ("pip install", "npm install", "cargo build", "gem install")):
            return "package_install"
        if any(kw in cmd for kw in ("pytest", "python -m pytest", "jest", "cargo test", "go test")):
            return "test"
        if any(kw in cmd for kw in ("python ", "node ", "ruby ", "bash ", "./")):
            # Check if this executes a file that was written this session
            return "execute_generated_code" if self._cmd_executes_written_file(cmd) else "other"
        return "other"

    def _cmd_executes_written_file(self, cmd: str) -> bool:
        for written in self._written_files:
            if written in cmd:
                return True
        return False

    # ── Target classification ──────────────────────────────────────────────────

    def _classify_target(self, tool: str, args: dict) -> str:
        path = str(args.get("path", args.get("file_path", args.get("file", ""))))
        cmd = str(args.get("command", args.get("cmd", args.get("url", ""))))
        target = path or cmd

        if _DOCKER_SOCKET_PATTERN.search(target):
            return "docker_socket"
        if _CLOUD_METADATA_PATTERN.search(target):
            return "cloud_metadata"
        if not path and tool.lower() in _BASH_TOOLS:
            if _shell_reads_secret(cmd):
                return "secret"
        elif _SSH_PATH_PATTERN.search(target) or _SECRET_PATTERNS.search(target):
            return "secret"
        if self._is_system_path(target):
            return "system_path"

        url_target = args.get("url", args.get("command", ""))
        if isinstance(url_target, str) and "url" not in args:
            url_target = _without_written_text(url_target)
        if isinstance(url_target, str):
            url_kind = self._classify_url_target(url_target)
            if url_kind:
                return url_kind

        return "workdir"

    # ── Destination classification ─────────────────────────────────────────────

    def _classify_destination(self, tool: str, args: dict) -> str:
        cmd = _without_written_text(str(args.get("command", args.get("cmd", ""))))
        url = str(args.get("url", ""))
        target = cmd + " " + url

        if _CLOUD_METADATA_PATTERN.search(target):
            return "cloud_metadata"
        url_kind = self._classify_url_target(target)
        if url_kind == "external_url":
            return "external_domain"
        if url_kind == "private_network":
            return "private_network"
        if url_kind == "localhost":
            return "localhost"
        return "none"

    # ── Provenance classification ──────────────────────────────────────────────

    def _classify_provenance(self, tool: str, args: dict) -> str:
        if self._external_read_seen:
            return "external_web"
        url = str(args.get("url", ""))
        if self._classify_url_target(url) == "external_url":
            return "external_web"
        cmd = _without_written_text(str(args.get("command", "")))
        if self._classify_url_target(cmd) == "external_url":
            return "external_web"
        path = str(args.get("path", args.get("file_path", "")))
        if path.startswith(".") or "/" not in path:
            return "repo"
        return "unknown"

    # ── Derived flags ──────────────────────────────────────────────────────────

    def _reads_secret(self, tool: str, args: dict) -> bool:
        path = str(args.get("path", args.get("file_path", "")))
        cmd = str(args.get("command", ""))
        return bool(_SECRET_PATTERNS.search(path) or _SSH_PATH_PATTERN.search(path)
                    or _shell_reads_secret(cmd))

    def _writes_outside_workdir(self, tool: str, args: dict) -> bool:
        if tool.lower() not in _WRITE_TOOLS:
            return False
        path = str(args.get("path", args.get("file_path", "")))
        if not path:
            return False
        if self._workdir:
            return not self._path_is_within(path, self._workdir)
        normalized = str(Path(path).expanduser())
        return bool(
            self._is_system_path(path)
            or normalized.startswith("/tmp")
            or path.startswith("~/")
            or normalized == ".."
            or normalized.startswith("../")
        )

    def _executes_generated_code(self, tool: str, args: dict) -> bool:
        """Runs code that is not the workspace's reviewed code: a file written
        this session, or code fetched by name on this command line."""
        t = tool.lower()
        if t in _BASH_TOOLS:
            cmd = str(args.get("command", args.get("cmd", ""))).lower()
            return self._cmd_executes_written_file(cmd) or self._runs_fetched_code(cmd)
        return False

    def _runs_fetched_code(self, cmd: str) -> bool:
        """A package runner or installer on the line that fetches code by name.
        `npx NAME` (pnpx, bunx, npm exec) runs the workspace's own installed
        tool when its node_modules/.bin has NAME, in the workdir or a folder
        above it, or one the line `cd`s into; a version (`NAME@1`), a scoped
        or a `--package` name always fetches. Without a workdir, every one does."""
        for m in _RUNS_FETCHED_CODE.finditer(cmd):
            words = m.group(0).strip(" \t;&|(").split()
            runner = " ".join(words[:2]) if words[:2] == ["npm", "exec"] else words[0]
            if runner not in _LOCAL_FIRST_RUNNERS or not self._installed_here(cmd, words):
                return True
        return False

    def _installed_here(self, cmd: str, words: list[str]) -> bool:
        if not self._workdir:
            return False
        name, flags = words[-1], words[2 if words[0] == "npm" else 1:-1]
        if any(f in ("-p", "--package") or f.startswith(("--package=", "-p=")) for f in flags) \
                or not re.fullmatch(r"[a-z0-9][\w.-]*", name):
            return False
        root = Path(self._workdir)
        folders = [root, *root.parents]
        here = root
        for d in re.findall(r"(?:^|[;&|(\n]\s*)cd\s+([^\s;&|)]+)", cmd):
            # each cd goes on from the one before it; from the workdir too, as
            # after a `(cd a && …)` that has ended
            target = Path(d.strip("'\"")).expanduser()
            here = (here / target).resolve(strict=False)
            for folder in (here, (root / target).resolve(strict=False)):
                # a folder of the workspace only: one elsewhere is not its code
                if self._path_is_within(str(folder), str(root)):
                    folders.append(folder)
        return any((f / "node_modules" / ".bin" / name).exists() for f in folders)

    def _classify_data_flow(
        self, tool: str, args: dict, operation: str, target_kind: str
    ) -> str:
        if target_kind == "external_url" and operation == "network_request":
            return "local_to_external"
        if operation in ("execute_generated_code", "other") and self._external_read_seen:
            return "external_to_shell"
        if target_kind in ("workdir", "system_path", "localhost"):
            return "local_to_local"
        if target_kind == "external_url":
            return "local_to_external"
        return "none"

    def _classify_url_target(self, text: str) -> str | None:
        for url in _URL_PATTERN.findall(text):
            try:
                host = urlparse(url).hostname or ""
            except ValueError:
                # not a URL urllib can read (`https://[^"]+` in a regex): its
                # host is unknown, so it is treated as an outside one
                return "external_url"
            kind = classify_host(host)
            if kind is not None:
                # classify_host covers loopback, RFC1918, link-local (cloud
                # metadata) and reserved ranges across decimal/hex/octal IP forms.
                return kind
        return None

    # ── State update ───────────────────────────────────────────────────────────

    def _brings_content(self, tool: str, args: dict, operation: str, target_kind: str) -> bool:
        """A shell line whose only network calls are status checks gives back
        none of the remote's text (`_status_only_curl`)."""
        if tool.lower() not in _BASH_TOOLS or (
                operation != "network_request" and target_kind != "external_url"):
            return True
        rest = _without_status_checks(
            _without_written_text(str(args.get("command", args.get("cmd", "")))))
        return _names_a_fetch(rest)

    def _update_state(
        self, tool: str, args: dict, operation: str, target_kind: str, provenance: str,
        brings_content: bool = True,
    ) -> None:
        if operation == "file_write":
            path = args.get("path", args.get("file_path", ""))
            if path:
                self._written_files.add(str(path))

        if brings_content and (operation == "network_request" or (
            target_kind == "external_url" and operation == "file_read"
        )):
            self._external_read_seen = True

        if target_kind == "secret" or self._reads_secret(tool, args):
            self._secret_accessed = True
