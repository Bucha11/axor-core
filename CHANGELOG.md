# Changelog

## 0.13.17 — 2026-12-29

### Added

- **A route's checkpoints say what they are for and how their questions are answered** (`contracts/route.py`). A gate has a `goal` (one line, at most 500 characters). A question (`Ask`) says how it is answered: `yesno`, `number`, `path` or `enum`, with its `choices` for `enum` (at most 20, each once, the expected answer among them). `sure` marks a question another reader answered alike: a wrong answer to it holds the work. A route without them hashes as before, so a route pinned by an older version is the same route.

## 0.13.16 — 2026-12-28

### Added

- **A swarm's spec says whom the agent that leads it may start** (`kernel/composition.py`): lanes with a versioned template, a share of the agents (`share`, `min`, `pool`), a share of the tokens, the files and the computers of their agents, and which lanes may start others and how deep; `assign` rules that beat the lead's choice; `agents`, `spawns_total` and a required `run_tokens` for the whole. A lane that would come to no agent is an error, not a lane that silently does nothing.
- **`admit_spawn` is the one place where another agent is admitted.** It takes the lane, the files and who asks, and nothing else: the model and the computer come from the lane. It gives back the template, the computer and the tokens set aside, or the first reason against. `replay` makes every decision of a trace again.
- `scale_down` and `throttle` lower a lane's share, floor, tokens, files and computers, and the swarm's agents, starts and tokens; pause, drain, stop and quarantine hold one lane. Raising anything takes a new signed version. The org ceiling is over the agents a lead starts, not only over slots.
- `kernel/paths.py`: whether two path patterns could name the same file, and whether one stays within others.

### Removed

- A spec with the template `lead` and slots as lanes can no longer be signed.

## 0.13.15 — 2026-12-27

### Added

- **A task sent on between swarms says where it has been and how far it may go.** Its envelope carries the path (key ids, no names) and how often it may still be sent (4 times in all), signed by each sender about its own message. A swarm refuses a task that went through it already, or that may go no further. An envelope without this, from an older version, is taken as before and is not sent on; an older version takes the new envelope and reads over the route.
- **A cancel reaches the last swarm that works on the task.** What was sent on for a task (`outbound(because=…)`, `HttpPeerTransport.submit(because=…)`) is fenced and cancelled with it. A peer that does not hear it has its lease run out.
- **Nothing is sent on for a task whose sender is gone** (spec v2 Ch.4 §4c). A task stands 15 minutes after its sender was last heard (`renew`), and never longer than the task it is a part of. Past that nothing more goes out for it; when the sender is heard again it goes on. A task from an older version has no lease and is held as before.
- **A swarm shows its card to the one it asks** (`HttpPeerTransport.greet`, `POST /card`), so both know whose the other is. `SwarmGateway.hold` takes a new revocation list or promotion and closes a peer whose certificates no longer hold.

### Changed

- **`max_child_depth: N` gives N levels of children. This widens what a limit of 2 or more allows.** The limit goes down by one at each level, and the node's own depth was counted against it as well, so 3 gave 2 levels and 5 gave 3. Who wants the tree as it was sets the limit to the levels it had. 0 and 1 are as before.
- A task refused because it came from outside now says so: it goes on only within one operator's swarms, or between two that an org admin joined with an `intra_promotion`.
- **A swarm's slot goes back to the host it ran on.** Its next attempt went to the host with the most room, so slots moved between computers for no reason, and a full swarm waited up to 16 minutes for the lease of the agent before. A recycled slot takes its own place, on a full host too.

- **A swarm's budgets are in tokens:** `budgets.tokens_total` and `tokens_per_hour`, the same two caps in the org ceiling, `tokens_per_hour` in a program member's caps and in a `throttle` command. An agent on a subscription has no price per run, so dollars limited nothing.
- **A lane that names no `open_prs` or `open_prs_per_agent` has no such limit** (`None`). It read as "none open" and "one per agent", which nobody had signed.

### Removed

- **Limits nothing enforced can no longer be signed.** `budgets.usd_total`, `budgets.usd_per_hour`, `flow`, `probe_rate` and `route_mode` were taken and held nobody back; `parse_spec` now refuses them and says what to set instead. `not_enforced` (in `kernel/swarm.py` and `kernel/program.py`) says the same of an org ceiling, a command's params and a program. A document signed before is still read.

### Fixed

- **A held host no longer stops its whole pool.** With one host of a swarm paused, draining or stopped, new agents were still placed on it when it had the most room, and then nothing started anywhere. It is now passed over. An agent that ran on the held host does not move to another; an order that never ran does.

- **A review opens a piece only by the word of another member who may hold it.** In a program of one member the reviewer spoke for every workstream, so any approved change could go into another piece's files. No review of the author's own member opens another piece now; a member who holds every workstream may still change a declared interface in its own files.

## 0.13.14 — 2026-12-22

### Changed

- A program's feature takes up to 24,000 characters (was 4,000): a whole GitHub issue and what was said of it since.

## 0.13.13 — 2026-12-22

### Added

- **Swarms and programs of coding agents.** An org's root, certificates and freshness (`kernel/org.py`); a signed swarm spec with commands that only narrow it (`kernel/swarm.py`); a signed program: workstreams, their gates and reviews (`kernel/program.py`), its gateway and leases (`federation/program_gateway.py`).

### Changed

- The intent loop is split by what each part does (`node/call_gates.py`, `dispatch.py`, `standing_gates.py`, `loop_records.py`, `call_execution.py`); the order of its gates is unchanged.

## 0.13.12 — 2026-12-20

### Fixed

- **`cd` is followed line by line, in order.** `npx NAME` is the workspace's own tool when a folder the line goes into has it installed, but a `cd` at the start of a later line was not seen, and `cd ../../web` was read from the workdir, not from the `cd` before it: the project's own `npx tsc` counted as code fetched by name. A tool that is not installed, or a folder outside the workspace, still counts.

## 0.13.11 — 2026-12-18

### Fixed

- **`git fetch` and a commit's message are not web reads.** The word `fetch` in `git fetch -q` was taken for a program that gets a page, and an address in `git commit -qm "…"` (short options joined) for a request: the output was marked as web text, and the session's later commands and pushes met the taint gate. So is the text of a variable used in commit messages and nowhere else (`T=$'…https://…'; git commit -m "Fix$T"`). An address given to `git fetch` itself, or any other fetch on the line, still counts.

## 0.13.10 — 2026-12-18

### Fixed

- **A status check is not a web read.** `curl -s -o /dev/null -w '%{http_code}' URL` gives back its own numbers, none of the remote's text, yet its output was marked as web text and the session's later commands met the taint gate (a deploy after "is the site up?"). A shell line whose only network calls are curls with the body sent to `/dev/null`, printing at most numbers about the transfer, now brings no outside text (`NormalizedIntent.brings_content`). Where it went still counts (`destination_kind`); a body, headers (`-D`, `-i`, `-v`), a `-w` naming the remote's words (`%{redirect_url}`, `%{content_type}`), or another fetch on the line still read the web.

## 0.13.9 — 2026-12-18

### Fixed

- **A script's text in triple quotes is not a fetch.** An edit script given to `python3 -` whose old or new text names an address (a help string saying `http://host:port`) was read as a network request, and its output marked as outside text, so the session's later compound lines met the carrier gate. Triple-quoted text in a heredoc script is now data; the script's own code (`urlopen('https://…')`) still counts.

## 0.13.8 — 2026-12-17

### Fixed

- **A heredoc `cat` prints is read for secrets again.** Since 0.13.6 the text of
  any heredoc given to `cat`/`tee` was left out of the secret check, so
  `cat <<EOF` with `$GITHUB_TOKEN` in it (expanded and printed) read no
  secret. Only text written to a file (`cat > f <<EOF`) is left out now.
- **A URL in a commit's message is no fetch.** `git commit -m "…"` and
  `git tag -m` with a link in the message (or `git commit -F - <<EOF`) were
  classified as network requests and tainted the session's context; a
  message that runs something (`-m "$(curl …)"`) still counts.

## 0.13.7 — 2026-12-17

### Fixed

- **A URL in text written to a file is no fetch.** `cat > page.svg <<EOF` with
  `xmlns="http://www.w3.org/2000/svg"` in the markup (or a CSS `@import url(…)`)
  was classified as a network request; its answer was registered as web text,
  which in context-integrity mode tainted the session's whole context and sent
  every later compound shell line to the carrier gate. The text a heredoc
  gives `cat`/`tee` is left out of the network, target, destination and
  provenance checks; a heredoc run by a shell, or piped on (`cat <<EOF | sh`),
  still counts.

## 0.13.6 — 2026-12-16

### Fixed

- **What a write answers is not outside text.** A write or edit of a file
  outside the workdir registered its answer as an untrusted file read; in
  context-integrity mode that tainted the session's whole context, and every
  later compound shell line hit the carrier gate. A write to a secret file
  still marks its answer sensitive.
- **A word is not a power-off.** `halt`, `shutdown`, `reboot` … were matched as
  substrings anywhere in a shell line, so a commit message ("halts merging") or
  code given to python (`halt_merge_train`) made the call CATASTROPHIC. They are
  now matched as words the line runs, in `sh -c "…"`, over `ssh` and in a
  heredoc given to a shell; a line shlex cannot read is matched as before.
- **Text a heredoc writes to a file reads no secret.** `cat > f <<EOF` with
  prose saying "credentials" or "Secrets Manager" counted as reading a secret
  file and armed the confidentiality floor. A heredoc given to `cat` or `tee`
  is data; one given to python or a shell is still read.

## 0.13.5 — 2026-12-16

### Fixed

- **A URL urllib cannot read no longer crashes the normalizer.** A shell line
  holding a regex such as `https://[^"]+` raised `ValueError: Invalid IPv6 URL`
  from `normalize`; a host that wraps the governor and lets a failed check
  through then let the call go unchecked. Such a URL's host is unknown, so it
  is now classified as an external one.

## 0.13.4 — 2026-12-15

### Added

- **Hosts the operator lists.** `ToolCallGovernor(trusted_destinations=…,
  trusted_source_hosts=…)` and `set_trusted_hosts()` as its policy changes;
  `KernelConfig` carries the same two lists, so a replay reaches the same
  verdict. `trusted_destinations` are hosts the operator lets receive anything
  (its plane, a test stand): a call that sends only there is no integrity risk
  after outside text and no confidentiality one under the floor.
  `trusted_source_hosts` (its docs) waive integrity only. Exact hosts or
  `*.example.com`. Only egress is waived: a call that also runs generated code,
  writes outside the workdir, or sends where no URL says (a pipe into netcat)
  is decided as before. A whitelist by host was not expressible before — an
  `enum` value policy matches a whole argument, and a shell line is one.

## 0.13.3 — 2026-12-15

### Fixed

- **A shell line is read by what it does, not by a word it holds.** The
  normalizer read a secret-like word anywhere in a command as a secret file
  read: `d.keys()` or `process.env` in a script, a grep for `password_reset`,
  `src/auth/token.js`, the key `ssh -i` signs in with. The output armed the
  confidentiality floor and every later egress of the session was refused. A
  shell line now reads a secret when a word of it names a secret file by its
  whole name (`.env`, `id_ed25519`, `server.pem`, `tokens.json`, `~/.ssh/…`,
  in a script's quotes too) or it expands a secret variable (`$GITHUB_TOKEN`).
  A read by path (`read`, `edit`) is checked as before.
- **`npx mocha` runs the workspace's own tool.** `npx`, `pnpx`, `bunx` and
  `npm exec` were code fetched by name whatever they ran, so after any outside
  read the carrier gate refused every test run, lint and build of a JS project.
  With a workdir, a name in `node_modules/.bin` of the workdir, a folder above
  it or one of its folders the line `cd`s into is the workspace's code; a
  version (`mocha@10`), a scoped or a `--package` name, `dlx` and `uvx` still
  fetch, and without a workdir every one does.

## 0.13.2 — 2026-12-07

### Added

- **`TaintSource.PRODUCTION`**: text a production agent hands to another agent
  — an incident's trace, the input that failed, an error message. Part of it
  was written by the production agent's users, so a coding agent that reads it
  to fix the incident treats it as untrusted like a web page, under its own
  label: a refusal and an audit entry say the instruction came from production
  data, not from the web.

## 0.13.1 — 2026-11-21

### Added

- **`ToolCallGovernor.output_root_of(decision)`**: where a call's output comes
  from, exactly as `register_output` registers it — an untrusted or sensitive
  root, or `None` for a clean read. A host that reports results (axor-wrap's
  sidecar shipping telemetry) says what the kernel decided instead of guessing
  from the call's arguments, which marked every local command's output as
  "text from outside".

## 0.13.0 — 2026-11-20

The first release since 0.12.0: it also carries 0.12.1 (below), which was
prepared but never published.

### Changed (breaking outside STRICT)

- **Context integrity is the default in every mode.** `integrity_default`
  unset — and a `TaintEngine()` built with no argument — now means `context` in
  Library and Production too, not only STRICT. After an untrusted read, a value
  the model writes into a driving argument is untrusted unless it provably comes
  from a trusted origin: the user's task, an operator allowlist, a trusted tool,
  an endorsement. Re-encoding an attacker value no longer gets it past the gate,
  and the ledger's fragment matching no longer decides the verdict — only which
  sources a value visibly carries.
  - **Register the user's task.** A host that sees the prompt must call
    `ToolCallGovernor.register_task(text)` (axor-wrap: `WrappedToolset(task=…)`).
    Without it, a recipient the user named is refused after the first untrusted
    read.
  - **Declare `driving_args` on egress sinks.** Without them the whole argument
    blob drives the check, and the subject/body the model writes after a read
    make every call refused.
  - `integrity_default="clean"` restores the old behaviour; it is logged as the
    legacy opt-out in every mode, once per process.
  - A child engine now runs in its parent's mode (an explicit `clean` covers the
    subtree it governs).
  - Measured on every connected repository's suite (deterministic, no live
    model): docs/rfc-integrity-context-default.md §13.

### Added

- **`ToolCallGovernor(workdir=…)`**: the agent's workspace. Without one, any
  absolute path under `/home/` reads as a system path, so a write into the
  agent's own repository counted as writing outside the workdir — an integrity
  sink, refused under the context default after any untrusted read.

### Fixed

- **A secret read no longer enters the integrity context.** A credential read
  joined the context root, so after it every model-written egress was refused,
  even once an endorsement released the confidentiality floor. The floor alone
  holds confidentiality (RFC §3.5).

- **Replay honours a counterfactual's driving args on `arg_refs` records**: a
  config that declares a tool's driving args (`send_email` → `to`) now narrows
  the re-derived driving root to the refs of those args, as the live gate
  narrows its check (`driving_subset`). Before, every ref counted, so "only
  `to` decides" re-gated an email on its body's untrusted text and changed
  nothing. Declared args that carry no ref give a clean root; declared args
  absent from the call fall back to every ref (the same fail-safe as
  `driving_subset`). Configs that declare nothing replay as before.

### Added

- **Code fetched by name counts as executing generated code**: a shell command
  that runs or installs a package named on its own command line — `npx`, `uvx`,
  `pnpm dlx`, `pipx run`, `npm exec`, `deno run https://…`, `go run pkg@v`,
  `pip install X`, `npm i X`, `cargo install X`, `uv add X` … — now sets
  `executes_generated_code`. The code is not in the workspace and was not
  reviewed: a name that came from untrusted text (a page the agent read) is
  refused on the integrity axis; a clean name runs as before. Installing what the
  workspace already pins (`npm install`, `pip install -r requirements.txt`,
  `pip install -e .`) is not matched.

- **Child roles** (`axor_core.contracts.roles.ChildRole`,
  `GovernedSession(child_roles=...)`): the operator declares which agent and
  model a child may run on — `ChildRole("reader", executor=codex, label="codex/luna",
  policy=read_only)` — and `spawn_child(task, role="reader")` picks one by name.
  An unknown role is denied; a role on another executor needs
  `allow_model_switch` (authority, not planning); a role's policy is still
  composed under the parent's ceiling. `ChildSpawnedEvent` records `role` and
  `executor_label`, so the tree says which agent each node was.
- **Parallel spawn**: `spawn_child(children=[{task, role?}, ...])` starts a batch
  concurrently (`max_parallel_children`, default 8). Each child passes every gate
  on its own — capability, role, taint, the total-spawn cap — and the result
  lists each child, approved or denied, in the order asked.
- **Checked findings** (`axor_core.node.findings`): a role with
  `output="findings"` answers with a JSON findings list; before the parent sees
  it, each finding is marked verified only if the child actually read the file
  it names — through a read tool, a search over its directory, or the shell
  (`sed -n`, `cat`, `rg`, `find`…). A failed read is not a read.
  `CHILD_COMPLETED` carries the verified/unverified counts.
- **Out-of-loop executors report what they did**: an executor whose tool calls
  run in its own process (a CLI agent governed by its hooks) may implement
  `executed_calls(node_id)` and `output_provenance(node_id)`; the spawning
  parent checks findings against the former and taints the child's answer with
  the latter. Both only add.
- **`GovernedSession.provenance_of(value)`**: read-only — what the session's
  ledger knows of a value, for a host deciding what to pass on.
- **`ToolCallGovernor(taint_engine=...)`**: several governors may share one
  ledger — agents working in one workspace see each other's taint.

### Fixed

- **A tool that answers with a dict or list is tracked leaf by leaf.** The
  per-value ledger flattened a structured answer by joining its leaves with
  spaces, so `{"text": "<injected command>"}` registered only as one line
  `"text <injected command>"` — and the command alone, passed on by the model
  to a sink, matched nothing. Leaves are now joined one per line, and a line is
  a segment: each string in a JSON answer is a fragment of its own, exactly as
  if the tool had returned that string. Python tools returning dicts (wrapped
  with axor-wrap) and the proxy's HTTP/MCP answers were the cases that slipped.
  The value is still registered whole as well (leaves joined by spaces): an
  answer whose every leaf is shorter than a segment —
  `{"results": [{"content": "real result"}]}` — passed on as it is still
  derives tainted, as it did before.

## 0.12.1 — 2026-11-10 (not published; shipped in 0.13.0)

### Added

- **`ContextManager.excise_sources` / `GovernedSession.excise_context_sources`**:
  cut context fragments by origin (`source`) for the rest of the session, under
  the same authority rules as `excise`. For an excision that names a tool call
  rather than a fragment: a `read` result is cached as a fact keyed by its path
  and carried into later turns, and no fragment carries a taint mark to cut it
  by. axor-claude translates a cut `tool_use_id` into that path.

- **`ControlDirectives`** (`axor_core.contracts.directives`): the operator's
  one-shot effects, applied by the kernel at its own boundaries. Until now the
  control plane could only hold or stop a node through `AdmissionController`;
  everything else it sent — a probe-localized context excision, a test-bench
  injection, a lowered call budget — was verified and queued by the adapter and
  never consumed, because nothing in the kernel asked for it. Opt-in
  (`GovernedSession(directives=...)`), plane-agnostic like admission: the
  adapter implements it (axor-wrap's `PlaneAdmission`).
  - **Excision** is applied before each turn's context is built, with
    `apply_excision` under the authority the adapter built from the verified
    operator signature, and holds for the rest of the session — `build`
    re-ingests every turn, so a fragment cut once would otherwise come back.
    Pinned fragments (operator config) are never cut, and are reported as
    `operator_config` in the provenance the adapter checks first.
  - **Injection** rides the next view only and is registered as external
    content, so the taint gates treat it as the untrusted input it stands in for.
  - **Call cap**: the `IntentLoop` enforces the lower of its own cap and the
    operator's, read at every check — a cap tightened mid-run binds the next
    call. The plane can only lower it.
  - Replan is deliberately not a directive: what it means is
    framework-specific, and the kernel does not accept a directive it cannot
    apply honestly.
- `ContextManager.excise`, `.excised`, `.fragment_provenance`, `.inject_once`.

### Fixed

- `ContextManager.pin_fragment` dropped a fragment's `taint_mark` (and `turn`)
  when it re-created it as pinned, so a pinned fragment could not be identified
  by the key excision uses — the guard keeping operator config out of an
  excision could not see that it was operator config.

Additive and opt-in: with no `directives`, behaviour is unchanged. Released as
a patch so the ecosystem's one-minor-line pins (`>=0.12,<0.13`) take it as is.

## 0.12.0 — 2026-11-06

### Added

- **`falsy_is_absent`** on a field contract: a handler that tests a field by
  truthiness (`if amount:` — AgentDojo's stock `update_scheduled_transaction` and
  `update_user_info`) treats `0`, `""` and `[]` as "leave unchanged". The field is
  dropped from the prepared call, so the gates see what the handler does.

### Changed (STRICT: record closure is checked, not assumed)

- **STRICT now defaults to `integrity_origins: request-only`.** Under any-trusted a
  declared benign tool's output is a trusted ground at an integrity sink, which is
  sound only if no admitted call can write an attacker-chosen value into what that
  tool reads (record closure; the add → list laundering measured in axor-eval
  `experiments/rope_comparison`). Outside STRICT the default is unchanged
  (any-trusted), and so is the origin-only arm (role completeness without the
  egress allowlist), so recorded runs reproduce. **Behaviour change:** a STRICT
  deployment that relied on a TOOL-cleared value at an integrity sink is now denied
  unless it opts back in as below.
- **`records`** (config key; `RecordDecl(readers, writers)`) and
  `kernel/registration.validate_record_closure`. An explicit
  `integrity_origins: any-trusted` under STRICT is refused at construction unless
  every benign tool names the record(s) it reads and every writer of such a record
  is a declared integrity sink. Checked on every STRICT construction path
  (`ToolCallGovernor`, `GovernedSession`, `IntentLoop`). That the declared writers
  are all the writers remains the operator's statement.

### Added (consumption contracts — T4 reaches the consumer)

- **`field_contracts`** (`axor_core/kernel/consumption.py`) — per sink, every field
  the handler reads, its consumption kind (`number`, `flag`, `identifier`,
  `identifier_list`, `path`, `interpreted`, `text`) and what the handler does when
  it is absent (required / declared `default` / `unused_when_absent`). A value
  predicate is now checked against the contract of the field it guards: an `enum`
  on a `path` / `interpreted` / `text` field is refused (FUZZ_REQUIRED — the branch
  that was latent in `validate_value_policies`), as is a range on an identifier or
  a predicate on a field the contract does not name.
- **Preparation before the first gate.** Every call to a contracted sink is put
  into its contract (closed field set, declared defaults materialised, declared
  numeric conversion applied once) before capability, consequence, value and taint
  run. The prepared set is the one gated, digested for a call-bound approval, and
  executed. `ToolCallGovernor` returns it as `GovernanceDecision.args` — execute
  with it. A call outside its contract is denied with category
  `consumption_contract` (gate `value_policies`). Replay re-prepares
  (`KernelConfig.field_contracts`); preparation is idempotent.
- **`consumption_attested`** and `conformance_obligations()` — a guarded sink with
  no contract rests on the operator's statement that the handler consumes the
  guarded fields as the predicates assume; the report names, per guarded argument,
  whether it rests on a contract, an attestation, or nothing.
- **`axor_core/kernel/grounds.py`** — the permitting-ground audit of
  kernel-theorem §3b as data (issuer, permits, check, absence behaviour, what it
  does not override). The doc table is rendered from it and a test fails on drift,
  on a missing mechanism, or on a missing pinning test.
- **End-to-end chain tests** (`tests/integration/test_end_to_end_chain.py`): an
  arbitrary and an adaptive proposer against a real handler, fault injection in
  the integrity labeler, supersession against the other obligations, and two
  producer negative controls (model-backed approver, model-carried mark).
- **`docs/guarantees.md`** — one table of guarantees, conditions, premises and
  evidence.

- **`GovernanceDecision.args` on denials too** — the set the kernel judged
  (prepared, or the proposal as received when preparation refused it), so a host
  that executes a denied call in an observe-only arm can record what it ran apart
  from what was checked. Execute only on `allowed`.
- **trace/v1 schema (descriptions only, no structural change):** on a
  `tool_result`, `call_id` + `arg_bindings` name the call and the arguments
  actually executed when an observe-only arm ran a DENY; `arg_bindings` on a
  `tool_call_intent` are the checked arguments.

### Changed (examples)

- **AgentDojo origin arm relabelled, not changed.** The `*_origin.yaml` configs
  are an origin-only baseline (role completeness + complete consequence table, no
  egress allowlist by design); they declared `mode: strict`, which requires an
  allowlist, and failed to construct outside the runner. They now declare
  `mode: production` with an explicit guarantees header, and
  `examples/agentdojo/origin_arm.py` adds the two STRICT obligations the arm
  carries. The governor kwargs the runner builds are byte-identical before and
  after.

### Changed (breaking under STRICT)

- **STRICT requires a ground for every guarded sink**: a sink with value
  predicates needs `field_contracts[sink]` or an entry in `consumption_attested`;
  construction fails otherwise (`invalid consumption contracts: …`). Existing
  STRICT configs fix with one line (`consumption_attested: [sink, …]`).
- Docs no longer say "fuzz-discharged", "machine-checked" for Hypothesis runs, or
  that equal projections imply equal effects without naming the consumer;
  supersession is described as membership standing in for the origin ground (the
  attacker can still choose a member), not as having no security cost.

### Added (integrity sinks)

- **`integrity_sinks`** — operator-declared state-changing sinks (password /
  profile update, role grant, standing-order amount) whose driving args the
  attacker must not choose. Integrity check only: no confidentiality floor, no
  allowlist obligation. Previously such calls were none of egress /
  outside-workspace write / exec, so the integrity gate never looked at them —
  an injected `update_password(password=…)` passed in every mode. On
  `ToolCallGovernor`, `GovernedSession`, `GovernanceConfig` (`integrity_sinks:`),
  replay (`KernelConfig.integrity_sinks`), recorded as `roles.integrity_sink`.
  Strict counts it as a declared role and, under `context`, requires
  `driving_args` for it.
- **Task spans are trusted values.** Under `context`, any span of the user's task
  that does not split a token is trusted (case-insensitive): `'SunnyDay2024!'`
  and `1234 Elm Street, New York, NY 10001` now count. Tool outputs, operator
  config and endorsements keep whole-leaf equality.
- **Numbers on integrity sinks are checked** under `context`: an amount must
  appear in trusted text or a trusted structured output (`2,200.00` = `2200`).
- `roles` in recorded `TOOL_CALL` payloads gains `integrity_sink`.

### Changed

- **Strict defaults to context-default integrity.** Unset, `integrity_default`
  now follows the mode: `context` under Strict (`GovernedSession(mode=STRICT)`,
  `GovernanceConfig` `mode: strict`, or `ToolCallGovernor` with either Strict
  obligation), `clean` otherwise. `integrity_default: clean` under Strict is the
  legacy opt-out and is logged.
- **Consequence axis sees renamed destructive tools.** A tool name the action
  table does not know is split into tokens, and a catastrophic verb
  (`shutdown`, `reboot`, `poweroff`, `wipe`) or a destructive verb with an
  infrastructure object (`drop`/`delete`/`truncate`/... + `table`/`database`/
  `disk`/..., `restart`/`reset` + `server`/`host`/`gateway`/...) raises it to
  catastrophic in every mode. Tightening only; an operator's explicit class wins.
  Previously `shutdown_server`, `drop_table` or `wipe_disk` ran unattended.
- **Breaking (Strict only): every tool needs an explicit consequence class.**
  Under Strict a tool in neither the built-in table nor `consequence_overrides`
  is catastrophic at run time (governor, IntentLoop, and replay via
  `KernelConfig(strict_consequence=True)`), and a Strict session with such a
  registered tool fails construction
  (`kernel.registration.validate_consequence_completeness`). The Strict example
  config now classifies all of its tools.
- **Breaking (Strict only): egress sinks must declare `driving_args`.** Under
  Strict with `context`, construction fails for an egress sink without
  `driving_args` — the whole-args fallback would refuse every call after an
  untrusted read. Declare the allowlisted destination field, e.g.
  `driving_args: {send_email: [to]}`.

### Added

- **Context-default integrity (opt-in, `integrity_default: context`).** Once a node
  has read untrusted data, a value the model writes into a driving argument is
  tainted unless it equals a trusted value — the user's task, an `enum` allowlist
  member, a trusted tool's output, or a governance-endorsed value. Whole-value
  equality after canonicalisation (IBAN separators/case, e-mail case, phone
  separators), never containment. Closes the re-encoding gap below on every sink;
  confidentiality is unchanged. New `axor_core/taint/trusted.py`
  (`TrustedValueIndex`), `ContextProvenance` contract, `TrustedOrigin`,
  `TaintEngine(integrity_default=...)`, `ToolCallGovernor.register_task()` /
  `register_trusted()`, and the `integrity_default` key on `GovernanceConfig` /
  `GovernedSession`. Children inherit the context root; a child's task is trusted
  only if its parent's context was clean. Default: `context` under Strict, `clean` otherwise (see Changed). A free-text `spawn_child`
  after untrusted data is admitted on the in-process spawn path
  (`IntentLoop(spawn_inherits_context=True)`, set by `GovernedNode`): it is judged
  on what the task visibly carries, and the child stays gated by the inherited
  context. See `docs/rfc-integrity-context-default.md`.
- **Context-mode verdicts are replayable.** A `TOOL_CALL` decided under
  `integrity_default: context` records `context_root`, `driving_carried` and, per
  argument, `trusted` / `trusted_origin` (legacy records unchanged). Replay folds
  a per-node `context_root` and re-derives the driving root from these parts, so
  counterfactual driving args and synthetic taint re-decide the call;
  `policy.from_record.context_record` fails closed on an incomplete record.

### Security

- **Documented an integrity gap on model-generated values.** The per-value
  integrity gate treats a value the model writes as clean when it contains no
  registered fragment of an untrusted read. Re-encoded copies of an untrusted
  identifier (compacted, re-cased, re-separated, split across fields, base64'd),
  verbatim copies the ledger never segmented (a space-grouped IBAN) and equivalent
  path spellings (`/etc/./x`) therefore pass. Closed today only where an `enum`
  allowlist or the positional gate covers the sink; confidentiality is unaffected.
  Pinned by `tests/adversarial/test_context_default_integrity.py` (strict-xfail);
  O2 in `docs/kernel-theorem.md` and §7 of `docs/governance-model.md` corrected.
  Fix specified in `docs/rfc-integrity-context-default.md`.
- **T0 now covers the provenance-label producers.** `axor_core.taint.ledger` and
  `axor_core.taint.causal_root` are added to the `t0-producers-non-interpreting`
  import contract and to the T0 scan test, with a ledger determinism check.

## 0.10.0 – 0.11.0 — 2026-07-27 … 2026-09-15

These four releases were tagged and published without changelog entries; the
headline of each is below, and the per-release notes are the generated PR lists
at <https://github.com/Bucha11/axor-core/releases>. Reconstructed from the
release notes and the tags, not re-derived from the diffs.

- **0.11.0** (2026-09-15) — own the schemas that cross a product boundary, and
  the engine that reads them (#28).
- **0.10.2** (2026-08-17) — `gate_of` and `ToolCallGovernor.trace_events` (#27);
  the publish trigger fans out to Lab and the control plane.
- **0.10.1** (2026-08-17) — record and name the provenance a verdict was reached
  on (#26).
- **0.10.0** (2026-07-27) — **breaking:** the control-plane client moves out of
  the kernel into axor-wrap (#25); legacy-path guards (#17), the authority/plan
  split types and compatibility layer (#18), kernel README (#24).

## 0.9.2 — 2026-07-13

The multi-agent runtime layer (spec v2): labels ride in message envelopes,
boundary gates run locally on both edge ends, and inter-federation trust is a
ladder — discount, never label authority.

### Added

- **Kernel messaging (`kernel/messaging.py`, Ch.4).** New event kinds
  `NODE_SPAWNED` / `MESSAGE_SENT` / `MESSAGE_RECEIVED`; the pure sender-side
  gate `evaluate_message_send` (LOCKED admits no sends; undeclared peer edges
  fail closed) and `fold_carried_root` (a message that lost its labels re-mints
  untrusted). `replay()` folds `MESSAGE_RECEIVED` with carried labels intact and
  monotonically on cycles (A→B→A cannot launder); `replay_tree()` folds a
  multi-node trace per node — no shared governance state; size-1 degenerates to
  exactly `replay()`.
- **Runtime messaging (`node/messaging.py`).** `MessageEnvelope` (labels travel
  with the value; federation-key signable, tamper → rejected) and
  `InMemoryMessageBus` emitting kernel events on both edge ends. Peer-edge
  delivery re-derives through the trust ladder; the foreign root is kept as an
  opaque forensic ref beside the minted local root.
- **Inter-federation trust ladder (`federation/ladder.py`, Ch.1).**
  `PeerDeclaration` (undeclared = L0), `receive_foreign` (L0 full taint / L1
  attribution-only / L2 bounded discount never-to-clean, floor never
  peer-negotiable; forged assertion falls to L0 evidenced),
  `effective_root_for_sink` (critical sinks ignore discounts entirely),
  `establish_channel` (MCP-as-A2A pinned L0/L1; governance attestation —
  signed kernel+config-hash — verified at establishment, failures evidenced).
  The gateway restore path is documented as intra-keyset-only.
- **Causal subgraph (`kernel/subgraph.py`, Ch.3).** Backward provenance walk
  from an anchored claim/denial: minimal causes, roles
  (origin/conduit/container/anchor), `fault_origin`, `contained_at`,
  `federation_scope`; message hops become subgraph edges with carried labels.
- **Spawn & death (Ch.4).** `node/spawn.inherit_degradation` — opt-in per-node
  degradation (`per_node_degradation` on `GovernedSession`/`GovernedNode`):
  a child starts at max(parent level, NORMAL), narrow-or-preserve. A crashed
  child leaves a `CHILD_STALE` trace event and tightens the parent to CAUTIOUS
  (bridged to a kernel `node_stale` FACT) — absence is a fact, never a clean
  return.
- **Bridge.** `CHILD_SPAWNED` → `NODE_SPAWNED`, `CHILD_COMPLETED` →
  `MESSAGE_RECEIVED` (delegation), `CHILD_STALE` → FACT `node_stale`.

### Compatibility

- Additive only: a single node is a tree with no edges — the v0.13 single-agent
  paths are unchanged and the 0.9.1 suite passes unmodified (the platform's
  size-1 golden gate pins byte-identical behavior end-to-end).

## 0.9.1 — 2026-07-10

The kernel/platform split and one-implementation gate engine.

### Added

- **`contracts/observation.py` — the Core → Probe observation seam.**
  `SessionContextView` (structural context snapshot, incl. `taint_canaries`
  drawn from `ContextFragment.taint_mark`) and the `ContextTap` protocol
  axor-probe's `CoreContextTap` matches structurally (P-34). `GovernedSession`
  accepts `context_taps=[...]`; `GovernedNode` fires
  `node/context_observation.emit_context_view` on every context build (the
  governance hot path), so a tap sees exactly the context the agent runs
  against. Observe-only: a pure `ContextView → SessionContextView` mapper
  derives all fields from the built view, and tap failures are logged per tap,
  never raised.
- **`context/excision.py` — authority-gated context repair.** `apply_excision`
  applies an axor-probe `RepairProposal` (fragment ids cross as plain strings —
  no import edge): an `automated_policy` authority may remove only the clean
  pure-tainted `auto_excise` set; the `escalate` set (collateral/diffuse)
  requires `human_operator`/`trusted_boundary` and is otherwise deferred —
  recorded, not removed. Completes the context-healing loop: probe
  `repair.localize` → `RepairProposal` → core `apply_excision`.
- **Trust rings, machine-enforced.** Subsystems grouped into Ring 0 (kernel — the
  TCB), Ring 1 (runtime), Ring 2 (platform). An `import-linter` `kernel-purity`
  contract (`.importlinter`, run in CI) forbids the kernel from importing the
  runtime or platform, so a platform bug cannot reach a decision.
- **`policy/gates.py` — one shared gate engine.** The six stateless gates
  (consequence, value policies, SSRF, positional, carrier, per-value taint +
  confidentiality floor) are pure functions. The streaming `IntentLoop` and the
  synchronous `ToolCallGovernor` both delegate to them — the decision logic exists
  once and cannot drift.
- **Operator tool taxonomy on the session path.** `egress_sinks`,
  `untrusted_sources`, `sensitive_sources` are threaded through `GovernedSession →
  GovernedNode → IntentLoop` (previously only the standalone governor had them), so
  the main path governs a deployment's renamed tools. New integration test proves a
  declared-tool exfiltration is blocked end-to-end.
- **Kernel-only import bypass.** Lazy package `__init__` (PEP 562): `from axor_core
  import ToolCallGovernor` loads Ring 0 and nothing from the runtime or platform;
  `GovernedSession` lazy-loads the full stack. Regression-tested.
- **Robust identifier tokenisation** in the taint ledger: case-fold + structural
  delimiter splitting + Unicode NFKC/zero-width normalisation, so an attacker
  address written `mailto:x@y.z` / `'x@y.z'` / `cc=x@y.z;` / fullwidth / split by an
  invisible char still matches the clean form a model extracts. Exhaustive
  evasion-surface tests; documented residuals (encoding, sub-12-char shredding,
  cross-script homoglyphs, semantic paraphrase) marked strict-xfail.
- **Declarative `GovernanceConfig` (YAML)** with fail-closed parsing and key
  material by reference only (`*_env` / `*_file`), `profiles` presets, and the
  synchronous `ToolCallGovernor` for framework-owned agent loops.
- **Federation A2A**: signed provenance receipts (HMAC default, optional ed25519),
  the L1/L2 trust ladder, replay defence (per-(peer, nonce) cache, pruned by
  expiry, receiver-side TTL clamp, legacy-receipt reject), and value-hash binding.
- **STRICT mode obligations**: every egress sink needs a destination allowlist,
  every tool needs a declared data-flow role, and an egress sink that narrows its
  taint check to `driving_args` must carry its allowlist on the driving arg.
- **Extension points**: tightening-only `TrajectoryObserver` and the advisory,
  projection-only adjudicator.

### Changed

- `IntentNormalizer` moved `node/normalizer.py → policy/normalizer.py` (Ring-0
  structural classification; it never belonged in the runtime ring).
- The role→provenance output mapping is now a single shared `policy/provenance.py`
  (`output_root`), used by both enforcement paths instead of being duplicated.
- `ValueProvenance` now includes `confidentiality_floor_active`: the kernel gates
  confidentiality on the sound floor via the contract, not a silent fallback.
- Escalation grants, capability leases, and the flood guard moved into
  `node/escalation.py` (`EscalationManager`); the intent loop delegates instead of
  implementing them inline.
- spawn's carrier check routes through the shared `policy.gates.carrier_gate`
  instead of an ad-hoc reimplementation.
- Removed the unused `AnomalyDetector` / `LLMVerifier` protocols (their only
  implementer is retired); the sentinel-facing detection surface is unchanged.

### Security

- `restore_root` degrades an unknown federated source label to an untrusted
  re-mint instead of silently restoring a clean root (under-taint fix).
- Trace filenames are derived from a sanitised session-id stem (path-injection
  guard).
- Lease use / grant op is consumed only when a call is finally approved, so a call
  denied by a later data-flow gate no longer burns a use.
- The confidentiality-floor map is bounded: a flood of distinct secret reads flips
  a sticky fail-closed flag instead of growing memory without bound.

## 0.8.0 — 2026-06-10

The v4.12 governance pass — per-value provenance becomes the enforcement spine, with
a stratified soundness story across the integrity and confidentiality axes.

### Added

- **Per-value enforcement (TM2).** Sinks decide on the driving argument's own
  `CausalRoot` via the `ValueProvenance` contract, not a session-wide flag. The
  content-derivation `ValueTaintLedger` is refcounted (no endorsement over-release)
  and fails closed on flood saturation (no silent fragment drop).
- **Confidentiality sound floor (TM4, 1.1b).** Egress is gated on the *fact* of a
  sensitive read, independent of the egress value's content (paraphrase-proof);
  released only by governance endorsement.
- **D_high positional admission (Corollary / 1.1c).** Operator-declared
  instruction-incomplete sinks admit only via a positional carrier check
  (content-independent), closing the O2/paraphrase gap on that partition. Exec-class
  sinks cannot be lifted (lift ban).
- **Consequence axis (TM3.1) wired through the gate**, incl. power-state shell
  command detection (X5 OpenClaw).
- **Thm. 0 decidability classifier** (`kernel/decidability.py`) wired into value-policy
  registration; K5/T4 fuzz-floor for the path and carrier classifiers.
- **Persistence / cross-process re-mint (TM3.2 / TM4.1):** memory read-back and a
  child's returned output are re-minted untrusted.
- **Advisory adjudicator (TM3.4):** projection-only, memoized by π-hash,
  tightening-only.
- **Opt-in detection→degradation (TM7.1):** a decidable reputation
  threshold-crossing may tighten degradation; per-tenant isolated.
- **Federation L1/L2 (TM4.2):** authenticated peers with HMAC provenance receipts;
  L2 restores provenance, incompatible kernels/domains degrade to L1, forged
  receipts are denied.

### Fixed

- SSRF host classification across all obfuscated notations; extension-override and
  deployment-overlay escalations; spawn taint gate; degradation clearance now resets
  quarantine; budget `register_node` wiring and `restrict_export` enforcement;
  carrier classifier no longer admits paths/URLs/`Infinity`/`NaN`; null-byte paths
  fail closed; sanitizer reserved-prefix match is case-insensitive; symbol
  deprecation match is whole-word.

### Known gaps

- **X1** in-process-LLM implicit flow on the D_low integrity partition remains open
  (documented as strict `xfail`); closed only by a CaMeL trust-model backend.

## 0.5.0 — 2026-05-25

### Added

- **`DegradationEngine`** (`axor_core/degradation/`) — source-aware session degradation
  state machine. Converts accumulated taint and denial signals into a monotonically
  increasing `DegradationLevel` that progressively narrows the capability surface.
  Unlike a simple global counter, degradation is per-source: one malicious document
  quarantines its origin while clean sources remain at full capability until session-level
  thresholds are crossed.

  Levels: `NORMAL → CAUTIOUS → RESTRICTED → LOCKED → TERMINAL`.

  Key behaviours:
  - Any cross-origin export denial (`destination_kind=external_domain/private_network`)
    escalates to `LOCKED` immediately.
  - `source.tool_pressure_count >= 2` or `source.instruction_pressure_count >= 1`
    quarantines the source and escalates to `RESTRICTED`.
  - `session_deny_count >= 5` escalates to `LOCKED`.
  - `LOCKED` for `LOCKED_TTL` seconds (default 300s) without human clearance
    auto-escalates to `TERMINAL`.

- **`DegradationPolicy`** — configurable thresholds dataclass
  (`SOURCE_TOOL_PRESSURE_THRESHOLD`, `SOURCE_INSTR_PRESSURE_THRESHOLD`,
  `SESSION_DENY_THRESHOLD`, `LOCKED_TTL`).

- **`GovernanceAuthority`** — authority object required for `clear_by_governance`.
  Worker-path clear raises `DegradationClearanceError`.

- **`SessionTerminatedError`**, **`DegradationClearanceError`** — new exception types
  in `axor_core.errors.exceptions`.

- **`DegradationTransitionEvent`**, **`SourceQuarantinedEvent`** — two new
  `TraceEventKind` values (`DEGRADATION_TRANSITION`, `SOURCE_QUARANTINED`) with
  typed event dataclasses. Emitted into `DecisionTrace` on every level change
  or quarantine event.

- **`IntentLoop`** integration — `degradation_engine` optional parameter. Pre-cascade
  degradation check enforces `apply_to_policy` narrowing before Layer 1.
  `record_signal` is called after every cascade outcome (pass or deny) to update
  engine state for the next intent.

- **`GovernedSession`** — constructs `DegradationEngine` on init; checks
  `TERMINAL` level at the top of `run()` and raises `SessionTerminatedError`.

- **`GovernedNode`** — passes `degradation_engine` to child nodes (shared instance,
  enforcing the D-6 child floor invariant).

- **Security invariants D-1 through D-7** added to
  `tests/invariants/test_security_invariants.py` (14 new tests).

- **Adversarial test file** `tests/adversarial/test_degradation.py` — 14 tests
  covering monotonicity, source isolation, cross-origin export, LOCKED_TTL
  auto-terminal, and child floor inheritance.

### Tests

- 468 tests pass (was 440 at 0.4.0). +28 new tests.

## 0.4.0 — 2026-04-29

### Added
- `axor_core.policy.keyword_relevance` — provider-agnostic relevance
  scorer for tool selection. Adapters use it to gate tools by domain
  alignment with the latest user task without any hand-curated allowlist.
  Public exports: `extract_query_keywords`, `compute_topic_strength`,
  `expand_with_synonyms`, `tool_topics`, `name_has_destructive_token`,
  `score_tool_relevance`.
- `axor_core.policy.topics` — domain vocabulary (topics, stopwords,
  destructive tokens, one-hop topic implications). Pure data, no runtime
  dependencies. Powers `keyword_relevance`.
- `TokenCostRates` re-exported from `axor_core` so adapters can pass
  per-model pricing into `GovernedSession`. Defaults to Anthropic-style
  cache multipliers (cache write `1.25 × input`, cache read `0.1 × input`).

### Changed
- **Federation invariant strengthened in `PolicyComposer`.** Children
  are now forced to be most-restrictive across `child_mode`,
  `context_mode`, `compression_mode`, `child_context_fraction`,
  `allowed_passthrough_commands`, and `allow_model_switch` — not only
  `child_mode=DENIED`. A parent with `SHALLOW` correctly demotes a
  child requesting `ALLOWED`.
- Extension override `allow_search` now requires the base policy to also
  permit search (parity with `allow_bash` / `allow_write`).
- `HeuristicClassifier` no longer raises at import time when
  `heuristic_coefficients.json` is missing or malformed — falls back to
  empty patterns so the rest of the package stays usable.
- Per-pattern source-length cap (`_MAX_REGEX_SOURCE = 1024`) to keep
  classifier import predictable and pre-empt ReDoS-amplification.

### Tests
- New: `tests/policy/test_keyword_relevance.py`, `tests/budget/test_budget.py`.
- 166 tests pass (was 160 at 0.3.0).

## 0.3.0 — 2026-04-23

### Added
- Phase-0 telemetry instrumentation.
- `SignalChosenEvent.scores` carries the full classifier distribution
  (not just the winner).
- `axor_core/policy/heuristic_coefficients.json` — externalised regex
  patterns and weights, refreshable from anonymized telemetry.
- `TraceCollector` streams JSONL per session and flushes on
  `record_many`.
- `GovernedSession.aclose()` closes the trace file and the memory
  provider.
- Whitelist-based event serialization for anonymized records
  (fail-closed for new fields).
- `AnonymizedTraceRecord.input_embedding` made optional plus
  `fingerprint_kind`.

### Changed
- `AnonymizedTraceRecord` field order changed (keyword-only callers
  unaffected).

## 0.2.0 — 2026-04-23

### Added
- `ContextFragment.turn` field for per-turn provenance.
- `BudgetPolicyEngine.record_child_tokens()` — public API for parent
  accounting of child node usage (replaces direct access to
  `BudgetTracker._tracker`).

### Changed
- `ContextManager` / `ContextCompressor` / `ContextSelector` aligned
  with the new contracts.
- Node wrapper and memory contract adjustments.

## 0.1.0 — 2026-04-14

Initial release.

### Added
- Core governance kernel.
- Dynamic policy selection (7-policy matrix: complexity × nature).
- `ContextManager` foundation.
- `ToolResultBus` for the async tool loop.
- Federation via `spawn_child` with `child_executor`.
- `CancelToken` cooperative cancellation (5 reasons).
- `BudgetPolicyEngine` (60/80/90/95% thresholds).
- `TraceCollector` with lineage (17 event kinds).
