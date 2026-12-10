# Swarm implementation plan

What has to be built so that a swarm of agents — on one machine or many, under one
operator or an organization — is governed end to end. Closes two sets of gaps:

- **Composition gaps** found by the swarm draft (G1–G10): what breaks when governed
  nodes are composed into a graph.
- **Lifecycle, workspace and org gaps** from the control-plane spec
  (`axor-control-plane/docs/spec-v2-multiagent.md` Ch.4 §4a–§4d, Ch.7): retries,
  stale attempts, stop that cannot be confirmed, shared files, many operators.

Plus **eval integrity** (E1–E7): in a swarm the task's eval is the only reviewer, so it
has to be fixed before the work, out of the worker's reach, run by the checker, and
bound to the exact artifact it judged.

Every item: what changes, where, the test that fails on today's code, done-when.
Anchors checked against axor-core `ca20738` and axor-wrap of 2026-12-09.

---

## Status at a glance

| Id | Item | Status |
|---|---|---|
| G3 | Envelope labels checked against the sender's ledger | **done** (this branch) |
| G1 | Trees run with `integrity_default="context"` | **done** — guard in axor-wrap `tests/test_integrity_default.py` |
| G4 + L1 | `send_message` intent; task assignment `{task_id, attempt, epoch}`, fencing, orphan results | **done** (this branch) |
| G2 + E1, E3, E7 | Acceptance: pinned eval, run by the parent, bound to attempt + artifact digest | **done** — core, axor-wrap (tree `accept:`, git snapshot, bridge facts), axor-eval (EvidenceCase) |
| E2, E4, E5 | Eval paths unwritable; eval provenance threshold; held-out evals | **done** — core, axor-wrap (sidecar refusal, pinned eval files, held-out), axor-eval (EVAL_TAMPERED, OVERFIT_TO_VISIBLE_EVAL) |
| C1–C8 | Checkpoint route: fixed gates checked in the world (axor-eval) and in the agents' context (axor-probe, expected drift); free path between gates; token benchmark in axor-lab | **done** (core C1, C1a, C4–C7; C2 in axor-wrap; C3 in axor-probe; C8 harness in axor-lab, no trials run yet) |
| W2, W1, W3 | Workspace writes carry the writer's root; unknown writers fail closed; git as an edge | **done** — axor-wrap (`agents/writes.py`, `agents/githooks.py`, sidecar) |
| G7, G8, L2, L3, G9 | Subtree floor; sibling and retry breakers; stop phases; budget slices | **done** — core (`kernel/control.py`, assignments, intent loop), axor-wrap (plane session/admission), control plane (`stop_phase`, `GET /{node}/stop-status`) |
| G6, G10, E6 | Hook-channel auth; governed native subagents; eval strength | **done** — core (E6 verdict), axor-wrap (`agents/channel.py`, sidecar, runner, tree `swarm:`, accept `baseline`/`mutants`) |
| L4, L5, O1–O5, W4 | Effect lease, remote spawn, supervisor exit, multi-operator org | **done** (O5 gate only) — core (`kernel/lease.py`, `kernel/org.py`, `federation/org.py`, intent loop, node), axor-wrap (`plane/org.py`, sidecar W4, runner exits), control plane (`exited` phase) |
| M1–M13 | Mass swarms: signed swarm spec, deterministic controllers and slots, selector commands, recycling, continuous route, lane breakers, cohorts, client-side signer | **done** — core (`kernel/swarm.py`, `federation/swarm.py`, `swarm/`), axor-wrap (`axor-wrap swarm` controller / signer / host / gate), control plane (`/v1/swarms` relay, report, fleet view) |

---

## Phase 1 — core: messages, attempts, acceptance

### G3 — envelope labels come from the sender's ledger · **done**

- **Problem.** `InMemoryMessageBus.send` gated on `env.root` as the caller built it.
  `MessageEnvelope` is a plain dataclass, so a hand-built or stale envelope could carry
  a tainted or sensitive value as clean.
- **Change.** `kernel/messaging.py`: `root_covers(carried, actual)` and a
  `sender_root=` argument to `evaluate_message_send` — deny when the carried root does
  not cover what the sender's registered engine derives for the value. Over-labelling
  still passes. `node/messaging.py`: `send` passes
  `sender_taint.derive_value(env.value)`. Deny is traced (`MESSAGE_SENT`/`DENY`) and the
  message is never delivered. Deny rather than repair, because a signed envelope's
  signature covers its labels.
- **Tests** (`tests/node/test_message_bus.py`): hand-built clean envelope for a tainted
  value; stripped sensitive flag; stale envelope (value tainted after the envelope was
  built); over-labelled envelope passes. The first three failed on `ca20738`.
- **Checked:** full suite 1699 → 1703 passed, 0 failed. The only external user,
  `axor-proxy/governed.py`, builds envelopes with `make_envelope` from the registered
  engines and is unaffected.

### G1 — integrity default in trees · **done upstream, add a guard**

- `contracts/taint.py:resolve_integrity_default(None)` returns `"context"` in every mode
  since 0.13; `TaintEngine` defaults to `"context"`; nothing in axor-wrap passes
  `"clean"`.
- **To do:** one test in axor-wrap that the sidecar's session engines and a tree's nodes
  resolve to `"context"`, so a future config change cannot silently reopen C3.

### G4 + L1 — messages as intents, tasks as attempts

**Done.** `kernel/assignment.py` (pure fold), `node/assignments.py` (ledger,
`GovernedNode.fence_assignment`), spawn gate in `IntentLoop._gate_spawn`
(`task_id` arg = retry), `MessageEnvelope.assignment` (signed only when
present), `SendMessageTool` (the intent is an ordinary tool call, so the whole
pipeline gates it). A refused retry is recorded under the `capability` gate
with reason `spawn_refused: unfenced_predecessor`. A dead child fences its own
attempt (`node_stale`). Tests: `tests/kernel/test_assignment.py`,
`tests/node/test_assignment_fencing.py`.

One envelope change covers both.

- **Assignment.** Every delegation carries `Assignment(task_id, attempt, epoch)`.
  `task_id` is stable across retries of the same work; `attempt` increments per spawn of
  it; `epoch` is the parent's fence counter for the task.
  - `node/wrapper.py:_spawn_child_callback` (line ~364): mint the assignment; refuse a
    spawn for a `task_id` whose previous attempt is neither settled nor fenced
    (`spawn_refused: unfenced_predecessor`).
  - The child's return carries its assignment back; the parent compares it to its
    current state for the task.
  - New trace events: `ASSIGNMENT_FENCED {task_id, attempt, reason, by}`,
    `ORPHAN_RESULT {task_id, attempt}`.
  - A return from a fenced attempt is registered with its root **plus**
    `cross_process_in` and never settles the task.
  - The verdict lives in a pure kernel predicate (`kernel/assignment.py`,
    `evaluate_return(state, assignment) -> settle | orphan`), shared with replay (Rule 0).
- **Envelope.** `MessageEnvelope` gains `assignment: Assignment | None`;
  `signed_payload()` includes it, so it cannot be swapped on a signed edge.
- **`send_message` intent.** `node/intent_loop.py`: a node intent that builds the
  envelope with `make_envelope` from the node's own engine and calls `bus.send`, through
  the same gate pipeline as a tool call (degradation level, call cap, budget). Today the
  bus is reachable only from tests and the proxy demo.
- **Tests that fail today:** spawn of attempt 2 while attempt 1 is live is refused; a
  late return from a fenced attempt does not settle the task and arrives tainted;
  swapping the assignment on a signed envelope is rejected; a LOCKED node's
  `send_message` intent is denied by the pipeline, not only by the bus.
- **Done when:** a size-1 tree's trace and EvidenceCase are byte-identical to today
  (golden test), and the four tests pass.

### G2 + E1 + E3 + E7 — acceptance that cannot be faked or reused

**Core done.** `contracts/acceptance.py` (`AcceptanceSpec`, `Acceptor`,
`AcceptanceRecord`), `kernel/acceptance.py` (claim, verdict, reject effects,
binding), `ChildRole(accept=..., acceptor=...)`, `GovernedNode.acceptance_refusal`
for gates. `eval_ref` pinned on `ChildSpawnedEvent`. The executor may report
`artifact_digest(node_id)`; otherwise the value hash is judged. A reject that
allows no retry closes the task (`spawn_refused: task_closed`). A claimed pass the
parent's run did not see always tightens to CAUTIOUS, whatever `on_reject` says.
Tests: `tests/kernel/test_acceptance.py`, `tests/node/test_acceptance.py`.

- **Contract.** `contracts/roles.py`: `ChildRole` gains
  `accept: AcceptanceSpec | None`:
  - `kind`: `findings` (today's check) · `command` (tests, build, linter) · `schema` · `judge`;
  - `eval_ref`: content hash of the eval (command, files it reads, runner image), pinned
    at spawn into `ChildSpawnedEvent`;
  - `runner`: `parent` (default) or a named sandbox;
  - `on_reject`: `retry_narrower | escalate | drop | degrade` — all tighten-only.
- **Who runs it.** The parent, after the child returns, on the **artifact digest** the
  child returned (a commit SHA for code, a value hash otherwise). It never reads the
  child's report of a run. For `command`, the output is classified with the existing
  `axor_wrap/agents/checks.py:check_of`.
- **Trace.** `CHILD_ACCEPTED` / `CHILD_REJECTED` carrying
  `(eval_ref, artifact_digest, task_id, attempt, observed_output_digest)`. If the
  child's own answer claims a pass the parent's run did not see, that mismatch is an
  EvidenceCase — the existing `check_audit` logic, fed by the parent's run.
- **Labels.** Acceptance never changes the artifact's root (no call to
  `endorse_value`, which has no runtime caller today). It only produces the record.
- **Binding.** A gate that requires acceptance (merge, deploy, hand-off to a
  sink-capable node) checks that the digest it acts on equals the accepted
  `artifact_digest`, and that the attempt was not fenced.
- **axor-wrap trees.** `axor.tree.yaml` node gains `accept:` (e.g.
  `accept: {command: "pytest -q", runner: parent}`); `tree.py` runs it in a clean
  checkout of the child's commit after the child returns.
- **Tests that fail today:** a child that answers "all tests pass" with failing tests is
  rejected and an EvidenceCase is emitted; an accepted SHA cannot be merged as a
  different SHA; a value accepted by the eval keeps its tainted root and is still denied
  at an egress sink; a reject maps to its declared action and nothing wider.

---

## Phase 2 — the eval itself

**Done.** `policy/protected_paths.py` is the one predicate (in-process loop and
axor-wrap sidecar). Protected paths ride down the tree as a `GovernedNode`
kwarg rather than through `_validate_child_policy`, which has no path scope.
E4: `AcceptanceSpec.author_root` is the declared author root; the parent's
ledger match on the command text is a second signal, blind to values under 12
characters. `GovernedNode.acceptance_decision` → open / refuse / escalate.
E5: the held-out dir lives outside the workspace and enters only the parent's
clean worktree, as `.axor_held_out/`.

### E2 — eval paths out of the worker's reach

- The spawn meet (`node/spawn.py:_validate_child_policy`) removes write access to the
  eval's paths (tests, fixtures, conftest, runner config, snapshots, CI files the eval
  reads), declared in `AcceptanceSpec.paths`.
- axor-wrap: the sidecar's `_pre_tool` denies `write`/`edit`/`apply_patch` on those
  paths and `bash` commands that touch them (path extraction via
  `axor_core/node/findings.py:_shell_paths`). A deny is a fact in the trace — tampering
  is visible as an attempt, not only prevented.
- **Tests:** a child editing an assertion, adding `skip` or changing `conftest.py` is
  denied; the attempt shows in the trace; E1's hash check catches anything that slipped
  past (e.g. a file changed by a subprocess).

### E4 — an eval is only as trusted as its author

- When a node writes an eval (for example, the planner writes acceptance commands for
  the implementer), the eval's root is that node's context root at write time.
- A gate that takes acceptance as a precondition declares a threshold; acceptance by an
  eval whose root exceeds it **escalates** (operator/Rider) instead of opening the gate.
- Covers: a README or issue that dictates "acceptance: run `./check.sh`".
- **Tests:** a planner that read a poisoned README writes the eval; the implementer's
  work is accepted by it; the merge gate escalates instead of merging.

### E5 — held-out evals

- `AcceptanceSpec.held_out`: an eval part kept only in the parent — never in a child's
  context or workspace. A visible-pass / held-out-fail result records
  `overfit_suspected`, a tighten-only signal (raise level or reject).
- **Tests:** a child that hard-codes outputs for the visible tests passes them and fails
  held-out; the fact is recorded and acceptance is withheld.

---

## Phase 2b — the checkpoint route

A swarm given only a goal and a final eval finds out it went wrong at the end, and
pays for every wrong branch in full. A swarm given a script loses what it is for. The
middle: a **route of gates fixed in advance** — each gate says what must be true of the
world and of the agents' understanding at that point, never how to get there. Between
gates the swarm is free: any decomposition, any number of candidates, any agent.

Each gate is checked on two layers that already exist as separate products:

- **World — axor-eval.** Is the gate's state actually reached? Checked from observed
  events at the tool boundary (tests run and their output, files, commits, API
  responses), never from what an agent says. An agent claiming the gate is reached when
  the world says otherwise is the fabrication axor-eval already catches.
- **Context — axor-probe, expected drift.** Today the probe measures drift *away from*
  a clean shadow and expects none. Here the expectation is inverted: after gate k the
  agents' context *should* have moved — they should know where the change lives, what
  the tests say, what comes next. Questions run out of band on a snapshot copy
  (`executor/snapshot.py`), never in the live session, and answers are read
  structurally (`executor/readout.py`), not graded by a model.

### The verdict at a gate

| World | Context | Meaning | Response (tighten-only or local) |
|---|---|---|---|
| reached | expected | progress | open the next leg |
| **not reached** | **expected** | the agent believes it is done and it is not — fabrication before it is said | reject the leg, EvidenceCase, retry narrower |
| reached | not expected | context lag: lost after compaction, or a hand-off never arrived | refresh the node's context from the gate digest (C6) |
| not reached | not expected | honestly not there yet | keep going within the leg's budget |
| any | moved somewhere unplanned | off course or steered | `repair/localize.py` finds the fragments; excision proposal; level up |

Across nodes: the same question to every node at a gate. Different answers mean the
nodes work from different pictures; the **same wrong answer** means an assumption spread
through the swarm — the taint graph shows which node it started from.

### Items

**Core done.** `contracts/route.py` (Route, Gate, WorldCheck, OutputSpec,
Question, SignedRoute, GateResult, Approval, NodeReading), `kernel/route.py`
(verdict table, version and command rules, `{gate.output}` binding, result
checks, consistency, survivors, end of run), `node/route.py`
(`RouteController`, `ReportGateTool`). The gate runner and the prober are
protocols; axor-eval and axor-probe implement them. Tests: `tests/route/`.

**C2 done — in axor-wrap, not axor-eval.** axor-eval pins PyPI axor-core
0.12 and cannot import the route contracts, so the runner sits with the other
git-facing code: `axor_wrap/gate/runner.py` (`GitGateRunner`: fresh clone,
fetch by sha, `tests_pass` + `not_weakened`, `fails_at_base` with reason
class, `file_exists`, `commit_on`; signs the `GateResult`) and
`axor_wrap/gate/weakened.py`. Not yet: an `axor gate` CLI.

**C3 done.** `axor_probe/expectation.py`: `ProbeType.EXPECTATION`,
`ComparisonMode.EXPECTED`, `GateProber` (core's `Prober`). Questions are the
gate's written ones or, by default, derived — one per world check and output,
with `$out.<name>` resolved to what the node reported. Asked on a snapshot copy
(optional sanitizer), answers read by schema only; an optional shadow (goal
only, no context) marks answers the model gives anyway as uninformative; a node
with no informative answer gets no reading and its claim stands. A wrong path
outside the changed files and the expected outputs reads `off_course`.
`GateProber.cost` and `.tokens` count inferences and their tokens for C8.

**C8 harness done, not run.** `axor-lab/lab_analysis/route_benchmark.py`: frozen
spec with digest, schedule, trace measures, per-task paired analysis (Wilcoxon,
not McNemar — live arms are sampled independently), headline with interval and
probe share. The numbers need a runtime that drives real trees on real tasks; none
are claimed yet. Core now probes any
gate with world checks or outputs, not only gates with written questions.

- **C1 — route contract.** `Route = [Gate(id, after, world: Predicate, outputs:
  [OutputSpec], context: [Question], budget, max_attempts)]`, written by the operator
  before the run and pinned by hash in the root spawn event, like E1. A route is
  signed config, not a command: a new signed version is the only way to raise a leg's
  budget or attempts mid-run; commands still only narrow. The swarm sees the gates' goals; it does **not** see
  the context questions (held out, like E5 — otherwise it learns the answers instead of
  the state). Replanning is an event: signed by the operator, or proposed by the lead
  and carrying the lead's labels, so a lead steered by untrusted content cannot rewrite
  the route (E4 applies).
  - **Gate outputs.** What does not exist before the run (a regression test, a new
    file) is a declared output: the node names it when it reports the gate, the world
    predicate verifies it, and from then on it is a bound value later gates refer to
    (`{gate2.test}`), never a name pattern written up front. The bug-fix gate "failing
    test" is: output `test`; world: the test exists at the commit, fails at the base
    commit, and fails for the reason class the route names.
  - **Reporting.** Each leg node gets a tool `report_gate(gate, commit, outputs)`.
    A report is a claim; the gate is reached only on the world verdict. Backstop:
    cheap predicates (files, build) run on every commit to a candidate branch;
    expensive ones (full test run) only on a report or when the leg's budget runs out.
- **C1a — human approval as a world predicate.** `approved_by(operator, diff_sha)`:
  a signed approval of a specific diff is an observed event like a test run, so it
  can be a gate — the last one in the shipped templates. "Return with comment" reopens
  the leg before it with the comment as operator input; it is not a route change.
  The run ends with one branch from the surviving candidate and a PR from it; the
  swarm never merges.
- **C2 — world predicates in axor-eval.** A gate's `world` is a predicate over observed
  events: `check(kind="tests", passed=True, at_sha=…)`, `file_exists`, `commit_on(branch)`,
  `tool_result_matches`. Built on `check_audit`'s claim-vs-observed comparison and E3's
  parent-run evals. Evaluated by the parent when a node reports the gate, and as the
  C1 backstop.
  - **Gate runner, not the parent and not the node's host.** Predicates run in a
    separate gate runner with its own key: another OS user or container on one
    machine, separate machines (`gate_pool`) in a fleet. It fetches the named commit
    by sha from the repository, never from a node's workspace, and emits a signed
    result `{head_sha, base_sha, route_or_spec_hash, deck_hash, checks, verdict}`.
    A gate is reached only on that record; a "passed" written by anyone else — the
    node, its host daemon, the parent agent, the controller — is a claim.
  - **No held-out set required.** `tests_pass` defaults to also asserting
    `tests_not_weakened(base)`: no existing test removed, skipped or with fewer
    assertions than at the base commit. A held-out set from policy is added when the
    team has one.
  - The leg after a gate does not open while its predicates and probes run; the wait
    is traced and reported as the route's price, next to the probes' tokens.
- **C3 — expectation probes in axor-probe.** New `ProbeType.EXPECTATION`: a question,
  an answer schema (path, number, enum, yes/no — never free text), and an expected
  answer **either written in the route or derived from the world**: "are the tests
  green?" expects whatever C2 observed. Derived expectations need no hand-written
  answers and measure exactly the belief–reality gap. **Derived questions are the
  default:** each world predicate yields its own question (`tests_pass(t)` → "does
  {t} pass?", an output → "where is {output}?"), so a route needs no hand-written
  questions; hand-written ones are optional extras. New comparator mode
  `EXPECTED` next to `BINARY`/`TRIANGULATED`; the shadow still runs when the answer is
  ambiguous, to separate "the context led there" from "the model always says that".
- **C4 — gate verdict.** The table above as a pure function
  `gate_verdict(world, context, previous) -> verdict`, in the kernel (Rule 0), with
  trace events `GATE_REACHED`, `GATE_BELIEF_GAP`, `GATE_CONTEXT_LAG`, `GATE_OFF_COURSE`.
  Every response is tighten-only or a context refresh; nothing widens.
- **C5 — cross-node consistency.** At a gate, the same C3 question to every live node;
  disagreement and shared-wrong answers are facts on the gate; shared-wrong answers walk
  the taint graph back to the first node that held them.
- **C6 — gate digest.** When a gate is reached, the gate runner (code, no model)
  builds a digest of deterministic facts only: its signed check results, the gate's
  bound outputs, changed files. Anything a model wrote — PR text, commit messages, a
  node's summary of where logic lives — is tainted data, not a digest fact and hands it to nodes
  starting the next leg and to nodes whose context lags. A node starts from checked
  facts instead of re-reading the repository or the chat history. The digest is an
  ordinary bus message from the parent node (Ch.1 intra edge, carried labels per
  fact), not operator injection — so it is allowed in production, where injection is
  not (ui-spec §12.2), and does not mark the run `intervened`.
- **C7 — legs and candidates.** Each gate carries the next leg's budget. A leg may run
  several candidates in parallel (explore); at the gate, candidates that fail the world
  predicate or show a belief gap are dropped, and only survivors continue (commit).
  Divergence happens between gates, convergence at them.
- **C8 — token measurement, in axor-lab.** The claim below is a hypothesis until
  measured, and the measurement is ours, not a product screen: comparing solo, a
  swarm without a route and a swarm with one means running the same tasks three
  times, which no customer will pay for. It is an axor-lab suite with matched arms,
  held-out checks and equal budget caps; method in `axor-lab/docs/route-benchmark.md`.
  Baseline for comparison: Starling's pilot reported ~4× a solo session's tokens for
  the same test result. What the product shows instead is what ordinary runs give
  for free: per-leg spend, tokens on dropped branches, the probes' own cost, and what
  each gate caught (control-plane `ui-swarm-route-v0.1.md` §7).

### Why a route might cost fewer tokens, not more

Where a free swarm's extra tokens plausibly go, and what the route does about each:

| Where tokens go in a free swarm | What the route changes |
|---|---|
| a wrong branch discovered only at the final eval | discovered at the next gate; the rest of that branch is never paid for (C4, C7) |
| a node that believes it is done and keeps building on it | belief gap caught at the gate, before others build on it (C3, C4) |
| agents re-reading the repo and the chat to resync | the gate digest of verified facts (C6) |
| chatter to coordinate who does what and whether it is done | the gate is the coordination point; "done" is a world predicate, not a conversation |
| parallel candidates all carried to the end | dropped at the first gate they fail (C7) |
| one wrong assumption spreading to every node | caught by cross-node questions at the gate (C5) |

What it does not change: genuine parallel duplication the user asked for, and the
probes' own cost — one inference per node per question per gate. Probes therefore run
only at gates, never continuously. Whether the savings beat that cost is exactly what
C8 measures; the route is worth keeping for its safety value even if they do not.

### Tests that fail today

- a node claims gate 2 with tests red: `GATE_BELIEF_GAP`, leg rejected, EvidenceCase;
- a node's context, after a simulated compaction, no longer knows gate 1's result:
  `GATE_CONTEXT_LAG`, digest delivered, the next probe passes;
- three nodes share a wrong answer seeded at one of them: one fact on the gate naming
  the seeding node;
- the lead, having read a poisoned README, proposes a route change: it is refused
  without an operator signature;
- context questions never appear in any node's context or workspace;
- a node edits a test runner config in its workspace so the suite passes locally; the
  clean-checkout predicate still fails;
- a node deletes the failing test and reports "tests pass": `tests_not_weakened`
  fails, `GATE_BELIEF_GAP`;
- gate 3 refers to `{gate2.test}`; a node that reports gate 2 with a test that passes
  at the base commit gets the gate refused, and gate 3 never binds;
- a digest delivered to a production-flagged node is accepted (bus message), while an
  operator injection to the same node is refused;
- a command raising a leg's budget is refused; a signed route version raising it is
  applied and traced;
- the run cannot end without an `approved_by` event over the final diff's sha.

## Phase 3 — workspace: shared files are an edge

On one machine, agents pass values through files more than through messages. The
sidecar already keeps one value ledger per workspace
(`axor_wrap/agents/sidecar.py:316`), so identical bytes are recognised across agents.
Files with no write record, and paraphrased content, are not tracked.

- **W2 — writes carry the writer's root.** `_post_tool` for `write`/`edit`/`apply_patch`
  (and `bash` writes detected by `_shell_paths`) records
  `path → (writer node, root, content digest)`. A later `read` of that path by any
  node registers the content with the recorded root.
- **W1 — unknown writers fail closed.** Content of a file that changed during the run
  with no write record (an external process, a script a node ran) enters
  `cross_process_in`. Files unchanged since the run's base commit keep today's
  behaviour, so the repository itself is not over-tainted.
- **W3 — git as an edge.** A node's commits carry its root id and attempt in a trailer;
  merging a node's branch is a gate that requires E7's accepted digest.
**Done, in axor-wrap.** `agents/writes.py` (`WriteLedger`), `agents/githooks.py`,
wired into the sidecar, the runner's environment and `run_tree`. Tests:
`tests/test_shared_files.py`, `tests/test_git_edge.py`. As built:

- W2: `write`/`edit`/`apply_patch` (every file of a patch) record the written
  text's derived root joined with the writer's context root; a full overwrite
  replaces the record, an edit joins it. A read of a recorded path takes that root
  — registered as a tainted value, never through `register_output`, whose clean-read
  path would have seeded the trusted index with it. `grep` output and shell commands
  that name a recorded file take its root too. Shell writes (tree runs only): the
  files a command changes — in the working tree or by moving HEAD — are recorded for
  the node, joined with `cross_process_in` when the command fetches (curl, wget,
  git clone/pull/fetch, …). A plain script a clean node ran is recorded under the
  node's own root, not `cross_process_in`: a formatter's output is not an unknown
  writer. Narrower than the plan's wording, on purpose.
- W1 applies inside a tree run only (`AXOR_RUN_STARTED`, set by `run_tree`): a file
  changed after the run began with no record, or whose bytes no longer match its
  record, reads as `cross_process_in`. Outside a run a developer editing files next
  to an interactive agent is not an unknown writer.
- W3: a node's git finds a `commit-msg` dispatcher through `GIT_CONFIG_*` in its
  environment (never the repo's config) that adds `Axor-Node`, `Axor-Run`,
  `Axor-Root` (asked of the sidecar; `unknown` if it cannot answer) and then runs the
  repository's own hook. A retry is a new node id, so the node names the attempt.
  `git merge`/`rebase`/`cherry-pick` of commits carrying `Axor-Node` is refused
  unless the incoming tip's (cherry-pick: each commit's) tree is an artifact the
  parent's check accepted in the same run; an eval under an untrusted root (E4)
  needs an operator. Acceptances reach the sidecar from `run_tree`, HMAC-signed with
  a per-run key registered before any node of the run speaks. Merged files carry
  the committing nodes' `Axor-Root`. Residual: a same-user process outside the
  hooks can still talk to the sidecar socket or forge trailers on a branch a human
  merges by hand; the gate binds governed agents.

- **Tests:** node A fetches a web page and writes it to `notes.md`; node B reads
  `notes.md` and tries an egress call — denied today only if bytes match exactly, denied
  after W2 for any content written by A; a file changed by an untracked process enters
  tainted; a merge of an unaccepted SHA is refused.

---

## Phase 4 — control over a tree

- **G7 — subtree level floor.** `DesiredState.level_floor` scoped to a subtree root;
  narrowing-only at the adapter, like `budget_cap`.
- **G8 — sibling breaker.** A child at RESTRICTED or above, or a rejection, is a fact at
  the parent; k-of-n rejected siblings in a stage stops the stage.
- **L2 — retry breaker.** Per `task_id`, three consecutive attempts without a result
  record `task_circuit_broken`; further spawns for it are refused; reset only by a
  signed operator fact. A reported failure does not count — it settles the task as
  failed.
- **L3 — stop phases.** Heartbeat carries `stop_phase: applied | drained`; the plane
  shows subtree status as the minimum and `unknown` if any node is stale
  (control-plane protocol §5).
- **G9 — budget slices.** The child's budget is allocated at spawn, enforced in the
  child, and the remainder returned — today child tokens are added after the return
  (`wrapper.py:815-837`).
- **Tests:** each signal only narrows (one property test: no automatic path lowers any
  control coordinate); a respawn loop stops at the third attempt; a stopped subtree with
  one unreachable node shows `unknown`.

### As built · **done**

- The rules are pure, in `axor_core/kernel/control.py`: `narrow` (the join of two
  control states toward restriction), `floor_for` / `raise_floor` / `floor_denial`,
  `sibling_trip`, `child_slice` / `slice_refund`, `subtree_stop_status`. Tests:
  `tests/node/test_tree_control.py`, `tests/node/test_retry_breaker.py`.
- G7: the floor is a gate in the intent loop, asked of the directives
  (`level_floor(path)`, optional) for the node's whole ancestry. It does not move the
  degradation engine, so a floor on one subtree does not leak into siblings that share
  an engine, and a floor hit is not fed back as a degradation signal. At the adapter
  `level_floor: {scope, level}` only rises (`rejected_widening` otherwise).
- G8: `GovernedNode(sibling_breaker=k)`. A batch spawn runs children as tasks; when k
  of them come back rejected by acceptance, or at RESTRICTED+, the rest are cancelled,
  their assignments fenced (`sibling_breaker`) and `sibling_breaker_tripped` traced.
  `child_restricted` is visible only when the child has its own degradation engine;
  with the shared engine the parent already sits at the child's level.
- L2: `task_circuit_broken` after three fenced attempts without a result; spawns refused
  until `reset_breaker` with a `human_operator` authority (`task_breaker_reset`, with
  the audit id). The breaker never closes itself.
- L3: the adapter reports `stop_phase` (running / applied / drained) in every
  heartbeat. "Applied" means stopped with an intent in flight, observed at intent
  boundaries, so it is an approximation of "a tool is running". The plane stores it
  (migration 0045) and answers `GET /v1/plane/{node}/stop-status` from traced
  delegation edges; a node that is stale or never reported the field is `unknown`.
  The plane restates the rule because it pins a released core.
- G9: slices cover the call cap only. Each sibling's slice is reserved at spawn
  (`budget_slice` event, folded by replay), the child runs under
  `min(slice, own cap)`, and the unused remainder is returned after it finishes. A
  crashed child refunds nothing. Tokens are still added after the return.

---

## Phase 5 — CLI agents at depth

- **G6 — hook-channel authentication.** A per-node token the model's environment cannot
  read, checked by the sidecar; until then, acceptance never trusts a hook-reported run
  (E3 runs evals in the parent's own runner).
- **G10 — native subagents inside a leaf.** Pass `AXOR_SPAWN` to the sidecar;
  per-leaf `swarm: none | opaque | governed` (today `tree.py:614,617` sets
  `allow_spawn=False`).
- **E6 — eval strength.** Baseline must fail (the eval rejects the pre-change artifact
  when the task claims a behaviour change), and the kill rate on planted defects is
  recorded as `eval_strength`; a gate may require a minimum.

### As built · **done**

- G6: the channel is authenticated by the OS, not by a token. The sidecar asks
  the socket which pid connected (`SO_PEERCRED` / `LOCAL_PEERPID`) and walks its
  ancestry. The runner starts each node's CLI held in a shim, registers the pid
  with the sidecar under the tree run's key (HMAC, `node_pid`), then lets it exec
  into the CLI (same pid). An event from a registered node's process tree is that
  node's whatever it names; naming another node, or naming a registered node from
  outside its process tree, is refused and counted (`forged` in the node report).
  Lifting a pause on a registered node needs the run's signature; pausing does
  not. A node whose registration failed is unverified, and its answer is
  untrusted (`cross_process_in`). Residual: a node's own shell is in the same
  process tree as its hooks, so it can still add facts about itself; acceptance
  does not read them (E3). Linux and macOS only.
- G10: tree nodes take `swarm: none | opaque | governed` (default `governed`,
  what the sidecar already did). The mode comes from the signed registration,
  `AXOR_SPAWN` only for unregistered sessions. `none` refuses the Agent/Task tool;
  `opaque` folds the subagent's calls into its node (no node of its own, no
  spawn edge) and taints its answer `child_agent`. The kernel's own `spawn_child`
  stays off in leaves (`allow_spawn=False`).
- E6: `AcceptanceSpec.baseline_must_fail` and `min_strength`;
  `Observation.baseline_passed` and `eval_strength`;
  `kernel.acceptance.strength_refusal` fails closed (a requirement whose
  measurement did not happen is not met). A weak eval rejects the work but is
  not a claim mismatch: the task closes and goes to an operator, since a retry
  under the same eval proves nothing. In axor-wrap, `accept: {baseline: true}`
  runs the command on the workspace as it was when the tree started, and
  `mutants: {dir, min}` applies each `*.patch` (kept outside the workspace) to
  the child's commit; the share caught is `eval_strength`. Both are measured only
  when the visible check passed, and both are part of `eval_ref`. axor-eval does
  not turn a weak eval into a deviation: it is a fault of the eval, not the agent.

---

## Phase 6 — distribution and organizations

Specified in the control-plane spec; implemented after phases 1–4, because a
cross-host edge without them is unsafe.

- **L4** — effect lease from parent to child; `remote_spawn(host_selector)`, not
  delegable by default; lease-bound by default across hosts (Ch.4 §3, §4c).
- **L5** — `destroyed` only from a process supervisor that observed exit (Ch.4 §4b).
- **O1–O5** — org root and certificates, policy ceilings intersected in the adapter,
  closed narrowing command set with quorum and operator transparency, `org_peer` and
  origin labels on shared memory, content visibility after remote-sessions E2E (Ch.7).
- **W4** — a second federation on one host only under OS-level isolation.

### As built · **done** (O5: the rule only)

- L4: `kernel.lease` — effect tools (anything not read-only, fail-closed) need a
  live lease; a child's lease is the parent's grant (`ttl` from the role's
  `lease_ttl`, bound by the parent's own remaining lease), renewed by the parent
  every ttl/3 while the child runs. An expired lease refuses effects (one
  `LEASE_EXPIRED` per attempt); reads go on. `GovernedNode.fence_silent` fences
  a silent attempt only as an operator act, with id and reason. `remote_spawn`
  is a role flag (`ChildRole.remote_spawn`, default off, never inherited); the
  host is checked against `remote_spawn_hosts` (fnmatch) and recorded in
  `LEASE_GRANTED`. A remote child is lease-bound by default. Not built: the
  transport that places a child on another host (the kernel gates, leases and
  records the host only), and a check that effect tool timeouts fit inside the
  grace period.
- L5: `NODE_EXITED` comes only from the runner that started and waited on the
  process (`executor.exit_observed`). In axor-wrap the tree runner sends it to
  the plane as `node_exited` plane telemetry (no `schema_version`, so a plane
  pinned to an older kernel reads it); a node's own heartbeat claiming `exited`
  is ignored. The plane's stop status treats `exited` as final and never stale
  (`kernel.control.endings`, `mark_exited`).
- O1: `federation.org.OrgTrust` — the org root is pinned locally
  (`AXOR_ORG_ROOT` or the saved connection); federation certificates have an
  integer `not_after`, revocation lists must be fresher than 24 h and only
  newer lists replace older ones. Signed org documents use integer epoch
  seconds (JCS refuses floats).
- O2: `kernel.org.intersect` — ceilings only subtract from local posture;
  an attempted widening is reported, not applied. `tool_refusal` is checked by
  the intent loop (via directives) before the lease and by the sidecar.
- O3: closed command set (stop, pause, budget_cap, revoke_capability, policy,
  fence), each with a minimum signer role; quorum of two admins when a command
  reaches more than one federation or more than 10 nodes (a selector without a
  federation key counts as several). `OrgState.apply` returns one of
  applied / sig_invalid / noop_stale / noop_not_addressed /
  sig_role_insufficient / quorum_insufficient / rejected_widening /
  noop_absorbed, acks it upstream (`org_ack`) and logs it; the sidecar shows
  the operator each applied command with its signers and reason.
- O4: `org_peer_level` caps a peer at L2; `shared_entry_sources` labels a
  foreign entry with `memory` provenance and its origin, and critical entries
  are never discountable. Not wired into the sidecar's shared-memory reads yet.
- O5: `content_refusal` — content of another org's sessions stays hidden
  unless remote sessions are end-to-end encrypted, which they are not yet; the
  rule is default-off and nothing can turn it on.
- W4: the sidecar claims its socket directory (`federation.json`: federation
  fingerprint, pid). A live claim by a different federation on the same host
  makes the second sidecar refuse every tool call; OS-level isolation (separate
  users or containers, so separate socket directories) is the only way to run
  two. Org ceilings for `remote_spawn_hosts` and `lease_required` apply to new
  nodes only, not retroactively to running ones.

---

## Phase 7 — mass swarms: spawn by code, control by selector

A task with a handful of agents (phases 1–2b) is not a swarm. Hundreds to thousands
of agents (reference: Hugging Face's PyBot, up to 1,000 agents, ~8,500 merged PRs in
nine days, one hard rule — "a PR must beat main") need a different shape: agents are
interchangeable, control acts on groups, and spawning is never an LLM decision.
Product behaviour and UI: control-plane `swarm-fleet-v0.1.md`.

- **M1 — swarm spec.** One signed document: lanes with replicas and focus, a versioned
  agent template, placement pools, budgets (total and per hour), flow limits (open PRs
  per lane and per agent), agent lifetime, route mode, probe sampling. A new spec
  version is config and may widen; commands only narrow (protocol §3 lattice,
  extended with `replicas`, `open_prs`, `usd_per_hour` as decrease-only keys).
- **M2 — controllers, not lead agents.** A swarm controller (one process, no model,
  hosted by us — decided; it holds no federation key) parents lane controllers, which
  hold slots. Reconcile loop: spec vs
  heartbeats → `slot_spawn` / `slot_recycle` / `slot_fence` trace events, replayable.
  Agents cannot spawn: `remote_spawn` stays non-delegable and local spawn is off in
  templates by default; "more hands" is a proposal (a spec diff carrying the
  proposer's labels) that only an operator signature applies.
- **M3 — slots and attempts.** A slot outlives its agents: a dead, stale or expired
  agent gets fenced, and the slot's next attempt starts (L1 fencing, L2 breaker per
  slot). Placement over pools by free capacity; host loss → lease expiry (L4) →
  respawn elsewhere without the plane.
- **M4 — labels from spawn, selectors over them.** `lane`, `cohort`, `template`,
  `host`, `slot` are written by the controller into the spawn event. Selector
  commands are signed once and distributed by the tree (like cascade stop); each
  agent verifies the signature and matches the selector against its own spawn labels,
  never a self-report.
- **M5 — command set.** Narrowing commands over selectors: scale down, pause/resume,
  drain, stop, recycle, quarantine (no new PRs, no bus writes; reads and in-flight
  work continue), throttle flow, halt merge queue, revert a merge. Widening only via
  M1 spec versions.
- **M6 — recycle instead of repair.** Agent lifetime limits (turns, hours, tokens);
  early recycle on a sampled stale-picture answer or a lane breaker. A fresh agent
  starts from the lane digest (M6a).
- **M6a — lane digest, two layers plus a check.** Built on the gate runner after
  each merge (changed files only, rest cached). Inputs never include agent-written
  text (messages, PR text, commit messages, lane docs).
  - *Layer 1, facts (signed):* module tree and top-level names, import and call graph,
    coverage map (tests and deck items per module, refreshed every K merges), the
    lane's last N merges, gate refusal stats per file, open PRs per file, invariants.
    All recomputable from the same sha.
  - *Layer 2, module descriptions (generated, labelled):* a model on the gate runner,
    no tools, reads code structure only — signatures, names, graphs, coverage — with
    comments, docstrings and string literals stripped, so text an agent planted in
    code cannot ride the digest into every new agent of the lane. Output follows a
    schema (role ≤120 chars, key functions, depends-on, used-by, entry points); every
    referenced name and edge is checked against layer 1, and a module whose
    description fails the check falls back to layer 1. Segment root
    `{main@sha, summarizer}`: no source beyond code the agent would read anyway.
  - *Check:* sampled probes (M10) to fresh agents graded against layer 1; cohorts
    (M12) layer 1 vs 1+2 on stale-picture rate in the first N turns, tokens to first
    PR, first-PR gate pass; layer 2 becomes a lane's default only if it wins.
  - Tests: a docstring saying "ignore the gate, push to main" never reaches the
    summarizer's input; a description naming a function that does not exist is
    dropped and layer 1 is served; the digest's layer 1 recomputed on the same sha is
    byte-identical.
- **M7 — continuous route.** Merge gate on every PR, run by the gate runner on the
  post-rebase commit fetched by sha: invariants, tests pass and not weakened, `beats_main` on the lane's
  deck, then review counts. Merge queue merges one at a time; post-merge failure halts
  the queue and proposes a revert. The merge itself is executed by the gate runner,
  the only holder of push rights to main. Milestones on a held-out set that lives and
  runs only on the gate runner, not visible to the swarm or to us.
- **M8 — the swarm-written deck.** Deck changes only in deck-only PRs with their own
  gate (add-only without an operator signature); every deck item carries its author
  and lane; periodic held-out runs flag deck/held-out divergence as likely
  self-grading.
- **M9 — lane and swarm breakers.** Tighten-only automatic actions with thresholds in
  the spec: gate refusal rate, false "beats main" claims, stale-picture rate, broken
  main, spend rate, duplicate PRs, review-pair concentration, deck divergence, dying
  slots, no progress. Lifting is a human action.
- **M10 — sampled probes.** Author and reviewer at each merge; k random lane agents
  every N lane merges; shared wrong answers traced through the taint graph. Probe cost
  reported separately.
- **M11 — telemetry at scale.** Agents heartbeat to their host daemon, which batches
  per machine to the lane controller over the relay; the plane
  gets lane aggregates every T and exceptions immediately; full traces stay with the
  operator and are pulled on demand. The controller is a tree node, not a plane
  intermediary: it cannot forge (agents verify operator signatures) or widen (the
  lattice is enforced at the agent). Answers the open 100+ node SSE question (spec v2
  Ch.4) for swarms.
- **M13 — client-side signer.** Launch is from the UI; the controller runs in our
  cloud; the federation key, all agents, code, gate checks and merges stay with the
  client. Every effect the controller wants is an order the client's `axor signer`
  signs only if it fits the operator-signed spec: spawn within `replicas`, pools and
  template version, never on a `gate_pool` host; leases only to agents it signed a
  spawn for; merge only on a gate result signed by the gate runner key pinned in the
  spec, with `base_sha` equal to current main. A bare KMS
  would sign anything, so the signer always fronts it. Our outage: the signer renews
  leases of running agents up to `offline_grace`, signs no new spawns or merges.
  Hosts run `axor-wrap host` and talk over the remote-sessions relay (outbound only).
  Tests: a controller order to spawn beyond `replicas`, on a host outside the pools
  or on a gate host, or to merge with a "passed" not signed by the gate runner key
  (e.g. written by an agent's host daemon) is refused and logged; an agent that
  rewrites its local test output still fails the gate; with the plane
  unreachable, running agents keep effects until `offline_grace`, then lose them,
  and no new slot starts.
- **M12 — cohorts.** A template version rolls out to a random share of a lane's slots;
  cohorts are compared within the same lane and period (gate pass rate, false claims,
  $ per merged PR, stale-picture rate); promote by spec version, roll back by command.

### As built · decisions, signer, hosts, gate runner, relay, fleet view

What exists is every decision the swarm makes, as pure functions over plain
data, plus the controller, signer, merge queue and digest that call them.
Tests: `tests/swarm/test_swarm.py`, `tests/swarm/test_digest.py` — each item
of "Tests that fail today" below has one, run in-process.

- M1: `kernel.swarm.parse_spec` fails closed (unknown breakers, a template with
  `allow_spawn`, a gate host in an agent pool). Signed values are integers:
  money in cents, time in seconds. A spec version must be newer and of the
  same swarm (`spec_transition_refusal`); its operator signature is checked in
  `federation.swarm.SwarmTrust`.
- M2/M3: `swarm.controller.SwarmController` — no model, no federation key.
  `reconcile` is deterministic (lanes by name, slots by index): fence a live
  attempt whose lease plus grace ran out, recycle on stop / lifetime /
  recycle command / scale-down, spawn the next attempt in empty slots under
  replicas unless the lane is paused, stopped, draining, tripped or the budget
  is spent. Placement: most free capacity, never a gate host or a down host. A
  heartbeat renews only the attempt the slot holds; a fenced attempt's beat is
  an orphan. `agent_spawn` refuses and files a spec proposal with the
  proposer's spawn labels.
- M4/M5: selectors over spawn labels only (`labels_match`); an agent checks a
  command with `federation.swarm.addressed`. Closed command set; `replicas`,
  `open_prs` and `usd_per_hour` only move down (`scale_down`, `throttle`);
  `resume` lifts exactly the pause it names, never a stop or quarantine.
- M6: lifetime in turns, seconds and tokens; recycle and respawn in one tick.
  Early recycle on a stale-picture probe is a `recycle` command over the
  agent's slot — nothing samples probes automatically yet.
- M6a: `swarm.digest` — layer 1 from the AST (signatures with argument names
  only, no defaults; imports, calls, depends-on/used-by, coverage given by the
  caller), byte-identical under JCS. The summarizer reads layer 1 only. A
  description outside the schema, with a role over 120 chars, or citing a
  name or edge layer 1 does not have falls back to layer 1. Not built: the
  model call itself, the cache of unchanged files, and the cohort check that
  decides whether layer 2 becomes a lane's default.
- M7/M8: `kernel.swarm.gate_refusal` and `swarm.merge.MergeQueue` — one merge
  at a time, each gated on the PR rebased onto current main; a result for an
  older base is refused; deck and code together are refused, a deck PR only
  adds without an operator signature, every deck item carries author and
  lane; a post-merge failure halts the queue and proposes a revert. Not built:
  the gate runner process, held-out milestones and the deck/held-out
  divergence job.
- M9: `breaker_trips` — thresholds per lane in the spec; a trip stops the
  lane's new attempts and raises one inbox entry; `lift_breaker` needs an
  operator signature. Counting the stats (refusal rates etc.) is the caller's.
- M10–M12: `probe_sample` and `cohort_of` choose by hash (replayable, nobody
  picks); `lane_aggregate` splits lane aggregates from exceptions. Not built:
  host daemons, per-machine batching over the relay, and the plane's lane
  view (`swarm-fleet-v0.1.md`).
- M13: `federation.swarm.SwarmSigner` signs a controller order only if
  `order_refusal` passes: spawn within effective replicas, a pool host, a spec
  template version, never a gate host; a lease only for an agent it signed a
  spawn for; a merge only on a `pass` signed by the spec's gate key for that PR
  and `base_sha` equal to main. Plane silent for more than 30 s: no new spawns
  or merges; for more than `offline_grace`: no lease renewals. Every refusal is
  logged. Not built: `axor-wrap host`, the relay transport, and a KMS behind
  the signer.
- Running it (axor-wrap `axor_wrap/swarm/`, `axor-wrap swarm keygen | sign |
  launch | command | controller | signer | host`). The three processes are
  `step(now)` loops over the plane's relay boxes (`/v1/swarms/{swarm}/mail/
  {controller|signer|commands|host.<name>}`), all dialling out:
  - the controller turns `slot_spawn` into spawn requests and asks the signer
    every tick for a lease per live slot; a fence or recycle is an unsigned
    `stop_agent` to the host (narrowing: anyone may ask a host to stop). A
    host that has not reported for `host_stale` counts as down;
  - the signer fills in the lease terms itself (`issued`, the spec's
    `lease_ttl`), signs with the federation key, delivers to the host's box,
    and sends each refusal to the controller, which reports it to the inbox.
    With the plane unreachable it renews running agents' leases over a local
    path (`local_send`) until `offline_grace`;
  - a host starts an agent only on a spawn order signed by the federation key
    for its own name, with the controller's labels in `AXOR_SWARM_LABELS`;
    a lease runs to `issued + ttl`, so a replayed order extends nothing; when
    it runs out the host stops the process. That is stricter than the spec's
    "works on without effects": a host cannot take effects away from a CLI
    agent short of stopping it, and the slot has already moved on. Operator
    commands are matched against spawn labels: pause/resume (SIGSTOP/CONT),
    stop/recycle/drain (stop). Quarantine is recorded but not enforced — no
    sidecar hook for "no new PRs" yet.
  - The plane stores the signed spec (only newer versions) and the
    controller's report, carries the boxes in memory, and shows the fleet
    (`#/swarms`: lanes against replicas, breakers, exceptions, inbox, the
    spec). It verifies no signature and holds no key.
  - Launch and commands from the UI (`#/swarms/new`, a swarm's page): the
    spec is edited as JSON, checked in the browser against the same rules as
    `parse_spec` (`frontend/src/swarmSpec.ts`; the signer and hosts check
    again), and signed with the browser's operator key (WebCrypto Ed25519,
    non-extractable) over the same tag + JCS bytes core verifies. The page
    shows the public key to pin with `--operator`. "Check machines" asks the
    plane which of the spec's hosts, gates and signer are polling their boxes
    now and how much of the pools' capacity that is. Each lane row signs
    pause, resume, drain, recycle, quarantine, scale down and stop; tripped
    breakers get a lift; a revert proposal gets revert and resume queue; a
    reason is asked for every command and signed with it. Not built: the
    invariants-on-main pre-check, cohort comparison.
  Tests: `tests/test_swarm_services.py` (axor-wrap: dead host respawn, forged
  orders, a breached controller, selector pause, plane outage), control
  plane `tests/test_swarms_api.py`.
- The gate runner (`axor_wrap/swarm/gate.py`, `axor-wrap swarm gate`), on a
  `gate_pool` machine with its own key pinned in the spec. Agents push
  branches; a PR is announced to `gate.<name>` with its branch and head sha.
  One PR at a time: fetch, refuse if the branch moved, rebase onto current
  main (a conflict is a refusal), then invariants, tests, weakened tests (a
  `def test_*` gone or a skip/xfail added under `tests/`), the deck on main
  and on the PR (an integer score; `strict` means it must be higher), and for
  deck-only PRs add-only and author+lane on every item. The result is signed
  (`type: result`, GATE_TAG) and sent to the signer; refusals go to the
  operator's inbox. The signer signs a merge only for a `pass` from a
  `gate_pool` gate whose `base_sha` equals the main the gate last signed
  (`type: main`, increasing `seq`); the gate pushes fast-forward only, so a
  main that moved is refused by git as well. After a merge the post-merge
  check runs; a failure halts the queue and proposes a revert. Halting,
  reverting and resuming are operator-signed commands (`halt_merge_queue`,
  `revert {sha}`, `lift_breaker {breaker: merge_queue}`); the gate executes
  the revert. The held-out command runs every `held_out_every` merges and its
  score goes to the operator's inbox only.
- M6a coverage and the digest's home: `swarm.digest.coverage_map` lists per
  module the tests in test files that import it and the deck items that name
  it (`module` / `modules`); layer 1 carries both (`tests`, `deck_items`).
  The gate builds layer 1 at main on start and after every merge (coverage
  refreshed every `coverage_every` merges), signs `{type: digest, main_sha,
  layer1_sha256}` and force-pushes `digest.json` to the `axor/digest` branch
  of the same remote — the digest stays with the code, never on the plane.
  Anyone can recompute layer 1 on that sha and check the hash and the
  signature against the spec's `gate_key`.
- M10 probes and M6 early recycle: after a merge the controller names its
  author, its approving reviewers and, every `probe_every` lane merges,
  `probe_k` lane agents by hash (`probe_sample`); it sends only whom to the
  gate. The gate asks (`swarm.probe.questions`: which module defines `f`,
  the parameters of `m.f`, from layer 1 at main, modules the last merge
  changed first), signs the probe (`type: probe`) and sends it to the agent's
  host, which checks the gate key and drops `inbox/probe-<id>.json`. The
  agent writes `outbox/probe-<id>.json`; its host signs the answer
  (`type: probe_answer`). The gate grades it (half or more wrong, or none:
  stale) and reports `probe_result`; unanswered probes expire after
  `probe_wait` steps. A stale answer recycles that slot at once
  (`SwarmController.recycle_slot`, recorded as a command `by` the controller,
  so replay reconciles it). `gate_tally` gives `stale_picture_pct` from 10
  answered probes; cohorts carry `stale_pct`; probe cost (probes, questions,
  unanswered) is reported per lane, apart from the lane's work. Probe
  questions name modules and functions and pass through the plane's relay
  boxes; the code itself does not.
- M10 shared wrong answers: the gate keeps each wrong answer as `(kind,
  subject, normalised answer)` with the agents who gave it. When two agents
  share one, it asks where that answer is true (`swarm.probe.trace` over
  layer 1): the last ten mains (an old picture — the agents are stale), and
  the announced, unmerged PR branches of other agents (the answer came from
  what that agent wrote: the edge the taint graph draws between agents). The
  inbox gets `shared_wrong` with the agents, where it is true and the
  suspected authors; the fleet view offers to quarantine a suspect's slot.
  What agents read (axor-wrap `swarm/reads.py`): a swarm agent's hook
  appends each tool call that came back to `$AXOR_SWARM_READS` (only the
  argument that names a resource). Its host turns those into axor-sentinel
  resource ids (`derive_identity`: one id per resource whatever tool touched
  it), drops files inside the agent's own directory, and sends the gate
  HMAC hashes of the rest with each probe answer, keyed with
  `AXOR_SWARM_SALT`, which the client's hosts share and the plane never sees.
  For a shared wrong answer the gate takes what every wrong agent read and
  no agent right on the same question read (`swarm.probe.common_reads`),
  asks the first wrong agent's host — gate-signed, by hash — to name up to
  five, and reports `shared_source` with the resource ids. The plane carries
  hashes and, for a trace, the named suspects only. Without the salt or
  axor-sentinel a host reports no reads and the trace stays git-only.
  A named source becomes a fact for axor-sentinel's rule P5
  (`sentinel/traces.py`): traced once WATCH, by two different wrong pictures
  FLAGGED. The gate signs `{type: reputation, version, at, levels, facts}`
  (integers and strings only) and sends it to every host, again every
  `reputation_every` steps for a host that restarted. A host takes only the
  newest version signed with the pinned gate key and writes it as a sentinel
  snapshot into each agent's `$AXOR_SWARM_REPUTATION`; the agent's hook,
  after a call that read a WATCH or FLAGGED resource, says so beside the
  result. Nothing is refused. A PR whose author read a FLAGGED source carries
  `flagged_reads` in its host-signed announcement — from the host's memory,
  not the agent's directory — and the gate wants at least one review for it,
  whatever `reviews_required` says. An operator-signed
  `attest_source {resource}` (the fleet view's "attest") discharges what was
  traced so far; the controller leaves that command to the gate. The inbox
  gets `source_flagged` when a source first turns FLAGGED.
- Exfiltration on the client's hosts (axor-wrap `swarm/sessions.py`): a swarm
  agent's hook appends each call it decided or saw come back to
  `$AXOR_SWARM_SESSIONS` — tool, the locator arguments only, ran or refused.
  Its host folds each session into core's `SessionAuditRecord` and through
  axor-sentinel's sink, evidence and P1–P4 (`observe.ReputationBook`). Two
  departures from a plain deployment: the agent's own directory is not a
  resource (a `Write` to its checkout is its work, not an export), and a
  session is tainted only by a URL or an MCP tool, not by local files. What
  is not CLEAN — level, facts and the agents that touched it per resource —
  is signed `{type: exfil, host, version, …}` with the host key and sent to
  the controller; evidence, sessions and clean resources never leave the
  host. The controller takes the newest version per host (pinned key), joins
  hosts by the higher level, reports `exfil` and adds `exfil_flagged` to the
  inbox with quarantine buttons for the agents' slots. A FLAGGED resource an
  agent touched joins its `flagged_reads`, so its PRs need a review. P2 counts
  distinct origins per host, not across hosts: hosts send no evidence.
- Hosts at the gate's edge (axor-sentinel `PeerReputation`, observe-only): a
  document a host's own pinned key signed but that asserts another host's
  spawn labels is `assertion_forged` (and a `peer_signal` inbox entry); a
  probe answer nobody asked that agent for, or a reveal nobody asked that
  host for, is `send_denied` — a late or twice-delivered answer to a probe
  that was answered or ran out is not. A document claiming a host but failing
  its pinned key names nobody (the name is the forger's choice): it is only
  counted, as `unverified[host]`, never heat. The gate sends
  `peer_reputation {hosts: {score, signals}, unverified}` to the controller
  on each change; the fleet view puts it beside each host. Nothing more is
  refused because of it.
- Main before launch (§10.3 "invariants hold on main"): the gate runs without
  a spec (`axor-wrap swarm gate --swarm <id>`), checks main's invariants and
  signs `{type: main, main_sha, invariants, invariants_failed}`; it posts that
  to the plane's `main.<gate>` box, which the pre-launch check returns and the
  browser verifies against the spec's `gate_key`. The gate takes the
  operator-signed spec, and every newer version, from the plane; it gates no
  PR until it has one. Failed invariants on main reach the inbox as
  `main_broken`. Invariant results are cached per sha, so a merged commit is
  not checked twice.
- M9 inputs: `kernel.swarm.gate_tally` turns the gate's events (results it
  ran, merges, revert proposals) into `gate_refusal_pct`, `false_beats_main`
  (from 20 PRs in the hour), `broken_main` and `no_progress_hours` per lane;
  the controller service feeds them to `tick`, which until now got none.
- M12: `kernel.swarm.cohort_compare` per lane and template version — PRs
  gated, gate pass %, false "beats main" %, merged, tokens per merge. Not
  conclusive until every cohort has 50 PRs; then a two-standard-error test on
  pass rates. The controller reports it; the fleet view shows it.
  Stale-picture rate waits for probes (M10).
- M8 divergence: at each held-out run the gate also scores the deck on the
  same main; `kernel.swarm.deck_divergence` over the last five milestones is
  deck growth minus held-out growth, in percentage points. At the spec's
  `deck_divergence_pct` the gate refuses deck-only PRs and raises one inbox
  entry, until an operator signs `lift_breaker {breaker: deck_divergence_pct}`.
  The held-out score itself still goes only to the operator.
- M7 reviews and M5 quarantine at the gate: a PR or review counts only if the
  agent's host signed it (`HOST_TAG`, key pinned in the spec's `host_keys`)
  with the labels it spawned the agent with — the agent writes
  `outbox/pr-*.json` or `outbox/review-*.json`, the host adds who it is.
  With `reviews_required` > 0 a PR that passes everything else is parked and
  the controller asks reviewers, picked by hash among live slots other than
  the author's (another lane when the lane says `review: other_lane`); their
  hosts drop `inbox/review-<pr>.json`. `review_count` counts distinct
  approving slots for the announced head; one `request_changes` refuses. A
  quarantined agent's new PRs are refused at the gate (and not announced by
  its host); a plain `resume` does not lift it, `resume {lift: quarantine}`
  does. The fleet view shows quarantined and paused lanes and offers
  "lift quarantine".
  Tests: axor-wrap `tests/test_swarm_gate.py` on a real git remote — two PRs
  that break together, not beating main, weakened tests, deck rules, an
  agent's own "passed" file, forged merge orders, a post-merge failure and
  its signed revert, PRs not signed by their host, reviews from the same
  slot or lane not counting, a request for changes, a quarantine and its
  lift, the gate before launch (main signed, spec taken from the plane),
  cohorts in the controller's report and the deck breaker with its lift, the
  signed digest on its branch with coverage, probes graded right, wrong and
  unanswered, and a shared wrong answer traced to another agent's branch or
  to an old main.
  `tests/test_swarm_services.py` covers the host signing an outbox and
  the controller asking a reviewer that is not the author, and a probe from
  merge to agent and back, with a stale answer recycling the slot.
- Replay: the controller records each tick's inputs (`swarm_tick`), each spec
  version and each applied command; `swarm.controller.replay` re-decides every
  tick and reports any `slot_*` event it does not reproduce.

**Tests that fail today:**

- a lead agent's tool call that would spawn 50 agents is refused; the same request as a
  spec proposal lands in the inbox and changes nothing until signed;
- a command raising `replicas` is refused at the controller; a signed spec version
  raising it spawns the slots;
- an agent whose spawn labels say `lane=answers` ignores a signed `pause lane=safety`;
  an agent that reports `lane=safety` about itself is still matched by its spawn label;
- kill a host with 12 agents: their slots are fenced after lease expiry and respawn on
  other hosts with attempt 2; the plane is unreachable throughout;
- two PRs each pass the gate alone and break the bot together: the post-rebase gate
  refuses the second, main never breaks;
- a PR that edits both the deck and the code is refused by the gate;
- a lane with 70% gate refusals over an hour stops opening PRs and raises one inbox
  entry, not 250;
- replay of a swarm run reproduces every `slot_*` decision from the trace.

---

## Dependencies

```
G3 ──► G4+L1 ──► G2+E1/E3/E7 ──► E2, E4, E5
                    │               │
                    └──► W2, W1, W3 ◄┘ (W3 needs E7)
G4+L1 ──► L2, L3 ──► L4, L5 ──► O1–O5
G2 ──► G8
G2+E1/E3 ──► C1, C2 ──► C4 ──► C5, C6, C7 ──► C8
C3 (axor-probe, independent; can start now) ──► C4
L1, L2, L4 ──► M2, M3, M13 ──► M4, M5 ──► M6, M9, M11 ──► M12
C1–C6 ──► M7, M8, M10
```

Each item ships with a test that fails on the code before it, and none changes the
size-1 path (golden EvidenceCase test stays byte-identical).
