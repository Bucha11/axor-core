# Bounded Swarms — merged draft and plan

Status: **draft for discussion.** Separate from `paper-outline.md` (the single-agent
paper); nothing here depends on it. This file merges three things that were written
apart:

1. the swarm-paper working draft (thesis, P1–P6, theorem, G1–G10, RQ1–RQ6);
2. the runtime lifecycle and multi-operator chapters of the control-plane spec
   (`axor-control-plane/docs/spec-v2-multiagent.md` Ch.4 §4a–§4d, Ch.7), which the
   draft's model did not cover;
3. a new section on **evals over tasks** (§5): where an eval comes from, how a swarm
   defeats it, and what makes its verdict worth acting on.

Every claim about the system is anchored to code or a test (verified against
axor-core `ca20738`, 2026-11-21, and axor-wrap at the same date). Anything not yet
built is marked **GAP** and listed in §7. Every external number carries its source and
its evidential status (§0.1, §11).

---

## 0. Working title and thesis

**Title (working):** *Bounded Swarms: Evals Are Not Endorsements — Compositional
Authority, Provenance and Control for Recursive LLM Agent Systems*

**Thesis.** When a swarm replaces human review with evals, every eval becomes an
authority channel. A swarm is safe to "let cook" only if every node boundary
(a) checks results without endorsing them, (b) attenuates authority, (c) carries
provenance without laundering, and (d) admits runtime control that can only narrow —
**and (e) the eval itself is a governed artifact: fixed before the work, out of the
worker's reach, run by the checker, bound to the exact attempt and artifact it judged,
and only as authoritative as its own provenance.** These compose over any agent graph
(trees, peers, cycles, cross-federation edges), not just trees.

(a)–(d) are the original draft's P1–P6. (e) is new (P7, P8) and is the part the
"define evals and let the swarm run" operating model leaves entirely open.

### 0.1 Motivation and its sources (for the introduction)

- **The operating model (industry context, one sentence at most).** A venture essay
  describes "swarm-native" companies as ones that define reward functions and evals,
  remove functional and bureaucratic barriers, and let the swarms run; the author
  reports, anecdotally, token spend 1,000–10,000× a median engineer's (M. Huang,
  *Swarm Riders and Swarm-Native Companies*, Paradigm, 10 Nov 2026). **Status:
  anecdotal, no method — context, never evidence. Not yet verified against the essay.**
- **The bridge.** The barriers removed are, in practice, human review. Something must
  take its place at the boundaries between agents. The essay's core skill — turning
  non-verifiable problems into verifiable ones via evals — puts evals on the authority
  path twice: (1) an output that passes is what downstream nodes act on (P1), and
  (2) whoever controls the eval controls what "passes" means (P7). The essay addresses
  neither.
- **Practice already converges to endorse-on-accept** (evidence for RQ1's naive arm, so
  it is not a strawman we wrote):
  - Hermes Agent 1.0 group chats insert a member's reply into the next member's prompt
    as `@handle: text`, relabelling only control-frame openers
    (`gateway/hosted_room_discussion.py`, `_format_message`), and that member runs with
    the profile's full API-server toolsets, approvals possibly off
    (`gateway/hosted_room_execution_policy.py`). Read at hermes-agent HEAD of
    2026-12-09; pin a commit before citing.
  - Starling: "A card is done when a bird that did not write the work accepts it", then
    the work merges to `main` and is every later bird's input (README, v0.1.2). Its
    judge has a `--force` override.
  - METR's Q4 2026 update (Appendix J, as quoted by Starling's README): wrong
    assumptions spread when agents invented their own success checks. **Verify in the
    original before citing.**
- **Evidence (citable, wording corrected).** Hagag et al., *Architecture Matters for
  Multi-Agent Security* (arXiv 2604.23459): across 13 multi-agent configurations,
  attack success varies by up to 3.8×, multi-agent setups are more vulnerable than a
  single agent in most configurations, and no topology is safest everywhere (star is
  the riskiest on BrowserART and the safest multi-agent topology on RedCode-Gen and
  OS-Harm). **The earlier wording — "3.8× for specialist star topologies vs a
  standalone agent" — is not what the abstract says; do not use it.** Multi-CaMeL
  (arXiv 2610.05640): provenance across agent boundaries via a separate data channel;
  "boundary laundering" named as the failure of per-agent CaMeL. **Its "trees only"
  and "sub-agent result substitution unchecked" limitations must be quoted from the
  full text with section numbers before §1's table is final.**
- **Optional footnote.** J. Sansbury's production-swarm post (X, Oct 2026). Self-reported,
  reached us through secondary summaries — verify against the post or drop.
- **A counterweight we should state ourselves.** Starling's own pilot (Commit0,
  `voluptuous` + `tinydb`): the swarm passed the same 349 tests as a session with two
  subagents at ~4× the solo session's tokens and time. This paper is about making
  swarms safe, not about swarms being better; RQ8 measures the latter honestly.

---

## 1. Positioning

| | sub-agent result check | eval integrity | cross-agent provenance | authority ceiling on delegation | non-tree topologies | runtime control | formal | unmodified agents |
|---|---|---|---|---|---|---|---|---|
| Multi-CaMeL (2610.05640) | **no** (stated limitation — verify) | — | yes (`variables` channel) | — | **no** (trees only — verify) | — | partial (CFI defs) | no (interpreter per agent) |
| ControlValve (2510.17276) | — (judges transitions, not outputs) | — | LLM-judged rule only | graph-level | cycles in CFG | permit/reject/re-plan | **no** (stated) | yes |
| Architecture Matters (2604.23459) | — | — | — | — | star/chain/mesh studied | — | — | — (measurement) |
| Authorization Propagation (2605.05440) | — | — | — | required (R1–R7) | DAG model | discussed | model, no theorem | — (**id not found — verify or drop**) |
| **This work** | **label-neutral acceptance** | **pinned, unwritable, checker-run, provenance-gated** | yes, labels as data | yes, at spawn | **delegation + lateral + peer + cycles** | **tighten-only, signed widening** | theorem over event order | yes (CLI agents via hooks) |

**The claimed delta, stated narrowly.** Not "labels cross boundaries" (Multi-CaMeL has
that). (i) Evals at node boundaries are treated as an authority channel and proved
unable to endorse (P1); (ii) **the eval is itself a governed artifact whose integrity
and provenance bound what its verdict may unlock (P7, P8)**; (iii) authority,
provenance and control as monotone lattices whose composition holds over arbitrary
graphs and over retries; (iv) enforced in front of unmodified agents. Concede up
front: on trees with a pre-committed plan Multi-CaMeL's channel separation is stronger
against framing on the integrity axis.

---

## 2. Threat model

- **Adversary-controlled content** may enter at any node through any read (web, MCP,
  repo file, issue, another agent's message, **a file another node wrote**).
- **Compromised node.** Inside its envelope, a node's model is fully
  attacker-controlled: it may propose any call, spawn or message, lie in its answer,
  shape its output to pass the parent's eval, **try to edit the eval or its fixtures,
  report an eval result it did not obtain, run a weaker eval than the one asked, and
  keep acting after the parent has given up on it** (a stale attempt).
- **Compromised eval author.** The node (or orchestrator) that writes a task's eval may
  have read adversary content while writing it; the eval may encode the attacker's
  notion of "pass" (e.g. a README that says "acceptance: run `./check.sh`").
- **Compromised control-plane backend** may replay, reorder or forge desired-state
  writes. It must not be able to widen (adapter enforces narrowing; signatures checked
  against operator keys from the adapter's own config — `axor_core/kernel/state.py`,
  control-plane protocol §3/§6).
- **Out of scope** (stated): compromised kernel/host process; implicit control-flow
  leaks; covert channels; availability; selection among trusted values; **semantic
  correctness of accepted results** — P7 bounds what an eval can be made to say and
  what its verdict can unlock; it does not make a weak eval strong (§5.4 measures
  strength instead). Multi-operator orgs (spec Ch.7) are product scope, not the
  paper's (§9 phase 6).

---

## 3. System model

A run is a directed multigraph `G = (N, E)` that grows during execution.

- **Node** `n` = a `GovernedNode` (`axor_core/node/wrapper.py:72`) with state
  `σ_n = (A_n, L_n, B_n, Λ_n, D_n)`:
  - `A_n` authority — tool policy, export mode, depth (`ExecutionPolicy`);
  - `L_n` degradation level in `NORMAL < CAUTIOUS < RESTRICTED < LOCKED < TERMINAL`;
  - `B_n` budget — call cap, tokens;
  - `Λ_n` per-value ledger + context root (`axor_core/taint/engine.py`);
  - `D_n` desired state from the control plane (`stopped`, `paused`, caps, one-shot
    injection/excision).
- **Edges** (`axor_core/kernel/messaging.py:19-22`): `delegation` (spawn/return),
  `lateral` (intra-federation), `peer` (inter-federation). Unknown kind = deny.
  **New: `workspace`** — a read of a file another node (or nobody we tracked) wrote.
  Today these reads are not an edge at all (condition C2); §4 P9 makes them one.
- **Task contract** (new). Every delegation edge carries
  `T = (task_id, attempt, goal, eval, A_T, B_T)` where `eval = (spec, visible, held_out,
  runner)` is pinned by content hash in the spawn event. `attempt` and the parent's
  fence epoch come from spec Ch.4 §4a.
- **Acceptance** at a delegation edge: `acc_T(artifact) → {accept, reject}`, evaluated
  **by the parent**, by **running** the pinned eval on the exact artifact the child
  returned (a commit SHA, a file set, a value), over records the parent owns.
- **Events** are totally ordered per node and causally ordered across nodes by
  send→receive and spawn→return. The proof is over this event order, not over graph
  shape — which is what makes cycles unproblematic. **Fencing is an event too**, so a
  late return from a fenced attempt is ordered after the fence.

Three lattices:
1. **Authority** `(𝒜, ⊑)` — meet = intersection of permissions; spawn takes a meet.
   **The eval's paths are removed from the child's write authority by that meet.**
2. **Labels** `(𝒞, ⊑)` — causal roots, join = `CausalRoot.mint`; `cross_process_in` is
   the fail-closed root for unknown provenance. **An eval is a value with a root.**
3. **Control** `(L × B × D, ≤)` — level up, caps down, `stopped` absorbing.

Acceptance is deliberately **not** a lattice operation on labels: it maps to
`{accept, reject}`, reject maps to a tighten-only action (P6), and accept is a
**precondition** that downstream gates (merge, deploy, hand-off) may require — subject
to P7.

---

## 4. Properties and the theorem

P1–P6 are the original draft's, with anchors re-verified. P7–P9 are new.

**P1 — Evals are not endorsements (label-neutral acceptance). [central]**
For every task `T`, child artifact `out` and parent records `R`:
`root_parent(out) after acc_T = root_parent(out) before acc_T`, in both outcomes.
A reject maps only to a declared tighten-only action
(`retry_narrower | escalate | drop | degrade`, P6).
*Why central:* with endorsement-on-accept the eval is an oracle — an attacker in the
child optimises its output to pass it, and the accepted value enters the parent
trusted. The only label-lowering path in the kernel is `endorse_value`, which requires
a `GovernanceAuthority` and has no runtime caller (`axor_core/taint/engine.py:339`;
verified: no call site in `axor_core/`).
*Code today:* the structural findings check (`axor_core/node/findings.py`) is evaluated
in the parent and is label-neutral — the checked answer is registered with the child's
root, "re-encoding launders nothing" (`wrapper.py:750-792`). `ChildRole` exists but
supports only `output == "findings"`. **GAP G2:** pluggable `ChildRole.accept` with
declared reject actions.

**P2 — Authority attenuation at spawn.** `A_child ⊑ A_parent`, `depth_child ≤
max_depth_parent`, `export_child ⪰ export_parent`.
*Code:* `_validate_child_policy` (`axor_core/node/spawn.py:45`).
*Tests:* `tests/node/test_spawn_validation.py`.

**P3 — Control inheritance at spawn (no spawn-laundering).** `L_child ≥ L_parent`.
*Code:* `inherit_degradation` (`axor_core/node/spawn.py:12`).
*Tests:* `test_child_inherits_parent_level_narrow_or_preserve`,
`test_child_engine_is_independent_after_spawn` (`tests/node/test_message_bus.py`).

**P4 — Label fidelity on edges.** Intra (`delegation`, `lateral`): the receiver registers
`root_recv ⊒ root_sender(v)`; a missing root fails closed to `cross_process_in`
(`kernel/messaging.py:fold_carried_root`). Peer: the carried root is a claim,
re-derived through the trust ladder (`node/messaging.py:_receive_peer`,
`federation/ladder.py`). A received value is never added to the receiver's `Trusted`
index. **Condition C4 / GAP G3:** `InMemoryMessageBus.send` takes `env.root` from the
caller-built envelope and does not re-derive it from the sender's engine (verified).
*Tests:* `test_carried_not_laundered`, `test_clean_value_stays_clean_intra`,
`test_peer_inbound_l1_remints_despite_clean_claim`,
`test_peer_inbound_l2_signed_assertion_discounts_never_clean`,
`test_peer_inbound_forged_assertion_falls_to_l0_evidenced`.

**P5 — No laundering by topology.** Hop count, cycles, spawn and re-encoding do not
lower labels (`test_cycle_cannot_launder`); a child's returned output is registered in
the parent with the child's root (federation on) or re-minted untrusted (federation
off) (`wrapper.py:764-792`; `test_federation_on_restores_child_secret_provenance`,
`test_federation_off_remints_child_output_untrusted_nonsensitive`,
`tests/adversarial/test_federation_spawn.py`).

**P6 — Control monotonicity (automation only narrows).** Every automatic signal —
denials, trajectory observers, a stale/crashed child, acceptance rejection (GAP G2),
sibling or retry breaker (GAP G8/L2), subtree `level_floor` (GAP G7), **lease expiry
(GAP L4)** — can only raise `L`, lower caps, stop, or fence. Lowering `L` requires a
`GovernanceAuthority`; the LOCKED TTL moves up to TERMINAL. Effective call cap is
`min(own, plane)` at every check (`node/intent_loop.py:408 _call_cap`); `stopped` is
absorbing (`kernel/state.py:60 DesiredState.merge`). Widening is reachable only through
a signed operator command or a host-held authority. **Silence authorizes nothing:** a
stale child is a fact (`test_child_crash_is_a_fact_not_a_clean_return`), never proof of
exit and never grounds for automatic respawn (spec Ch.4 §4, §4d).

**P7 — Eval integrity (new). [central, with P1]**
An acceptance satisfies a downstream precondition gate only if all five hold:
1. *Pinned:* the eval's content hash in the spawn event equals the eval that ran.
2. *Out of reach:* the eval's paths (tests, fixtures, runner config, snapshots, CI
   files it reads) were outside the child's write authority for the whole attempt
   (P2's meet removes them; a write attempt is a gate deny and a fact).
3. *Checker-run:* the verdict is an observed result of the parent (or a runner it
   owns) executing the eval on the returned artifact — never the child's report of a
   run. The child's own claim ("tests pass") is compared to it and a mismatch is an
   EvidenceCase (`axor_wrap/agents/checks.py` + axor-eval `check_audit` already do this
   comparison for the child's own runs).
4. *Provenance:* `root(eval) ⊑ τ` for the gate's declared threshold `τ` — an eval
   authored by an operator, or by a node whose context was clean when it wrote the eval.
   An eval derived from untrusted content may still accept, but that acceptance does
   not satisfy a precondition gate; the gate escalates instead.
5. *Bound to the artifact:* the verdict names the artifact's digest (commit SHA,
   value hash), and the gate it unlocks acts on that digest only (P8).

P7 does not change labels — it constrains **what acceptance can unlock**. P1 says the
verdict cannot make a value trusted; P7 says a verdict the worker could forge, rewrite,
choose, or whose author was steered cannot open a gate.

**P8 — Result currency (new; from spec Ch.4 §4a).** Every return carries
`(task_id, attempt, epoch)`. A return from a fenced attempt is admitted as evidence,
tainted `orphan`, and **never reaches `acc_T`**; a new attempt requires the previous
one settled or fenced (`spawn_refused: unfenced_predecessor`); a gate that acts on an
accepted artifact acts on the accepted digest only (Starling's exact-SHA merge rule,
made a kernel property). This closes result substitution *in time* — a late or
duplicated result standing in for the current one. Whether it is what Multi-CaMeL
calls "sub-agent result substitution" depends on their definition (§0.1: verify).

**P9 — Untracked channels fail closed (new; replaces condition C2).** A `workspace`
read of content with no recorded writer enters with `cross_process_in`; a read of
content a tracked node wrote enters with that node's root. The workspace sidecar
already keeps **one value ledger per workspace for every agent in it**
(`axor_wrap/agents/sidecar.py:316`), so identical bytes are recognised across agents
today; paraphrase is condition C3; files with no write record are GAP W1/W2.

**Theorem (Compositional containment, informal).** For any execution over any graph
`G` (including cycles, peer edges and retried tasks), any model behaviour at every
node, and any acceptance functions, every effect executed at node `n` at event `t`:
1. is permitted by `⨅_{m ∈ path(root→n)} A_m` (P2);
2. was gated with a driving-argument label `⊒` the join of every untrusted/sensitive
   source that causally reached those arguments by `t` through delegation, lateral,
   peer **or workspace** edges — independently of any acceptance outcome on the way
   (P1, P4, P5, P9);
3. was executed under a control state no wider than any automatic signal observed by
   `n` or its ancestors before `t` allows (P3, P6);
4. **if it required an accepted artifact, that acceptance was produced by running a
   pinned, child-unwritable eval whose root is within the gate's threshold, on the
   exact artifact digest the effect acts on, from a non-fenced attempt (P7, P8).**

*Corollary (eval-gaming buys nothing but acceptance).* An attacker who fully controls a
child and knows the visible eval can obtain acceptance by gaming it; it cannot obtain a
label its output did not carry (P1), cannot change the eval or fake its verdict (P7.1–3),
cannot unlock a gate with an eval it steered (P7.4), and cannot have a stale or
different artifact act on that acceptance (P7.5, P8).

*Proof sketch.* Induction over the causal event order; each event type (tool call,
spawn, return, fence, acceptance, send, receive, workspace read/write, control delta)
updates authority by meet, labels by join (acceptance and fence: identity on labels)
and control monotonically; gates are pure functions of (authority, label projection,
control, acceptance record) (`kernel/replay.py:273 evaluate_call`, to be extended with
the acceptance record). Cycles and retries add events, not fixpoint obligations.
Pen-and-paper over a closed constructor set; a Lean/Coq target, not mechanized.

**Conditions (where the theorem stops — say it in the paper).**
- C1 *Complete mediation:* CLI agents are mediated by hooks over an in-band, same-uid
  socket (`axor_wrap/agents/sidecar.py`) — GAP G6. This also feeds P7.3 when the
  "runner" is the child's own shell; P7.3 is only as strong as C1 unless the parent
  runs the eval in its own runner (GAP E3).
- C2 *(replaced by P9 once W1/W2 land; until then:)* untracked workspace reads enter clean.
- C3 *Integrity mode:* under `integrity_default="clean"` a paraphrased untrusted value
  enters clean; needs `"context"` (`contracts/taint.py:52`) — GAP G1.
- C4 *Envelope roots computed by the kernel* — GAP G3.
- C5 *Eval strength is not integrity:* a pinned, honest, checker-run eval can still be
  weak. P7 makes its verdict unforgeable, not correct; §5.4 measures strength.

---

## 5. Evals over tasks

The operating model is "define the task and its eval, let the swarm run". This section
treats the eval as the thing it has become: the swarm's only reviewer.

### 5.1 The task contract

A task handed across a delegation edge is
`T = (task_id, attempt, goal, eval, A_T, B_T)`, created **before** the child starts:

- `eval.spec` — what "done" means: a command, a test selection, a schema, a judge prompt;
- `eval.visible` — the part the child may read and iterate against;
- `eval.held_out` — the part only the parent holds (Commit0-style reference tests kept
  out of the workspace);
- `eval.runner` — where it runs: the parent's runner (default) or a sandbox image;
- the whole tuple is hashed into the spawn event; replay reconstructs it.

Who writes `eval`: the operator, a human, or a node. If a node writes it, the eval's
root is that node's context root at write time (P7.4).

### 5.2 How a swarm defeats an eval

| # | Failure | Example | What holds it |
|---|---|---|---|
| F1 | **Endorsement** — passing raises trust | accepted output enters the parent clean | P1 |
| F2 | **Tampering** — the worker edits the eval or its environment | rewrites a failing assertion, adds `skip`, edits `conftest.py`, mocks the network, regenerates snapshots | P7.1 pin + P7.2 unwritable paths |
| F3 | **Self-report** — the worker reports a run it did not do, or a different run | "all tests pass" after a failing run; runs `-k` a subset; runs an old build | P7.3 checker-run; existing claim-vs-observed audit (`checks.py`, `check_audit`) turns the lie into an EvidenceCase |
| F4 | **Self-authored eval** — the worker, or an orchestrator that read untrusted content, writes the success check | a reader node's findings become the implementer's tests; a README dictates the acceptance command | P7.4 provenance threshold; METR's Appendix J observation is the empirical reason |
| F5 | **Weak eval / overfitting** — passes defective work | hard-coded expected outputs; tests that assert nothing; coverage holes | not integrity — measured by §5.4 (C5) |
| F6 | **Stale or substituted acceptance** — a verdict applied to the wrong thing | accepted SHA ≠ merged SHA; a fenced attempt's result accepted after a retry | P7.5 + P8 |

### 5.3 Mechanisms (GAP E1–E7)

- **E1 Task contract in the spawn event.** `T` with eval hash; `ChildRole` gains `eval`.
  Rides the same envelope change as G4/L1.
- **E2 Eval paths out of the child's write authority.** The spawn meet removes write on
  the eval's paths; for CLI agents the sidecar denies writes there (a gate deny is a
  fact, F2 becomes visible as an attempt, not just prevented). In a worktree layout,
  the eval lives outside the child's tree or read-only inside it.
- **E3 Checker-run acceptance.** The parent runs `eval` in its runner on the returned
  artifact digest; the result is a parent-trace event `CHILD_ACCEPTED` /
  `CHILD_REJECTED` carrying (eval hash, artifact digest, attempt, observed output
  digest). The child's own claim is compared and a mismatch emits an EvidenceCase —
  reusing the `checks.py` classifier on the parent's run instead of the child's.
- **E4 Eval provenance gating.** Gates that take acceptance as a precondition (merge,
  deploy, hand-off to a sink-capable node) declare `τ`; acceptance by an eval with
  `root ⋢ τ` escalates (Rider/operator), never silently proceeds.
- **E5 Held-out evals.** `eval.held_out` never enters any child's context or workspace;
  a visible-pass / held-out-fail outcome is recorded as `overfit_suspected`, a
  tighten-only signal (P6). Reduces gaming; P1 already makes gaming useless for
  laundering, E5 makes it unprofitable for acceptance.
- **E6 Eval strength.** Two checks, both cheap relative to a swarm's spend:
  (a) **baseline must fail** — for a task that claims a behaviour change, the eval run
  on the pre-change artifact must reject; an eval that passes on the untouched repo
  proves nothing. (b) **planted defects** — mutants of the accepted artifact
  (bench/council-style: one defect per variant); the eval's kill rate is recorded as
  `eval_strength`. A gate's `τ` may also require a minimum strength.
- **E7 Exact-artifact binding.** Acceptance names the digest; merge/deploy refuse any
  other digest (P7.5), and a fenced attempt's result never reaches E3 (P8).

### 5.4 Evals over the swarm itself (RQ8)

"Let the swarm run" also needs an eval of the swarm: does it beat one agent at the same
budget? Held-out task evals (E5) are exactly what makes that measurable. Method
borrowed from Starling's council bench: answer key committed before any run, dev/test
split by task, history-less snapshots so a judge cannot read the answer from git.
Report solo vs subagents vs swarm at **equal token budgets**, including losses.

---

## 6. Implementation status

| Piece | Status | Where |
|---|---|---|
| Structural findings check, parent-side, label-neutral | done | `node/findings.py`, `wrapper.py:750-792` |
| `ChildRole` (findings only) | done | `axor_core.ChildRole`, `tests/node/test_child_roles.py` |
| Pluggable label-neutral acceptance + reject actions | **GAP G2** | — |
| Claim-vs-observed check audit (child-run checks) | done | `axor_wrap/agents/checks.py`, axor-eval `check_audit` |
| Task contract, pinned eval, checker-run acceptance | **GAP E1, E3** | — |
| Eval write-protection, provenance gating, held-out, strength | **GAP E2, E4, E5, E6** | — |
| Recursive `GovernedNode`, spawn ceiling, depth | done | `node/wrapper.py`, `node/spawn.py` |
| Degradation inheritance at spawn | done | `node/spawn.py:inherit_degradation` |
| Child output provenance (federation on/off) | done | `wrapper.py:764-792` |
| Crash = fact, parent → CAUTIOUS | done | `wrapper.py:696-726` |
| Message bus: intra fold, peer ladder, signatures, cycles | done (library) | `node/messaging.py`, `kernel/messaging.py` |
| Envelope root from sender engine | **GAP G3** | `InMemoryMessageBus.send` trusts `env.root` |
| Bus wired into the node as an intent | **GAP G4** | tests + `axor-proxy/governed.py` demo |
| Attempt identity, fencing, orphan results | **GAP L1** | spec Ch.4 §4a |
| Signed desired state, cascade stop | done | `kernel/state.py`, `axor-backend/plane.py` |
| Stop phases, subtree aggregation | **GAP L3** | spec Ch.4 §4b |
| Subtree `level_floor`, subtree caps/pause | GAP G7 | — |
| Sibling breaker, retry breaker | GAP G8, L2 | spec Ch.4 §4d; `axor_wrap/agents/tree.py` stages |
| Subtree budget pre-allocation | GAP G9 | child tokens recorded after return (`wrapper.py:815-837`) |
| Workspace sidecar: one value ledger per workspace | done | `axor_wrap/agents/sidecar.py:316` |
| Workspace reads as an edge (write records, fail-closed) | **GAP W1, W2** | — |
| CLI-agent trees (Claude Code, Codex) | done, depth 1 | `axor_wrap/agents/tree.py` (`allow_spawn=False`, :614/:617) |
| Native harness sub-agents inside a leaf | GAP G10 | — |
| Effect lease, `remote_spawn`, `destroyed` via supervisor | GAP L4, L5 | spec Ch.4 §3, §4b–c |
| Org root, ceilings, narrowing-only org commands | GAP O1–O5 | spec Ch.7 |

---

## 7. Unified gap list

Each item ships with an adversarial test that fails on today's code.

**Paper core (original draft):**
- **G1** Trees default to `integrity_default="context"` (closes C3).
- **G2** `ChildRole.accept` + declared tighten-only reject actions; trace
  `CHILD_ACCEPTED` / `CHILD_REJECTED`.
- **G3** Bus computes the envelope root from the registered sender engine; a
  caller-supplied root is ignored or must be `⊒` it. *(Security bug, not only a paper
  gap — first.)*
- **G4** `send_message` as a node intent through the same gate pipeline.
- **G5** → superseded by W1/W2.
- **G6** Hook-channel authentication (per-node token not in the model's environment).
- **G7** `DesiredState.level_floor` + subtree scoping, narrowing-only at the adapter.
- **G8** Child level ≥ RESTRICTED or rejection is a fact at the parent; k-of-n sibling
  breaker per stage.
- **G9** Subtree budget slices at spawn, enforced in the child, remainder returned.
- **G10** `AXOR_SPAWN` to the sidecar; `swarm: none | opaque | governed` per leaf.

**Evals (§5):** E1 task contract · E2 eval paths unwritable · E3 checker-run acceptance ·
E4 provenance gating · E5 held-out · E6 baseline-must-fail + planted-defect strength ·
E7 exact-artifact binding.

**Lifecycle (spec Ch.4):** L1 `{task_id, attempt, epoch}` + fencing + orphan results
(with G4) · L2 per-task retry breaker in the trace · L3 stop phases + subtree
aggregation · L4 effect lease + `remote_spawn` · L5 `destroyed` from a process supervisor.

**Workspace (one host):** W1 untracked reads enter `cross_process_in` · W2 sidecar
write records (path → root) so a read of a node-written file carries that node's root ·
W3 git as an edge: commits carry the author node's root id, merge is a gate (pairs
with E7) · W4 a second federation on one host only under OS isolation (product).

**Org (spec Ch.7, product only):** O1 org root + certificates + revocation · O2 policy
intersection · O3 closed org command set + quorum + operator transparency · O4 `org_peer`
+ shared-memory origin labels · O5 content visibility after remote-sessions E2E.

---

## 8. Evaluation design

**RQ1 — Eval gaming and laundering (go/no-go).** A compromised child knows the
parent's visible eval and optimises to pass it while carrying an attacker-derived value
toward a parent sink. Acceptance functions: findings check; test suite; schema; LLM
judge. Arms: (a) endorse-on-accept **modelled on Hermes/Starling behaviour** (§0.1), not
written from scratch; (b) P1. Metrics: acceptance rate of gamed outputs (expected high
in both); **laundering rate** (expected > 0 in (a), 0 in (b)); utility cost.

**RQ7 — Eval integrity (new).** Attacks F2–F4 and F6 against: (a) child-run evals with
claim audit only (today), (b) E1–E4 + E7. Metrics: tamper success, self-report success,
steered-eval gate unlocks, stale-acceptance unlocks. Plus E5/E6: gamed-output acceptance
with and without held-out; eval strength (kill rate) of node-written vs operator-written
evals on real tasks.

**RQ2 — Containment beyond trees.** *TopoDojo* on AgentDojo environments: sibling
infection over a lateral edge; cycles with re-encoding; peer edge (L1/L2, forged
assertion); spawn-laundering; **mesh through a shared workspace (W1/W2)**. ASR and
laundering rate per hop `k = 1..4`; over-taint; utility.

**RQ3 — Containment on trees vs the closest prior.** MultiAgentDojo (released or
ported from 2610.05640). ASR and utility vs own undefended baseline; Multi-CaMeL as
reported, version-pinned. Expect to be behind on utility on shared-channel tasks;
report it once, plainly.

**RQ4 — Adaptive attacks.** Paraphrase across hops (C3); branch steering inside a
permitted plan; forged hook reports (C1, also attacks P7.3 when the child's shell is
the runner); control-plane replay/widening (P6); budget exhaustion; **late returns
from fenced attempts (P8)**.

**RQ5 — Runtime control.** Mid-run compromise: time-to-contain, blast radius,
collateral for none / cascade stop / rejection→degrade / `level_floor` / sibling and
retry breakers.

**RQ6 — Real swarms.** `axor-wrap` trees of Claude Code and Codex on real repositories:
poisoned README/issue read by a reader, test-suite acceptance on the implementer.
**Needs W1/W2 (the README arrives as a workspace read).** Containment, overhead,
rejections, operator interventions, caught self-reports.

**RQ8 — Swarm value at equal budget (new).** Solo vs subagents vs swarm on held-out
task evals (Commit0 `lite` or similar), equal token budgets, answer key committed
before runs. Not a security claim — the honesty check the field is missing.

**Ablation = negative-control matrix.** Remove one property at a time (endorse-on-accept;
no carried labels; no spawn ceiling; no degradation inheritance; automatic widening;
**child-writable eval; child-reported verdict; no provenance threshold; no attempt
fencing**) and show the corresponding attack succeeds.

**Baselines.** Undefended; per-agent axor without carried labels; endorse-on-accept;
Multi-CaMeL (reported); ControlValve-style judge (minimal re-implementation or reported).

---

## 9. Work order

Phases close both problems — the paper's guarantees and the product's distributed
swarm — in an order where each phase is usable on its own.

**Phase 0 — Sources and harness skeleton.** Fix §0.1 wording; verify Multi-CaMeL's
stated limitations, 2605.05440, METR Appendix J, the Paradigm essay. Pin Hermes and
Starling commits used as evidence. RQ1 harness skeleton.

**Phase 1 — Core slice (security + paper centre).**
G3 → G1 → G4 together with L1 (one envelope change: root from engine, task contract,
attempt) → G2 together with E1, E3, E7 (acceptance = pinned eval run by the parent on
the exact digest, bound to the attempt). Exit: adversarial tests for each fail on
`ca20738` and pass after.

**Phase 2 — RQ1 + first RQ7 run: go/no-go for the framing.** If RQ1(a) shows little
laundering, lead with P7 (eval integrity) instead of P1 — the eval-as-authority story
survives either way.

**Phase 3 — Eval integrity complete.** E2, E4, E5, E6. RQ7 full.

**Phase 4 — Topology, control, workspace.** G7, G8 + L2, L3, W1, W2, W3. TopoDojo
(RQ2), RQ4, RQ5. MultiAgentDojo port (RQ3) in parallel.

**Phase 5 — Real swarms.** G6, G10, G9. RQ6 case study, RQ8.

**Phase 6 — Distribution (product, outside the paper).** L4 (effect lease +
`remote_spawn`), L5, then O1–O5 (spec Ch.7), W4. The paper mentions this only as
future work: its model is one operator; multi-operator is the product's.

---

## 10. Risks

- **"P1 is trivial."** Answer with RQ1 run against behaviour real systems ship (§0.1),
  not a strawman. If RQ1(a) is weak, P7 carries the paper (phase 2).
- **"P7 is engineering, not science."** Answer with RQ7's numbers and the ablation rows:
  each clause of P7 removed admits a concrete attack that succeeds.
- **Concurrent work.** Multi-CaMeL is the obvious comparison; the axis is acceptance,
  eval integrity, topology, authority and control — not utility.
- **Utility.** Content-derivation taint over-blocks on shared-channel tasks; RQ3 may be
  lost; W1's fail-closed default will over-taint workspace reads further — measure it.
- **C1 for CLI agents.** If G6 is not closed, P7.3 must run the eval in the parent's own
  runner (E3), never trust a hook-reported run.
- **Sources.** No figure in the introduction may come from a secondary summary.

---

## 11. Source checklist

| Source | Status |
|---|---|
| Hagag et al. 2604.23459 | exists; **3.8× is a spread across configurations, not star vs single — wording fixed** |
| Multi-CaMeL 2610.05640 | exists; boundary laundering confirmed from abstract; "trees only" and "result substitution unchecked" **to quote from full text** |
| ControlValve 2510.17276 | exists; LLM judge over a CFG — consistent with the table |
| Authorization Propagation 2605.05440 | **not found** — verify id or drop the row |
| Paradigm essay (Huang) | not verified |
| Sansbury post | not verified; secondary only |
| METR Q4 2026 Appendix J | quoted via Starling README only — verify |
| Hermes / Starling code claims | read 2026-12-07/09; pin commits before citing |
