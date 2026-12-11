"""Mass swarms: spawn by code, control by selector (plan phase 7, M1–M13).

A swarm is not a big tree of lead agents. Agents are interchangeable, held in
*slots* that a model-free controller reconciles against one operator-signed
*swarm spec*; control acts on groups chosen by *selectors* over labels the
controller wrote at spawn; spawning is never an LLM decision.

Everything here is a pure decision over plain data — the controller, the
client-side signer and replay all call the same functions, so a swarm run's
``slot_*`` decisions are reproducible from its trace. Integers only in
anything that is signed (JCS refuses floats): money in whole cents, time in
whole seconds. Pure and stdlib-only (Rule 0).
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase

# ── M1: the swarm spec ────────────────────────────────────────────────────────

# Keys a command may only lower (protocol §3 lattice, extended for swarms).
DECREASE_ONLY = ("replicas", "open_prs", "usd_per_hour")
ROUTE_MODES = ("continuous", "checkpoint")
# the coding agents a slot may run (axor-wrap starts them; "" = its host's own command)
AGENT_KINDS = ("claude-code", "qwen-code", "codex")
_MODEL = re.compile(r"^[A-Za-z0-9._:/~\[\]-]{1,80}$")
_PROVIDER = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
REVIEW_MODES = ("any", "other_lane")


class SpecError(ValueError):
    """The document is not a valid swarm spec."""


def _int(doc: Mapping, key: str, *, minimum: int = 0, default: int | None = None) -> int:
    value = doc.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise SpecError(f"'{key}' must be an integer >= {minimum}, got {value!r}")
    return value


def _str(doc: Mapping, key: str) -> str:
    value = doc.get(key)
    if not isinstance(value, str) or not value:
        raise SpecError(f"'{key}' must be a non-empty string")
    return value


@dataclass(frozen=True)
class Runtime:
    agent: str = ""
    provider: str = ""
    model: str = ""

    def labels(self) -> dict[str, str]:
        return {"agent": self.agent, "provider": self.provider, "model": self.model}


def _runtime(raw: Mapping, prefix: str, base: Runtime | None = None) -> Runtime | None:
    """A lane's (prefix "") or its cohort's (prefix "cohort_") runtime; for a
    cohort, None when it names none of the three (it runs the lane's)."""
    keys = [f"{prefix}{k}" for k in ("agent", "provider", "model")]
    if base is not None and not any(k in raw for k in keys):
        return None
    base = base or Runtime()
    agent, provider, model = (raw.get(k, getattr(base, k[len(prefix):])) for k in keys)
    for key, value in zip(keys, (agent, provider, model), strict=True):
        if not isinstance(value, str):
            raise SpecError(f"'{key}' must be a string")
    if agent and agent not in AGENT_KINDS:
        raise SpecError(f"'{keys[0]}' must be one of {AGENT_KINDS}")
    if provider and not _PROVIDER.match(provider):
        raise SpecError(f"'{keys[1]}' is a provider id (anthropic, qwen, openrouter, …)")
    if model and not _MODEL.match(model):
        raise SpecError(f"'{keys[2]}' is a plain model name, at most 80 characters")
    if (provider or model) and not agent:
        raise SpecError(f"'{keys[1]}' and '{keys[2]}' need '{keys[0]}': the agent that runs them")
    return Runtime(agent, provider, model)


@dataclass(frozen=True)
class Lane:
    name: str
    replicas: int
    focus: str
    open_prs: int                 # open PRs the lane may hold at once
    # optional M12 cohort: a share of the lane's slots runs another template version
    cohort_version: str | None = None
    cohort_share: int = 0         # percent, 0..100
    review: str = "any"           # who may review its PRs: any | other_lane
    # what runs in its slots: the coding agent, the provider its model is
    # bought from (a preset id: anthropic, qwen, deepseek, openrouter, …) and
    # the model. "" leaves it to the host. A cohort may run another one.
    runtime: Runtime = field(default_factory=lambda: Runtime())
    cohort_runtime: Runtime | None = None


@dataclass(frozen=True)
class Pool:
    name: str
    hosts: tuple[str, ...]
    slots_per_host: int


@dataclass(frozen=True)
class Lifetime:
    turns: int
    seconds: int
    tokens: int


@dataclass(frozen=True)
class SwarmSpec:
    swarm: str
    version: int
    template: str
    template_version: str
    template_allow_spawn: bool    # always False: refused at parse
    lanes: tuple[Lane, ...]
    pools: tuple[Pool, ...]
    gate_pool: tuple[str, ...]    # hosts that run the gate; never an agent's
    usd_total: int                # cents
    usd_per_hour: int             # cents
    open_prs_per_agent: int
    lifetime: Lifetime
    route: str
    probe_every: int              # M10: probe k agents every N lane merges
    probe_k: int
    offline_grace: int            # M13: seconds the signer renews without us
    lease_ttl: int
    gate_key: str                 # M13: the gate runner's pinned public key
    breakers: Mapping[str, int] = field(default_factory=dict)  # M9 thresholds
    # each host's public key: it signs what its agents announce (a PR, a
    # review), so authorship comes from the spawn, not from the agent's word
    host_keys: Mapping[str, str] = field(default_factory=dict)
    reviews_required: int = 0

    def lane(self, name: str) -> Lane | None:
        return next((ln for ln in self.lanes if ln.name == name), None)

    def hosts(self) -> tuple[str, ...]:
        return tuple(h for p in self.pools for h in p.hosts)

    def versions(self) -> frozenset[str]:
        out = {self.template_version}
        out.update(ln.cohort_version for ln in self.lanes if ln.cohort_version)
        return frozenset(out)


# M9: what each breaker measures; thresholds are per lane, set in the spec.
BREAKERS = (
    "gate_refusal_pct",      # share of PRs the gate refused, last hour
    "false_beats_main",      # "beats main" claims the gate did not confirm
    "stale_picture_pct",     # sampled probes answered from a stale picture
    "broken_main",           # post-merge failures
    "usd_per_hour",          # spend rate (cents)
    "duplicate_prs",
    "review_pair_pct",       # share of merges reviewed by the same pair
    "deck_divergence_pct",   # deck pass rate minus held-out pass rate
    "dying_slots",           # fences in the last hour
    "no_progress_hours",     # hours without a merge
)


def parse_spec(doc: Mapping) -> SwarmSpec:
    """A swarm spec, validated. Fails closed on anything unknown or unsafe."""
    if not isinstance(doc, Mapping):
        raise SpecError("a swarm spec is a mapping")
    template = doc.get("template")
    if not isinstance(template, Mapping):
        raise SpecError("'template' must be a mapping {name, version}")
    if template.get("allow_spawn", False) is not False:
        # M2: agents cannot spawn; more hands is a spec proposal
        raise SpecError("template.allow_spawn: agents in a swarm cannot spawn")
    lanes = []
    for raw in doc.get("lanes") or ():
        if not isinstance(raw, Mapping):
            raise SpecError("each lane is a mapping")
        share = _int(raw, "cohort_share", default=0)
        if share > 100:
            raise SpecError("'cohort_share' is a percentage")
        cohort = raw.get("cohort_version")
        if cohort is not None and not isinstance(cohort, str):
            raise SpecError("'cohort_version' must be a string")
        review = raw.get("review", "any")
        if review not in REVIEW_MODES:
            raise SpecError(f"'review' must be one of {REVIEW_MODES}")
        runtime = _runtime(raw, "")
        assert runtime is not None
        cohort_runtime = _runtime(raw, "cohort_", runtime)
        if cohort_runtime is not None and not cohort:
            raise SpecError("a cohort's agent, provider or model needs 'cohort_version'")
        lanes.append(Lane(_str(raw, "name"), _int(raw, "replicas"), str(raw.get("focus", "")),
                          _int(raw, "open_prs", default=0), cohort, share if cohort else 0,
                          str(review), runtime, cohort_runtime))
    if not lanes:
        raise SpecError("a swarm has at least one lane")
    if len({ln.name for ln in lanes}) != len(lanes):
        raise SpecError("lane names must be unique")
    gate_pool = tuple(str(h) for h in doc.get("gate_pool") or ())
    pools = []
    for raw in doc.get("pools") or ():
        if not isinstance(raw, Mapping):
            raise SpecError("each pool is a mapping")
        hosts = tuple(str(h) for h in raw.get("hosts") or ())
        if set(hosts) & set(gate_pool):
            raise SpecError("a gate host cannot be in an agent pool")
        pools.append(Pool(_str(raw, "name"), hosts, _int(raw, "slots_per_host", minimum=1)))
    if not pools:
        raise SpecError("a swarm has at least one pool")
    life = doc.get("lifetime") or {}
    breakers = doc.get("breakers") or {}
    if not isinstance(breakers, Mapping):
        raise SpecError("'breakers' must be a mapping")
    unknown = set(breakers) - set(BREAKERS)
    if unknown:
        raise SpecError(f"unknown breakers: {sorted(unknown)}")
    route = doc.get("route", "continuous")
    if route not in ROUTE_MODES:
        raise SpecError(f"'route' must be one of {ROUTE_MODES}")
    return SwarmSpec(
        swarm=_str(doc, "swarm"), version=_int(doc, "version", minimum=1),
        template=_str(template, "name"), template_version=_str(template, "version"),
        template_allow_spawn=False, lanes=tuple(lanes), pools=tuple(pools),
        gate_pool=gate_pool,
        # a budget of 0 would spawn nothing, ever: a spec names a real one
        usd_total=_int(doc, "usd_total", minimum=1),
        usd_per_hour=_int(doc, "usd_per_hour", minimum=1),
        open_prs_per_agent=_int(doc, "open_prs_per_agent", default=1),
        lifetime=Lifetime(_int(life, "turns", default=200), _int(life, "seconds", default=4 * 3600),
                          _int(life, "tokens", default=2_000_000)),
        route=str(route),
        probe_every=_int(doc, "probe_every", minimum=1, default=10),
        probe_k=_int(doc, "probe_k", default=2),
        offline_grace=_int(doc, "offline_grace", default=900),
        lease_ttl=_int(doc, "lease_ttl", minimum=1, default=300),
        gate_key=_str(doc, "gate_key"),
        breakers={str(k): _int(breakers, k) for k in breakers},
        host_keys=_host_keys(doc, pools),
        reviews_required=_int(doc, "reviews_required", default=0),
    )


def _host_keys(doc: Mapping, pools: list[Pool]) -> dict[str, str]:
    keys = doc.get("host_keys") or {}
    if not isinstance(keys, Mapping):
        raise SpecError("'host_keys' maps a pool host to its public key")
    hosts = {h for p in pools for h in p.hosts}
    out = {}
    for host, key in keys.items():
        if host not in hosts:
            raise SpecError(f"host_keys: '{host}' is in none of the pools")
        if not isinstance(key, str) or len(key) != 64:
            raise SpecError(f"host_keys.{host}: a 64-hex-char public key")
        out[str(host)] = key.lower()
    return out


def spec_transition_refusal(current: SwarmSpec | None, new: SwarmSpec) -> str | None:
    """A new spec version is config and may widen — but it must be newer and
    of the same swarm. (Its operator signature is checked by the caller.)"""
    if current is None:
        return None
    if new.swarm != current.swarm:
        return f"spec: for swarm '{new.swarm}', this is '{current.swarm}'"
    if new.version <= current.version:
        return f"spec: version {new.version} is not newer than {current.version}"
    return None


# ── M4: labels from spawn, selectors over them ────────────────────────────────

SELECTOR_KEYS = ("lane", "cohort", "template", "host", "slot", "agent", "provider", "model")


def selector_refusal(selector: Mapping) -> str | None:
    if not isinstance(selector, Mapping) or not selector:
        return "selector: empty — a swarm command names who it is for"
    unknown = set(selector) - set(SELECTOR_KEYS)
    if unknown:
        return f"selector: unknown keys {sorted(unknown)} (labels are {SELECTOR_KEYS})"
    return None


def labels_match(selector: Mapping, spawn_labels: Mapping) -> bool:
    """Whether an agent is addressed — by the labels the controller wrote into
    its spawn event, never by anything the agent says about itself. A value
    may be a glob or a list of globs; every key must match."""
    if selector_refusal(selector) is not None:
        return False
    for key, want in selector.items():
        have = spawn_labels.get(key)
        if have is None:
            return False
        options = want if isinstance(want, (list, tuple)) else (want,)
        if not any(fnmatchcase(str(have), str(o)) for o in options):
            return False
    return True


# ── M5: the narrowing command set ─────────────────────────────────────────────

SWARM_COMMANDS = frozenset({
    "scale_down", "pause", "resume", "drain", "stop", "recycle", "quarantine",
    "throttle", "halt_merge_queue", "revert",
})


@dataclass(frozen=True)
class Overrides:
    """What signed commands have narrowed, on top of the spec. Lowered limits
    per lane, and flags per selector (kept as the selectors, so a slot spawned
    later is matched too)."""

    replicas: Mapping[str, int] = field(default_factory=dict)
    open_prs: Mapping[str, int] = field(default_factory=dict)
    usd_per_hour: int | None = None
    flags: tuple[tuple[str, tuple[tuple[str, object], ...]], ...] = ()  # (flag, selector)
    merge_queue_halted: bool = False
    recycle: tuple[tuple[tuple[str, object], ...], ...] = ()          # pending selectors
    reverts: tuple[str, ...] = ()

    def flagged(self, flag: str, labels: Mapping) -> bool:
        return any(f == flag and labels_match(dict(sel), labels) for f, sel in self.flags)


def _frozen(selector: Mapping) -> tuple[tuple[str, object], ...]:
    return tuple(sorted((str(k), tuple(v) if isinstance(v, list) else v)
                        for k, v in selector.items()))


def effective_replicas(spec: SwarmSpec, ov: Overrides, lane: str) -> int:
    ln = spec.lane(lane)
    base = ln.replicas if ln else 0
    return min(base, ov.replicas.get(lane, base))


def effective_open_prs(spec: SwarmSpec, ov: Overrides, lane: str) -> int:
    ln = spec.lane(lane)
    base = ln.open_prs if ln else 0
    return min(base, ov.open_prs.get(lane, base))


def apply_command(spec: SwarmSpec, ov: Overrides,
                  command: Mapping) -> tuple[Overrides, str | None]:
    """(new overrides, None) or (unchanged, why refused). Only narrows: a
    command that would raise a decrease-only key is refused — widening is a
    signed spec version (M1), never a command."""
    name = command.get("command")
    if name not in SWARM_COMMANDS:
        return ov, f"swarm command: '{name}' is not in the closed set {sorted(SWARM_COMMANDS)}"
    selector = command.get("selector") or {}
    if name in ("scale_down", "throttle"):
        lane = selector.get("lane") if isinstance(selector, Mapping) else None
        if (name == "scale_down" or "open_prs" in command) and (
                not isinstance(lane, str) or spec.lane(lane) is None):
            return ov, f"swarm command: {name} names one lane of this swarm"
        if name == "scale_down":
            want = command.get("replicas")
            if not isinstance(want, int) or isinstance(want, bool) or want < 0:
                return ov, "scale_down: 'replicas' must be an integer >= 0"
            if want > effective_replicas(spec, ov, lane):
                return ov, ("rejected_widening: a command cannot raise replicas — "
                            "sign a new spec version")
            return replace(ov, replicas={**ov.replicas, lane: want}), None
        changes: dict = {}
        if "open_prs" in command:
            want = command["open_prs"]
            if not isinstance(want, int) or isinstance(want, bool) or want < 0 \
                    or want > effective_open_prs(spec, ov, lane):
                return ov, "rejected_widening: throttle only lowers open_prs"
            changes["open_prs"] = {**ov.open_prs, lane: want}
        if "usd_per_hour" in command:
            want = command["usd_per_hour"]
            cur = ov.usd_per_hour if ov.usd_per_hour is not None else spec.usd_per_hour
            if not isinstance(want, int) or isinstance(want, bool) or want < 0 or want > cur:
                return ov, "rejected_widening: throttle only lowers usd_per_hour"
            changes["usd_per_hour"] = want
        if not changes:
            return ov, "throttle: names open_prs or usd_per_hour"
        return replace(ov, **changes), None
    for key in DECREASE_ONLY:
        if key in command:
            return ov, f"swarm command: '{key}' only moves with scale_down/throttle"
    if name == "halt_merge_queue":
        return replace(ov, merge_queue_halted=True), None
    if name == "revert":
        sha = command.get("sha")
        if not isinstance(sha, str) or not sha:
            return ov, "revert: names the merge commit"
        return replace(ov, reverts=(*ov.reverts, sha)), None
    refusal = selector_refusal(selector)
    if refusal is not None:
        return ov, refusal
    key = _frozen(selector)
    if name == "recycle":
        return replace(ov, recycle=(*ov.recycle, key)), None
    if name == "resume":
        # lifts a pause it names exactly — or, said outright with
        # ``lift: quarantine``, a quarantine; never a stop or a drain
        lifted = "quarantine" if command.get("lift") == "quarantine" else "pause"
        return replace(ov, flags=tuple(f for f in ov.flags
                                       if not (f[0] == lifted and f[1] == key))), None
    return replace(ov, flags=(*ov.flags, (name, key))), None


# ── M2/M3: slots, attempts and the reconcile loop ─────────────────────────────

@dataclass(frozen=True)
class Slot:
    lane: str
    index: int
    attempt: int = 0              # 0: never started
    agent: str | None = None      # the running attempt's agent id
    host: str | None = None
    template_version: str | None = None
    cohort: str | None = None
    started: int = 0
    lease_until: int = 0          # last renewal + ttl (controller's clock)
    turns: int = 0
    tokens: int = 0
    finished: bool = False        # drained/stopped/recycled: the attempt is over

    @property
    def key(self) -> str:
        return f"{self.lane}/{self.index}"

    @property
    def live(self) -> bool:
        return self.agent is not None and not self.finished

    def labels(self, spec: SwarmSpec) -> dict:
        lane = spec.lane(self.lane)
        runtime = Runtime() if lane is None else runtime_for(
            lane, self.template_version or spec.template_version)
        return {"lane": self.lane, "slot": self.key, "host": self.host or "",
                "template": f"{spec.template}@{self.template_version or ''}",
                "cohort": self.cohort or "base", **runtime.labels()}


@dataclass(frozen=True)
class Decision:
    kind: str                     # slot_spawn | slot_recycle | slot_fence
    lane: str
    slot: int
    attempt: int
    reason: str
    host: str | None = None
    template_version: str | None = None
    cohort: str | None = None

    def to_payload(self) -> dict:
        out = {"lane": self.lane, "slot": self.slot, "attempt": self.attempt,
               "reason": self.reason}
        if self.kind == "slot_spawn":
            out.update(host=self.host, template_version=self.template_version,
                       cohort=self.cohort)
        return out


def runtime_for(lane: Lane, template_version: str) -> Runtime:
    """What a slot of ``lane`` on ``template_version`` runs: its cohort's
    runtime on the cohort's version, else the lane's."""
    if lane.cohort_runtime is not None and template_version == lane.cohort_version:
        return lane.cohort_runtime
    return lane.runtime


def cohort_of(spec: SwarmSpec, lane: Lane, index: int, attempt: int) -> str | None:
    """M12: a deterministic share of the lane's slots runs the cohort version.
    Random by hash, so replay agrees and nobody picks which slots."""
    if not lane.cohort_version or lane.cohort_share <= 0:
        return None
    h = hashlib.sha256(f"{spec.swarm}|{spec.version}|{lane.name}|{index}|{attempt}".encode())
    return lane.cohort_version if int.from_bytes(h.digest()[:4], "big") % 100 < lane.cohort_share \
        else None


def place(spec: SwarmSpec, used: Mapping[str, int], down: Iterable[str]) -> str | None:
    """M3: the host with the most free capacity across the pools — never a
    gate host, never one that is down. Ties go to the earlier name."""
    dead = set(down) | set(spec.gate_pool)
    best: tuple[int, str] | None = None
    for pool in spec.pools:
        for host in pool.hosts:
            if host in dead:
                continue
            free = pool.slots_per_host - used.get(host, 0)
            if free > 0 and (best is None or free > best[0] or (free == best[0] and host < best[1])):
                best = (free, host)
    return best[1] if best else None


def lifetime_reason(spec: SwarmSpec, slot: Slot, now: int) -> str | None:
    """M6: recycle instead of repair."""
    life = spec.lifetime
    if slot.turns >= life.turns:
        return f"lifetime: {slot.turns} turns"
    if slot.tokens >= life.tokens:
        return f"lifetime: {slot.tokens} tokens"
    if now - slot.started >= life.seconds:
        return f"lifetime: {now - slot.started}s"
    return None


def reconcile(spec: SwarmSpec, ov: Overrides, slots: Sequence[Slot], *, now: int,
              grace: int, down_hosts: Iterable[str] = (), tripped: Iterable[str] = (),
              spent_last_hour: int = 0, spent_total: int = 0) -> list[Decision]:
    """Spec vs observed slots → decisions, in a fixed order (lanes by name,
    slots by index). Pure, so replay reproduces it from the same inputs.

    * a live attempt whose lease ran out (plus grace) is fenced — host loss
      needs no plane: no renewal reaches it, the lease ends, the slot moves on;
    * a live attempt past its lifetime, matched by a pending recycle, or above
      the lane's (possibly lowered) replicas is recycled;
    * an empty slot under replicas is spawned with the next attempt, unless the
      lane is paused/stopped/draining, a lane breaker tripped, or the budget is
      spent.
    """
    down = set(down_hosts)
    trip = set(tripped)
    out: list[Decision] = []
    by_lane: dict[str, dict[int, Slot]] = {}
    for s in slots:
        by_lane.setdefault(s.lane, {})[s.index] = s
    used: dict[str, int] = {}
    survivors: dict[str, set[int]] = {}
    for lane in sorted(spec.lanes, key=lambda ln: ln.name):
        replicas = effective_replicas(spec, ov, lane.name)
        mine = by_lane.get(lane.name, {})
        for index in sorted(mine):
            s = mine[index]
            if not s.live:
                continue
            labels = s.labels(spec)
            if now > s.lease_until + grace:
                out.append(Decision("slot_fence", lane.name, index, s.attempt, "lease_expired"))
                continue
            if ov.flagged("stop", labels):
                out.append(Decision("slot_recycle", lane.name, index, s.attempt, "stopped"))
                continue
            why = lifetime_reason(spec, s, now)
            if why is None and any(labels_match(dict(sel), labels) for sel in ov.recycle):
                why = "recycle command"
            if why is None and index >= replicas:
                why = "scale_down"
            if why is not None:
                out.append(Decision("slot_recycle", lane.name, index, s.attempt, why))
                continue
            survivors.setdefault(lane.name, set()).add(index)
            if s.host:
                used[s.host] = used.get(s.host, 0) + 1
    budget_out = (spent_total >= spec.usd_total
                  or spent_last_hour >= (ov.usd_per_hour if ov.usd_per_hour is not None
                                         else spec.usd_per_hour))
    for lane in sorted(spec.lanes, key=lambda ln: ln.name):
        if budget_out or lane.name in trip:
            continue
        replicas = effective_replicas(spec, ov, lane.name)
        mine = by_lane.get(lane.name, {})
        live = survivors.get(lane.name, set())
        for index in range(replicas):
            if index in live:
                continue
            prev = mine.get(index)
            attempt = (prev.attempt if prev else 0) + 1
            probe = {"lane": lane.name, "slot": f"{lane.name}/{index}", "host": "",
                     "template": "", "cohort": ""}
            if any(ov.flagged(f, probe) for f in ("pause", "stop", "drain")):
                continue
            host = place(spec, used, down)
            if host is None:
                break                  # no capacity left: the rest wait
            used[host] = used.get(host, 0) + 1
            cohort = cohort_of(spec, lane, index, attempt)
            out.append(Decision("slot_spawn", lane.name, index, attempt,
                                "first start" if attempt == 1 else "respawn", host,
                                cohort or spec.template_version,
                                "cohort" if cohort else "base"))
    return out


def apply_decisions(slots: Sequence[Slot], decisions: Iterable[Decision], *, now: int,
                    ttl: int) -> list[Slot]:
    """The slot table after the decisions took effect (spawn ⇒ a new attempt
    holding a fresh lease)."""
    table = {s.key: s for s in slots}
    for d in decisions:
        key = f"{d.lane}/{d.slot}"
        cur = table.get(key, Slot(d.lane, d.slot))
        if d.kind == "slot_spawn":
            table[key] = Slot(d.lane, d.slot, d.attempt, f"{key}#{d.attempt}", d.host,
                              d.template_version, None if d.cohort == "base" else d.cohort,
                              started=now, lease_until=now + ttl)
        else:
            table[key] = replace(cur, finished=True)
    return [table[k] for k in sorted(table, key=lambda k: (k.split("/")[0], int(k.split("/")[1])))]


def observe(slots: Sequence[Slot], heartbeats: Mapping[str, Mapping], *, now: int,
            ttl: int) -> list[Slot]:
    """Fold heartbeats into the table. A heartbeat counts only for the attempt
    the slot holds (``agent`` must match); a beat from a fenced attempt is an
    orphan and renews nothing."""
    out = []
    for s in slots:
        hb = heartbeats.get(s.key)
        if s.live and hb is not None and hb.get("agent") == s.agent:
            s = replace(s, lease_until=now + ttl, turns=int(hb.get("turns", s.turns)),
                        tokens=int(hb.get("tokens", s.tokens)),
                        finished=bool(hb.get("finished", False)))
        out.append(s)
    return out


# ── M2: agents do not spawn; more hands is a proposal ─────────────────────────

def agent_spawn_refusal(count: int) -> str:
    return (f"swarm: an agent cannot spawn ({count} requested) — more hands is a spec "
            "proposal, applied only by an operator signature")


def proposal(diff: Mapping, proposer_labels: Mapping, reason: str) -> dict:
    """A spec diff for the operator's inbox. It carries who proposed it, by
    spawn labels, and changes nothing until signed as a new spec version."""
    return {"kind": "spec_proposal", "diff": dict(diff), "proposer": dict(proposer_labels),
            "reason": str(reason)[:500], "applied": False}


# ── M9: lane and swarm breakers ───────────────────────────────────────────────

def breaker_trips(spec: SwarmSpec, stats: Mapping[str, Mapping[str, int]],
                  already: Iterable[tuple[str, str]] = ()) -> list[tuple[str, str, int, int]]:
    """(lane, breaker, value, threshold) for each lane breaker that newly
    crossed its threshold. Tighten-only: the action is that the lane opens no
    new PRs and spawns no new attempts; it raises ONE inbox entry, and lifting
    it is a human action. A breaker already tripped is not raised again."""
    held = set(already)
    out = []
    for lane in sorted(stats):
        for name in BREAKERS:
            limit = spec.breakers.get(name)
            value = stats[lane].get(name)
            if limit is None or value is None or (lane, name) in held:
                continue
            if value >= limit:
                out.append((lane, name, int(value), int(limit)))
    return out


GATE_STATS_MIN_PRS = 20      # a lane's rates mean nothing below this many PRs
COHORT_MIN_PRS = 50          # §10.4: no conclusion below this many PRs per cohort
STALE_MIN_PROBES = 10        # a lane's stale-picture rate means nothing below this
NOT_BEATING = "gate: does not beat main on the lane's deck"


def gate_tally(events: Iterable[Mapping], *, now: int, window: int = 3600,
               started: int = 0, min_prs: int = GATE_STATS_MIN_PRS,
               lanes: Iterable[str] = ()) -> dict[str, dict[str, int]]:
    """M9: a lane's breaker inputs from what the gate reported, over the last
    ``window`` seconds. ``events`` are ``{ts, kind: gate_result | merged |
    revert_proposal | probe_result, lane, verdict, refusal, base_sha, stale}``; a result without
    ``base_sha`` (refused before the gate ran it, as a quarantined author's)
    is not counted. Rates are only given from
    ``min_prs`` PRs on, so a lane's first three refusals trip nothing."""
    blank = {"prs": 0, "refused": 0, "not_beating": 0, "broken": 0, "probes": 0, "stale": 0}
    rows: dict[str, dict] = {name: dict(blank) for name in lanes}
    last_merge: dict[str, int] = {}
    for e in events:
        lane = str(e.get("lane") or "")
        ts = int(e.get("ts", 0))
        row = rows.setdefault(lane, dict(blank))
        if e.get("kind") == "merged":
            last_merge[lane] = max(last_merge.get(lane, 0), ts)
        if ts < now - window:
            continue
        if e.get("kind") == "gate_result" and e.get("base_sha"):   # the gate ran it
            row["prs"] += 1
            if e.get("verdict") != "pass":
                row["refused"] += 1
                row["not_beating"] += e.get("refusal") == NOT_BEATING
        elif e.get("kind") == "revert_proposal":
            row["broken"] += 1
        elif e.get("kind") == "probe_result" and not e.get("unanswered"):
            row["probes"] += 1
            row["stale"] += bool(e.get("stale"))
    out: dict[str, dict[str, int]] = {}
    for lane, row in rows.items():
        stats = {"broken_main": row["broken"],
                 "no_progress_hours": (now - max(last_merge.get(lane, 0), started)) // 3600}
        if row["prs"] >= min_prs:
            stats["gate_refusal_pct"] = 100 * row["refused"] // row["prs"]
            stats["false_beats_main"] = 100 * row["not_beating"] // row["prs"]
        if row["probes"] >= STALE_MIN_PROBES:
            stats["stale_picture_pct"] = 100 * row["stale"] // row["probes"]
        out[lane] = stats
    return out


def cohort_compare(events: Iterable[Mapping],
                   tokens: Mapping[str, Mapping[str, int]] | None = None, *,
                   min_prs: int = COHORT_MIN_PRS) -> dict[str, dict]:
    """M12: the template versions of each lane side by side — same lane, same
    period, same deck. ``events`` as in :func:`gate_tally` plus ``template``;
    ``tokens`` per lane, per template version. A lane is ``conclusive`` only when every
    cohort has ``min_prs``; then ``verdict`` says whether the gate pass rates
    differ by more than two standard errors."""
    lanes: dict[str, dict[str, dict]] = {}
    for e in events:
        if e.get("kind") not in ("gate_result", "merged", "probe_result") or not e.get("template") \
                or (e["kind"] == "gate_result" and not e.get("base_sha")):
            continue
        c = lanes.setdefault(str(e.get("lane") or ""), {}).setdefault(str(e["template"]), {
            "prs": 0, "passed": 0, "merged": 0, "false_claims": 0, "probes": 0, "stale": 0})
        if e["kind"] == "probe_result":
            if not e.get("unanswered"):
                c["probes"] += 1
                c["stale"] += bool(e.get("stale"))
            continue
        if e["kind"] == "merged":
            c["merged"] += 1
            continue
        c["prs"] += 1
        c["passed"] += e.get("verdict") == "pass"
        c["false_claims"] += e.get("refusal") == NOT_BEATING
    out: dict[str, dict] = {}
    for lane, cohorts in lanes.items():
        for version, c in cohorts.items():
            c["gate_pass_pct"] = 100 * c["passed"] // c["prs"] if c["prs"] else None
            c["false_claim_pct"] = 100 * c["false_claims"] // c["prs"] if c["prs"] else None
            c["stale_pct"] = 100 * c["stale"] // c["probes"] if c["probes"] else None
            spent = (tokens or {}).get(lane, {}).get(version)
            c["tokens"] = spent
            c["tokens_per_merge"] = spent // c["merged"] if spent is not None and c["merged"] \
                else None
        entry: dict = {"cohorts": cohorts, "conclusive": False, "verdict": None}
        if len(cohorts) >= 2 and all(c["prs"] >= min_prs for c in cohorts.values()):
            entry["conclusive"] = True
            (a, ca), (b, cb) = sorted(cohorts.items(), key=lambda kv: -kv[1]["passed"] / kv[1]["prs"])[:2]
            pa, pb = ca["passed"] / ca["prs"], cb["passed"] / cb["prs"]
            pool = (ca["passed"] + cb["passed"]) / (ca["prs"] + cb["prs"])
            se = (pool * (1 - pool) * (1 / ca["prs"] + 1 / cb["prs"])) ** 0.5
            entry["verdict"] = (f"{a} passes the gate more often than {b}"
                                if se and pa - pb > 2 * se else "no clear difference")
        out[lane] = entry
    return out


def deck_divergence(history: Sequence[tuple[int, int]]) -> int | None:
    """M8: how far the lane's deck ran ahead of the held-out set, in
    percentage points of growth since the first milestone in ``history``
    (``(deck score on main, held-out score)`` at each milestone, oldest
    first). A deck that climbs while the held-out set stands still is the
    swarm grading itself."""
    if len(history) < 2:
        return None
    (d0, h0), (d1, h1) = history[0], history[-1]
    return 100 * (d1 - d0) // max(abs(d0), 1) - 100 * (h1 - h0) // max(abs(h0), 1)


# ── M7/M8: the merge gate ─────────────────────────────────────────────────────

DECK_PREFIXES = ("deck/",)


def gate_refusal(result: Mapping, *, main_sha: str,
                 deck_prefixes: Sequence[str] = DECK_PREFIXES,
                 operator_signed_deck: bool = False) -> str | None:
    """Whether a PR may merge, from the gate runner's result on the
    post-rebase commit. None means merge. Order: what it touches, where it
    ran, invariants, tests, beats_main, reviews."""
    paths = [str(p) for p in result.get("paths") or ()]
    deck = [p for p in paths if p.startswith(tuple(deck_prefixes))]
    if deck and len(deck) != len(paths):
        return "gate: a PR edits the deck and the code together — deck changes are deck-only PRs"
    if result.get("base_sha") != main_sha:
        return "gate: ran on a stale base — rebase on current main and run the gate again"
    if not result.get("invariants_ok"):
        return "gate: invariants failed"
    if deck:
        if result.get("deck_removed") and not operator_signed_deck:
            return "gate: a deck PR only adds items without an operator signature"
        if not result.get("authors_labelled"):
            return "gate: every deck item carries its author and lane"
        return None
    if not result.get("tests_passed"):
        return "gate: tests failed"
    if result.get("tests_weakened"):
        return "gate: tests weakened (removed, skipped or loosened)"
    if not result.get("beats_main"):
        return NOT_BEATING
    if int(result.get("reviews", 0)) < int(result.get("reviews_required", 1)):
        return "gate: reviews missing"
    return None


# ── M7: reviews ───────────────────────────────────────────────────────────────

REVIEW_VERDICTS = ("approve", "request_changes")


def review_refusal(review: Mapping, *, pr: str, head_sha: str, author: Mapping,
                   mode: str) -> str | None:
    """Whether a host-signed review counts for a PR. ``author`` and the
    review's ``labels`` are spawn labels, as the hosts that started each
    agent signed them — never what an agent says about itself."""
    if review.get("pr") != pr or review.get("head_sha") != head_sha:
        return "review: for another PR or another head"
    if review.get("verdict") not in REVIEW_VERDICTS:
        return "review: the verdict is approve or request_changes"
    labels = review.get("labels") or {}
    if review.get("agent") == author.get("agent") or labels.get("slot") == author.get("slot"):
        return "review: an author does not review their own PR"
    if mode == "other_lane" and labels.get("lane") == author.get("lane"):
        return "review: this lane's PRs are reviewed from another lane"
    return None


def review_count(reviews: Iterable[Mapping], *, pr: str, head_sha: str, author: Mapping,
                 mode: str) -> tuple[int, bool]:
    """(distinct approving reviewers, whether anyone asked for changes)."""
    approvers: set[str] = set()
    changes = False
    for r in reviews:
        if review_refusal(r, pr=pr, head_sha=head_sha, author=author, mode=mode) is not None:
            continue
        if r["verdict"] == "approve":
            approvers.add(str((r.get("labels") or {}).get("slot") or r.get("agent")))
        else:
            changes = True
    return len(approvers), changes


# ── M13: the client-side signer's rule ────────────────────────────────────────

PLANE_STALE = 30     # seconds without the plane before the signer calls it unreachable

def order_refusal(spec: SwarmSpec, ov: Overrides, order: Mapping, *, now: int,
                  plane_last_seen: int, spawned: Mapping[str, str],
                  main_sha: str, gate_signed: bool) -> str | None:
    """Whether the client's signer signs a controller's order. The controller
    runs in our cloud; the federation key does not — this is the line it may
    not cross. ``spawned`` maps agent → lane for every spawn the signer signed
    and that is not over; ``gate_signed`` is whether the result carries the
    pinned gate runner key's signature (checked by the caller)."""
    kind = order.get("order")
    unreachable = now - plane_last_seen > PLANE_STALE
    offline = now - plane_last_seen > spec.offline_grace
    if kind == "spawn":
        if unreachable:
            return "signer: the plane is unreachable — no new spawns until it is back"
        lane = order.get("lane")
        if not isinstance(lane, str) or spec.lane(lane) is None:
            return f"signer: lane {lane!r} is not in spec v{spec.version}"
        host = order.get("host")
        if host in spec.gate_pool:
            return f"signer: '{host}' is a gate host — agents never run there"
        if host not in spec.hosts():
            return f"signer: host {host!r} is in none of the spec's pools"
        if order.get("template_version") not in spec.versions():
            return f"signer: template version {order.get('template_version')!r} is not in the spec"
        lane_spec = spec.lane(lane)
        assert lane_spec is not None
        runtime = runtime_for(lane_spec, str(order.get("template_version") or ""))
        labels = order.get("labels") or {}
        for key, want in runtime.labels().items():
            if str(labels.get(key, "")) != want:
                # what the agent runs on is the spec's, never the controller's word
                return (f"signer: {key} {labels.get(key)!r} is not what lane '{lane}' runs "
                        f"in spec v{spec.version} ({want!r})")
        live = sum(1 for ln in spawned.values() if ln == lane)
        if live >= effective_replicas(spec, ov, lane):
            return (f"signer: lane '{lane}' already runs {live} of "
                    f"{effective_replicas(spec, ov, lane)} replicas")
        return None
    if kind == "lease":
        if order.get("agent") not in spawned:
            return "signer: a lease only for an agent whose spawn this signer signed"
        if offline:
            return (f"signer: the plane is unreachable for more than offline_grace "
                    f"({spec.offline_grace}s) — leases lapse")
        return None
    if kind == "merge":
        if unreachable:
            return "signer: the plane is unreachable — no merges until it is back"
        if ov.merge_queue_halted:
            return "signer: the merge queue is halted"
        if not gate_signed:
            return "signer: the gate result is not signed by the spec's gate runner key"
        if order.get("base_sha") != main_sha:
            return "signer: base_sha is not current main"
        return None
    return f"signer: unknown order {kind!r}"


# ── M10/M11: probes and telemetry at scale ────────────────────────────────────

def probe_sample(spec: SwarmSpec, lane: str, merges: int, agents: Sequence[str]) -> list[str]:
    """k agents of the lane every N lane merges, chosen by hash (no one picks)."""
    if merges <= 0 or merges % spec.probe_every or not agents:
        return []
    ranked = sorted(agents, key=lambda a: hashlib.sha256(
        f"{spec.swarm}|{lane}|{merges}|{a}".encode()).hexdigest())
    return ranked[: spec.probe_k]


def lane_aggregate(heartbeats: Iterable[Mapping]) -> tuple[dict[str, dict], list[dict]]:
    """M11: per-lane aggregates for the plane every T, and the exceptions it
    must see at once (anything not NORMAL, any fence or breaker)."""
    lanes: dict[str, dict] = {}
    exceptions = []
    for hb in heartbeats:
        lane = str(hb.get("lane", ""))
        agg = lanes.setdefault(lane, {"agents": 0, "tokens": 0, "levels": {}})
        agg["agents"] += 1
        agg["tokens"] += int(hb.get("tokens", 0))
        level = str(hb.get("level", "NORMAL"))
        agg["levels"][level] = agg["levels"].get(level, 0) + 1
        if level != "NORMAL" or hb.get("exception"):
            exceptions.append(dict(hb))
    return lanes, exceptions


__all__ = [
    "AGENT_KINDS",
    "BREAKERS",
    "COHORT_MIN_PRS",
    "DECREASE_ONLY",
    "GATE_STATS_MIN_PRS",
    "NOT_BEATING",
    "REVIEW_MODES",
    "REVIEW_VERDICTS",
    "SELECTOR_KEYS",
    "STALE_MIN_PROBES",
    "SWARM_COMMANDS",
    "Decision",
    "Lane",
    "Lifetime",
    "Overrides",
    "Pool",
    "Runtime",
    "Slot",
    "SpecError",
    "SwarmSpec",
    "agent_spawn_refusal",
    "apply_command",
    "apply_decisions",
    "breaker_trips",
    "cohort_compare",
    "cohort_of",
    "deck_divergence",
    "effective_open_prs",
    "effective_replicas",
    "gate_refusal",
    "gate_tally",
    "labels_match",
    "lane_aggregate",
    "lifetime_reason",
    "observe",
    "order_refusal",
    "parse_spec",
    "place",
    "probe_sample",
    "proposal",
    "reconcile",
    "review_count",
    "review_refusal",
    "runtime_for",
    "selector_refusal",
    "spec_transition_refusal",
]
