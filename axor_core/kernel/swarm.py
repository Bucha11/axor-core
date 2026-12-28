"""A swarm's signed spec and the commands that narrow it (plans M1, M4, M5).

**M1, the spec.** One operator-signed document (kind ``spec``, plan O1) gives:
- lanes, each with replicas per variant and a focus;
- the variants (H1, H2): which runtime, provider and model each runs, and
  whether on a person's own subscription seat or through the API;
- the versioned agent template;
- the placement pools;
- the budgets, in tokens (total, per hour);
- the flow limits (open PRs per lane and per agent);
- the agent lifetime.

A limit nothing enforces is not signed (:func:`not_enforced`): it would say
that agents are held where they are not. A document signed before that is
still read, without those limits.

A new spec version is configuration, so it may widen.

**M5, the commands.** A command narrows the spec in force, and nothing else does.
The commands are O3's closed set (``org.NARROWING_ACTIONS``).
- ``replicas``, ``open_prs``, ``open_prs_per_agent`` and ``tokens_per_hour``
  only decrease.
- Resume and lift are not commands here, because they widen.
- A command is bound to the spec version it was signed against. A newer version
  starts from its own word: it was signed by an operator, who is above any
  command's signer.

**O2, the org ceiling.** An ``org_admin``-signed ``org_ceiling`` caps every
swarm in the org: replicas per lane and in all, spend, and which runtimes,
providers and account classes may run. It is applied last, on the machine,
over the spec and its commands (:func:`cap`), so a command signed against the
spec's own numbers still applies, and a lower ceiling narrows a running swarm
at once instead of refusing it.

**M4, selectors.** A selector matches the labels the controller wrote into an
agent's spawn event, never what the agent says about itself.

**Lanes with templates.** A spec that names ``agents`` is of a swarm one agent
leads (:mod:`axor_core.kernel.composition`): its lanes say whom that agent may
start, as what, where and for how many tokens. To the controller such a swarm
is one slot, the lead's (lane ``lead``); whoever keeps the lead's tree admits
the rest. The same commands narrow it: ``scale_down`` (agents, spawns_total;
of a lane share, min, hosts, paths) and ``throttle`` (run_tokens; of a lane
tokens).

This module only computes. Signatures are checked by ``org.chain_valid``
before anything here is called.
"""
from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from axor_core.kernel import composition as comp
from axor_core.kernel.org import NARROWING_ACTIONS, Refusal

# what a selector may name: the labels written at spawn (M4)
SELECTOR_KEYS = frozenset({"lane", "cohort", "template", "host", "slot", "variant",
                           "runtime", "provider", "model"})
_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_SPEC_KEYS = frozenset({"swarm", "lanes", "template", "pools", "budgets",
                        "lifetime", "variants", "peers", "egress"})
_SPEC_KEYS |= comp.KEYS
LEAD = "lead"                   # the one slot of a swarm that an agent leads, and its template
_LED = {"id": LEAD, "version": "1"}
_TOKENS = ("tokens_total", "tokens_per_hour")
_DOLLARS = ("usd_total", "usd_per_hour")
MAX_TOKENS = 10**12
_LANE_KEYS = frozenset({"replicas", "focus", "open_prs", "open_prs_per_agent"})
MAX_LANES = 256
MAX_REPLICAS = 10_000
# H2: the providers each runtime can drive
RUNTIME_PROVIDERS = {
    "claude-code": frozenset({"anthropic"}),
    "codex": frozenset({"openai"}),
    "qwen-code": frozenset({"qwen", "openrouter", "deepseek", "openai-compatible"}),
}
ACCOUNT_CLASSES = frozenset({"subscription", "api"})
FOCUS_MAX = 2000
_VARIANT_KEYS = frozenset({"runtime", "provider", "model", "account_class"})
_MODEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@\[\]-]{0,127}$")


@dataclass(frozen=True)
class Lane:
    name: str
    replicas: Mapping[str, int]          # variant -> slots
    focus: str = ""
    open_prs: int | None = None          # open at once; 0: none, None: no limit
    open_prs_per_agent: int | None = None


@dataclass(frozen=True)
class SwarmSpec:
    swarm: str
    seq: int                             # the spec version (the statement's seq)
    lanes: Mapping[str, Lane]
    template: Mapping[str, str]          # {"id", "version"}
    pools: tuple[str, ...]
    usd_total: float                     # dollars: read from older specs, enforced by nothing
    usd_per_hour: float
    lifetime: Mapping[str, int]          # turns, hours, tokens
    tokens_total: int = 0                # of the whole swarm, since it began; 0: no limit
    tokens_per_hour: int = 0
    # variant -> {runtime, provider, model, account_class}; empty: variants
    # are names only and the host decides what runs
    variants: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    # F1: the peer swarms it federates with; undeclared is L0
    peers: Mapping[str, Mapping] = field(default_factory=dict)
    # PG2: the hosts its agents may reach beyond the forge (their sandbox's network)
    egress: tuple[str, ...] = ()
    # whom the agent that leads may start; None: nobody leads, the lanes are slots
    composition: comp.Composition | None = None


@dataclass
class LaneState:
    """A lane as the commands since its spec version left it."""
    replicas: dict[str, int]
    open_prs: int | None
    open_prs_per_agent: int | None
    held: set[str] = field(default_factory=set)   # lane-wide pause, drain, stop, quarantine


@dataclass
class Effective:
    """What is in force: a spec version, narrowed by the commands signed
    against it."""
    spec: SwarmSpec
    lanes: dict[str, LaneState]
    usd_per_hour: float
    tokens_per_hour: int = 0                           # 0: no limit
    merge_halted: bool = False
    # narrowing by finer selectors (a cohort, a host, a slot): each agent
    # matches them against its own spawn labels
    held: list[tuple[str, dict[str, str]]] = field(default_factory=list)
    # (selector, signed at): recycles the attempts started before it, once
    recycle: list[tuple[dict[str, str], int]] = field(default_factory=list)
    applied: list[str] = field(default_factory=list)   # command doc ids, in order
    capped: list[str] = field(default_factory=list)    # what the org ceiling took (O2)
    composition: comp.Composition | None = None        # as the commands left it
    lane_held: dict[str, set[str]] = field(default_factory=dict)       # its lanes: pause, drain, stop, quarantine


def _int(value: object, name: str, top: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= top:
        raise ValueError(f"{name} is a whole number from 0 to {top}")
    return value


def _num(value: object, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or \
            not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} is a number, 0 or more")
    return float(value)


def _variants(raw: object) -> dict[str, dict[str, str]]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping) or len(raw) > MAX_LANES:
        raise ValueError(f"variants is a map of up to {MAX_LANES}")
    out = {}
    for name, v in raw.items():
        if not _NAME.match(str(name)) or not isinstance(v, Mapping):
            raise ValueError(f"variant {str(name)[:40]!r} is a name with a map")
        if set(v) - _VARIANT_KEYS:
            raise ValueError(f"variant {name}: unknown keys {sorted(set(v) - _VARIANT_KEYS)}")
        runtime, provider = str(v.get("runtime", "")), str(v.get("provider", ""))
        if runtime not in RUNTIME_PROVIDERS:
            raise ValueError(f"variant {name}: runtime is one of {sorted(RUNTIME_PROVIDERS)}")
        if provider not in RUNTIME_PROVIDERS[runtime]:
            raise ValueError(f"variant {name}: {runtime} cannot drive provider {provider[:40]!r}"
                             f" (it drives {sorted(RUNTIME_PROVIDERS[runtime])})")
        model = str(v.get("model", ""))
        if model and not _MODEL.match(model):
            raise ValueError(f"variant {name}: model {model[:40]!r} is not a model name")
        account = str(v.get("account_class", "subscription"))
        if account not in ACCOUNT_CLASSES:
            raise ValueError(f"variant {name}: account_class is one of {sorted(ACCOUNT_CLASSES)}")
        out[str(name)] = {"runtime": runtime, "provider": provider, "model": model,
                          "account_class": account}
    return out


_PEER_SPEC_KEYS = frozenset({"level", "public_key", "governance_attested",
                             "discount_classes", "send_lanes", "receive_lanes"})
_HEX_KEY = re.compile(r"^[0-9a-f]{64}$")


def _peers(raw: object, lanes: Mapping[str, Lane]) -> dict[str, dict]:
    """The spec's ``peers`` (plan F1): per peer swarm its level, its
    federation key, the message classes the L2 discount applies to, the
    lanes that may send to it and take tasks from it."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping) or len(raw) > MAX_LANES:
        raise ValueError(f"peers is a map of up to {MAX_LANES}")
    out = {}
    for name, p in raw.items():
        if not _NAME.match(str(name)) or not isinstance(p, Mapping):
            raise ValueError(f"peer {str(name)[:40]!r} is a swarm name with a map")
        if set(p) - _PEER_SPEC_KEYS:
            raise ValueError(f"peer {name}: unknown keys {sorted(set(p) - _PEER_SPEC_KEYS)}")
        level = str(p.get("level", "L0"))
        if level not in ("L0", "L1", "L2"):
            raise ValueError(f"peer {name}: level is L0, L1 or L2")
        key = str(p.get("public_key", ""))
        if (key or level != "L0") and not _HEX_KEY.match(key):
            raise ValueError(f"peer {name}: {level} needs its ed25519 public_key (hex)")
        entry: dict = {"level": level, "public_key": key,
                       "governance_attested": bool(p.get("governance_attested", False))}
        for k in ("discount_classes", "send_lanes", "receive_lanes"):
            names = p.get(k, [])
            if not isinstance(names, list) or not all(
                    isinstance(n, str) and _NAME.match(n) for n in names):
                raise ValueError(f"peer {name}: {k} is a list of names")
            if k != "discount_classes" and set(names) - set(lanes):
                raise ValueError(f"peer {name}: no lane {sorted(set(names) - set(lanes))}")
            entry[k] = sorted(set(names))
        out[str(name)] = entry
    return out


_HOST = re.compile(r"[a-z0-9][a-z0-9.-]{0,252}|\*\.[a-z0-9][a-z0-9.-]{0,250}")


def _egress(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list) or len(raw) > MAX_LANES or not all(
            isinstance(h, str) and _HOST.fullmatch(h) for h in raw):
        raise ValueError("egress is a list of host names")
    return tuple(sorted(set(raw)))


def not_enforced(body: object) -> str:
    """The limits in what is about to be signed (a spec, an org ceiling, a
    command's params) that nothing would enforce, and what to set instead;
    "" when there are none. Asked before a signature, never of a signed one."""
    if not isinstance(body, Mapping):
        return ""
    budgets = body.get("budgets")
    asked = {**body, **(budgets if isinstance(budgets, Mapping) else {})}
    out = []
    dollars = [k for k in _DOLLARS if k in asked]
    if dollars:
        out.append(f"{', '.join(dollars)}: agents run on a subscription, where a run has no price; "
                   f"limit tokens instead ({', '.join(_TOKENS)})")
    out += [f"{k}: nothing acts on it; leave it out" for k in ("flow", "probe_rate", "route_mode")
            if k in body]
    return "; ".join(out)


def parse_signed_spec(body: Mapping, seq: int | None = None) -> SwarmSpec | Refusal:
    """A signed spec document's body: the document's own keys (kind, org,
    doc_id, ...) beside the spec's are set aside, and those of an older spec
    that nothing acts on; ``seq`` is the body's."""
    try:
        seq = int(body["seq"]) if seq is None else seq
    except (KeyError, TypeError, ValueError):
        return Refusal("a signed spec names its seq")
    return _parse({k: v for k, v in body.items() if k in _SPEC_KEYS}, seq)


def parse_spec(body: Mapping, seq: int) -> SwarmSpec | Refusal:
    """A spec to be signed as a :class:`SwarmSpec`. Unknown keys, ill-typed
    values or names, and limits nothing enforces are refused, never guessed."""
    why = not_enforced(body)
    if not why and isinstance(body, Mapping) and isinstance(body.get("template"), Mapping) and body["template"].get("id") == LEAD:
        why = "a swarm that an agent leads names agents, run_tokens, lead, templates and its lanes"
    return Refusal(f"not a swarm spec: {why}") if why else _parse(body, seq)


def _parse(body: Mapping, seq: int) -> SwarmSpec | Refusal:
    try:
        if not isinstance(body, Mapping):
            raise TypeError("a spec is a map")
        unknown = set(body) - _SPEC_KEYS
        if unknown:
            raise ValueError(f"unknown keys {sorted(unknown)}")
        swarm = str(body.get("swarm", ""))
        if not _NAME.match(swarm):
            raise ValueError("swarm is a name")
        composition = None
        if comp.KEYS & set(body) - {"lanes"}:
            composition = comp.parse(body, lambda name, what: _variants({"default": what})["default"])
            if odd := {"variants", "template", "lifetime", "budgets"} & set(body):
                raise ValueError(f"a swarm that an agent leads is said in its lanes and templates, not in {sorted(odd)}")
            body = {**body, "lanes": {LEAD: {"replicas": 1}}, "template": _LED, "pools": body.get("pools") or ["laptop"],
                    "variants": {"default": composition.templates[composition.lead]}}
        raw_lanes = body.get("lanes")
        if not isinstance(raw_lanes, Mapping) or not 0 < len(raw_lanes) <= MAX_LANES:
            raise ValueError(f"lanes is a map of 1 to {MAX_LANES} lanes")
        lanes = {}
        for name, raw in raw_lanes.items():
            if not _NAME.match(str(name)) or not isinstance(raw, Mapping):
                raise ValueError(f"lane {str(name)[:40]!r} is a name with a map")
            if set(raw) - _LANE_KEYS:
                raise ValueError(f"lane {name}: unknown keys {sorted(set(raw) - _LANE_KEYS)}")
            replicas = raw.get("replicas")
            if isinstance(replicas, int):
                replicas = {"default": replicas}
            if not isinstance(replicas, Mapping) or not replicas:
                raise ValueError(f"lane {name}: replicas is a number or a map per variant")
            reps = {}
            for variant, n in replicas.items():
                if not _NAME.match(str(variant)):
                    raise ValueError(f"lane {name}: variant {str(variant)[:40]!r} is a name")
                reps[str(variant)] = _int(n, f"lane {name} replicas", MAX_REPLICAS)
            focus = raw.get("focus", "")
            if not isinstance(focus, str) or len(focus) > FOCUS_MAX:
                # never cut: what is shown before signing is what its agents are told
                raise ValueError(f"lane {name}: focus is text, at most {FOCUS_MAX} characters")
            lanes[str(name)] = Lane(
                name=str(name), replicas=reps, focus=focus,
                **{k: _int(raw[k], f"lane {name} {k}", most) for k, most in
                   (("open_prs", MAX_REPLICAS), ("open_prs_per_agent", 100)) if k in raw})
        variants = _variants(body.get("variants"))
        if variants:
            for lane in lanes.values():
                missing = set(lane.replicas) - set(variants)
                if missing:
                    raise ValueError(f"lane {lane.name}: no variant {sorted(missing)}")
        template = body.get("template")
        if not isinstance(template, Mapping) or not _NAME.match(str(template.get("id", ""))) \
                or not str(template.get("version", "")):
            raise ValueError("template is {id, version}")
        pools = body.get("pools")
        if not isinstance(pools, list) or not pools or \
                not all(isinstance(p, str) and _NAME.match(p) for p in pools):
            raise ValueError("pools is a list of pool names")
        budgets = body.get("budgets") or {}
        if not isinstance(budgets, Mapping) or set(budgets) - {*_TOKENS, *_DOLLARS}:
            raise ValueError(f"budgets is {{{', '.join(_TOKENS)}}}")
        lifetime = body.get("lifetime") or {}
        if not isinstance(lifetime, Mapping) or set(lifetime) - {"turns", "hours", "tokens"}:
            raise ValueError("lifetime is {turns, hours, tokens}")
        return SwarmSpec(
            swarm=swarm, seq=int(seq), lanes=lanes,
            template={"id": str(template["id"]), "version": str(template["version"])},
            pools=tuple(pools),
            usd_total=_num(budgets.get("usd_total", 0), "usd_total"),
            usd_per_hour=_num(budgets.get("usd_per_hour", 0), "usd_per_hour"),
            lifetime={k: _int(v, f"lifetime {k}", 10**9) for k, v in lifetime.items()},
            **{k: _int(budgets.get(k, 0), k, MAX_TOKENS) for k in _TOKENS}, variants=variants,
            peers=_peers(body.get("peers"), lanes), egress=_egress(body.get("egress", [])), composition=composition)
    except (ValueError, TypeError) as exc:
        return Refusal(f"not a swarm spec: {exc}")


def effective(spec: SwarmSpec) -> Effective:
    """A spec version as it stands before any command."""
    return Effective(spec=spec, usd_per_hour=spec.usd_per_hour, composition=spec.composition,
                     tokens_per_hour=spec.tokens_per_hour, lanes={
        name: LaneState(replicas=dict(lane.replicas), open_prs=lane.open_prs,
                        open_prs_per_agent=lane.open_prs_per_agent)
        for name, lane in spec.lanes.items()})


_CEILING_KEYS = frozenset({"max_replicas_per_lane", "max_replicas_total", "usd_per_hour",
                           "usd_total", "tokens_per_hour", "tokens_total",
                           "runtimes", "providers", "account_classes"})


@dataclass(frozen=True)
class Ceiling:
    """The org's caps on every swarm (O2); None is no cap."""
    max_replicas_per_lane: int | None = None
    max_replicas_total: int | None = None
    usd_per_hour: float | None = None
    usd_total: float | None = None
    tokens_per_hour: int | None = None
    tokens_total: int | None = None
    runtimes: frozenset[str] | None = None
    providers: frozenset[str] | None = None
    account_classes: frozenset[str] | None = None


def parse_ceiling(body: Mapping) -> Ceiling | Refusal:
    """A signed org ceiling's body. Unknown keys are refused, never guessed."""
    try:
        if not isinstance(body, Mapping):
            raise TypeError("a ceiling is a map")
        unknown = set(body) - _CEILING_KEYS
        if unknown:
            raise ValueError(f"unknown keys {sorted(unknown)}")
        out: dict = {}
        for key in ("max_replicas_per_lane", "max_replicas_total"):
            if key in body:
                out[key] = _int(body[key], key, MAX_REPLICAS * MAX_LANES)
        for key in ("usd_per_hour", "usd_total"):
            if key in body:
                out[key] = _num(body[key], key)
        for key in _TOKENS:
            if key in body:
                out[key] = _int(body[key], key, MAX_TOKENS)
                if not out[key]:
                    raise ValueError(f"{key} is 1 or more: 0 would say no limit")
        for key in ("runtimes", "providers", "account_classes"):
            if key in body:
                names = body[key]
                if not isinstance(names, list) or not all(
                        isinstance(n, str) and _NAME.match(n) for n in names):
                    raise ValueError(f"{key} is a list of names")
                out[key] = frozenset(names)
        return Ceiling(**out)
    except (ValueError, TypeError) as exc:
        return Refusal(f"not an org ceiling: {exc}")


def cap(eff: Effective, ceiling: Ceiling | None) -> Effective:
    """What is in force under the org ceiling: ``eff`` narrowed, never
    widened, and ``capped`` saying what was taken. A variant the ceiling does
    not allow runs no replicas; one the spec does not describe is not allowed
    once the ceiling names runtimes, providers or account classes. Replicas
    over a cap are taken lane by lane and variant by variant in name order,
    so every machine takes the same ones."""
    if ceiling is None:
        return eff
    out = dataclasses.replace(_copy(eff), capped=[])
    rules = (("runtime", ceiling.runtimes), ("provider", ceiling.providers),
             ("account_class", ceiling.account_classes))
    for name in sorted(out.lanes):
        state = out.lanes[name]
        for variant in sorted(state.replicas):
            what = eff.spec.variants.get(variant, {})
            for key, allowed in rules:
                if allowed is not None and state.replicas[variant] and \
                        what.get(key) not in allowed:
                    out.capped.append(f"{name}/{variant}: {key} "
                                      f"{what.get(key) or 'undeclared'} is not allowed")
                    state.replicas[variant] = 0
                    break
    if out.composition is not None:
        _cap_composition(out, ceiling)
    left = ceiling.max_replicas_total
    for name in sorted(out.lanes):
        state = out.lanes[name]
        lane_left = ceiling.max_replicas_per_lane
        for variant in sorted(state.replicas):
            n = state.replicas[variant]
            room = min(x for x in (n, lane_left, left) if x is not None)
            if room < n:
                out.capped.append(f"{name}/{variant}: {n} → {room} replicas")
                state.replicas[variant] = room
            lane_left = None if lane_left is None else lane_left - room
            left = None if left is None else left - room
    if ceiling.usd_per_hour is not None and out.usd_per_hour > ceiling.usd_per_hour:
        out.capped.append(f"usd_per_hour {out.usd_per_hour:g} → {ceiling.usd_per_hour:g}")
        out.usd_per_hour = ceiling.usd_per_hour
    if ceiling.usd_total is not None and out.spec.usd_total > ceiling.usd_total:
        out.capped.append(f"usd_total {out.spec.usd_total:g} → {ceiling.usd_total:g}")
        out.spec = dataclasses.replace(out.spec, usd_total=ceiling.usd_total)
    for key, held in (("tokens_per_hour", out.tokens_per_hour), ("tokens_total", out.spec.tokens_total)):
        most = getattr(ceiling, key)
        if most is not None and not 0 < held <= most:        # 0: the spec set no limit
            out.capped.append(f"{key} {held or 'no limit'} → {most}")
            if key == "tokens_per_hour":
                out.tokens_per_hour = most
            else:
                out.spec = dataclasses.replace(out.spec, tokens_total=most)
    return out


def _cap_composition(out: Effective, ceiling: Ceiling) -> None:
    """The same caps over the agents a lead starts: as many in all and in a
    lane, only in lanes whose template is allowed, for so many tokens."""
    c = out.composition
    shut = {n: why for n, r in sorted(c.lanes.items()) if (why := next((
        f"{key} {c.templates[r.template].get(key) or 'undeclared'} is not allowed" for key, allowed in (
            ("runtime", ceiling.runtimes), ("provider", ceiling.providers), ("account_class", ceiling.account_classes))
        if allowed is not None and c.templates[r.template].get(key) not in allowed), ""))}
    new = comp.under(c, agents=ceiling.max_replicas_total, per_lane=ceiling.max_replicas_per_lane, tokens=ceiling.tokens_total, shut=shut)
    was, now = comp.lane_caps(c), comp.lane_caps(new)
    out.capped += [f"{n}: {why}" for n, why in shut.items()]
    out.capped += [f"{n}: {was[n]} → {now[n]} agents" for n in sorted(c.lanes) if n not in shut and now[n] < was[n]]
    out.capped += [f"{what} {a} → {b}" for what, a, b in (("agents", c.agents, new.agents), ("run_tokens", c.run_tokens, new.run_tokens)) if b < a]
    out.composition = new


def _copy(eff: Effective) -> Effective:
    return dataclasses.replace(eff, lane_held={k: set(v) for k, v in eff.lane_held.items()}, lanes={
        k: dataclasses.replace(v, replicas=dict(v.replicas), held=set(v.held))
        for k, v in eff.lanes.items()})


def matches(selector: Mapping[str, str], labels: Mapping[str, str]) -> bool:
    """Whether an agent with these spawn labels is selected. Every key must
    match. An empty selector selects the whole swarm."""
    return all(str(labels.get(k, "")) == str(v) for k, v in selector.items())


def _selector(command: Mapping) -> dict[str, str]:
    # the whole swarm only when it says so ({}): a missing or ill-typed
    # selector is a mistake, never everything
    raw = command.get("selector")
    if not isinstance(raw, Mapping) or set(raw) - SELECTOR_KEYS or \
            not all(isinstance(v, str) and v for v in raw.values()):
        raise ValueError(f"a selector names only {sorted(SELECTOR_KEYS)}")
    return {str(k): str(v) for k, v in raw.items()}


def apply_command(eff: Effective, command: Mapping) -> Effective | Refusal:
    """``eff`` narrowed by one command body (already verified). Returns a new
    state, or a refusal when the command would widen, names another spec
    version, or is outside the closed set."""
    if not isinstance(command, Mapping):
        return Refusal("a command is a map")
    action = command.get("action")
    if not isinstance(action, str) or action not in NARROWING_ACTIONS or action == "floor":
        return Refusal(f"{action!r} is not a swarm command (the closed narrowing set)")
    if command.get("swarm") != eff.spec.swarm:
        return Refusal("the command names another swarm")
    if command.get("spec_seq") != eff.spec.seq:
        return Refusal("the command was signed against another spec version")
    doc = command.get("doc_id")
    if not isinstance(doc, str) or not doc:
        return Refusal("a command names its doc_id")
    if doc in eff.applied:
        return Refusal("this command was already applied")
    try:
        sel = _selector(command)
        params = command.get("params") or {}
        if not isinstance(params, Mapping):
            raise TypeError("params is a map")
        out = dataclasses.replace(_copy(eff), held=list(eff.held), recycle=list(eff.recycle),
                                  applied=[*eff.applied, doc])
        lane = sel.get("lane")
        if out.composition is not None and lane in out.composition.lanes:
            return _command_lane(out, str(action), sel, lane, params)
        if lane is not None and lane not in out.lanes:
            raise ValueError(f"no lane {lane!r}")
        lanes = [out.lanes[lane]] if lane else list(out.lanes.values())
        lane_wide = set(sel) <= {"lane"}
        if out.composition is not None and action in ("scale_down", "throttle") and "tokens_per_hour" not in params:
            if sel:
                raise ValueError("agents, starts and tokens are lowered for the whole swarm, or for one lane")
            out.composition = comp.narrow(out.composition, None, _of(action, params, None))
        elif action == "scale_down":
            if not lane_wide:
                raise ValueError("scale_down selects lanes (a cohort shrinks by its lane's "
                                 "variant)")
            want = params.get("replicas")
            for state in lanes:
                if isinstance(want, Mapping) and set(want) - set(state.replicas):
                    raise ValueError(f"no variant {sorted(set(want) - set(state.replicas))}")
                for variant, now in state.replicas.items():
                    new = want.get(variant, now) if isinstance(want, Mapping) else want
                    new = _int(new, "replicas", MAX_REPLICAS)
                    if new > now:
                        raise ValueError(f"replicas only decrease ({variant}: {now} → {new})")
                    state.replicas[variant] = new
        elif action == "throttle":
            if set(params) - {"open_prs", "open_prs_per_agent", "tokens_per_hour",
                              "usd_per_hour"} or not params:
                raise ValueError("throttle lowers open_prs, open_prs_per_agent or tokens_per_hour")
            if not lane_wide:
                raise ValueError("throttle selects lanes")
            for key in ("tokens_per_hour", "usd_per_hour"):
                if key in params and sel:
                    raise ValueError(f"{key} is the swarm's: throttle it with no selector")
            for key in ("open_prs", "open_prs_per_agent"):
                if key in params:
                    for state in lanes:
                        new = _int(params[key], key, MAX_REPLICAS)
                        now = getattr(state, key)
                        if now is not None and new > now:
                            raise ValueError(f"{key} only decreases")
                        setattr(state, key, new)
            if "usd_per_hour" in params:
                new = _num(params["usd_per_hour"], "usd_per_hour")
                if new > out.usd_per_hour:
                    raise ValueError("usd_per_hour only decreases")
                out.usd_per_hour = new
            if "tokens_per_hour" in params:
                new = _int(params["tokens_per_hour"], "tokens_per_hour", MAX_TOKENS)
                if not new:
                    raise ValueError("tokens_per_hour is 1 or more: pause the swarm to start nothing")
                if out.tokens_per_hour and new > out.tokens_per_hour:
                    raise ValueError("tokens_per_hour only decreases")
                out.tokens_per_hour = new
        elif action == "halt_merge_train":
            out.merge_halted = True
        elif action == "recycle":
            out.recycle.append((sel, int(command.get("issued_at") or 0)))
        else:                     # pause, drain, stop, quarantine
            if lane_wide:
                for state in lanes:
                    state.held.add(str(action))
            else:
                out.held.append((str(action), sel))
        return out
    except (ValueError, TypeError) as exc:
        return Refusal(f"the command does not narrow: {exc}")


_LOWERED = {("scale_down", False): {"agents", "spawns_total"}, ("scale_down", True): {"share", "min", "hosts", "paths"},
            ("throttle", False): {"run_tokens"}, ("throttle", True): {"tokens"}}


def _of(action: str, params: Mapping, lane: str | None) -> Mapping:
    """The params, when they are the ones this action lowers."""
    may = _LOWERED[action, lane is not None]
    if not params or set(params) - may:
        raise ValueError(f"{action} of {'a lane' if lane else 'the whole swarm'} lowers {', '.join(sorted(may))}")
    return params


def _command_lane(out: Effective, action: str, sel: Mapping, lane: str, params: Mapping) -> Effective:
    """A command on one of the lanes the lead starts agents in."""
    if set(sel) != {"lane"}:
        raise ValueError(f"a command on lane {lane} selects the whole lane")
    if action in ("scale_down", "throttle"):
        out.composition = comp.narrow(out.composition, lane, _of(action, params, lane))
    elif action in ("pause", "drain", "stop", "quarantine"):
        out.lane_held.setdefault(lane, set()).add(action)
    else:
        raise ValueError(f"{action} is not for a lane whose agents a lead starts")
    return out


def holds(eff: Effective, labels: Mapping[str, str]) -> set[str]:
    """The narrowing actions in force for one agent, by its spawn labels."""
    out = {a for a, sel in eff.held if matches(sel, labels)}
    state = eff.lanes.get(str(labels.get("lane", "")))
    if state is not None:
        out |= state.held
    if eff.merge_halted:
        out.add("halt_merge_train")
    return out
