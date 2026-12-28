"""Whom a swarm is made of, and whether one more agent may start.

One agent **leads** a swarm: it decides *what* is done (the pieces, their
files, their order, and the lane each goes to). *Who* does a piece and *where*
(the template with its model, the computer, the tokens) is decided here, from
the lanes the operator signed. Nothing the lead reads, an issue, a file or an
agent's words, can change that: a :class:`SpawnRequest` has no field for it.

* :func:`parse` reads the signed composition strictly.
* :func:`admit_spawn` is the one admission function. The keeper of a tree asks
  it before it signs, whoever signs asks it again on its own state, and a
  replay asks it a third time over the trace. It is pure: the same state,
  request and composition give the same answer.
* :func:`stands` says whether an agent that was admitted may still run, after
  a command narrowed its lane.
* :func:`narrow` applies a command: every number only goes down, files and
  computers are only taken away. Raising anything is a new signed version.

Percentages are of ``agents`` and of ``run_tokens``. The shares of all lanes
may come to more than 100 (they are ceilings, not reservations); their tokens
may not.
"""
from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from axor_core.kernel.paths import inside, meet

SELF = "self"                 # the computer the lead runs on
ROOT = "root"                 # the lead's own id: it is of no lane
MAX_AGENTS = 64
MAX_LANES = 32
MAX_DEPTH = 3                 # levels below an agent of a lane that spawns
MAX_TOKENS = 10**12
MIN_SLICE = 10_000            # tokens: an agent with less only reads its task and stops

KEYS = frozenset({"agents", "spawns_total", "run_tokens", "lanes", "assign", "templates", "lead", "review"})
_LANE_KEYS = frozenset({"template", "share", "min", "tokens", "paths", "hosts", "spawn", "spawn_into", "max_depth", "pool"})
_TEMPLATE_KEYS = frozenset({"runtime", "provider", "model", "account_class"})
_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_HOST = re.compile(r"[a-z][a-z0-9-]{0,29}")
_TEMPLATE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}@[A-Za-z0-9][A-Za-z0-9._-]{0,31}")
RESERVED = frozenset({"lead", ROOT})


# ── what is signed ──

@dataclass(frozen=True)
class LaneRule:
    name: str
    template: str
    share: int                          # % of agents, a ceiling
    tokens: int                         # % of run_tokens, a ceiling
    min: int = 0                        # the ceiling is not below this
    paths: tuple[str, ...] = ("**",)    # what its agents may write
    hosts: tuple[str, ...] = (SELF,)    # where they may run, the first with room first
    spawn_into: tuple[str, ...] = ()    # the lanes its agents may start others in; none: they start nobody
    max_depth: int = 0                  # levels below one of them
    pool: str = ""                      # lanes of one pool lend each other the places they do not use
    most: int | None = None             # an org ceiling's number of agents, under the share


@dataclass(frozen=True)
class Composition:
    agents: int                         # at once, the lead counted
    spawns_total: int
    run_tokens: int
    lanes: Mapping[str, LaneRule]
    templates: Mapping[str, Mapping[str, str]]
    lead: str                           # the lead's template
    review: str = ""                    # the lane whose agents only read; one of them reviews the whole
    assign: tuple[tuple[tuple[str, ...], str], ...] = ()    # (paths, the lane they belong to)


def _whole(value: object, what: str, low: int, high: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(f"{what} is a whole number from {low} to {high}")
    return value


def _percent(value: object, what: str) -> int:
    if isinstance(value, str) and re.fullmatch(r"\d{1,3}%", value):
        value = int(value[:-1])
    return _whole(value, f"{what}, in %,", 0, 100)


def _list(value: object, what: str, ok: object, *, empty: bool = False) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not (value or empty) or len(value) > 100 or \
            not all(isinstance(x, str) and ok(x) for x in value):        # type: ignore[operator]
        raise ValueError(f"{what} is a list of names" if ok is not _path_ok else f"{what} is a list of repository paths (globs)")
    return tuple(dict.fromkeys(value))


def _path_ok(p: str) -> bool:
    if not p or len(p) > 256 or "\\" in p:
        return False
    parts = p.split("/")
    return ":" not in parts[0] and all(seg not in ("", ".", "..") for seg in parts)


def _is_name(x: str) -> bool:
    return _NAME.fullmatch(x) is not None


def _lane(name: str, raw: object) -> LaneRule:
    if not _is_name(name) or name in RESERVED or not isinstance(raw, Mapping):
        raise ValueError(f"lane {name[:40]!r} is a name with a map (and not {' or '.join(sorted(RESERVED))})")
    if odd := set(raw) - _LANE_KEYS:
        raise ValueError(f"lane {name}: unknown keys {sorted(map(str, odd))}")
    if missing := {"template", "share", "tokens"} - set(raw):
        raise ValueError(f"lane {name}: {', '.join(sorted(missing))} is missing")
    into = _list(raw.get("spawn_into", []), f"lane {name}: spawn_into", _is_name, empty=True)
    spawn = raw.get("spawn", bool(into))
    if spawn is not bool(into):
        raise ValueError(f"lane {name}: spawn says whether its agents start others, and spawn_into in which lanes: one without the other")
    if "max_depth" in raw and not into:
        raise ValueError(f"lane {name}: max_depth is for a lane that spawns")
    pool = raw.get("pool", "")
    if not isinstance(pool, str) or (pool and not _is_name(pool)):
        raise ValueError(f"lane {name}: pool is a name")
    return LaneRule(
        name=name, template=str(raw["template"]), share=_percent(raw["share"], f"lane {name}: share"),
        tokens=_percent(raw["tokens"], f"lane {name}: tokens"), min=_whole(raw.get("min", 0), f"lane {name}: min", 0, MAX_AGENTS),
        paths=_list(raw.get("paths", ["**"]), f"lane {name}: paths", _path_ok),
        hosts=_list(raw.get("hosts", [SELF]), f"lane {name}: hosts", lambda x: _HOST.fullmatch(x) is not None), spawn_into=into,
        max_depth=_whole(raw.get("max_depth", 1), f"lane {name}: max_depth", 1, MAX_DEPTH) if into else 0, pool=pool)


def parse(body: Mapping, read_template: object = None) -> Composition:
    """The composition of a spec's body; ValueError says what does not hold.
    ``read_template``: reads one entry of ``templates`` strictly (swarm.py's
    own reading of a variant)."""
    out = _read(body, read_template)
    _holds_together(out)
    return out


def _read(body: Mapping, read_template: object = None) -> Composition:
    """As :func:`parse`, for one that commands have lowered too: a lane may
    have come to nothing since."""
    raw = body.get("lanes")
    if not isinstance(raw, Mapping) or not 0 < len(raw) <= MAX_LANES:
        raise ValueError(f"lanes is a map of 1 to {MAX_LANES} lanes")
    if "run_tokens" not in body:
        raise ValueError("run_tokens is missing: say how many tokens the whole run may take")
    agents = _whole(body.get("agents"), "agents", 0, MAX_AGENTS)
    total = body.get("spawns_total", "auto")
    lanes = {str(k): _lane(str(k), v) for k, v in raw.items()}
    templates = body.get("templates")
    if not isinstance(templates, Mapping) or not templates or len(templates) > MAX_LANES + 1:
        raise ValueError("templates is a map of name@version to what it runs")
    held = {}
    for name, what in templates.items():
        if not _TEMPLATE.fullmatch(str(name)) or not isinstance(what, Mapping) or set(what) - _TEMPLATE_KEYS:
            raise ValueError(f"template {str(name)[:40]!r} is name@version with {{{', '.join(sorted(_TEMPLATE_KEYS))}}}")
        held[str(name)] = dict(read_template(str(name), what)) if callable(read_template) else {k: str(v) for k, v in what.items()}
    return Composition(
        agents=agents, spawns_total=max(12, 6 * agents) if total == "auto" else _whole(total, "spawns_total (or auto)", 0, 10_000),
        run_tokens=_whole(body["run_tokens"], "run_tokens", 0, MAX_TOKENS), lanes=lanes, templates=held,
        lead=str(body.get("lead", "")), review=str(body.get("review", "")), assign=_assign(body.get("assign", [])))


def _assign(raw: object) -> tuple[tuple[tuple[str, ...], str], ...]:
    if not isinstance(raw, (list, tuple)) or len(raw) > 100 or not all(isinstance(r, Mapping) and set(r) == {"paths", "lane"} for r in raw):
        raise ValueError("assign is a list of {paths, lane}")
    return tuple((_list(r["paths"], "assign: paths", _path_ok), str(r["lane"])) for r in raw)


def _holds_together(c: Composition) -> None:
    if c.agents < 2 or c.spawns_total < 1:
        raise ValueError("agents is 2 or more, the lead counted, and spawns_total 1 or more")
    if c.run_tokens < MIN_SLICE:
        raise ValueError(f"run_tokens is {MIN_SLICE:,} or more")
    if c.lead not in c.templates:
        raise ValueError(f"lead is the template of the agent that leads: no template {c.lead[:40]!r}")
    if c.review and (c.review not in c.lanes or c.lanes[c.review].spawn_into):
        raise ValueError("review names a lane that starts nobody: its agents only read")
    if (tokens := sum(r.tokens for r in c.lanes.values())) > 100:
        raise ValueError(f"the lanes' tokens come to {tokens}% of run_tokens: 100% at most")
    caps = lane_caps(c)
    for name, r in c.lanes.items():
        if r.template not in c.templates:
            raise ValueError(f"lane {name}: no template {r.template[:40]!r}")
        if not caps[name]:
            raise ValueError(f"lane {name}: {r.share}% of {c.agents} agents is none: give it min: 1, or a larger share")
        if lane_tokens(c, name) < MIN_SLICE:
            raise ValueError(f"lane {name}: {r.tokens}% of {c.run_tokens:,} tokens is {lane_tokens(c, name):,}, and an agent needs {MIN_SLICE:,}")
        for into in r.spawn_into:
            if into not in c.lanes:
                raise ValueError(f"lane {name}: spawn_into names no lane {into!r}")
            if c.lanes[into].spawn_into and r.max_depth < 2:
                raise ValueError(f"lane {name}: an agent it starts in {into} could start nobody: max_depth {r.max_depth} is used up")
    for paths, lane in c.assign:
        rule = c.lanes.get(lane)
        if rule is None:
            raise ValueError(f"assign: no lane {lane!r}")
        if rule.spawn_into or lane == c.review:
            raise ValueError(f"assign: the agents of {lane} write nothing themselves")
        if out := [p for p in paths if not inside(p, rule.paths)]:
            raise ValueError(f"assign: {', '.join(out[:3])} is not within the paths of lane {lane}")


def body_of(c: Composition) -> dict:
    """The composition as :func:`parse` reads it (an org ceiling's numbers are
    not the spec's, and are left out)."""
    lanes = {}
    for name, r in c.lanes.items():
        lanes[name] = {"template": r.template, "share": r.share, "tokens": r.tokens, "min": r.min, "paths": list(r.paths), "hosts": list(r.hosts),
                       **({"spawn_into": list(r.spawn_into), "max_depth": r.max_depth} if r.spawn_into else {}),
                       **({"pool": r.pool} if r.pool else {})}
    return {"agents": c.agents, "spawns_total": c.spawns_total, "run_tokens": c.run_tokens, "lanes": lanes,
            "templates": {k: dict(v) for k, v in c.templates.items()}, "lead": c.lead, **({"review": c.review} if c.review else {}),
            **({"assign": [{"paths": list(p), "lane": lane} for p, lane in c.assign]} if c.assign else {})}


# ── the numbers that come of it ──

def _cap(c: Composition, r: LaneRule) -> int:
    got = min(c.agents, max(r.min, r.share * c.agents // 100))
    return got if r.most is None else min(got, r.most)


def lane_caps(c: Composition) -> dict[str, int]:
    """Agents at once, lane by lane."""
    return {name: _cap(c, r) for name, r in c.lanes.items()}


def lane_tokens(c: Composition, lane: str) -> int:
    return c.lanes[lane].tokens * c.run_tokens // 100


# ── who runs ──

@dataclass(frozen=True)
class Live:
    """An agent that runs, as its keeper signed it."""
    id: str
    parent: str                                         # ROOT, or another's id
    lane: str
    host: str
    paths: tuple[str, ...]
    tokens: int                                         # set aside for it, or what it took when that is more
    aside: Mapping[str, tuple[int, int]] = field(default_factory=dict)   # of one that leads elsewhere: lane -> (agents, tokens) it may start there
    waits: bool = False                                 # its agent has ended and its work waits for others': its files are taken, its place is not


@dataclass(frozen=True)
class Host:
    free: int                                           # agents it still takes
    runs: tuple[str, ...] = ()                          # the runtimes it has; none said: any


@dataclass(frozen=True)
class CompositionState:
    live: tuple[Live, ...] = ()
    spawns: int = 0                                     # started so far
    used: Mapping[str, int] = field(default_factory=dict)      # tokens of those that ended, by lane
    lead_used: int = 0                                  # tokens of no lane: the lead's own
    hosts: Mapping[str, Host] = field(default_factory=lambda: {SELF: Host(MAX_AGENTS)})
    held: frozenset[str] = frozenset()                  # lanes a command paused, drained or stopped
    paths: tuple[str, ...] = ("**",)                    # what the whole tree may change


@dataclass(frozen=True)
class SpawnRequest:
    """What a lead asks. There is no field for a model, a computer or a budget."""
    parent: str
    parent_lane: str                                    # "" for the lead of the whole
    lane: str
    paths: tuple[str, ...]
    task_id: str
    attempt: int = 1


@dataclass(frozen=True)
class Admit:
    template: str
    host: str
    tokens: int                                         # set aside for it, out of its lane's
    aside: Mapping[str, tuple[int, int]] = field(default_factory=dict)


@dataclass(frozen=True)
class Refused:
    reason: str                                         # one of REASONS
    why: str                                            # in words, for the lead


REASONS = ("no_lane", "parent", "spawn_into", "depth", "lane_held", "assign_rule", "lane_cap", "agents", "spawns_total", "lane_paths",
           "parent_paths", "paths_taken", "lane_tokens", "run_tokens", "no_host")


def in_lane(state: CompositionState, lane: str) -> int:
    """Agents at work in a lane, those set aside for who leads elsewhere too."""
    return sum((x.lane == lane and not x.waits) + x.aside.get(lane, (0, 0))[0] for x in state.live)


def at_work(state: CompositionState) -> int:
    """All agents at once, the lead of the whole among them."""
    return 1 + sum((not x.waits) + sum(n for n, _ in x.aside.values()) for x in state.live)


def tokens_taken(state: CompositionState, lane: str) -> int:
    """Used by those that ended, and set aside for those that run."""
    return state.used.get(lane, 0) + sum((x.tokens if x.lane == lane else 0) + x.aside.get(lane, (0, 0))[1] for x in state.live)


def run_taken(state: CompositionState) -> int:
    return state.lead_used + sum(state.used.values()) + sum(x.tokens + sum(t for _, t in x.aside.values()) for x in state.live)


def room(state: CompositionState, c: Composition, lane: str) -> int:
    """Agents that may still start in a lane, by its ceiling and that of all.
    A lane of a pool may take the places the others of it leave."""
    caps, rule = lane_caps(c), c.lanes[lane]
    free = caps[lane] - in_lane(state, lane)
    if rule.pool and rule.most is None:
        pool = [n for n, r in c.lanes.items() if r.pool == rule.pool]
        free = sum(caps[n] for n in pool) - sum(in_lane(state, n) for n in pool)
    return max(0, min(free, c.agents - at_work(state)))


def _slice(state: CompositionState, c: Composition, lane: str, among: int = 0) -> int | Refused:
    """What is set aside for one more agent of a lane: an equal part of what is
    left of the lane, for each place still free in it (and ``among`` more)."""
    left = lane_tokens(c, lane) - tokens_taken(state, lane)
    if left < MIN_SLICE:
        return Refused("lane_tokens", f"the tokens of lane {lane} are used up or set aside: {max(0, left):,} of {lane_tokens(c, lane):,} are left")
    run = c.run_tokens - run_taken(state)
    if run < MIN_SLICE:
        return Refused("run_tokens", f"the tokens of the whole run are used up or set aside: {max(0, run):,} of {c.run_tokens:,} are left")
    return min(left, run, max(MIN_SLICE, left // max(1, among + room(state, c, lane))))


def more_tokens(state: CompositionState, c: Composition, agent: str) -> int | Refused:
    """What an agent that took all that was set aside for it gets on top, so
    that it is not ended while its lane has some left."""
    lane = next(x.lane for x in state.live if x.id == agent)
    return _slice(state, c, lane, in_lane(state, lane))


def _above(state: CompositionState, parent: str) -> list[Live] | None:
    """The one that asks and all above it, the nearest first; None: it does not run."""
    by, out = {x.id: x for x in state.live}, []
    while parent != ROOT:
        if parent not in by or by[parent] in out:
            return None
        out.append(by[parent])
        parent = by[parent].parent
    return out


def _parentage(state: CompositionState, c: Composition, req: SpawnRequest, above: Sequence[Live] | None) -> Refused | None:
    if req.lane not in c.lanes:
        return Refused("no_lane", f"no lane {req.lane[:60]!r}: there are {', '.join(sorted(c.lanes))}")
    if above is None or (above[0].lane if above else "") != req.parent_lane:
        return Refused("parent", f"{req.parent[:60]} does not run in lane {req.parent_lane[:60] or 'none'}")
    if above:
        rule = c.lanes.get(req.parent_lane)
        if rule is None or req.lane not in rule.spawn_into:
            return Refused("spawn_into", f"lane {req.parent_lane} may not start agents in {req.lane}"
                           + (f": only in {', '.join(rule.spawn_into)}" if rule and rule.spawn_into else ""))
        for far, x in enumerate(above, 1):
            if far > (c.lanes[x.lane].max_depth if x.lane in c.lanes else 0):
                return Refused("depth", f"nobody may stand {far} levels below {x.id}: lane {x.lane} allows {c.lanes[x.lane].max_depth}")
    if req.lane in state.held:
        return Refused("lane_held", f"lane {req.lane} is held by a command: nothing new begins in it")
    return None


def _assigned(c: Composition, lane: str, paths: Sequence[str]) -> Refused | None:
    """The operator's rules beat the lead's choice. An agent that leads writes
    nothing: its lane has to reach the one the rule names."""
    if lane == c.review:
        return None
    rule = c.lanes[lane]
    for theirs, to in c.assign:
        if (hit := next((p for p in paths if any(meet(p, q) for q in theirs)), None)) is None:
            continue
        if lane != to and to not in rule.spawn_into:
            return Refused("assign_rule", f"{hit}: what is in {', '.join(theirs)} belongs to lane {to}, by the operator's rule")
    return None


def _placed(state: CompositionState, c: Composition, lane: str) -> str:
    """The first of the lane's computers that has room and runs its template.
    A lane that may run on the lead's computer alone is not held back by what
    fits there: whoever signed the lane said how many."""
    rule = c.lanes[lane]
    runtime = c.templates[rule.template].get("runtime", "")
    for name in rule.hosts:
        host = state.hosts.get(name)
        need = 2 if rule.spawn_into and name != SELF else 1         # who leads elsewhere has somebody there to lead
        if host is not None and (host.free >= need or rule.hosts == (SELF,)) and (not host.runs or runtime in host.runs):
            return name
    return ""


def _aside(state: CompositionState, c: Composition, lane: str, host: str) -> dict[str, tuple[int, int]]:
    """Of one that leads on another computer, whom it may start there: its
    keeper is that computer's, so it is counted here before it goes. One to
    each lane in turn, as long as that computer, the lane and the whole have
    room and the lane has tokens."""
    at = state.hosts[host]
    lanes = [n for n in c.lanes[lane].spawn_into if n not in state.held and host in c.lanes[n].hosts and not c.lanes[n].spawn_into
             and (not at.runs or c.templates[c.lanes[n].template].get("runtime", "") in at.runs)]
    got: dict[str, tuple[int, int]] = {}
    here, places, more = state, at.free - 1, True
    while more and places > 0:
        more = False
        for n in lanes:
            part = _slice(here, c, n) if places > 0 and room(here, c, n) > 0 else None
            if not isinstance(part, int):
                continue
            agents, tokens = got.get(n, (0, 0))
            got[n] = agents + 1, tokens + part
            here = dataclasses.replace(here, live=(*here.live, Live(f"\0{len(here.live)}", ROOT, n, host, (), part)))
            places, more = places - 1, True
    return got


def admit_spawn(state: CompositionState, req: SpawnRequest, c: Composition) -> Admit | Refused:
    """Whether one more agent starts, and as what and where. The first check
    that fails is the reason."""
    above = _above(state, req.parent)
    if (no := _parentage(state, c, req, above)) or (no := _assigned(c, req.lane, req.paths)):
        return no
    caps = lane_caps(c)
    if at_work(state) >= c.agents:
        return Refused("agents", f"all {c.agents} agents are at work: collect what is done first")
    if room(state, c, req.lane) < 1:
        return Refused("lane_cap", f"lane {req.lane} is full: {in_lane(state, req.lane)} at work, {caps[req.lane]} at most")
    if state.spawns >= c.spawns_total:
        return Refused("spawns_total", f"all {c.spawns_total} starts of this run are used up")
    if no := _files(state, c, req, above or []):
        return no
    part = _slice(state, c, req.lane)
    if isinstance(part, Refused):
        return part
    host = _placed(state, c, req.lane)
    if not host:
        return Refused("no_host", f"no computer of lane {req.lane} has room now ({', '.join(c.lanes[req.lane].hosts)}): collect what is done first")
    rule, aside = c.lanes[req.lane], {}
    if rule.spawn_into and host != SELF:
        mine = Live("\0", req.parent, req.lane, host, (), part)
        aside = _aside(dataclasses.replace(state, live=(*state.live, mine)), c, req.lane, host)
        if not aside:
            return Refused("lane_cap", f"whoever leads on {host} could start nobody there now: {', '.join(rule.spawn_into)} have no room")
    return Admit(template=rule.template, host=host, tokens=part, aside=aside)


def _files(state: CompositionState, c: Composition, req: SpawnRequest, above: Sequence[Live]) -> Refused | None:
    if not req.paths:
        return Refused("lane_paths", "say which files it may change")
    if out := [p for p in req.paths if not inside(p, c.lanes[req.lane].paths)]:
        return Refused("lane_paths", f"{', '.join(out[:5])}: not within the files of lane {req.lane} ({', '.join(c.lanes[req.lane].paths[:8])})")
    of = above[0].paths if above else state.paths
    if out := [p for p in req.paths if not inside(p, of)]:
        return Refused("parent_paths", f"{', '.join(out[:5])}: not within your files ({', '.join(of[:8])})")
    if req.lane == c.review:
        return None
    lines = {x.id for x in above}
    for x in state.live:
        if x.id in lines or x.lane == c.review:
            continue
        for p in req.paths:
            for q in x.paths:
                if meet(p, q):
                    return Refused("paths_taken", f"{x.id} works on {q}, and {p} could be the same file: wait for it, or name the files so that no "
                                   "two could change the same one")
    return None


def stands(state: CompositionState, c: Composition, agent: Live) -> Refused | None:
    """Why an agent that was admitted may run no more: what is in force now has
    no such lane, or not its files, its computer or its place below another.
    A ceiling that was lowered ends nobody: the lane only starts nobody new."""
    above = _above(state, agent.parent)
    rule = c.lanes.get(agent.lane)
    if rule is None:
        return Refused("no_lane", f"no lane {agent.lane!r} is in force any more")
    if above is None:
        return Refused("parent", "who started it does not run")
    if above and agent.lane not in getattr(c.lanes.get(above[0].lane), "spawn_into", ()):
        return Refused("spawn_into", f"lane {above[0].lane} may not start agents in {agent.lane}")
    if any(far > (c.lanes[x.lane].max_depth if x.lane in c.lanes else 0) for far, x in enumerate(above, 1)):
        return Refused("depth", "it stands too deep")
    if out := [p for p in agent.paths if not inside(p, rule.paths)]:
        return Refused("lane_paths", f"{', '.join(out[:5])}: not within the files of lane {agent.lane} any more")
    if out := [p for p in agent.paths if above and not inside(p, above[0].paths)]:
        return Refused("parent_paths", f"{', '.join(out[:5])}: not within the files of {above[0].id}")
    if agent.host not in rule.hosts:
        return Refused("no_host", f"lane {agent.lane} may not run on {agent.host}")
    return _assigned(c, agent.lane, agent.paths)


# ── commands ──

def narrow(c: Composition, lane: str | None, params: Mapping) -> Composition:
    """The composition with a command's params on it: numbers that only go
    down, files and computers that are only taken away. ValueError when it
    would widen. ``lane``: whose; None: the whole swarm's numbers."""
    def lower(now: int, new: object, what: str) -> int:
        got = _whole(new, what, 0, MAX_TOKENS)
        if got > now:
            raise ValueError(f"rejected_widening: {what} only decreases ({now} → {got})")
        return got

    allowed = {"share", "min", "tokens", "hosts", "paths"} if lane else {"agents", "run_tokens", "spawns_total"}
    if not params or set(params) - allowed:
        raise ValueError(f"{'a lane' if lane else 'the whole swarm'} is lowered in {', '.join(sorted(allowed))}")
    if not lane:
        return dataclasses.replace(c, **{k: lower(getattr(c, k), v, k) for k, v in params.items()})
    if lane not in c.lanes:
        raise ValueError(f"no lane {lane!r}")
    rule, new = c.lanes[lane], {}
    for k, v in params.items():
        if k in ("share", "min", "tokens"):
            new[k] = lower(getattr(rule, k), int(v[:-1]) if isinstance(v, str) and re.fullmatch(r"\d{1,3}%", v) else v, f"{lane} {k}")
            continue
        got = _list(v, f"{lane} {k}", _path_ok if k == "paths" else lambda x: _HOST.fullmatch(x) is not None)
        if out := [x for x in got if (x not in rule.hosts if k == "hosts" else not inside(x, rule.paths))]:
            raise ValueError(f"rejected_widening: {lane} {k}: {', '.join(out[:3])} is not in what it has")
        new[k] = got
    return dataclasses.replace(c, lanes={**c.lanes, lane: dataclasses.replace(rule, **new)})


def under(c: Composition, *, agents: int | None = None, per_lane: int | None = None, tokens: int | None = None,
          shut: Iterable[str] = ()) -> Composition:
    """Under an org ceiling: ``shut`` are the lanes whose template it does not allow."""
    shut = set(shut)
    most = {n: 0 if n in shut else per_lane for n in c.lanes}
    return dataclasses.replace(
        c, agents=c.agents if agents is None else min(c.agents, agents), run_tokens=c.run_tokens if tokens is None else min(c.run_tokens, tokens),
        lanes={n: r if most[n] is None else dataclasses.replace(r, most=most[n] if r.most is None else min(r.most, most[n]))
               for n, r in c.lanes.items()})


# ── the trace, and its replay ──

SPAWN_ADMITTED, SPAWN_REFUSED = "SPAWN_ADMITTED", "SPAWN_REFUSED"
LANE_CAP_REACHED, LANE_TOKENS_EXHAUSTED = "LANE_CAP_REACHED", "LANE_TOKENS_EXHAUSTED"


def state_json(state: CompositionState) -> dict:
    return {"live": [{**dataclasses.asdict(x), "paths": list(x.paths), "aside": {k: list(v) for k, v in x.aside.items()}} for x in state.live],
            "spawns": state.spawns, "used": dict(state.used), "lead_used": state.lead_used,
            "hosts": {k: {"free": h.free, "runs": list(h.runs)} for k, h in state.hosts.items()}, "held": sorted(state.held),
            "paths": list(state.paths)}


def state_from(raw: Mapping) -> CompositionState:
    return CompositionState(
        live=tuple(Live(**{**x, "paths": tuple(x["paths"]), "aside": {k: (v[0], v[1]) for k, v in x["aside"].items()}}) for x in raw["live"]),
        spawns=raw["spawns"], used=dict(raw["used"]), lead_used=raw["lead_used"],
        hosts={k: Host(h["free"], tuple(h["runs"])) for k, h in raw["hosts"].items()}, held=frozenset(raw["held"]), paths=tuple(raw["paths"]))


def _most(c: Composition) -> dict[str, int]:
    return {n: r.most for n, r in c.lanes.items() if r.most is not None}


def decided(state: CompositionState, req: SpawnRequest, c: Composition, got: Admit | Refused) -> list[dict]:
    """The events of one decision. The first holds all that :func:`replay`
    needs: what was asked, and on what state under what composition."""
    known = req.lane in c.lanes
    seen = {"request": {**dataclasses.asdict(req), "paths": list(req.paths)}, "state": state_json(state), "composition": body_of(c), "most": _most(c)}
    counts = {"cap": lane_caps(c)[req.lane], "live": in_lane(state, req.lane)} if known else {}
    if isinstance(got, Admit):
        out = [{"kind": SPAWN_ADMITTED, "lane": req.lane, **counts, "paths": list(req.paths), "host": got.host, "template": got.template,
                "slice": got.tokens, "aside": {k: list(v) for k, v in got.aside.items()}, **seen}]
        after = dataclasses.replace(state, live=(*state.live, Live("\0", req.parent, req.lane, got.host, req.paths, got.tokens, got.aside)))
        return [*out, *([{"kind": LANE_CAP_REACHED, "lane": req.lane, "cap": counts["cap"]}] if not room(after, c, req.lane) else [])]
    return [{"kind": SPAWN_REFUSED, "lane": req.lane, **counts, "reason": got.reason, "why": got.why, "requested_by": req.parent, **seen},
            *([{"kind": LANE_TOKENS_EXHAUSTED, "lane": req.lane}] if got.reason == "lane_tokens" else [])]


def replay(events: Iterable[Mapping]) -> list[str]:
    """Every decision of a trace made again; what came out otherwise, in words."""
    out = []
    for n, e in enumerate(events):
        if e.get("kind") not in (SPAWN_ADMITTED, SPAWN_REFUSED):
            continue
        c = _read(e["composition"])
        c = dataclasses.replace(c, lanes={k: dataclasses.replace(r, most=e["most"].get(k)) for k, r in c.lanes.items()})
        got = admit_spawn(state_from(e["state"]), SpawnRequest(**{**e["request"], "paths": tuple(e["request"]["paths"])}), c)
        same = (e["kind"], e["host"], e["template"], e["slice"], {k: tuple(v) for k, v in e["aside"].items()}) == \
            (SPAWN_ADMITTED, got.host, got.template, got.tokens, dict(got.aside)) if isinstance(got, Admit) and e["kind"] == SPAWN_ADMITTED \
            else isinstance(got, Refused) and e["kind"] == SPAWN_REFUSED and e["reason"] == got.reason
        if not same:
            out.append(f"event {n}: {e['kind']} in lane {e['lane']} comes out as {got}")
    return out
