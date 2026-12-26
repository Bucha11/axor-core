"""A program: several operators' swarms on one feature (plan PG1, PG3).

One document, kind ``program``, signed by the program owner (an O1
``program_owner`` certificate an ``org_admin`` issued, constrained to this
program, namespace ``program/<id>``). Its body::

    {kind: program, org, doc_id, seq, issued_at, not_after, namespace,
     program: {id, feature, repo},
     route: <a Route body: the checkpoints, the owner's approval last>,
     ceiling: {<org-ceiling keys>, egress, protected_paths, sandbox,
               cross_member_review, cross_family_review},
     workstreams: {id: {paths, interfaces, gates, members, fallback_member}},
     members: {id: {operator, mode, workstreams, caps, gate, lease_hours}}}

- The **integration branch** is ``program/<id>``; main is reached only by the
  final approved PR. No member swarm merges to main.
- A **workstream** owns paths (globs), exposes interfaces (paths other
  workstreams may not change alone), must reach some of the route's gates,
  may be taken by the members it names, and names a ``fallback_member``.
- A **member** is a colleague by their ``operator`` id (their O1 operator
  certificate's subject: ``operator/<id>`` is their namespace), joining in
  mode ``a`` (their own swarm) or ``b`` (contributed machines, API only), with
  caps the program holds them to. ``gate``: their laptop may gate others'
  work for the program (PG0). ``lease_hours``: how long their assignment
  holds without them (8 for a laptop: a closed lid for the night is not
  failure).

Pure: a body in, a :class:`Program` or a :class:`Refusal` out. A new program
version is the only way to raise the ceiling or change the route.
"""
from __future__ import annotations

import dataclasses
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter

from axor_core.contracts.route import Route
from axor_core.kernel import org as ko
from axor_core.kernel import swarm as sw

_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_BODY_KEYS = frozenset({"kind", "org", "doc_id", "seq", "issued_at", "not_after", "namespace",
                        "scope", "program", "route", "ceiling", "workstreams", "members"})
_PROGRAM_KEYS = frozenset({"id", "feature", "repo", "gateway"})
_CEILING_EXTRA = frozenset({"egress", "protected_paths", "sandbox", "cross_member_review",
                            "cross_family_review"})
_STREAM_KEYS = frozenset({"paths", "interfaces", "gates", "members", "fallback_member"})
_MEMBER_KEYS = frozenset({"operator", "mode", "workstreams", "caps", "gate", "lease_hours"})
_CAP_KEYS = frozenset({"max_replicas_total", "max_sessions", "usd_per_hour", "tokens_per_hour"})
_HOST = sw._HOST
MAX_ITEMS = 256
MAX_FEATURE = 24_000                    # a whole GitHub issue, and what was said of it since
DEFAULT_LEASE_HOURS = 8


@dataclass(frozen=True)
class ProgramCeiling:
    """What every member swarm must fit inside (PG2)."""
    swarm: sw.Ceiling
    egress: frozenset[str] = frozenset()          # hosts agents may reach
    protected_paths: tuple[str, ...] = ()         # no member may write them
    sandbox: bool = True                          # the runtime's own sandbox (K1)
    cross_member_review: bool = True              # PG6
    cross_family_review: bool = False


@dataclass(frozen=True)
class Workstream:
    id: str
    paths: tuple[str, ...]
    interfaces: tuple[str, ...]
    gates: tuple[str, ...]
    members: tuple[str, ...]
    fallback_member: str


@dataclass(frozen=True)
class Member:
    id: str
    operator: str                                 # their namespace: operator/<id>
    mode: str                                     # "a" | "b"
    workstreams: tuple[str, ...]
    caps: Mapping[str, float] = field(default_factory=dict)
    gate: bool = False
    lease_hours: float = DEFAULT_LEASE_HOURS


@dataclass(frozen=True)
class Program:
    id: str
    seq: int
    feature: str
    repo: str
    route: Route
    ceiling: ProgramCeiling
    workstreams: Mapping[str, Workstream]
    members: Mapping[str, Member]

    @property
    def integration_branch(self) -> str:
        return f"program/{self.id}"

    def member_of(self, operator_namespace: str) -> Member | None:
        return next((m for m in self.members.values() if m.operator == operator_namespace),
                    None)


@dataclass(frozen=True)
class Refusal:
    reason: str


def _names(raw: object, what: str, *, pattern: re.Pattern = _ID) -> tuple[str, ...]:
    if not isinstance(raw, list) or len(raw) > MAX_ITEMS or not all(
            isinstance(n, str) and pattern.fullmatch(n) for n in raw):
        raise ValueError(f"{what} is a list of names")
    return tuple(dict.fromkeys(raw))


def _path_ok(p: object) -> bool:
    """Repository-relative, as a gate matches it: no root, no drive, no
    backslash, no empty, ``.`` or ``..`` segment."""
    if not isinstance(p, str) or not p or len(p) > 256 or "\\" in p:
        return False
    parts = p.split("/")
    return ":" not in parts[0] and all(seg not in ("", ".", "..") for seg in parts)


def _paths(raw: object, what: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or len(raw) > MAX_ITEMS or not all(map(_path_ok, raw)):
        raise ValueError(f"{what} is a list of repository paths (globs)")
    return tuple(dict.fromkeys(raw))


def _keys(m: object, allowed: frozenset[str], what: str) -> Mapping:
    if not isinstance(m, Mapping):
        raise TypeError(f"{what} is a map")
    unknown = set(m) - allowed
    if unknown:
        raise ValueError(f"{what}: unknown keys {sorted(unknown)}")
    return m


def _name(v: object, what: str) -> str:
    if not isinstance(v, str) or not _ID.fullmatch(v):
        raise ValueError(f"{what} is a name")
    return v


def _bool(v: object, what: str) -> bool:
    if not isinstance(v, bool):
        raise TypeError(f"{what} is true or false")
    return v


def _ceiling(raw: object) -> ProgramCeiling:
    raw = _keys(raw, sw._CEILING_KEYS | _CEILING_EXTRA, "ceiling")
    base = sw.parse_ceiling({k: v for k, v in raw.items() if k in sw._CEILING_KEYS})
    if isinstance(base, sw.Refusal):
        raise ValueError(base.reason)  # noqa: TRY004 - a refusal, not a type
    return ProgramCeiling(
        swarm=base,
        egress=frozenset(_names(raw.get("egress", []), "ceiling egress", pattern=_HOST)),
        protected_paths=_paths(raw.get("protected_paths", []), "ceiling protected_paths"),
        sandbox=_bool(raw.get("sandbox", True), "ceiling sandbox"),
        cross_member_review=_bool(raw.get("cross_member_review", True),
                                  "ceiling cross_member_review"),
        cross_family_review=_bool(raw.get("cross_family_review", False),
                                  "ceiling cross_family_review"))


def parse_program(body: Mapping) -> Program | Refusal:
    """A signed program's body. Unknown keys are refused, never guessed."""
    try:
        body = _keys(body, _BODY_KEYS, "a program")
        if body.get("kind") != "program":
            raise ValueError("not a program document")
        p = _keys(body.get("program"), _PROGRAM_KEYS, "program")
        pid = _name(p.get("id"), "program id")
        repo = p.get("repo")
        if not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",
                                                         repo):
            raise ValueError("program repo is owner/name")
        feature = p.get("feature", "")
        if not isinstance(feature, str) or len(feature) > MAX_FEATURE:
            raise ValueError(f"program feature is text, at most {MAX_FEATURE} characters")
        gw = _keys(p.get("gateway", {}), frozenset({"key", "endpoint"}), "program gateway")
        if gw.get("key") is not None and not (isinstance(gw["key"], str)
                                              and sw._HEX_KEY.match(gw["key"])):
            raise ValueError("program gateway key is an ed25519 public key (hex)")
        if not isinstance(gw.get("endpoint", ""), str):
            raise TypeError("program gateway endpoint is a URL")
        if body.get("doc_id") != f"program/{pid}":
            raise ValueError(f"a program's doc_id is program/{pid}")
        if body.get("namespace") != f"program/{pid}":
            raise ValueError(f"a program is signed in its own namespace, program/{pid}")
        seq = body.get("seq")
        if not isinstance(seq, int) or isinstance(seq, bool) or not 1 <= seq < 2**53:
            raise ValueError("seq is a whole number from 1")
        route = Route.from_body(body.get("route") or {})
        gates = {g.id for g in route.gates}
        raw_streams, raw_members = body.get("workstreams"), body.get("members")
        if not isinstance(raw_streams, Mapping) or not isinstance(raw_members, Mapping) \
                or not raw_members or not raw_streams:
            raise ValueError("a program has members and workstreams")
        if len(raw_members) > MAX_ITEMS or len(raw_streams) > MAX_ITEMS:
            raise ValueError(f"at most {MAX_ITEMS} members and workstreams")
        members: dict[str, Member] = {}
        for mid, m in raw_members.items():
            _name(mid, "a member id")
            m = _keys(m, _MEMBER_KEYS, f"member {mid}")
            operator = _name(m.get("operator"), f"member {mid} operator")
            mode = m.get("mode", "a")
            if mode not in ("a", "b"):
                raise ValueError(f"member {mid}: mode is a or b")
            caps = _keys(m.get("caps", {}), _CAP_KEYS, f"member {mid} caps")
            lease = m.get("lease_hours", DEFAULT_LEASE_HOURS)
            members[mid] = Member(
                id=mid, operator=f"operator/{operator}", mode=mode,
                workstreams=_names(m.get("workstreams", []), f"member {mid} workstreams"),
                caps={k: sw._num(v, f"member {mid} {k}") for k, v in caps.items()},
                gate=_bool(m.get("gate", False), f"member {mid} gate"),
                lease_hours=sw._num(lease, f"member {mid} lease_hours"))
            if members[mid].lease_hours <= 0:
                raise ValueError(f"member {mid}: lease_hours is more than 0")
        if len({m.operator for m in members.values()}) != len(members):
            raise ValueError("one member per operator")
        streams: dict[str, Workstream] = {}
        for wid, w in raw_streams.items():
            _name(wid, "a workstream id")
            w = _keys(w, _STREAM_KEYS, f"workstream {wid}")
            ws = Workstream(
                id=wid, paths=_paths(w.get("paths", []), f"workstream {wid} paths"),
                interfaces=_paths(w.get("interfaces", []), f"workstream {wid} interfaces"),
                gates=_names(w.get("gates", []), f"workstream {wid} gates"),
                members=_names(w.get("members", []), f"workstream {wid} members"),
                fallback_member=_name(w["fallback_member"], f"workstream {wid} fallback")
                if w.get("fallback_member") is not None else "")
            if not ws.paths or not ws.gates:
                raise ValueError(f"workstream {wid} owns some paths and reaches some gates")
            if set(ws.gates) - gates:
                raise ValueError(f"workstream {wid}: no gate {sorted(set(ws.gates) - gates)}")
            if not ws.members or set(ws.members) - set(members):
                raise ValueError(f"workstream {wid}: its members are program members")
            # a program of one member (a single swarm) has nobody to fall back to
            if ws.fallback_member and (ws.fallback_member not in members
                                       or ws.members == (ws.fallback_member,)):
                raise ValueError(f"workstream {wid}: fallback_member is another program member")
            streams[wid] = ws
        for m in members.values():
            if set(m.workstreams) - set(streams):
                raise ValueError(f"member {m.id}: no workstream "
                                 f"{sorted(set(m.workstreams) - set(streams))}")
        for ws in streams.values():   # one relation, said from both sides alike
            for mid in ws.members:
                if ws.id not in members[mid].workstreams:
                    raise ValueError(f"workstream {ws.id} names {mid}, whose workstreams "
                                     "do not")
        return Program(id=pid, seq=seq, feature=feature, repo=repo, route=route,
                       ceiling=_ceiling(body.get("ceiling", {})),
                       workstreams=streams, members=members)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return Refusal(f"not a program: {exc}")


def program_from(statement: Mapping, authority: object) -> Program | Refusal:
    """A program, when its signer may set it: the program owner of exactly
    this program (PG3). ``authority`` is what O1's ``chain_valid`` gave."""
    if not isinstance(authority, ko.Authority):
        return Refusal(getattr(authority, "reason", "no authority"))
    if authority.role != "program_owner":
        return Refusal(f"a {authority.role} does not set a program")
    if isinstance(statement, Mapping) and isinstance(statement.get("body"), Mapping) and \
            authority.org != statement["body"].get("org"):
        return Refusal("the authority is for another org")
    got = parse_program(statement.get("body") if isinstance(statement, Mapping) else None)
    if isinstance(got, Refusal):
        return got
    if authority.namespace != f"program/{got.id}" or \
            authority.constraints.get("program") != got.id:
        return Refusal(f"the program owner of {authority.namespace} does not set "
                       f"program/{got.id}")
    return got


def not_enforced(body: object) -> str:
    """The limits in a program about to be signed that nothing would enforce,
    and what to set instead; "" when there are none (:func:`swarm.not_enforced`)."""
    if not isinstance(body, Mapping):
        return ""
    members = body.get("members")
    out = [f"the ceiling: {why}"] if (why := sw.not_enforced(body.get("ceiling"))) else []
    for name, m in sorted(members.items()) if isinstance(members, Mapping) else ():
        caps = m.get("caps") if isinstance(m, Mapping) else None
        if why := sw.not_enforced(caps):
            out.append(f"member {name}: {why}")
    return "; ".join(out)


# ── PG2: membership ──────────────────────────────────────────────────────────

def member_ceiling(program: Program, member: Member) -> sw.Ceiling:
    """The caps a member's swarm runs its program work under: the program's
    ceiling, lowered by the member's own caps. Applied over the member's spec
    (:func:`swarm.cap`), it narrows at once when a new program version
    narrows, and widens nothing until the member signs a spec that uses it."""
    c = program.ceiling.swarm
    total = member.caps.get("max_replicas_total")
    rate, tokens = member.caps.get("usd_per_hour"), member.caps.get("tokens_per_hour")
    return dataclasses.replace(
        c,
        max_replicas_total=_lower(c.max_replicas_total, None if total is None else int(total)),
        usd_per_hour=_lower(c.usd_per_hour, rate),
        tokens_per_hour=_lower(c.tokens_per_hour, None if tokens is None else int(tokens)))


def _lower(a, b):
    return b if a is None else a if b is None else min(a, b)


def fits(spec: sw.SwarmSpec, program: Program, member: Member) -> list[str]:
    """Every way the member's ``spec`` exceeds what the program allows it,
    key by key (empty: it fits). Joining is refused with this list."""
    out: list[str] = []
    ceiling = program.ceiling
    caps = member_ceiling(program, member)
    for host in spec.egress:
        if not _host_allowed(host, ceiling.egress):
            out.append(f"egress {host} is outside the program's")
    restricted = any(a is not None for a in (caps.runtimes, caps.providers,
                                             caps.account_classes))
    used = {v for lane in spec.lanes.values() for v in lane.replicas}
    for name in sorted(used - set(spec.variants)):
        if restricted:
            out.append(f"variant {name} does not say what runs; the program allows only some")
    for name, v in spec.variants.items():
        for key, allowed in (("runtime", caps.runtimes), ("provider", caps.providers),
                             ("account_class", caps.account_classes)):
            if allowed is not None and v.get(key) not in allowed:
                out.append(f"variant {name}: {key} {v.get(key)} is not the program's")
    total = 0
    for lane in spec.lanes.values():
        n = sum(lane.replicas.values())
        total += n
        if caps.max_replicas_per_lane is not None and n > caps.max_replicas_per_lane:
            out.append(f"lane {lane.name}: {n} replicas, over {caps.max_replicas_per_lane}")
    if caps.max_replicas_total is not None and total > caps.max_replicas_total:
        out.append(f"{total} replicas in all, over {caps.max_replicas_total}")
    if caps.usd_per_hour is not None and spec.usd_per_hour > caps.usd_per_hour:
        out.append(f"usd_per_hour {spec.usd_per_hour:g}, over {caps.usd_per_hour:g}")
    if caps.usd_total is not None and spec.usd_total > caps.usd_total:
        out.append(f"usd_total {spec.usd_total:g}, over {caps.usd_total:g}")
    for key in ("tokens_per_hour", "tokens_total"):
        most, has = getattr(caps, key), getattr(spec, key)
        if most is not None and not 0 < has <= most:
            out.append(f"{key} {has or 'has no limit'}, over {most}")
    if member.mode != "a":
        out.append("a member swarm joins in mode a; mode b is a contribution grant")
    return out


def _host_allowed(host: str, allowed: frozenset[str]) -> bool:
    return host in allowed or any(
        a.startswith("*.") and (host.endswith(a[1:]) and not host.startswith("*."))
        for a in allowed)


# ── a single swarm's program ─────────────────────────────────────────────────

def single_swarm(operator: str, program: str, *, feature: str, repo: str,
                 workstreams: Mapping[str, Sequence[str]], egress: Sequence[str] = (),
                 after: Mapping[str, Sequence[str]] | None = None,
                 checks: Mapping[str, Sequence[str]] | None = None,
                 asks: Mapping[str, Sequence[Mapping]] | None = None) -> dict:
    """The program a single swarm runs (its operator its one member): each
    workstream owns its paths and reaches its own gate, and the last gate is
    the operator approving the final commit; it allows the swarm's own egress.
    ``after``: workstream -> the ones merged before it starts (ValueError when
    they wait in a circle). ``checks``: workstream -> commands its gate runs
    beside the program's check; ``asks``: workstream -> the ``{q, a}`` its
    author is asked after the work. Both held out from the author. To be
    signed by the operator."""
    after = {ws: list((after or {}).get(ws, ())) for ws in workstreams}
    gates = [{"id": ws, **({"after": after[ws]} if after[ws] else {}),
              "world": [{"kind": "tests_pass", "args": {"path": ws}},
                        *({"kind": "tests_pass", "args": {"path": ws, "check": c}}
                          for c in (checks or {}).get(ws, ()))],
              **({"context": [dict(q) for q in asks[ws]]} if (asks or {}).get(ws) else {})}
             for ws in TopologicalSorter(after).static_order() if ws in after]
    gates.append({"id": "ship", "after": list(workstreams),
                  "world": [{"kind": "approved_by", "args": {"who": operator}}]})
    return {"program": {"id": program, "feature": feature, "repo": repo},
            "route": {"route_id": program, "version": 1, "gates": gates},
            "ceiling": {"egress": list(egress)} if egress else {},
            "workstreams": {ws: {"paths": list(paths), "gates": [ws], "members": [operator]}
                            for ws, paths in workstreams.items()},
            "members": {operator: {"operator": operator, "workstreams": list(workstreams)}}}


def single_swarm_holds(program: str, *, feature: str, repo: str,
                       workstreams: object, after: object = None, checks: object = None,
                       asks: object = None) -> str | None:
    """Why a single swarm's program would not hold (None: it would), before
    anyone signs it: the console checks what it asks for."""
    if not isinstance(workstreams, Mapping) or not workstreams or not all(
            isinstance(p, list) for p in workstreams.values()):
        return "workstreams is a map of id to its paths"
    if "ship" in workstreams:
        return "ship is the last gate's name: call the workstream something else"
    for what, said, typ in (("after", after, str), ("checks", checks, str),
                            ("asks", asks, Mapping)):
        if said is None:
            continue
        if not isinstance(said, Mapping) or not all(
                isinstance(v, list) and all(isinstance(x, typ) for x in v) for v in said.values()):
            return f"{what} is a map of workstream to a list"
        unknown = [w for w in (*said, *(x for v in said.values() for x in v if what == "after"))
                   if w not in workstreams]
        if unknown:
            return f"{what}: no workstream {unknown[0]!r}"
    for check in (c for v in (checks or {}).values() for c in v):
        try:
            if not shlex.split(check) or not check.isprintable():
                return "a check is a command on one line"
        except ValueError as exc:
            return f"check {check!r} is not a command: {exc}"
    try:
        single = single_swarm("operator", program, feature=feature, repo=repo,
                              workstreams=workstreams, after=after, checks=checks,
                              asks=asks)
    except CycleError as exc:
        return f"workstreams wait for each other: {' -> '.join(exc.args[1])}"
    body = {**single,
            "kind": "program", "org": "org", "doc_id": f"program/{program}", "seq": 1,
            "issued_at": 0, "not_after": 1, "namespace": f"program/{program}",
            "scope": {"program": program}}
    got = parse_program(body)
    return got.reason if isinstance(got, Refusal) else None
