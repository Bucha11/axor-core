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

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from axor_core.contracts.route import Route
from axor_core.kernel import org as ko
from axor_core.kernel import swarm as sw

_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_BODY_KEYS = frozenset({"kind", "org", "doc_id", "seq", "issued_at", "not_after", "namespace",
                        "scope", "program", "route", "ceiling", "workstreams", "members"})
_PROGRAM_KEYS = frozenset({"id", "feature", "repo"})
_CEILING_EXTRA = frozenset({"egress", "protected_paths", "sandbox", "cross_member_review",
                            "cross_family_review"})
_STREAM_KEYS = frozenset({"paths", "interfaces", "gates", "members", "fallback_member"})
_MEMBER_KEYS = frozenset({"operator", "mode", "workstreams", "caps", "gate", "lease_hours"})
_CAP_KEYS = frozenset({"max_replicas_total", "max_sessions", "usd_per_hour"})
_HOST = re.compile(r"[a-z0-9][a-z0-9.-]{0,252}|\*\.[a-z0-9][a-z0-9.-]{0,250}")
MAX_ITEMS = 256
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
        if not isinstance(feature, str):
            raise TypeError("program feature is text")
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
                fallback_member=_name(w.get("fallback_member"), f"workstream {wid} fallback"))
            if not ws.paths or not ws.gates:
                raise ValueError(f"workstream {wid} owns some paths and reaches some gates")
            if set(ws.gates) - gates:
                raise ValueError(f"workstream {wid}: no gate {sorted(set(ws.gates) - gates)}")
            if not ws.members or set(ws.members) - set(members):
                raise ValueError(f"workstream {wid}: its members are program members")
            if ws.fallback_member not in members or ws.members == (ws.fallback_member,):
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
        return Program(id=pid, seq=seq, feature=feature[:1000], repo=repo, route=route,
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
