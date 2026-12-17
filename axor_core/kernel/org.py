"""The org root and its certificates: the pure verifier (plan O1).

An organization has one trust anchor, pinned on every machine as one value:
the fingerprint of its genesis. Every authority — signing a command, a policy,
a spec; issuing a certificate — is a chain of certificates that ends at it.
The plane carries certificates, revocations and freshness statements; it can
withhold them, never make them.

Everything here is pure: documents in, a decision out. No I/O, no clock (the
caller passes ``now``), no crypto backend (the caller passes ``verify``), no
memory (the caller passes what its machine has seen: ``first_seen``, the CRL
it holds), so a replay reaches the same decision.

Documents
---------
A signed document is ``{"body": {...}, "sigs": [{"key": <hex>, "sig": <hex>}]}``,
signed over the JCS bytes of its body (``kernel.jcs``). Times are integer unix
seconds. Bodies:

* root version — ``{kind: org_root, org, version, parent, keys, threshold,
  recovery: {keys, threshold, notice}, freshness: {crl_max_age}, created}``;
  the genesis is version 1 with ``parent`` None, signed by its own threshold;
  version n+1 by the threshold of version n (rotation) or by n's recovery
  threshold (recovery, effective ``notice`` seconds after the machine first
  saw it). ``{kind: root_veto, org, recovery: <digest>}`` signed by the
  threshold of the recovery's parent, during the notice.
* certificate — ``{kind: cert, org, serial, subject: {id, pubkey}, role,
  service_kind?, scopes, constraints, not_before, not_after, issuer: {id,
  serial, root_version?}}``; ``issuer.serial`` is ``"root"`` for one the root
  signed, and ``root_version`` names the root version that signed it.
* CRL — ``{kind: crl, org, seq, entries: [{serial, reason, since?}]}``,
  ``reason`` retired | compromised; each CRL carries every entry of the one
  before it.
* freshness — ``{kind: freshness, org, namespace, root_version, crl_seq,
  heads: {doc_id: [seq, digest]}, issued_at}``.
* any other statement — ``{kind, org, doc_id, seq, issued_at, not_after,
  namespace, scope?, action?, ...}``.

Namespaces come from the chain, never from a document: an org_admin's are
``org/…``, an operator X's ``operator/X/…``, a program owner P's
``program/P/…``; a service certificate is in its owner's.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

from axor_core.kernel.jcs import canonicalize

# verify(public key hex, payload bytes, signature hex) -> bool
Verify = Callable[[str, bytes, str], bool]

MAX_DEPTH = 4            # root → admin → operator | program_owner → signer → host
CLOCK_SKEW = 300         # how far ahead of `now` a statement may be dated

# who may issue whom (the "may issue" column; "root" is the genesis keys)
MAY_ISSUE: dict[str, frozenset[str]] = {
    "root": frozenset({"org_admin"}),
    "org_admin": frozenset({"operator", "program_owner", "service:freshness"}),
    "operator": frozenset({"service:swarm", "service:signer", "service:gate", "service:host",
                           "service:ops_delegate", "service:freshness"}),
    "program_owner": frozenset({"service:gate", "service:signer", "service:ops_delegate",
                                "service:freshness"}),
    "service:signer": frozenset({"service:host"}),
}

# what each role may sign (beyond the certificates it may issue)
MAY_SIGN: dict[str, frozenset[str]] = {
    "root": frozenset({"crl"}),
    "org_admin": frozenset({"crl", "org_ceiling", "intra_promotion", "command",
                            "coding_policy"}),   # command: the org brake, narrowing only
    "operator": frozenset({"spec", "policy", "coding_policy", "route", "approval", "revert",
                           "command", "grant"}),
    "program_owner": frozenset({"program", "program_ceiling", "approval", "revert",
                                "command", "lift", "board_post"}),  # commands narrow; PG7, PG9
    "service:swarm": frozenset({"receipt", "card"}),
    "service:signer": frozenset({"spawn_order", "lease_order", "merge_order"}),
    "service:gate": frozenset({"gate_result"}),
    "service:host": frozenset({"host_fact", "containment", "spawn_event",
                               "workspace_snapshot"}),
    "service:ops_delegate": frozenset({"command"}),
    "service:freshness": frozenset({"freshness"}),
}
# signed configuration: stands for its own not_after once signed (its signer's
# certificate may later expire or retire); whether it is *current* is the
# heads' word (may_widen). Everything else is checked at use.
CONFIG_KINDS = frozenset({"spec", "policy", "coding_policy", "route", "approval", "grant",
                          "program", "program_ceiling", "org_ceiling", "intra_promotion"})
# statements an operator signs only when its scopes list them (T1)
SCOPED_KINDS = frozenset({"declassify", "attest_source"})
# The closed narrowing set (plan O3), defined once: what an ops_delegate, an
# org_admin (the org brake) or a program_owner may command. Not in it: resume
# and lift (they widen), a revert (a write), reassigning work (it widens that
# one). "floor" is G7's level floor, which only rises.
NARROWING_ACTIONS = frozenset({"pause", "drain", "stop", "throttle", "quarantine",
                               "recycle", "scale_down", "halt_merge_train", "floor"})
# roles whose commands must be narrowing
NARROWING_ONLY = frozenset({"service:ops_delegate", "org_admin", "program_owner"})


@dataclass(frozen=True)
class Authority:
    """Who signed, under what: the chain checked to the pinned root."""
    org: str
    signer: str              # the leaf subject id
    role: str                # e.g. "operator", "service:gate"
    serial: str
    scopes: tuple[str, ...]
    constraints: Mapping[str, str]
    chain: tuple[str, ...]   # serials, root-most first
    root_version: int
    namespace: str           # the owner's: "org", "operator/ada", "program/p1"


@dataclass(frozen=True)
class Refusal:
    reason: str


@dataclass(frozen=True)
class RootState:
    """What the root chain comes to: the version in force and its keys."""
    org: str
    version: int
    digest: str
    keys: tuple[str, ...]
    threshold: int
    crl_max_age: int
    contested: bool = False      # two versions claim authority: no widening
    pending: tuple[int, ...] = field(default=())   # recoveries in their notice period
    # every version followed to this one, (version, keys, threshold, the
    # certificates the next version carried over): a certificate a superseded
    # version signed holds only if the rotation that superseded it names it —
    # its dates are its signer's word, so they cannot decide
    lineage: tuple[tuple[int, tuple[str, ...], int, frozenset[str] | None], ...] = \
        field(default=())


def digest(body: Mapping) -> str:
    return "sha256:" + hashlib.sha256(canonicalize(body)).hexdigest()


def fingerprint(genesis: Mapping) -> str:
    """The one value a machine pins: the digest of the genesis body."""
    return digest(genesis["body"])


def _signers(doc: Mapping, verify: Verify) -> set[str]:
    """The keys whose signature over the body holds."""
    payload = canonicalize(doc["body"])
    out = set()
    for s in doc.get("sigs") or ():
        try:
            if verify(str(s["key"]), payload, str(s["sig"])):
                out.add(str(s["key"]))
        except Exception:  # noqa: BLE001 - a malformed signature is no signature
            continue
    return out


def _met(doc: Mapping, keys: Sequence[str], threshold: int, verify: Verify) -> bool:
    return threshold >= 1 and len(_signers(doc, verify) & set(keys)) >= threshold


def threshold_met(doc: Mapping, keys: Sequence[str], threshold: int, verify: Verify) -> bool:
    """Whether ``threshold`` distinct keys of ``keys`` signed ``doc``."""
    return _met(doc, keys, threshold, verify)


# ── the root chain ───────────────────────────────────────────────────────────

def root_state(versions: Sequence[Mapping], pinned: str, now: int, verify: Verify,
               first_seen: Mapping[str, int]) -> RootState | Refusal:
    """Follow the root's versions from the pinned genesis. A rotation is
    signed by the previous version's threshold and keeps its recovery keys; a
    recovery by its recovery threshold, effective ``notice`` seconds after the
    later of its ``created`` and when this machine first saw it
    (``first_seen[digest]``; unseen counts as now), and it voids every
    rotation that descends from its parent. A veto signed by the parent's
    threshold during the notice, two live recoveries, or two rotations of
    one parent leave the root contested."""
    if not versions:
        return Refusal("no root")
    genesis = versions[0]
    g = genesis["body"]
    if fingerprint(genesis) != pinned:
        return Refusal("the genesis is not the pinned root")
    if g.get("kind") != "org_root" or g.get("version") != 1 or g.get("parent") is not None:
        return Refusal("the first root document is not a genesis")
    if not _met(genesis, g["keys"], int(g["threshold"]), verify):
        return Refusal("the genesis is not signed by its own threshold")
    org = g["org"]
    children: dict[str, list[tuple[Mapping, str]]] = {}
    vetoes: list[Mapping] = []
    for doc in versions[1:]:
        b = doc["body"]
        if b.get("org") != org:
            continue
        if b.get("kind") == "root_veto":
            vetoes.append(doc)
        elif b.get("kind") == "org_root":
            children.setdefault(str(b.get("parent")), []).append((doc, digest(b)))

    current, cur_digest, contested, pending = genesis, digest(g), False, []
    lineage: list[tuple[int, tuple[str, ...], int, frozenset[str] | None]] = []
    while True:
        cb = current["body"]
        rec = cb["recovery"]
        rotations, recoveries = [], []
        for doc, d in children.get(cur_digest, []):
            b = doc["body"]
            if b.get("version") != cb["version"] + 1:
                continue
            if _met(doc, rec["keys"], int(rec["threshold"]), verify):
                recoveries.append((doc, d))
            elif _met(doc, cb["keys"], int(cb["threshold"]), verify) and \
                    b.get("recovery") == rec:
                rotations.append((doc, d))
        live = []
        for doc, d in recoveries:
            start = max(int(doc["body"].get("created", 0)), int(first_seen.get(d, now)))
            ends = start + int(rec.get("notice", 0))
            # a veto counts only if it came during the notice
            vetoed = any(v["body"].get("recovery") == d
                         and int(first_seen.get(digest(v["body"]), now)) < ends
                         and _met(v, cb["keys"], int(cb["threshold"]), verify) for v in vetoes)
            if vetoed:
                contested = True
            elif now >= ends:
                live.append((doc, d))
            else:
                pending.append(int(doc["body"]["version"]))
        if contested:
            break
        nxt = live if live else rotations
        if len(nxt) > 1:
            contested = True       # evidence of compromise: wait for a recovery
            break
        if not nxt:
            break
        doc, d = nxt[0]
        lineage.append((int(cb["version"]), tuple(cb["keys"]), int(cb["threshold"]),
                        frozenset(str(c) for c in doc["body"].get("carried") or ())))
        current, cur_digest = doc, d
        if live:
            # a recovery: what the replaced keys signed under this lineage no
            # longer counts
            lineage = []
    b = current["body"]
    lineage.append((int(b["version"]), tuple(b["keys"]), int(b["threshold"]), None))
    return RootState(org=org, version=int(b["version"]), digest=cur_digest,
                     keys=tuple(b["keys"]), threshold=int(b["threshold"]),
                     crl_max_age=int(b.get("freshness", {}).get("crl_max_age", 900)),
                     contested=contested, pending=tuple(pending), lineage=tuple(lineage))


# ── certificates, revocation ─────────────────────────────────────────────────

def _role(cert: Mapping) -> str:
    b = cert["body"]
    return f"service:{b.get('service_kind')}" if b.get("role") == "service" else str(b.get("role"))


def revoked(crl: Mapping | None, serial: str) -> Mapping | None:
    if crl is None:
        return None
    for e in crl["body"].get("entries") or ():
        if str(e.get("serial")) == serial:
            return e
    return None


def crl_valid(crl: Mapping, previous: Mapping | None, root: RootState,
              chain: Sequence[Mapping], now: int, verify: Verify) -> bool:
    """Whether ``crl`` may replace ``previous`` (the one the machine holds):
    a higher seq, every entry of ``previous`` kept, and signed by the root's
    threshold or by an org_admin whose chain ``previous`` does not revoke."""
    b = crl["body"]
    if b.get("kind") != "crl" or b.get("org") != root.org:
        return False
    if previous is not None:
        p = previous["body"]
        if int(b.get("seq", 0)) <= int(p.get("seq", 0)):
            return False
        now_entries = {str(e.get("serial")): e for e in b.get("entries") or ()}
        if any(not _as_strict(now_entries.get(str(e.get("serial"))), e)
               for e in p.get("entries") or ()):
            return False
    if _met(crl, root.keys, root.threshold, verify):
        return True
    got = chain_valid(root, chain, crl, now, previous, verify)
    return isinstance(got, Authority) and got.role == "org_admin"


def _as_strict(new: Mapping | None, old: Mapping) -> bool:
    """A later CRL keeps an entry, or makes it stricter: retired may become
    compromised; a compromise's ``since`` may only move earlier."""
    if new is None:
        return False
    if old.get("reason") == "compromised":
        return new.get("reason") == "compromised" and \
            int(new.get("since", 0)) <= int(old.get("since", 0))
    return new.get("reason") in ("retired", "compromised")


# a namespace segment: one name, never a path — "ada/evil" would sit inside ada's
_SEGMENT = re.compile(r"[A-Za-z0-9_.@-]{1,128}")


def _owner_namespace(role: str, body: Mapping, inherited: str) -> str:
    """The owner's namespace, or "" when the name is not one segment."""
    if role == "org_admin":
        return "org"
    if role == "operator":
        name = body["subject"]["id"]
        return f"operator/{name}" if isinstance(name, str) and _SEGMENT.fullmatch(name) else ""
    if role == "program_owner":
        program = (body.get("constraints") or {}).get("program") or body["subject"]["id"]
        return f"program/{program}" if isinstance(program, str) and \
            _SEGMENT.fullmatch(program) else ""
    return inherited


def _within(name: str, owner: str) -> bool:
    return bool(owner) and bool(name) and (name == owner or name.startswith(owner + "/"))


def _root_signed(cert: Mapping, root: RootState, verify: Verify) -> bool:
    """A root-issued certificate, signed by the version it names: the one in
    force, or one it superseded — then only if every rotation since carried
    it over (``carried`` lists the digests of the certificates it keeps)."""
    named = cert["body"].get("issuer", {}).get("root_version")
    if not isinstance(named, int):
        return False          # a root-issued certificate names the version that signed it
    d = digest(cert["body"])
    for i, (version, keys, threshold, _) in enumerate(root.lineage):
        if version != named:
            continue
        if any(carried is not None and d not in carried
               for _, _, _, carried in root.lineage[i:]):
            return False
        return _met(cert, keys, threshold, verify)
    return False


def _walk(root: RootState, chain: Sequence[Mapping], now: int, crl: Mapping | None,
          verify: Verify, at_use: bool, signed_at: int):
    """Down the chain from the root: (leaf role, leaf keys, scopes,
    constraints, serials, owner namespace) or the refusal."""
    issuer_role, issuer_keys, issuer_threshold = "root", root.keys, root.threshold
    issuer_scopes: tuple[str, ...] | None = None            # the root delegates anything
    issuer_constraints: Mapping[str, str] = {}
    issuer_serial, namespace = "root", ""
    serials: list[str] = []
    for cert in chain:
        b = cert["body"]
        if b.get("kind") != "cert" or b.get("org") != root.org:
            return Refusal(f"certificate {b.get('serial')} is not one of this org's")
        if str(b.get("issuer", {}).get("serial")) != issuer_serial:
            return Refusal(f"certificate {b.get('serial')} is not issued by the one above it")
        role = _role(cert)
        if role not in MAY_ISSUE.get(issuer_role, frozenset()):
            return Refusal(f"a {issuer_role} may not issue a {role}")
        if not b.get("not_after") or b.get("not_before") is None:
            return Refusal(f"certificate {b.get('serial')} has no validity period")
        signed = _root_signed(cert, root, verify) if issuer_role == "root" else \
            _met(cert, issuer_keys, issuer_threshold, verify)
        if not signed:
            return Refusal(f"certificate {b.get('serial')} is not signed by its issuer")
        scopes = tuple(b.get("scopes") or ())
        if issuer_scopes is not None and not set(scopes) <= set(issuer_scopes):
            return Refusal(f"certificate {b.get('serial')} widens its issuer's scopes")
        constraints = dict(b.get("constraints") or {})
        if any(constraints.get(k) != v for k, v in issuer_constraints.items()):
            return Refusal(f"certificate {b.get('serial')} drops its issuer's constraints")
        serial = str(b["serial"])
        entry = revoked(crl, serial)
        if entry is not None:
            if at_use:
                return Refusal(f"certificate {serial} is revoked ({entry.get('reason')})")
            if entry.get("reason") != "retired" and signed_at >= int(entry.get("since", 0)):
                return Refusal(f"certificate {serial} was compromised before this was signed")
        when = now if at_use else signed_at
        if not int(b["not_before"]) <= when <= int(b["not_after"]):
            return Refusal(f"certificate {serial} is not in date")
        serials.append(serial)
        namespace = _owner_namespace(role, b, namespace)
        if not namespace:
            return Refusal(f"certificate {serial}: its owner's name is not one name")
        issuer_role, issuer_keys, issuer_threshold = role, (b["subject"]["pubkey"],), 1
        issuer_scopes, issuer_constraints, issuer_serial = scopes, constraints, serial
    return issuer_role, issuer_keys, issuer_scopes, issuer_constraints, serials, namespace


def cert_valid(root: RootState, chain: Sequence[Mapping], now: int, crl: Mapping | None,
               verify: Verify) -> Authority | Refusal:
    """Whether the last certificate of ``chain`` holds now: the chain checked
    at use (every certificate in date, none on the CRL). Accepting a new one
    widens — the caller also asks :func:`revocation_fresh`."""
    if not chain:
        return Refusal("no certificate chain")
    if len(chain) > MAX_DEPTH:
        return Refusal("the chain is deeper than the root allows")
    walked = _walk(root, chain, now, crl, verify, True, now)
    if isinstance(walked, Refusal):
        return walked
    role, _, scopes, constraints, serials, namespace = walked
    leaf = chain[-1]["body"]
    return Authority(org=root.org, signer=str(leaf["subject"]["id"]), role=role,
                     serial=serials[-1], scopes=scopes or (), constraints=dict(constraints),
                     chain=tuple(serials), root_version=root.version, namespace=namespace)


def chain_valid(root: RootState, chain: Sequence[Mapping], statement: Mapping, now: int,
                crl: Mapping | None, verify: Verify, *,
                as_signed: bool = False) -> Authority | Refusal:
    """Whether ``statement`` is signed under a valid chain to ``root``: every
    certificate issued by one that may issue it, scopes only narrowing and
    constraints only adding, none revoked; the statement's kind one its
    signer's role may sign, in its signer's namespace, for its org.

    Signed configuration (CONFIG_KINDS) is checked as of its ``issued_at``
    (it stands after its signer's certificate expires or retires; whether it
    is current is :func:`may_widen`'s word). Everything else — commands,
    orders, gate results, host facts — is checked at use: every certificate
    in date now, none on the CRL for any reason. ``crl`` is the CRL the
    machine holds (accepted through :func:`crl_valid`).

    ``as_signed``: check any kind as of its ``issued_at`` and past its
    ``not_after`` — for a narrowing command replayed after a restart, which
    holds because it was signed, not because it is still fresh (a compromise
    ``since`` before it still voids it)."""
    s = statement["body"]
    kind = str(s.get("kind"))
    if s.get("org") != root.org:
        return Refusal("the statement is for another org")
    if not chain:
        return Refusal("no certificate chain")
    if len(chain) > MAX_DEPTH:
        return Refusal("the chain is deeper than the root allows")
    if kind not in ("crl",) and any(s.get(k) is None for k in ("issued_at",)):
        return Refusal("the statement carries no issued_at")
    if kind not in ("crl", "freshness") and any(
            s.get(k) is None for k in ("doc_id", "seq", "not_after", "namespace")):
        return Refusal("the statement lacks doc_id, seq, not_after or namespace")
    signed_at = int(s.get("issued_at", now))
    if signed_at > now + CLOCK_SKEW:
        return Refusal("the statement is dated in the future")
    at_use = kind not in CONFIG_KINDS and not as_signed
    walked = _walk(root, chain, now, crl, verify, at_use, signed_at)
    if isinstance(walked, Refusal):
        return walked
    issuer_role, issuer_keys, issuer_scopes, issuer_constraints, serials, namespace = walked
    leaf = chain[-1]["body"]
    if kind not in MAY_SIGN.get(issuer_role, frozenset()) and not (
            kind in SCOPED_KINDS and kind in (issuer_scopes or ())):
        return Refusal(f"a {issuer_role} may not sign a {kind}")
    if kind == "command" and issuer_role in NARROWING_ONLY and \
            s.get("action") not in NARROWING_ACTIONS:
        return Refusal(f"a {issuer_role} signs only commands that narrow")
    if not _met(statement, issuer_keys, 1, verify):
        return Refusal("the statement is not signed by its certificate's key")
    if kind != "crl" and not _within(str(s.get("namespace", "")), namespace):
        return Refusal(f"the statement is outside its signer's namespace ({namespace})")
    scope = dict(s.get("scope") or {})
    for k, v in issuer_constraints.items():
        if k != "namespace" and scope.get(k) != v:
            return Refusal(f"the statement is outside its signer's constraints ({k})")
    if not as_signed and s.get("not_after") is not None and now > int(s["not_after"]):
        return Refusal("the statement has expired")
    return Authority(org=root.org, signer=str(leaf["subject"]["id"]), role=issuer_role,
                     serial=serials[-1], scopes=issuer_scopes or (),
                     constraints=dict(issuer_constraints), chain=tuple(serials),
                     root_version=root.version, namespace=namespace)


# ── freshness: may this widen? ───────────────────────────────────────────────

def _fresh(root: RootState, freshness: Mapping | None, chain: Sequence[Mapping],
           crl: Mapping | None, now: int, verify: Verify, what: str) -> Authority | Refusal:
    if freshness is None:
        return Refusal(f"no {what} freshness statement: widening waits")
    f = freshness["body"]
    got = chain_valid(root, chain, freshness, now, crl, verify)
    if isinstance(got, Refusal):
        return Refusal(f"the {what} freshness statement does not hold: {got.reason}")
    if got.role != "service:freshness" or f.get("kind") != "freshness":
        return Refusal(f"the {what} freshness statement is not signed by a freshness "
                       "certificate")
    if now - int(f.get("issued_at", 0)) > root.crl_max_age:
        return Refusal(f"the {what} freshness statement is stale: widening waits")
    if int(f.get("root_version", 0)) != root.version:
        return Refusal(f"the {what} freshness statement names another root version")
    return got


def revocation_fresh(root: RootState, org_freshness: Mapping | None,
                     org_freshness_chain: Sequence[Mapping], crl: Mapping | None, now: int,
                     verify: Verify) -> Refusal | None:
    """None when the machine knows of every revocation the org has made, as
    of no longer ago than the root's ``crl_max_age``: the root is not
    contested; the org's own freshness statement (namespace ``org``, from an
    org_admin's freshness certificate) is young, names the root version in
    force, and names a CRL the machine holds (``crl``, at least as new).
    Revocation is the org's word, never the word of the key being revoked."""
    if root.contested:
        return Refusal("the root is contested: nothing widens until it is settled")
    org = _fresh(root, org_freshness, org_freshness_chain, crl, now, verify, "org")
    if isinstance(org, Refusal):
        return org
    if org.namespace != "org" or org_freshness["body"].get("namespace") != "org":
        return Refusal("the org freshness statement is not the org's")
    held = int(crl["body"].get("seq", 0)) if crl is not None else 0
    if held < int(org_freshness["body"].get("crl_seq", 0)):
        return Refusal("the CRL the org names has not arrived: widening waits")
    return None


def may_widen(root: RootState, statement: Mapping, freshness: Mapping | None,
              freshness_chain: Sequence[Mapping], org_freshness: Mapping | None,
              org_freshness_chain: Sequence[Mapping], crl: Mapping | None, now: int,
              verify: Verify) -> Refusal | None:
    """None when a statement already valid by its chain may widen:

    * the root is not contested;
    * the org's own freshness statement (namespace ``org``, from an
      org_admin's freshness certificate) is younger than the root's
      ``crl_max_age``, names the root version in force, and names a CRL the
      machine holds (``crl``, at least as new) — revocation is the org's word,
      never the word of the key being revoked;
    * for a document, a freshness statement for its namespace, from that
      namespace owner's freshness certificate, as fresh, whose heads name
      this document's digest. A new certificate needs only the org's.

    Narrowing never needs this: a swarm can always be stopped."""
    refused = revocation_fresh(root, org_freshness, org_freshness_chain, crl, now, verify)
    if refused is not None:
        return refused
    s = statement["body"]
    if s.get("kind") == "cert":
        return None
    got = _fresh(root, freshness, freshness_chain, crl, now, verify, "namespace")
    if isinstance(got, Refusal):
        return got
    f = freshness["body"]
    if not _within(str(s.get("namespace", "")), str(f.get("namespace", ""))):
        return Refusal("the freshness statement is not for this statement's namespace")
    head = (f.get("heads") or {}).get(str(s.get("doc_id")))
    if head is None or [int(head[0]), str(head[1])] != [int(s.get("seq", -1)), digest(s)]:
        return Refusal("the current heads do not name this document")
    return None
