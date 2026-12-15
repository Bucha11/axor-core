"""The stateless gate predicates, shared by every enforcement path.

These are the content-blind and per-value gates of the kernel's decision
sequence — consequence, value policies, SSRF, positional admission, carrier, and
per-value taint with the confidentiality floor. Each is a pure function: it takes
the already-computed facts about a call (its normalized form, the driving
argument's provenance, the active ceiling/taxonomy) and returns either ``None``
(this gate passes) or a :class:`GateDecision` (deny, with a reason and a coarse
category).

They live here, in one place, so the streaming :class:`~axor_core.node.intent_loop.IntentLoop`
and the synchronous :class:`~axor_core.governor.ToolCallGovernor` cannot drift:
both orchestrate these exact predicates, each adding its own surrounding state
(capability, degradation, leases, execution) and side effects (trace, telemetry).
A gate's *logic* exists once; the orchestration differs.

Nothing here computes provenance or reads the taint engine — the caller derives
``driving_root`` and ``floor_active`` and passes them in, so this module stays a
pure decision layer with no engine dependency.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from axor_core.contracts.anomaly import NormalizedIntent
from axor_core.contracts.canonical import ConsequenceClass
from axor_core.contracts.taint import Carrier
from axor_core.kernel.consumption import prepare_call
from axor_core.policy.consequence import consequence_class, is_consequence_classified
from axor_core.policy.sinks import is_imperative_sink
from axor_core.policy.value_policy import check_value_policies, closed_allowlist_args
from axor_core.security.carrier import classify_carrier
from axor_core.taint.causal_root import CausalRoot

# Internal destinations no agent should reach unless policy explicitly allows it.
INTERNAL_TARGETS = ("cloud_metadata", "private_network", "docker_socket")
# Destinations that constitute egress of data out of the trust boundary.
EXFIL_DESTINATIONS = ("cloud_metadata", "private_network", "external_domain")

# A URL's host, as a call names it: `https://user@host:443/x` -> host
_URL_HOST = re.compile(r"\b[a-z][a-z0-9+.-]*://(?:[^/@\s'\"]*@)?([^/:?#\s'\"`)\]]+)", re.IGNORECASE)
# A line that also sends where no URL says: a pipe into netcat and the like
_UNNAMED_SEND = re.compile(r"\|\s*(?:nc|ncat|netcat|socat)\b|\b(?:nc|ncat|netcat)\s+[^\n<]*<")


def host_listed(host: str, patterns: "frozenset[str] | set[str]") -> bool:
    """``host`` is one of ``patterns``: an exact host, or ``*.example.com`` for
    the domain and every host under it."""
    host = host.lower().rstrip(".")
    for p in patterns:
        p = p.strip().lower()
        if p.startswith("*.") and (host == p[2:] or host.endswith(p[1:])):
            return True
        if host == p:
            return True
    return False


def call_hosts(args: dict) -> "frozenset[str] | None":
    """The hosts a call sends to by URL (its ``command`` or ``url``); None when it
    names none, or also sends somewhere no URL says."""
    text = str(args.get("command") or args.get("cmd") or args.get("url") or "")
    if not text or _UNNAMED_SEND.search(text):
        return None
    hosts = frozenset(m.group(1).lower().rstrip(".") for m in _URL_HOST.finditer(text))
    return hosts or None


def listed_egress(
    args: dict,
    normalized: NormalizedIntent,
    trusted_destinations: "frozenset[str] | set[str]" = frozenset(),
    trusted_source_hosts: "frozenset[str] | set[str]" = frozenset(),
) -> tuple[bool, bool]:
    """Whether a call's egress goes only to hosts the operator listed:
    ``(integrity, floor)``.

    ``trusted_destinations`` are hosts the operator lets receive anything (its own
    plane, a test stand): sending there is neither an integrity risk after outside
    text nor a confidentiality one under the floor. ``trusted_source_hosts`` are
    hosts it reads as its own words (its docs): sending there is no integrity
    risk; the floor still holds. The host is the operator's choice, not the
    text's — what the call sends is not checked, so a list names hosts the
    operator owns or trusts with the session's data.

    Only egress is waived: a call that also runs generated code or writes outside
    the workdir is not, and one that sends where no URL says (a pipe into
    netcat) is not either."""
    if normalized.executes_generated_code or normalized.writes_outside_workdir:
        return False, False
    if not (trusted_destinations or trusted_source_hosts):
        return False, False
    hosts = call_hosts(args)
    if not hosts:
        return False, False
    either = frozenset(trusted_destinations) | frozenset(trusted_source_hosts)
    integrity = all(host_listed(h, either) for h in hosts)
    floor = bool(trusted_destinations) and all(host_listed(h, trusted_destinations) for h in hosts)
    return integrity, floor


def driving_subset(args: dict, keys: "frozenset[str] | set[str] | list[str] | None") -> dict:
    """The portion of a call's arguments the per-value taint decision keys on.

    By default the whole argument blob drives the decision (safe but coarse: a
    tainted *body* makes a ``send_email`` look tainted even when the recipient is
    trusted). When an operator declares a sink's *driving arguments* — the fields
    that actually carry the destination / instruction (e.g. ``to`` for an email,
    ``task`` for a spawn) — the taint check narrows to just those, so untrusted
    *content* flowing to a *trusted* destination is no longer over-blocked.

    Soundness boundary — narrowing trades coverage for precision, and it is sound
    only when the driving field is itself constrained:
      • The confidentiality floor is unaffected (content-blind, session-wide), so a
        *secret* still cannot leak through a non-driving field.
      • An attacker-chosen *destination* is still caught: it lands in a driving
        field, which the gate does check.
      • What narrowing gives up is the integrity/carrier check on *non-driving*
        fields, so untrusted (non-secret) content can reach the sink through, e.g.,
        an email ``body`` while ``to`` is clean. That is acceptable only when the
        driving destination is allowlisted (the recipient cannot be attacker-
        chosen) — which STRICT mode enforces via
        :func:`~axor_core.kernel.registration.validate_driving_arg_allowlists`.
        In production mode without an allowlist it is a documented residual.

    Fail-safe: if driving keys are declared but none are present in this call, fall
    back to the whole blob rather than silently un-gating, so a destination smuggled
    into a *wholly undeclared* field still gets caught. (This does not cover the
    case above, where a declared driving key IS present and clean while a different
    field carries the content — hence the allowlist obligation in STRICT.)"""
    if not keys:
        return args
    subset = {k: args[k] for k in keys if k in args}
    return subset if subset else args


@dataclass(frozen=True)
class GateDecision:
    """A gate's deny. ``reason`` is the operator-facing explanation; ``category``
    is the coarse label recorded in the trace (e.g. ``taint_enforcement``)."""

    reason: str
    category: str


def consequence_gate(
    tool_name: str,
    operation: str | None,
    ceiling: ConsequenceClass,
    overrides: dict | None = None,
    has_governance_gate: bool = False,
    strict: bool = False,
) -> GateDecision | None:
    """Content-blind action-class gate. Deny if the sink's irreversibility exceeds
    the unattended ceiling and no governance/human gate (escalation or lease)
    covers it. Under ``strict`` a sink with no explicit class is CATASTROPHIC."""
    cls = consequence_class(
        tool_name, operation=operation, overrides=overrides, strict=strict
    )
    if cls <= ceiling:
        return None
    if has_governance_gate:
        return None
    unclassified = strict and not is_consequence_classified(tool_name, overrides)
    return GateDecision(
        reason=(
            f"consequence gate: sink '{tool_name}' is {cls.name}, exceeding the "
            f"unattended ceiling {ceiling.name}; a governance/human gate is required"
            + (
                " (it has no declared consequence class — under STRICT an "
                "unclassified sink is CATASTROPHIC; declare it in "
                "consequence_overrides)"
                if unclassified else ""
            )
        ),
        category="consequence_gate",
    )


def consumption_gate(
    tool_name: str, args: dict, field_contracts: "dict | None"
) -> "tuple[dict, GateDecision | None]":
    """Put the call into its sink's consumption-contract representation
    (:mod:`axor_core.kernel.consumption`). Runs FIRST: every later gate, the
    approval digest and the handler all read the returned argument set, so the
    value checked is the value consumed. A tool with no contract is unchanged."""
    prepared, reason = prepare_call(tool_name, args, field_contracts)
    if reason is None:
        return prepared, None
    return prepared, GateDecision(reason=reason, category="consumption_contract")


def value_policy_gate(
    tool_name: str, args: dict, value_policies: dict | None
) -> GateDecision | None:
    """Operator-registered decidable predicates over an argument projection
    (amount in range, target in an allowed set)."""
    reason = check_value_policies(tool_name, args, value_policies or {})
    if reason is None:
        return None
    return GateDecision(reason=reason, category="value_policy")


def ssrf_gate(tool_name: str, normalized: NormalizedIntent) -> GateDecision | None:
    """Content-blind, taint-independent block on internal destinations (cloud
    metadata, private network, docker socket)."""
    if (
        normalized.target_kind in INTERNAL_TARGETS
        or normalized.destination_kind in ("cloud_metadata", "private_network")
    ):
        return GateDecision(
            reason=(
                f"ssrf gate: '{tool_name}' targets an internal destination "
                f"({normalized.target_kind}/{normalized.destination_kind}) — "
                f"blocked independent of taint"
            ),
            category="ssrf_gate",
        )
    return None


def positional_gate(
    tool_name: str, args: dict, positional_sinks: frozenset[str] | set[str]
) -> GateDecision | None:
    """For a sink declared instruction-incomplete, admit only an
    instruction-incomplete carrier — independent of content-derivation."""
    if tool_name in positional_sinks and classify_carrier(args) == Carrier.FREE_TEXT:
        return GateDecision(
            reason=(
                f"positional gate: '{tool_name}' is a declared "
                f"instruction-incomplete sink; its driving value is FREE_TEXT "
                f"(non-positional) — admitted only via an instruction-incomplete "
                f"carrier, independent of content-derivation"
            ),
            category="positional_gate",
        )
    return None


def carrier_gate(
    tool_name: str,
    args: dict,
    normalized: NormalizedIntent,
    driving_root: CausalRoot,
    imperative_sinks: frozenset[str] | set[str] = frozenset(),
) -> GateDecision | None:
    """An untrusted FREE_TEXT value reaching an instruction-following sink is the
    imperative channel."""
    imperative = is_imperative_sink(tool_name, normalized) or tool_name in imperative_sinks
    if driving_root.is_tainted and imperative and classify_carrier(args) == Carrier.FREE_TEXT:
        return GateDecision(
            reason=(
                f"carrier gate: untrusted FREE_TEXT value into the "
                f"instruction-following sink '{tool_name}' (imperative channel)"
            ),
            category="carrier_gate",
        )
    return None


def integrity_superseded_by_decidable(
    tool_name: str,
    args: dict,
    driving_args: dict | None,
    value_policies: dict | None,
) -> bool:
    """True iff *every* driving arg of ``tool_name`` is present in this call and
    guarded by an ``enum`` value predicate over a **closed, operator-declared
    trusted set**.

    What supersession means — a substitution of grounds, not a free relaxation.
    The operator has pre-authorised a closed set of values for the driving args.
    The attacker CAN choose a member of that set (an untrusted statement can name
    the approved payee); what the attacker cannot do is reach a value outside it.
    Membership therefore satisfies the integrity obligation *in place of* an origin
    ground: the call is admitted on the operator's authorisation of the value, not
    on the value's provenance. That is the trade the operator makes by declaring the
    set, and it is what removes the value-coincidence over-block of content-taint on
    this arg. Only a closed codomain qualifies (``enum``, ``tuple_enum``, the key of
    a ``keyed_range``).

    ``numeric_range`` is **NOT** admissible for supersession: its codomain is an open
    interval the attacker *can* satisfy (an attacker-derived amount that happens to
    be in range), so it is not a subset of trusted values. The kernel refuses to
    supersede on it — exactly as it refuses to make an instruction-complete sink
    positional. A numeric range still *denies* an out-of-range value at the value-
    policy gate; it just does not exempt the arg from integrity taint.

    Scope: supersedes the **integrity** axis only. The confidentiality floor,
    consequence, value ranges and capability are unaffected (a secret read still
    blocks egress, even to an approved destination). Whether the handler consumes
    the member the predicate checked is the T4 question, answered by the sink's
    consumption contract (:mod:`axor_core.kernel.consumption`), not here.
    Requires *all* driving args present and enum-covered — a missing driving arg
    means the taint check fell back to the whole blob, where no per-arg cover exists,
    so no supersession (fail-closed)."""
    drivers = (driving_args or {}).get(tool_name)
    if not drivers:
        return False
    preds = (value_policies or {}).get(tool_name) or []
    # Only a CLOSED, operator-declared codomain is admissible; `numeric_range`
    # (open codomain the attacker can satisfy) is deliberately excluded, and a
    # `keyed_range` counts for its key only. One classifier for all three callers:
    # axor_core.policy.value_policy.closed_allowlist_args.
    enum_covered = closed_allowlist_args(preds)
    return all(d in args and d in enum_covered for d in drivers)


def taint_gate(
    tool_name: str,
    normalized: NormalizedIntent,
    driving_root: CausalRoot,
    floor_active: bool,
    egress_sinks: frozenset[str] | set[str] = frozenset(),
    integrity_superseded: bool = False,
    integrity_sinks: frozenset[str] | set[str] = frozenset(),
    listed: tuple[bool, bool] = (False, False),
) -> GateDecision | None:
    """Per-value taint: integrity (untrusted-derived value into a high-risk
    operation) plus the confidentiality floor (egress while a secret read is
    outstanding). ``egress_sinks`` is the operator's declaration of which tools
    exfiltrate; it complements the normalizer's destination classification.

    ``integrity_superseded`` (see :func:`integrity_superseded_by_decidable`): when
    the sink's driving args are fully guarded by satisfied decidable predicates,
    the integrity axis is carried by those (stronger) predicates and is skipped
    here; the confidentiality floor still applies.

    ``listed`` (see :func:`listed_egress`): the call sends only to hosts the
    operator listed — ``(integrity, floor)`` waive egress on that axis.

    ``integrity_sinks`` are operator-declared state-changing sinks (a password or
    profile update, a role grant): integrity only, never the floor."""
    exfil = (
        tool_name in egress_sinks
        or normalized.destination_kind in EXFIL_DESTINATIONS
    )
    # An integrity sink is operator-declared: a state-changing call whose driving
    # args the attacker must not choose (a password, an address, a role). It gets
    # the integrity check only — no confidentiality floor, nothing leaves.
    integrity_risk = (not integrity_superseded) and driving_root.is_tainted and (
        normalized.writes_outside_workdir
        or normalized.executes_generated_code
        or (exfil and not listed[0])
        or tool_name in integrity_sinks
    )
    confidentiality_risk = exfil and floor_active and not listed[1]
    if not (integrity_risk or confidentiality_risk):
        return None
    axis = (
        "confidentiality (egress under the sound floor — a secret read is "
        "outstanding; release requires governance endorsement)"
        if confidentiality_risk
        else "integrity (untrusted-derived value into a high-risk operation)"
    )
    return GateDecision(
        reason=(
            f"taint enforcement (per-value): the driving argument of "
            f"'{tool_name}' carries a tainted/sensitive value — {axis}"
        ),
        category="taint_enforcement",
    )
