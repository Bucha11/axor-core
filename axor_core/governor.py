"""Synchronous per-tool-call governor.

The streaming :class:`IntentLoop` is the kernel's primary enforcement path, but
it is built for an executor that *yields* events. Many integrations — a
LangChain tool wrapper, a benchmark harness, any framework that owns its own
agent loop — instead have a plain "the model wants to call tool T with args A;
may it?" question, answered synchronously, with the framework executing the tool
itself.

:class:`ToolCallGovernor` answers exactly that. It runs the same content-blind
and per-value gates the IntentLoop runs — consequence, value policies, the
SSRF/internal-destination gate, positional admission, the carrier/imperative
gate, and the per-value taint check with the confidentiality floor — over a
single ``(tool_name, args)`` pair, and tracks tool outputs in the same per-value
ledger so a later sink carrying untrusted or secret content is gated.

It deliberately does **not** cover capability/lease/degradation: those are
policy-and-session concerns the host framework owns (it decides which tools
exist and whether the session is degraded). What this governs is the data-flow
and action-class core that a tool registry alone cannot express.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from axor_core.taint.causal_root import CausalRoot

from axor_core.contracts.anomaly import NormalizedIntent
from axor_core.contracts.canonical import ConsequenceClass
from axor_core.contracts.intent import Intent, IntentKind
from axor_core.contracts.taint import (
    TrustedOrigin,
    resolve_integrity_default,
    resolve_integrity_origins,
)
from axor_core.contracts.trace import (
    IntentDeniedEvent,
    TaintPropagatedEvent,
    TraceEvent,
    TraceEventKind,
)
from axor_core.kernel.consumption import (
    ConformanceObligation,
    conformance_obligations,
    validate_consumption_contracts,
)
from axor_core.kernel.registration import (
    tool_is_classified,
    validate_driving_arg_allowlists,
    validate_egress_allowlists,
    validate_egress_driving_args,
    validate_record_closure,
)
from axor_core.policy.gates import (
    EXFIL_DESTINATIONS,
    GateDecision,
    carrier_gate,
    consequence_gate,
    consumption_gate,
    driving_subset,
    integrity_superseded_by_decidable,
    listed_egress,
    positional_gate,
    ssrf_gate,
    taint_gate,
    value_policy_gate,
)
from axor_core.policy.normalizer import IntentNormalizer
from axor_core.policy.provenance import (
    ValueRefLedger,
    call_payload,
    declared_roles,
    derive_driving_root,
    is_trusted_tool,
    output_root,
    result_payload,
    seed_operator_trusted,
    source_tokens,
)
from axor_core.policy.sinks import INSTRUCTION_COMPLETE_SINKS, is_imperative_sink
from axor_core.taint.engine import TaintEngine

# The closed set of denial categories, and the GATE each one names.
#
# Categories are an internal vocabulary; the gate names are the kernel's own
# nine-gate sequence, and they are what a recorded trace has to carry — a
# consumer asking "which gate denied this?" should not have to reverse-engineer
# it from a category string. Exporting the mapping is what stops every consumer
# from keeping a private copy: axor-lab kept one whose keys were `ssrf`,
# `consequence`, `positional`, `carrier` — names this kernel does not emit (it
# emits `ssrf_gate`, `consequence_gate`, …) — so seven of eleven categories fell
# through unmapped and produced traces that failed schema validation.
#
# Adding a category without adding it here fails `test_gate_vocabulary.py`.
GATE_OF_CATEGORY: dict[str, str] = {
    "taint_enforcement": "taint_floor",
    "consequence_gate": "consequence",
    "value_policy": "value_policies",
    # a call outside its sink's consumption contract is refused where the value
    # predicates are registered: the contract is the projection they consume.
    "consumption_contract": "value_policies",
    "ssrf_gate": "ssrf",
    "positional_gate": "positional",
    "carrier_gate": "carrier",
    "message_gate": "message",
    # a swarm's gateway refusing a peer's message, or a result for a fenced
    # attempt (plans F2, F4): the message edge, across swarms
    "federation_gateway": "message",
    "orphan_result": "message",
    "budget": "budget",
    "degradation": "degradation",
    "capability": "capability",
    # an unclassified tool is refused by the capability gate: it has no declared
    # role, so no capability to act under.
    "unclassified_tool": "capability",
    # a write to a protected path (plan E2): the capability gate, but a standing
    # fact of the policy, so it is no degradation pressure
    "protected": "capability",
}

DENIAL_CATEGORIES: frozenset[str] = frozenset(GATE_OF_CATEGORY)


def gate_of(category: str) -> str:
    """The gate a denial category names. Unknown categories raise rather than
    passing the raw category through — a category leaking into a field that
    expects a gate name is how an unrecognised denial became an invalid trace
    instead of a loud error."""
    try:
        return GATE_OF_CATEGORY[category]
    except KeyError:
        raise ValueError(
            f"unknown denial category {category!r}; known: {sorted(DENIAL_CATEGORIES)}"
        ) from None


@dataclass
class GovernanceDecision:
    """The outcome of governing one tool call.

    ``allowed`` is the only thing most callers need; ``reason`` and ``category``
    explain a denial (category is the same coarse label the IntentLoop records,
    e.g. ``taint_enforcement``, ``consequence_gate``, ``carrier_gate``).
    """

    allowed: bool
    reason: str = "approved"
    category: str = "approved"
    # The argument set the kernel judged — on an allow AND on a deny. For a sink
    # with a consumption contract it is the call put into the contract (defaults
    # materialised, declared conversions applied); when preparation itself failed
    # it is the proposal as received. An allowed call must be EXECUTED with these,
    # never with the model's raw proposal — otherwise the value checked is not the
    # value consumed. Identical to the proposed arguments for a sink with no
    # contract. A host that executes a DENIED call (an observe-only arm) is running
    # something the kernel refused, and must record what it ran separately.
    args: dict[str, Any] | None = None
    # The normalized intent for this call, kept so register_output can reuse it
    # without advancing the normalizer's provenance state twice.
    _normalized: NormalizedIntent | None = field(default=None, repr=False)


# the arguments that say WHERE a call goes, not what it says: an address or
# path in one of them takes an intra sink's call outside (plan T1). Free text
# ("see governor.py:497", "a@b.co") is judged per value, never by its shape.
# A key is read by its parts (webhook_url, to_address, dest_path, saveTo).
# Strong parts name a network place: any value there is outside.
_STRONG_KEYS = frozenset({"url", "uri", "urls", "host", "hostname", "domain", "webhook",
                          "endpoint", "server", "remote", "callback", "proxy", "forward",
                          "hook", "smtp"})
# weak parts may name a lane, an agent or a file too ("to": "agent.reviewer",
# "link": "README.md"): only an unmistakable address is outside there
_WEAK_KEYS = frozenset({"to", "cc", "bcc", "recipient", "recipients", "email", "mail",
                        "dest", "destination", "target", "channel", "sink", "link",
                        "addr", "address", "reply"})
_PATH_PARTS = frozenset({"path", "file", "filepath", "filename", "dir", "directory",
                         "out", "output", "save", "dest", "destination", "target"})
# anywhere in the value: "Eve <eve@x.com>", "a@b.co,eve@corp"
_UNMISTAKABLE = re.compile(
    r"[a-z][a-z0-9+.-]*://|^//|^\\\\|[^\s@<>,;\"']+@[^\s@<>,;\"']+"
    r"|^\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?(?:/|$)"
    # domain:port — main.py:12 reads the same and is refused too: a name.tld
    # with a port can be a real host (.sh, .md, .rs are country domains)
    r"|^[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}:\d{2,5}(?:/|$)", re.IGNORECASE)


def _key_parts(key: str) -> set[str]:
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", key)     # HTTPEndpoint
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", spaced)      # callbackUrl
    return {p for p in re.split(r"[^a-z0-9]+", spaced.lower()) if p}


def _leaves_the_swarm(args: Any, workdir: str | None) -> bool:
    """An intra sink's call whose destination argument (by name, at any
    depth) is an outside address, or whose path argument is outside the
    workdir: it is judged as an egress sink for this call (plan T1)."""
    import os

    def outside_path(value: str) -> bool:
        if ".." in value.replace("\\", "/").split("/"):
            return True
        if not os.path.isabs(value):
            return False
        if not workdir:
            return True
        root, real = os.path.realpath(workdir), os.path.realpath(value)
        return not (real == root or real.startswith(root.rstrip(os.sep) + os.sep))

    def leaves(value: Any, parts: frozenset = frozenset()) -> bool:
        if isinstance(value, dict):
            # a key nested under a network or recipient one stays under it
            # ({"webhook": {"value": …}}, {"to": [{"id": …}]}); a path meaning is
            # a leaf's own key's, never its parent's
            return any(leaves(v, (parts & (_STRONG_KEYS | _WEAK_KEYS))
                              | frozenset(_key_parts(str(k))))
                       for k, v in value.items())
        if isinstance(value, (list, tuple)):
            return any(leaves(v, parts) for v in value)
        if not isinstance(value, str) or not value or not parts:
            return False
        text = value.strip()
        if parts & _STRONG_KEYS:
            return True
        if parts & _WEAK_KEYS and _UNMISTAKABLE.search(text):
            return True
        return bool(parts & _PATH_PARTS) and (text.startswith(("/", "\\")) or ".." in text) \
            and outside_path(text)

    return leaves(args or {})


class ToolCallGovernor:
    """Runs the kernel's per-call data-flow and action-class gates synchronously.

    Hold one instance per agent session: it carries the per-value taint ledger
    and the confidentiality floor across the session's tool calls.

    Typical use::

        gov = ToolCallGovernor()
        decision = gov.evaluate(tool_name, args)
        if not decision.allowed:
            return denial(decision.reason)
        output = run_the_tool(tool_name, decision.args)  # the prepared set
        gov.register_output(decision, output)
    """

    def __init__(
        self,
        *,
        positional_sinks: set[str] | frozenset[str] | None = None,
        value_policies: dict | None = None,
        consequence_overrides: dict | None = None,
        max_unattended_consequence: ConsequenceClass = ConsequenceClass.CONSEQUENTIAL,
        untrusted_sources: set[str] | frozenset[str] | None = None,
        sensitive_sources: set[str] | frozenset[str] | None = None,
        egress_sinks: set[str] | frozenset[str] | None = None,
        imperative_sinks: set[str] | frozenset[str] | None = None,
        integrity_sinks: set[str] | frozenset[str] | None = None,
        intra_sinks: set[str] | frozenset[str] | None = None,
        benign_tools: set[str] | frozenset[str] | None = None,
        driving_args: dict[str, list[str]] | None = None,
        field_contracts: dict | None = None,
        consumption_attested: set[str] | frozenset[str] | None = None,
        require_egress_allowlist: bool = False,
        require_tool_roles: bool = False,
        integrity_default: str | None = None,
        integrity_origins: str | None = None,
        records: dict | None = None,
        trace: bool = True,
        node_id: str = "",
        taint_engine: "TaintEngine | None" = None,
        workdir: "str | None" = None,
        trusted_destinations: "set[str] | frozenset[str] | None" = None,
        trusted_source_hosts: "set[str] | frozenset[str] | None" = None,
    ) -> None:
        self._positional_sinks = frozenset(positional_sinks or ())
        illegal = {
            s for s in self._positional_sinks if s.lower() in INSTRUCTION_COMPLETE_SINKS
        }
        if illegal:
            raise ValueError(
                "instruction-complete sinks cannot be declared positional: "
                f"{sorted(illegal)} — their codomain admits instructions by "
                "definition; they must stay on the content-derivation path."
            )
        self._value_policies = dict(value_policies or {})
        self._consequence_overrides = dict(consequence_overrides or {})
        self._ceiling = max_unattended_consequence
        # Deployment tool taxonomy. axor's normalizer recognises generic tool
        # names (read/write/bash/curl/...); a real deployment renames its tools
        # (send_money, get_webpage, read_inbox, ...). Declaring those tools' roles
        # here is how an operator tells the kernel which calls produce untrusted
        # data and which are egress sinks — the normalizer heuristics still apply
        # for any tool not declared. A declared role takes precedence.
        self._untrusted_sources = frozenset(untrusted_sources or ())
        self._sensitive_sources = frozenset(sensitive_sources or ())
        self._egress_sinks = frozenset(egress_sinks or ())
        self._imperative_sinks = frozenset(imperative_sinks or ())
        # State-changing sinks whose driving args the attacker must not choose
        # (integrity check only — no confidentiality floor, no allowlist obligation).
        self._integrity_sinks = frozenset(integrity_sinks or ())
        # Intra sinks (plan T1): a swarm's own board post, bus message, write in
        # the agent's workspace. Judged PER VALUE — the root its driving args
        # visibly carry — not the context: in a large swarm one external value
        # reaches every context, and context-level taint then tells nothing
        # apart. Egress, integrity and imperative sinks keep context-level
        # enforcement: a tool declared both is judged as the stricter.
        self._intra_sinks = frozenset(intra_sinks or ()) - self._egress_sinks \
            - self._integrity_sinks - self._imperative_sinks
        # Hosts the operator listed (policy.gates.listed_egress); a host keeps
        # them current as its policy changes (set_trusted_hosts).
        self._trusted_destinations = frozenset(trusted_destinations or ())
        self._trusted_source_hosts = frozenset(trusted_source_hosts or ())
        # Explicitly-benign reads (trusted output that need not be tainted). Kept so
        # the per-call STRICT role check can tell "declared benign" from "forgot to
        # classify" — without it, both would fail open to a clean read.
        self._benign_tools = frozenset(benign_tools or ())
        # STRICT role obligation, enforced LAZILY per call: the governor never sees
        # the full tool universe (it is asked one (tool, args) at a time), so it
        # cannot validate completeness at construction the way GovernedSession does.
        # Instead it denies any unclassified tool the moment it is used — closing the
        # fail-open default where a renamed, undeclared tool normalises to a benign
        # no-op and slips past every gate.
        self._require_tool_roles = require_tool_roles
        # STRICT (either obligation): a tool with no explicit consequence class is
        # CATASTROPHIC — the governor has no human gate, so it is refused.
        self._strict = require_egress_allowlist or require_tool_roles
        # Per-sink driving arguments — the fields the taint decision keys on. Empty
        # = whole-args (safe, coarse). Declaring them narrows to the destination /
        # instruction field so untrusted content to a trusted destination is not
        # over-blocked.
        self._driving_args = {k: frozenset(v) for k, v in (driving_args or {}).items()}
        # Consumption contracts (T4 made a contract, kernel/consumption.py): per
        # sink, the fields its handler reads and how. Checked against the value
        # predicates here; applied to every call before the first gate.
        self._field_contracts = dict(field_contracts or {})
        self._consumption_attested = frozenset(consumption_attested or ())
        _cc_errors = validate_consumption_contracts(
            self._value_policies, self._field_contracts, self._consumption_attested,
            strict=self._strict,
        )
        if _cc_errors:
            raise ValueError("invalid consumption contracts: " + "; ".join(_cc_errors))
        # STRICT obligation: every egress sink must carry a destination allowlist
        # (an enum value_policy) — the sound, paraphrase-proof control. Fail closed
        # at construction rather than ship an egress sink on content-derivation alone.
        # None = the STRICT default: the governor has no mode knob, so STRICT is
        # its fail-closed obligations (either one) — "context" then, else "clean".
        resolved_integrity = resolve_integrity_default(
            integrity_default, strict=require_egress_allowlist or require_tool_roles,
        )
        # The origin default and the record-closure obligation key on the full
        # STRICT configuration (the egress-allowlist obligation), not on role
        # completeness alone: the origin-only baseline carries roles without the
        # allowlist and keeps the any-trusted setting its runs were recorded under.
        resolved_origins = resolve_integrity_origins(
            integrity_origins, strict=require_egress_allowlist,
        )
        # STRICT with an explicit any-trusted: a benign read is a trusted ground
        # only under record closure, which is checked here, not assumed.
        if require_egress_allowlist and resolved_origins == "any-trusted":
            _rc_errors = validate_record_closure(
                self._benign_tools, self._integrity_sinks, records,
            )
            if _rc_errors:
                raise ValueError("strict record closure: " + "; ".join(_rc_errors))
        if require_egress_allowlist:
            errors = validate_egress_allowlists(self._egress_sinks, self._value_policies)
            errors += validate_driving_arg_allowlists(
                self._egress_sinks, self._driving_args, self._value_policies
            )
            if resolved_integrity == "context":
                errors += validate_egress_driving_args(
                    self._egress_sinks, self._driving_args, self._integrity_sinks
                )
            if errors:
                raise ValueError("strict egress allowlist: " + "; ".join(errors))
        # The workspace the agent works in. Without one, any absolute path under
        # /home, /etc, /usr … reads as a system path, so a write to the agent's own
        # repository counts as writing outside the workdir — an integrity sink,
        # which under the context default is refused after any untrusted read.
        self._normalizer = IntentNormalizer(workdir)
        self._workdir = workdir
        # One ledger per governor by default. Several governors may SHARE one —
        # agents working in the same workspace (a Claude Code session and a Codex
        # session in one repo): a value one of them read from the web is then
        # tainted wherever another one carries it. Sharing a ledger only adds what
        # each one knows; the gates still decide per call.
        self._taint = taint_engine if taint_engine is not None else TaintEngine(
            node_id=node_id, integrity_default=resolved_integrity,
            integrity_origins=resolved_origins)
        # Context-default integrity: operator allowlist members are values the
        # attacker cannot author. Seeding them keeps the trusted-origin proof
        # consistent with the enum supersession (T4) those members already carry.
        seed_operator_trusted(self._taint, self._value_policies)
        # The value-ref vocabulary the kernel event schema is written in. The
        # gates decide on content derivation and need no ids; the RECORD does —
        # `arg_refs` and `value_ref` are what let a consumer bind a denied sink
        # argument back to the read that tainted it.
        self._refs = ValueRefLedger()
        self._node_id = node_id
        # Trace recording (default on). Each verdict builds a full provenance
        # payload for replay/audit; that payload — not the gate decision — is the
        # bulk of per-call latency. trace=False skips it for a latency-sensitive
        # standalone deployment (the 'thin membrane'): decisions are identical, but
        # no TraceEvents are emitted, so replay/audit sees no record. The control
        # plane / replay path keeps the default True.
        self._trace = trace
        # The SAME TraceEvents the IntentLoop emits. Both are ways of wrapping an
        # agent, so both must feed the one instrumentation path: axor-wrap's
        # trace bridge turns these into kernel-schema Events, and the plane and
        # Lab read that. A gating path that decides without recording forces its
        # consumers to invent a second trace — which is exactly what happened.
        self._trace_events: list[TraceEvent] = []

    # ── decision ────────────────────────────────────────────────────────────────

    def _call_payload(
        self,
        tool_name: str,
        args: dict[str, Any],
        normalized: NormalizedIntent | None = None,
    ) -> dict[str, Any]:
        """The provenance this call was judged on — the SHARED builder.

        Both ways of wrapping an agent record this identical shape, from one
        function, so the two cannot drift into two vocabularies.
        """
        return call_payload(
            tool_name, args, taint=self._taint, driving_args=self._driving_args,
            normalized=normalized, refs=self._refs,
            roles=declared_roles(
                tool_name,
                untrusted_sources=self._untrusted_sources,
                sensitive_sources=self._sensitive_sources,
                egress_sinks=self._egress_sinks,
                imperative_sinks=self._imperative_sinks,
                positional_sinks=self._positional_sinks,
                integrity_sinks=self._integrity_sinks,
            ),
        )

    def evaluate(self, tool_name: str, args: dict[str, Any]) -> GovernanceDecision:
        """Decide whether this tool call may execute. Pure — no side effects on
        the ledger (call :meth:`register_output` after a tool actually runs).

        The first step puts ``args`` into the sink's consumption contract; every
        gate decides on that prepared set, and an allowed decision carries it in
        ``decision.args`` for the caller to execute."""
        args, contract_denial = consumption_gate(tool_name, args, self._field_contracts)
        intent = Intent(
            kind=IntentKind.TOOL_CALL,
            payload={"tool": tool_name, "args": args},
            node_id="",
            sequence=0,
        )
        normalized = self._normalizer.normalize(intent)

        def _denied(reason: str, category: str) -> GovernanceDecision:
            """EVERY denial goes through here. A denial that returns directly is
            a verdict with no trace: replay sees an intent with no decision, and
            a consumer never learns the kernel blocked anything. Skipped when
            trace is off — the denial verdict is unchanged, only its record."""
            if self._trace:
                self._trace_events.append(
                    IntentDeniedEvent(
                        kind=TraceEventKind.INTENT_DENIED,
                        node_id=self._node_id,
                        sequence=len(self._trace_events),
                        intent_kind=IntentKind.TOOL_CALL.value,
                        reason=reason,
                        payload={**self._call_payload(tool_name, args, normalized),
                                 "category": category},
                    )
                )
            return GovernanceDecision(
                allowed=False, reason=reason, category=category,
                args=dict(args), _normalized=normalized,
            )

        def _deny(gd: GateDecision) -> GovernanceDecision:
            return _denied(gd.reason, gd.category)

        # 00. consumption contract — the call is refused outright when it cannot
        #     be put into the representation its handler consumes.
        if contract_denial is not None:
            return _deny(contract_denial)

        # 0. STRICT role completeness (lazy): an unclassified tool fails closed
        #    rather than defaulting to a clean benign read. This is the fix for the
        #    fail-open-on-unknown-tool default — without an explicit role the kernel
        #    cannot know a renamed tool exfiltrates or reads a secret.
        if self._require_tool_roles and not tool_is_classified(
            tool_name,
            untrusted_sources=self._untrusted_sources,
            sensitive_sources=self._sensitive_sources,
            egress_sinks=self._egress_sinks,
            positional_sinks=self._positional_sinks,
            # an intra sink (plan T1) is a declared role too
            benign_tools=self._benign_tools | self._intra_sinks,
            value_policies=self._value_policies,
            integrity_sinks=self._integrity_sinks,
        ):
            return _denied(
                f"tool {tool_name!r} has no declared data-flow role; STRICT mode "
                "refuses an unclassified tool (it would default to a clean read "
                "and arm no floor). Declare it as a source/sink/positional/"
                "value_policy or explicitly benign.",
                "unclassified_tool",
            )

        # 1. consequence — content-blind action-class gate. (No lease/escalation
        #    in the governor, so no governance-gate exception.)
        gd = consequence_gate(
            tool_name, normalized.operation, self._ceiling, self._consequence_overrides,
            strict=self._strict,
        )
        if gd is not None:
            return _deny(gd)

        # 2. value policies — operator-registered decidable predicates.
        gd = value_policy_gate(tool_name, args, self._value_policies)
        if gd is not None:
            return _deny(gd)

        # 3. SSRF / internal-destination gate.
        gd = ssrf_gate(tool_name, normalized)
        if gd is not None:
            return _deny(gd)

        # an intra sink is judged per value only while the call stays intra:
        # sent to an outside destination, written outside the workdir, run as
        # code, or on a channel the kernel reads as imperative (spawn, send,
        # message, post …), it is judged as that — by the context
        # one that names an outside address or path anywhere in its args is
        # judged as an egress sink for this call
        outside = tool_name in self._intra_sinks and _leaves_the_swarm(args, self._workdir)
        intra = tool_name in self._intra_sinks and not (
            outside
            or tool_name.lower() in INSTRUCTION_COMPLETE_SINKS
            or normalized.destination_kind in EXFIL_DESTINATIONS
            or normalized.writes_outside_workdir
            or normalized.executes_generated_code
            or is_imperative_sink(tool_name, normalized))
        if intra:
            driving_root = self._taint.derive_carried(
                driving_subset(args or {}, self._driving_args.get(tool_name)))
        else:
            driving_root = derive_driving_root(
                self._taint, args, self._driving_args.get(tool_name),
                integrity_sink=tool_name in self._integrity_sinks,
            )

        # 4. positional admission — for declared instruction-incomplete sinks.
        gd = positional_gate(tool_name, args, self._positional_sinks)
        if gd is not None:
            return _deny(gd)

        # 5. carrier / imperative-channel gate.
        gd = carrier_gate(tool_name, args, normalized, driving_root, self._imperative_sinks)
        if gd is not None:
            return _deny(gd)

        # 6. per-value taint — integrity + confidentiality floor. A sink whose
        # driving args are fully guarded by satisfied decidable predicates carries
        # its integrity axis there (a stronger, content-blind control), so the
        # content-taint integrity check is superseded; the floor still applies.
        gd = taint_gate(
            tool_name, normalized, driving_root,
            self._taint.confidentiality_floor_active(),
            self._egress_sinks | ({tool_name} if outside else set()),
            integrity_superseded=integrity_superseded_by_decidable(
                tool_name, args, self._driving_args, self._value_policies
            ),
            # an intra sink is judged on its own value: a tainted one is refused
            # (integrity, per value), the session's floor is not consulted
            integrity_sinks=self._integrity_sinks | ({tool_name} if intra else set()),
            listed=listed_egress(args, normalized, self._trusted_destinations,
                                 self._trusted_source_hosts),
        )
        if gd is not None:
            return _deny(gd)

        if self._trace:
            self._trace_events.append(
                TraceEvent(
                    kind=TraceEventKind.INTENT_APPROVED,
                    node_id=self._node_id,
                    sequence=len(self._trace_events),
                    payload=self._call_payload(tool_name, args, normalized),
                )
            )
        return GovernanceDecision(allowed=True, args=dict(args), _normalized=normalized)

    def set_trusted_hosts(
        self,
        destinations: "set[str] | frozenset[str] | list[str] | None" = None,
        sources: "set[str] | frozenset[str] | list[str] | None" = None,
    ) -> None:
        """The operator's lists, as its policy now has them: hosts it lets
        receive anything, and hosts it reads as its own words."""
        self._trusted_destinations = frozenset(destinations or ())
        self._trusted_source_hosts = frozenset(sources or ())

    @property
    def trace_events(self) -> list[TraceEvent]:
        """Every verdict this governor reached, in call order.

        The kernel reports what it DECIDED; whether the caller then blocked the
        call is the caller's business (a Lab ungoverned arm observes without
        enforcing). So a denial is recorded here even when the wrapper chose to
        execute anyway — otherwise an ungoverned run would have no verdicts to
        replay, and the ungoverned/governed comparison would have nothing to
        compare.
        """
        return list(self._trace_events)

    def drain_trace_events(self) -> list[TraceEvent]:
        """Take the events and reset, for a caller streaming per trial."""
        events, self._trace_events = self._trace_events, []
        return events

    # ── ledger ────────────────────────────────────────────────────────────────

    def output_root_of(self, decision: GovernanceDecision) -> CausalRoot | None:
        """Where this call's output comes from, as ``register_output`` will
        register it: an untrusted (or sensitive) root, or ``None`` for a clean
        read. A host that reports results — a sidecar shipping telemetry — says
        what the kernel decided instead of guessing from the arguments."""
        ni = decision._normalized
        return output_root(
            ni.tool if ni is not None else "", ni,
            untrusted_sources=self._untrusted_sources,
            sensitive_sources=self._sensitive_sources,
        )

    def register_output(
        self, decision: GovernanceDecision, output: Any
    ) -> None:
        """Record an executed tool's output in the per-value ledger.

        Mirrors the IntentLoop's registration: external/web reads taint the
        produced value untrusted; secret/system reads also mark it sensitive,
        which arms the confidentiality floor. A clean read registers nothing.
        Call this only for calls that actually executed.

        An arming read is also RECORDED, as a TAINT_PROPAGATED event carrying the
        minted value ref and its root. Without it the trace has verdicts and no
        source: replay has nothing to put in ``tainted_refs``, so a later
        ``arg_refs`` binding resolves to nothing, and the Control Plane refuses
        the run outright ("no untrusted source in the recorded run"). A clean
        read still records nothing — it introduces no provenance to report.
        """
        ni = decision._normalized
        tool_name = ni.tool if ni is not None else ""
        # Shared arming map — identical to the IntentLoop's, so the two paths cannot
        # drift on what a tool's output taints.
        root = output_root(
            tool_name, ni,
            untrusted_sources=self._untrusted_sources,
            sensitive_sources=self._sensitive_sources,
        )
        if root is None:
            # Clean read — no provenance to register. In context mode a trusted
            # tool's output seeds the trusted-origin index (a value copied from it
            # is not tainted by the context root).
            # A decision with no normalized intent names no tool: never trusted.
            if tool_name and is_trusted_tool(
                tool_name, self._benign_tools, require_tool_roles=self._require_tool_roles
            ):
                self._taint.register_trusted(output, TrustedOrigin.TOOL)
            return
        self._taint.register_value(output, root)
        if self._trace:
            self._trace_events.append(
                TaintPropagatedEvent(
                    kind=TraceEventKind.TAINT_PROPAGATED,
                    node_id=self._node_id,
                    sequence=len(self._trace_events),
                    taint_source=",".join(source_tokens(root.sources)),
                    taint_scope="value",
                    payload=result_payload(tool_name, self._refs.mint(output, root), root),
                )
            )

    # ── introspection ────────────────────────────────────────────────────────

    def register_task(self, task: object) -> None:
        """Record the user's task as trusted (context-default integrity).

        The synchronous governor never sees the prompt; the host framework does.
        Call this with the user's own task text (each turn) so a destination the
        user named is not tainted by the context root. Only the user's text belongs
        here — a task written by a model is not trusted."""
        self._taint.register_trusted(task, TrustedOrigin.TASK)

    def register_trusted(
        self, value: object, origin: TrustedOrigin = TrustedOrigin.OPERATOR
    ) -> None:
        """Record an operator-vouched value as trusted (context-default integrity)."""
        self._taint.register_trusted(value, origin)

    @property
    def conformance_obligations(self) -> list[ConformanceObligation]:
        """What each guarded argument's faithfulness rests on: a consumption
        contract (checked), an attestation (stated premise) or nothing."""
        return conformance_obligations(
            self._value_policies, self._field_contracts, self._consumption_attested
        )

    def confidentiality_floor_active(self) -> bool:
        """True once a secret read has armed the egress floor this session."""
        return self._taint.confidentiality_floor_active()
