"""Signatures of a swarm (plan M1, M4, M7, M13).

Four documents, each signed over JCS under its own domain tag so one can never
be replayed as another:

* the **swarm spec** — signed by an operator; a new version may widen;
* a **swarm command** — signed by an operator once, distributed by the tree;
  each agent checks the signature and matches the selector against its own
  *spawn labels* (never a self-report);
* a **gate result** — signed by the gate runner key pinned in the spec;
* a **controller order** — what the client's signer signs, or refuses.

What a valid document means is decided in :mod:`axor_core.kernel.swarm`.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

from axor_core.federation.signing import Signer, Verifier
from axor_core.kernel.jcs import canonicalize
from axor_core.kernel.swarm import (
    Overrides,
    SwarmSpec,
    labels_match,
    order_refusal,
    parse_spec,
    spec_transition_refusal,
)

SPEC_TAG = b"axor-swarm-spec\n"
SWARM_COMMAND_TAG = b"axor-swarm-command\n"
GATE_TAG = b"axor-swarm-gate\n"
ORDER_TAG = b"axor-swarm-order\n"
HOST_TAG = b"axor-swarm-host\n"


def signed_bytes(tag: bytes, document: Mapping) -> bytes:
    return tag + canonicalize(dict(document))


def sign(signer: Signer, tag: bytes, document: Mapping, pubkey: str) -> dict:
    return {"doc": dict(document), "pubkey": pubkey,
            "sig": signer.sign(signed_bytes(tag, document)).hex()}


@dataclass
class SwarmTrust:
    """Keys pinned locally: the operators who may sign specs and commands.
    The gate key comes from the (operator-signed) spec itself."""

    operators: Mapping[str, Verifier]
    verifier_for: Callable[[str], Verifier]

    def _verify(self, keys: Mapping[str, Verifier], tag: bytes, signed: Mapping) -> dict | None:
        doc, key, sig = signed.get("doc"), str(signed.get("pubkey", "")).lower(), signed.get("sig")
        if not isinstance(doc, Mapping) or key not in keys or not isinstance(sig, str):
            return None
        try:
            ok = keys[key].verify(signed_bytes(tag, doc), bytes.fromhex(sig))
        except Exception:  # noqa: BLE001 - a malformed signature verifies nothing
            ok = False
        return dict(doc) if ok else None

    def spec(self, signed: Mapping) -> SwarmSpec | None:
        doc = self._verify(self.operators, SPEC_TAG, signed)
        return parse_spec(doc) if doc is not None else None

    def command(self, signed: Mapping) -> dict | None:
        return self._verify(self.operators, SWARM_COMMAND_TAG, signed)

    def gate_result(self, signed: Mapping, spec: SwarmSpec) -> dict | None:
        key = spec.gate_key.lower()
        try:
            keys = {key: self.verifier_for(key)}
        except Exception:  # noqa: BLE001 - an unusable pinned key verifies nothing
            return None
        return self._verify(keys, GATE_TAG, signed)


def host_doc(trust: SwarmTrust, signed: Mapping, spec: SwarmSpec) -> dict | None:
    """What a host announced for one of its agents (a PR, a review), if the
    key pinned for that host in the spec signed it."""
    doc = signed.get("doc")
    host = doc.get("host") if isinstance(doc, Mapping) else None
    key = spec.host_keys.get(str(host)) if host else None
    if key is None or str(signed.get("pubkey", "")).lower() != key:
        return None
    try:
        keys = {key: trust.verifier_for(key)}
    except Exception:  # noqa: BLE001 - an unusable pinned key verifies nothing
        return None
    return trust._verify(keys, HOST_TAG, signed)


def addressed(trust: SwarmTrust, signed_command: Mapping, spawn_labels: Mapping) -> dict | None:
    """The agent's side of M4: the command, if an operator signed it and its
    selector matches the labels this agent was spawned with."""
    cmd = trust.command(signed_command)
    if cmd is None or not labels_match(cmd.get("selector") or {}, spawn_labels):
        return None
    return cmd


@dataclass
class SwarmSigner:
    """M13: the client-side signer. Fronts the federation key (a bare KMS
    would sign anything) and signs a controller's order only if it fits the
    operator-signed spec. Every refusal is logged."""

    key: Signer
    pubkey: str
    trust: SwarmTrust
    spec: SwarmSpec
    overrides: Overrides = field(default_factory=Overrides)
    plane_last_seen: int = 0
    spawned: dict[str, str] = field(default_factory=dict)   # agent -> lane
    refused: list[dict] = field(default_factory=list)

    def take_spec(self, signed: Mapping) -> str | None:
        spec = self.trust.spec(signed)
        if spec is None:
            return "signer: spec not signed by a pinned operator"
        refusal = spec_transition_refusal(self.spec, spec)
        if refusal is None:
            self.spec = spec
        return refusal

    def plane_seen(self, now: int) -> None:
        self.plane_last_seen = max(self.plane_last_seen, now)

    def ended(self, agent: str) -> None:
        self.spawned.pop(agent, None)

    def sign_order(self, order: Mapping, *, now: int, main_sha: str = "",
                   gate_result: Mapping | None = None) -> dict | None:
        gate_signed = False
        if order.get("order") == "merge" and gate_result is not None:
            result = self.trust.gate_result(gate_result, self.spec)
            gate_signed = result is not None and result.get("pr") == order.get("pr") \
                and result.get("base_sha") == order.get("base_sha") \
                and result.get("verdict") == "pass"
        refusal = order_refusal(self.spec, self.overrides, order, now=now,
                                plane_last_seen=self.plane_last_seen, spawned=self.spawned,
                                main_sha=main_sha, gate_signed=gate_signed)
        if refusal is not None:
            self.refused.append({"order": str(order.get("order")), "lane": order.get("lane"),
                                 "host": order.get("host"), "agent": order.get("agent"),
                                 "reason": refusal})
            return None
        if order.get("order") == "spawn":
            self.spawned[str(order.get("agent"))] = str(order["lane"])
        return sign(self.key, ORDER_TAG, order, self.pubkey)


def pinned(keys: Iterable[tuple[str, Verifier]]) -> dict[str, Verifier]:
    return {k.lower(): v for k, v in keys}


__all__ = [
    "GATE_TAG",
    "HOST_TAG",
    "ORDER_TAG",
    "SPEC_TAG",
    "SWARM_COMMAND_TAG",
    "SwarmSigner",
    "SwarmTrust",
    "addressed",
    "host_doc",
    "pinned",
    "sign",
    "signed_bytes",
]
