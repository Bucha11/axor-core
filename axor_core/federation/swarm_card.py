"""A swarm's federation identity and card (plan F1).

One swarm is one federation peer: its ``peer_id`` is the swarm's name, its key
the swarm's own ed25519 federation key. The **card** is what it shows another
swarm: a JCS document signed by that key, carrying

- the peer id and public key, the kernel version;
- a governance attestation whose ``config_hash`` is the digest of the swarm's
  signed spec (M1), valid for a window;
- the message classes it offers, its entry lanes (which take outside tasks,
  each with an input schema), its endpoint, and the card's own validity.

Nothing in a card is a grant. The receiving swarm's own spec (``peers``,
:func:`axor_core.kernel.swarm.parse_spec`) decides the level and which key it
trusts: a card is checked against the key declared there, never the key the
card names for itself. A card that does not verify, or is out of date, gets the
channel no standing (L0) and says why.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from axor_core.federation import ladder as ld
from axor_core.federation import org as fo
from axor_core.federation.signing import Ed25519Signer, Ed25519Verifier
from axor_core.kernel.jcs import canonicalize

_LEVEL = {"L0": ld.L0, "L1": ld.L1, "L2": ld.L2}
CARD_TTL = 86_400


def card(swarm: str, private_hex: str, *, kernel_version: str, spec_digest: str,
         now: int, classes: tuple[str, ...] = ("default",),
         entry_points: Mapping[str, Mapping] | None = None, endpoint: str = "",
         ttl: int = CARD_TTL) -> dict:
    """The swarm's signed card, valid ``ttl`` seconds from ``now``."""
    att = ld.GovernanceAttestation(peer_id=swarm, kernel_version=kernel_version,
                                   config_hash=spec_digest, signature=b"",
                                   issued_at=now, expires_at=now + ttl)
    signature = Ed25519Signer(bytes.fromhex(private_hex)).sign(att.payload())
    body = {"kind": "card", "peer_id": swarm, "public_key": fo.public_of(private_hex),
            "kernel_version": kernel_version,
            "attestation": {"config_hash": spec_digest, "issued_at": now,
                            "expires_at": now + ttl, "signature": signature.hex()},
            "classes": sorted(set(classes)), "entry_points": dict(entry_points or {}),
            "endpoint": endpoint, "issued_at": now, "expires_at": now + ttl}
    return fo.sign(body, private_hex)


def declaration(peer_id: str, peer: Mapping) -> ld.PeerDeclaration:
    """The ladder's declaration for a peer the spec lists."""
    level = _LEVEL[str(peer.get("level", "L0"))]
    key = str(peer.get("public_key", ""))
    return ld.PeerDeclaration(
        peer_id=peer_id, level=level,
        verifier=Ed25519Verifier(bytes.fromhex(key)) if key else None,
        discount_classes=frozenset(peer.get("discount_classes") or ()),
        governance_attested=bool(peer.get("governance_attested")))


def card_refused(signed: Any, peer_id: str, key: str, now: float) -> str | None:
    """Why the card does not hold for ``peer_id`` under the declared key."""
    try:
        body, sigs = signed["body"], signed["sigs"]
        payload = canonicalize(body)
    except (TypeError, KeyError, ValueError):
        return "card_malformed"
    if not isinstance(body, Mapping) or not isinstance(sigs, list):
        return "card_malformed"
    if body.get("kind") != "card" or body.get("peer_id") != peer_id:
        return "card_not_this_peer"
    if not any(isinstance(s, Mapping) and s.get("key") == key
               and fo.verify(key, payload, str(s.get("sig", ""))) for s in sigs):
        return "card_not_signed_by_declared_key"
    issued, expires = body.get("issued_at"), body.get("expires_at")
    if not all(isinstance(t, int) and not isinstance(t, bool) for t in (issued, expires)):
        return "card_malformed"
    if not issued <= now < expires:
        return "card_expired"
    return None


def channel(signed_card: Any, peer_id: str, peers: Mapping[str, Mapping],
            *, now: float, transport: str = "native") -> ld.ChannelGrant:
    """The channel to ``peer_id`` as our spec's ``peers`` declares it, on the
    card the peer presented. Undeclared: L0. A card that does not hold under
    the declared key: L0, with evidence. Otherwise the declared level, and
    attested standing only on a valid attestation of the peer's spec."""
    peer = peers.get(peer_id)
    if peer is None:
        return ld.establish_channel(None)
    why = card_refused(signed_card, peer_id, str(peer.get("public_key", "")), now)
    if why is not None:
        return ld.ChannelGrant(peer_id, ld.L0, False, None, (why, "card_failed_l0"))
    body = signed_card["body"]
    a = body.get("attestation")
    a = a if isinstance(a, Mapping) else {}
    try:
        attestation = ld.GovernanceAttestation(
            peer_id=peer_id, kernel_version=str(body.get("kernel_version", "")),
            config_hash=str(a.get("config_hash", "")),
            signature=bytes.fromhex(str(a.get("signature", ""))),
            issued_at=int(a.get("issued_at", 0)), expires_at=int(a.get("expires_at", 0)))
    except (TypeError, ValueError):
        attestation = None
    return ld.establish_channel(declaration(peer_id, peer), transport=transport,
                                attestation=attestation, now=now)
