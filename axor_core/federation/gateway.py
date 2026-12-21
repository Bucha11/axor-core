"""Federation gateway — decide the provenance of an incoming federated value.

receive() returns the CausalRoot to register locally for a value arriving from a
peer, applying the L1/L2 ladder:

  • no receipt                       → L1: re-mint untrusted (cross_process_in)
  • receipt fails verification       → DENY (FederationError) — a forged or tampered
                                        receipt is an attack, not a downgrade
  • valid receipt, but peer's kernel
    is incompatible or its domain is
    not in our federated set         → L1: degrade to untrusted re-mint
  • valid receipt, compatible kernel,
    federated domain                 → L2: RESTORE the attested provenance
"""

from __future__ import annotations

import time
from enum import Enum

from axor_core.taint.causal_root import CausalRoot
from axor_core.federation.receipt import (
    FederationPeer,
    FederationReceipt,
    restore_root,
    verify_receipt,
)


class FederationError(Exception):
    """A federated value must be rejected (forged/tampered receipt, unknown peer)."""


class FederationLevel(str, Enum):
    L1 = "l1"   # untrusted re-mint
    L2 = "l2"   # provenance restored


CLOCK_GRACE_S = 30.0


class FederationGateway:
    """Local federation policy: which peers are trusted, which kernel versions are
    compatible, and which domains are federated. Each session/tenant owns one."""

    def __init__(
        self,
        peers: dict[str, FederationPeer] | None = None,
        compatible_kernels: frozenset[str] | set[str] | None = None,
        federated_domains: frozenset[str] | set[str] | None = None,
        started_at: float | None = None,
    ) -> None:
        self._peers = dict(peers or {})
        self._compatible_kernels = frozenset(compatible_kernels or ())
        self._federated_domains = frozenset(federated_domains or ())
        # Consumed receipts this session: (peer_id, nonce) -> expires_at. A signed
        # receipt is a one-shot attestation; re-presenting the same one (replay) is
        # rejected. Keyed by PEER as well as nonce so one trusted peer cannot burn
        # another peer's nonce (a targeted DoS), and pruned by expiry on each
        # receive so the set stays bounded by the live-receipt window, not session
        # length.
        self._seen_nonces: dict[tuple[str, str], float] = {}
        # The cache lives in memory only, so a receipt minted before this
        # gateway started may have been consumed by its predecessor: refused
        # (plan F0; decidable, nothing to persist). The grace is for the
        # peers' clocks; a replay inside it right across a restart is the
        # remaining window.
        self._started_at = time.time() if started_at is None else started_at

    def receive(
        self,
        value: object,
        receipt: FederationReceipt | None,
        claimed_peer_id: str | None = None,
    ) -> tuple[CausalRoot, FederationLevel]:
        """Return (causal_root, level) for an incoming federated value.

        Raises FederationError when the value must be rejected outright (a receipt
        that fails authentication — never silently downgraded, since a forged
        receipt is an active attack to launder provenance)."""
        # L1 default: no receipt → the peer is unauthenticated for this value.
        if receipt is None:
            return CausalRoot.cross_process_in(), FederationLevel.L1

        peer_id = claimed_peer_id or receipt.peer_id
        peer = self._peers.get(peer_id)
        if peer is None:
            raise FederationError(f"receipt from unknown peer {peer_id!r}")

        if not verify_receipt(value, receipt, peer):
            raise FederationError(
                f"forged, stale, or value-mismatched receipt from peer {peer_id!r}"
            )

        # Authentic, unexpired receipt — but a one-shot. Reject a replay of one we
        # have already consumed (a captured receipt re-presented to re-launder a
        # value's provenance). verify_receipt has already guaranteed a non-empty
        # nonce and a bounded expiry, so the cache key and prune horizon are sound.
        if receipt.issued_at < self._started_at - CLOCK_GRACE_S:
            raise FederationError(
                f"receipt from peer {peer_id!r} minted before this gateway started "
                "(its nonce may have been consumed before a restart)"
            )
        now_ts = time.time()
        self._prune_nonces(now_ts)
        key = (peer_id, receipt.nonce)
        if key in self._seen_nonces:
            raise FederationError(
                f"replayed receipt (nonce already consumed) from peer {peer_id!r}"
            )
        self._seen_nonces[key] = receipt.expires_at

        # Authentic receipt. L2 requires BOTH a compatible kernel AND a federated
        # domain; otherwise we trust the peer's identity but not its labels → L1.
        kernel_ok = receipt.kernel_version in self._compatible_kernels
        domain_ok = receipt.domain in self._federated_domains
        if kernel_ok and domain_ok:
            return restore_root(receipt), FederationLevel.L2
        return CausalRoot.cross_process_in(), FederationLevel.L1

    def _prune_nonces(self, now_ts: float) -> None:
        """Forget consumed nonces past their receipt's expiry. An expired receipt
        is already rejected by verify_receipt, so its nonce can never be replayed
        and need not be retained — keeping the cache bounded by the live window."""
        expired = [k for k, exp in self._seen_nonces.items() if exp <= now_ts]
        for k in expired:
            del self._seen_nonces[k]
