"""Signatures of the org (spec v2 Ch.7 §2; plan O1, O3).

The only key pinned at install is the org root's public key. Everything else
chains to it and may therefore arrive over any channel — the plane included:

* a **federation certificate** ``{pubkey, kind, operator, machines, role,
  not_after}`` signed by the root; ``role: org_admin`` certifies an admin key,
  which a node accepts only for the closed narrowing command set;
* a **revocation list** ``{revoked: [pubkey…], issued}`` signed by the root;
* an **org command** — a payload signed by one or more certified admins.

Signed bytes are JCS (RFC 8785) of the document under a domain tag, so a
certificate cannot be replayed as a command. What a valid document then
*means* is decided in :mod:`axor_core.kernel.org`.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from axor_core.federation.signing import Verifier
from axor_core.kernel.jcs import canonicalize
from axor_core.kernel.org import certificate_refusal

CERT_TAG = b"axor-org-cert\n"
REVOCATION_TAG = b"axor-org-revocations\n"
COMMAND_TAG = b"axor-org-command\n"


def signed_bytes(tag: bytes, document: Mapping) -> bytes:
    return tag + canonicalize(dict(document))


def _sig(value: object) -> bytes | None:
    if not isinstance(value, str):
        return None
    try:
        return bytes.fromhex(value)
    except ValueError:
        return None


@dataclass
class OrgTrust:
    """What one node believes of its org: the pinned root, the freshest
    revocation list it verified, and the admin keys certified by the root."""

    root: Verifier
    verifier_for: Callable[[str], Verifier]
    revoked: frozenset[str] = frozenset()
    revocations_issued: float | None = None

    def take_revocations(self, signed: Mapping) -> bool:
        """A root-signed revocation list, if newer than the one held."""
        doc, sig = signed.get("list"), _sig(signed.get("sig"))
        if not isinstance(doc, Mapping) or sig is None \
                or not self.root.verify(signed_bytes(REVOCATION_TAG, doc), sig):
            return False
        issued = doc.get("issued")
        if not isinstance(issued, int) or isinstance(issued, bool) or (
                self.revocations_issued is not None and issued <= self.revocations_issued):
            return False
        self.revoked = frozenset(str(k).lower() for k in doc.get("revoked") or ())
        self.revocations_issued = float(issued)
        return True

    def certificate(self, signed: Mapping, now: float) -> tuple[dict | None, str | None]:
        """(the certificate, None) when the root signed it and it holds now;
        (None, why) otherwise."""
        cert, sig = signed.get("cert"), _sig(signed.get("sig"))
        if not isinstance(cert, Mapping) or sig is None \
                or not self.root.verify(signed_bytes(CERT_TAG, cert), sig):
            return None, "certificate: not signed by the org root"
        refusal = certificate_refusal(cert, now, revoked=self.revoked,
                                      revocations_issued=self.revocations_issued)
        return (dict(cert), None) if refusal is None else (None, refusal)

    def admin_signers(self, payload: Mapping, signatures: Iterable[Mapping],
                      admin_certs: Iterable[Mapping], now: float) -> set[str]:
        """The certified org admins (by operator) whose signature covers
        exactly ``payload``. A signature by a key without a valid ``org_admin``
        certificate counts for nothing."""
        admins: dict[str, str] = {}
        for signed in admin_certs:
            cert, _ = self.certificate(signed, now)
            if cert is not None and cert.get("role") == "org_admin":
                admins[str(cert.get("pubkey", "")).lower()] = str(cert.get("operator", ""))
        message = signed_bytes(COMMAND_TAG, payload)
        out: set[str] = set()
        for s in signatures:
            key = str(s.get("pubkey", "")).lower()
            sig = _sig(s.get("sig"))
            if key in admins and sig is not None:
                try:
                    ok = self.verifier_for(key).verify(message, sig)
                except Exception:  # noqa: BLE001 - a key that cannot verify signs nothing
                    ok = False
                if ok:
                    out.add(admins[key] or key)
        return out


__all__ = ["CERT_TAG", "REVOCATION_TAG", "COMMAND_TAG", "signed_bytes", "OrgTrust"]
