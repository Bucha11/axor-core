"""The org root's formats and signatures (plan O1): making and signing the
documents :mod:`axor_core.kernel.org` verifies. ed25519 over the JCS bytes of
a document's body; keys and signatures as hex."""
from __future__ import annotations

from typing import Any, Mapping

from axor_core.federation.signing import Ed25519Signer, Ed25519Verifier, generate_ed25519_keypair
from axor_core.kernel.jcs import canonicalize


def new_key() -> tuple[str, str]:
    """(private hex, public hex)."""
    priv, pub = generate_ed25519_keypair()
    return priv.hex(), pub.hex()


def public_of(private_hex: str) -> str:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519

    sk = ed25519.Ed25519PrivateKey.from_private_bytes(bytes.fromhex(private_hex))
    return sk.public_key().public_bytes(encoding=serialization.Encoding.Raw,
                                        format=serialization.PublicFormat.Raw).hex()


def sign(body: Mapping[str, Any], *private_hex: str) -> dict:
    """A signed document: ``body`` and one signature per key."""
    payload = canonicalize(dict(body))
    return {"body": dict(body),
            "sigs": [{"key": public_of(k), "sig": Ed25519Signer(bytes.fromhex(k)).sign(payload).hex()}
                     for k in private_hex]}


def verify(public_hex: str, payload: bytes, signature_hex: str) -> bool:
    """The ``verify`` the kernel verifier takes."""
    try:
        return Ed25519Verifier(bytes.fromhex(public_hex)).verify(payload, bytes.fromhex(signature_hex))
    except ValueError:
        return False


def genesis_body(org: str, keys: list[str], recovery: list[str], *, created: int,
                 threshold: int = 1, recovery_threshold: int = 1, notice: int = 72 * 3600,
                 crl_max_age: int = 900) -> dict:
    return {"kind": "org_root", "org": org, "version": 1, "parent": None, "keys": keys,
            "threshold": threshold,
            "recovery": {"keys": recovery, "threshold": recovery_threshold, "notice": notice},
            "freshness": {"crl_max_age": crl_max_age}, "created": created}


def cert_body(org: str, serial: str, subject_id: str, pubkey: str, role: str, *,
              issuer_id: str, issuer_serial: str, not_before: int, not_after: int,
              service_kind: str | None = None, scopes: list[str] | None = None,
              constraints: dict[str, str] | None = None,
              root_version: int | None = None) -> dict:
    """A certificate body. One the root signs (``issuer_serial`` "root")
    names the root version that signs it."""
    if issuer_serial == "root" and root_version is None:
        raise ValueError("a root-issued certificate names the root version that signs it")
    body = {"kind": "cert", "org": org, "serial": serial,
            "subject": {"id": subject_id, "pubkey": pubkey}, "role": role,
            "scopes": scopes or [], "constraints": constraints or {},
            "not_before": not_before, "not_after": not_after,
            "issuer": {"id": issuer_id, "serial": issuer_serial,
                       **({"root_version": root_version} if issuer_serial == "root" else {})}}
    if service_kind:
        body["service_kind"] = service_kind
    return body
