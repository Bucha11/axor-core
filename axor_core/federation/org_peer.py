"""Swarms of one organization (plan F8): the peer's certificate chain, checked
against our org root, chooses how far its word goes.

- **intra** — the peer's swarm certificate chains to the same ``operator`` as
  ours (one operator's swarms are one federation), or an ``org_admin`` signed
  an ``intra_promotion`` naming both operators. Labels are data: they arrive
  as carried.
- **org peer** — another operator in our org. L2 with governance attested,
  verified against the org root, so no trust ceremony is needed; labels are
  claims, discounted on arrival.
- anything that does not check out (another org, revoked, expired, a key
  other than the one the peer signs with) — no org standing: the spec's
  ``peers`` and the card decide, as for any other swarm.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from axor_core.kernel import org as ko

INTRA = "intra"
ORG_PEER = "org_peer"


@dataclass(frozen=True)
class OrgContext:
    """What our machine holds of the org: its root, our own swarm's
    namespace (``operator/<id>``), the CRL, and the promotions it was given
    (each a signed ``intra_promotion`` with its chain)."""
    root: ko.RootState
    namespace: str
    verify: ko.Verify
    crl: Mapping | None = None
    promotions: Sequence[tuple[Mapping, Sequence[Mapping]]] = field(default_factory=tuple)


def swarm_operator(org: OrgContext, chain: Sequence[Mapping], peer_key: str,
                   now: int) -> str | ko.Refusal:
    """The namespace (``operator/<id>``) of the operator whose swarm has the
    certificate chain ``chain`` and the federation key ``peer_key``."""
    try:
        got = ko.cert_valid(org.root, chain, now, org.crl, org.verify)
    except (TypeError, KeyError, ValueError, AttributeError) as e:
        return ko.Refusal(f"malformed chain: {type(e).__name__}")
    if isinstance(got, ko.Refusal):
        return got
    if got.role != "service:swarm":
        return ko.Refusal(f"a {got.role} certificate is not a swarm's")
    if chain[-1]["body"]["subject"].get("pubkey") != peer_key:
        return ko.Refusal("the certificate is for another key than the peer's")
    return got.namespace


def standing(org: OrgContext, chain: Sequence[Mapping], peer_key: str,
             now: int) -> str | ko.Refusal:
    """The org standing of the swarm whose certificate chain is ``chain`` and
    whose federation key is ``peer_key``."""
    namespace = swarm_operator(org, chain, peer_key, now)
    if isinstance(namespace, ko.Refusal):
        return namespace
    if namespace == org.namespace:
        return INTRA
    if any(_promotes(org, p, c, {org.namespace, namespace}, now)
           for p, c in org.promotions):
        return INTRA
    return ORG_PEER


def _promotes(org: OrgContext, statement: Mapping, chain: Sequence[Mapping],
              pair: set[str], now: int) -> bool:
    try:
        auth = ko.chain_valid(org.root, chain, statement, now, org.crl, org.verify)
        body = statement["body"]
    except (TypeError, KeyError, ValueError, AttributeError):
        return False
    return (isinstance(auth, ko.Authority) and auth.role == "org_admin"
            and body.get("kind") == "intra_promotion"
            and isinstance(body.get("operators"), list)
            and all(isinstance(o, str) for o in body["operators"])
            and set(body["operators"]) == pair)
