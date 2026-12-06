"""Exclusive compliance minting authority for ApprovedOrder instances.

SOLID (S - Single Responsibility): This module exists solely to hold the one-time
cryptographic seal claimed from ``portfolio_ms.domain.orders`` and issue
:class:`ApprovedOrder` instances from verified :class:`ComplianceDecision` objects.
"""

from __future__ import annotations

from decimal import Decimal

from portfolio_ms.domain.models import ComplianceDecision, ProposedOrder
from portfolio_ms.domain.orders import ApprovedOrder, claim_compliance_seal_issuer

_ISSUER = claim_compliance_seal_issuer()


def approve_order(
    *,
    order_id: str,
    proposed: ProposedOrder,
    decision: ComplianceDecision,
    approved_qty: Decimal | None = None,
) -> ApprovedOrder:
    """Mint an :class:`ApprovedOrder` using the compliance layer's exclusive seal."""
    return _ISSUER.mint(
        order_id=order_id,
        proposed=proposed,
        decision=decision,
        approved_qty=approved_qty,
    )


__all__ = ["approve_order"]
