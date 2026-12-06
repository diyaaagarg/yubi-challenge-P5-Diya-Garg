"""Type-level and cryptographic compliance gate for ApprovedOrder construction.

ApprovedOrder is defined in the domain layer so high-level execution Protocols can
depend on it (Dependency Inversion), yet it can ONLY be minted by the compliance
package via a one-time sealed capability bound to process-local HMAC-SHA256 secrets.
"""

from __future__ import annotations

import hashlib
import hmac
import inspect
import secrets
from dataclasses import dataclass, field
from decimal import Decimal

from portfolio_ms.domain.models import ComplianceDecision, ProposedOrder
from portfolio_ms.domain.money import to_qty


class ComplianceBypassError(PermissionError):
    """Raised when code constructs or tampers with ApprovedOrder outside compliance."""


_PROCESS_HMAC_KEY: bytes = secrets.token_bytes(32)
_SEAL_CLAIMED: bool = False


def _compute_seal(
    order_id: str,
    proposed: ProposedOrder,
    decision_id: str,
    approved_qty: Decimal,
) -> bytes:
    payload = "|".join(
        [
            order_id,
            proposed.client_id,
            proposed.asset_id,
            proposed.side.value,
            str(approved_qty),
            decision_id,
        ]
    ).encode("utf-8")
    return hmac.new(_PROCESS_HMAC_KEY, payload, hashlib.sha256).digest()


@dataclass(frozen=True, slots=True)
class ApprovedOrder:
    """Execution-ready order guaranteed to have passed pre-trade compliance.

    Direct instantiation without a valid HMAC seal issued by ``portfolio_ms.compliance``
    raises :class:`ComplianceBypassError`. Modifying fields via ``dataclasses.replace``
    invalidates the seal and also raises :class:`ComplianceBypassError`.
    """

    order_id: str
    proposed: ProposedOrder
    decision_id: str
    approved_qty: Decimal
    _seal: bytes = field(default=b"", repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.order_id.strip():
            raise ValueError("order_id must not be blank")
        if not self.decision_id.strip():
            raise ValueError("decision_id must not be blank")
        normalized_qty = to_qty(self.approved_qty, "approved_qty")
        if normalized_qty <= Decimal("0"):
            raise ValueError("approved_qty must be strictly positive")
        object.__setattr__(self, "approved_qty", normalized_qty)
        self.verify_integrity()

    def verify_integrity(self) -> None:
        """Verify that this ApprovedOrder bears an authentic untampered compliance seal."""
        if not isinstance(self._seal, bytes) or len(self._seal) != 32:
            raise ComplianceBypassError(
                "ApprovedOrder can only be constructed by the compliance layer"
            )
        expected = _compute_seal(
            self.order_id,
            self.proposed,
            self.decision_id,
            self.approved_qty,
        )
        if not hmac.compare_digest(self._seal, expected):
            raise ComplianceBypassError(
                "ApprovedOrder seal verification failed (forged or tampered order)"
            )


class ComplianceSealIssuer:
    """Single-instance capability object held exclusively by ``portfolio_ms.compliance``."""

    def __init__(self, _capability_token: object) -> None:
        if _capability_token is not _CAPABILITY_TOKEN:
            raise ComplianceBypassError("ComplianceSealIssuer cannot be instantiated directly")

    def mint(
        self,
        *,
        order_id: str,
        proposed: ProposedOrder,
        decision: ComplianceDecision,
        approved_qty: Decimal | None = None,
    ) -> ApprovedOrder:
        """Mint an ApprovedOrder from an approved ComplianceDecision."""
        if not decision.approved:
            raise ComplianceBypassError(
                f"cannot mint ApprovedOrder for rejected decision {decision.decision_id}"
            )
        qty = proposed.qty if approved_qty is None else to_qty(approved_qty, "approved_qty")
        seal = _compute_seal(order_id, proposed, decision.decision_id, qty)
        return ApprovedOrder(
            order_id=order_id,
            proposed=proposed,
            decision_id=decision.decision_id,
            approved_qty=qty,
            _seal=seal,
        )


_CAPABILITY_TOKEN = object()


def claim_compliance_seal_issuer() -> ComplianceSealIssuer:
    """Claim the process-wide compliance minting capability exactly once.

    Only modules under ``portfolio_ms.compliance.`` may invoke this function.
    """
    global _SEAL_CLAIMED
    frame = inspect.currentframe()
    caller_name = ""
    if frame is not None and frame.f_back is not None:
        caller_name = str(frame.f_back.f_globals.get("__name__", ""))
    if not caller_name.startswith("portfolio_ms.compliance."):
        raise ComplianceBypassError(
            f"unauthorized module {caller_name!r} attempted to claim compliance seal"
        )
    if _SEAL_CLAIMED:
        raise ComplianceBypassError("compliance seal issuer has already been claimed")
    _SEAL_CLAIMED = True
    return ComplianceSealIssuer(_CAPABILITY_TOKEN)
