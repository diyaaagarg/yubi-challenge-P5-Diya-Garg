"""Tests enforcing that ApprovedOrder can ONLY be minted inside portfolio_ms.compliance."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

import pytest

from portfolio_ms.compliance.authority import approve_order
from portfolio_ms.domain.models import (
    ComplianceDecision,
    Order,
    OrderSide,
    ProposedOrder,
    RuleResult,
)
from portfolio_ms.domain.orders import (
    ApprovedOrder,
    ComplianceBypassError,
    ComplianceSealIssuer,
    claim_compliance_seal_issuer,
)


def _sample_proposed() -> ProposedOrder:
    return ProposedOrder(
        client_id="CLIENT_001",
        order=Order(side=OrderSide.BUY, asset_id="EQ_01", qty=Decimal("25")),
        reason="target rebalance",
        proposed_at_step=3,
    )


def _approved_decision() -> ComplianceDecision:
    return ComplianceDecision(
        approved=True,
        rule_results=(
            RuleResult(
                rule_name="suitability",
                passed=True,
                code="OK",
                message="asset suitable for client",
            ),
        ),
        decision_id="DEC_001",
    )


@pytest.mark.unit
def test_direct_approved_order_construction_raises() -> None:
    proposed = _sample_proposed()
    with pytest.raises(ComplianceBypassError):
        ApprovedOrder(
            order_id="ORD_1",
            proposed=proposed,
            decision_id="DEC_001",
            approved_qty=Decimal("25"),
        )

    with pytest.raises(ComplianceBypassError):
        ApprovedOrder(
            order_id="ORD_2",
            proposed=proposed,
            decision_id="DEC_001",
            approved_qty=Decimal("25"),
            _seal=b"forged" * 5 + b"xx",
        )


@pytest.mark.unit
def test_seal_claim_and_issuer_construction_outside_compliance_raise() -> None:
    with pytest.raises(ComplianceBypassError):
        claim_compliance_seal_issuer()

    with pytest.raises(ComplianceBypassError):
        ComplianceSealIssuer(object())


@pytest.mark.unit
def test_compliance_layer_can_mint_and_tampering_is_detected() -> None:
    proposed = _sample_proposed()
    decision = _approved_decision()
    approved = approve_order(
        order_id="ORD_VALID_1",
        proposed=proposed,
        decision=decision,
    )
    approved.verify_integrity()
    assert approved.approved_qty == Decimal("25.000000")

    # Tampering via dataclasses.replace must invalidate the HMAC seal immediately
    with pytest.raises(ComplianceBypassError):
        replace(approved, approved_qty=Decimal("999999"))

    # Forged instance via object.__new__ fails verify_integrity()
    forged = object.__new__(ApprovedOrder)
    object.__setattr__(forged, "order_id", "ORD_FORGED")
    object.__setattr__(forged, "proposed", proposed)
    object.__setattr__(forged, "decision_id", "DEC_001")
    object.__setattr__(forged, "approved_qty", Decimal("25.000000"))
    object.__setattr__(forged, "_seal", b"\x00" * 32)
    with pytest.raises(ComplianceBypassError):
        forged.verify_integrity()


@pytest.mark.unit
def test_rejected_decision_cannot_mint_approved_order() -> None:
    proposed = _sample_proposed()
    rejected = ComplianceDecision(
        approved=False,
        rule_results=(
            RuleResult(
                rule_name="restricted",
                passed=False,
                code="RESTRICTED_ASSET",
                message="client restricts this asset",
                severity="REJECT",
            ),
        ),
        decision_id="DEC_REJECT",
    )
    with pytest.raises(ComplianceBypassError):
        approve_order(
            order_id="ORD_REJECT",
            proposed=proposed,
            decision=rejected,
        )
