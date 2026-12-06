"""Invariant tests proving no public path can bypass ComplianceEngine / ApprovedOrder."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from decimal import Decimal

import pytest

from portfolio_ms.compliance.engine import ComplianceEngine
from portfolio_ms.domain.models import (
    Fill,
    Order,
    OrderSide,
)
from portfolio_ms.domain.orders import (
    ApprovedOrder,
    ComplianceBypassError,
    ComplianceSealIssuer,
    claim_compliance_seal_issuer,
)
from portfolio_ms.domain.protocols import OrderExecutor
from tests.unit.rules._helpers import make_account, make_order, make_policy, make_snapshot


class _StrictExecutor:
    """Minimal OrderExecutor verifying runtime ApprovedOrder integrity."""

    def execute(
        self,
        orders: Sequence[ApprovedOrder],
        prices: Mapping[str, Decimal],
        adv: Mapping[str, Decimal],
        step: int,
    ) -> tuple[Fill, ...]:
        _ = prices, adv, step
        for order in orders:
            if not isinstance(order, ApprovedOrder):
                raise ComplianceBypassError("executor rejects unapproved order types")
            order.verify_integrity()
        return ()


@pytest.mark.invariants
def test_no_bypass_paths_can_create_or_execute_unapproved_orders() -> None:
    snap = make_snapshot()
    policy = make_policy(max_risk_rating=3)
    acct = make_account(cash=Decimal("50000.00"))
    unsuitable = make_order("C1", OrderSide.BUY, "EQ_RISKY", Decimal("10"))
    executor: OrderExecutor = _StrictExecutor()

    # 1. Direct ApprovedOrder instantiation fails
    with pytest.raises(ComplianceBypassError):
        ApprovedOrder(
            order_id="BYPASS_1",
            proposed=unsuitable,
            decision_id="DEC_FAKE",
            approved_qty=Decimal("10"),
        )

    # 2. Forged HMAC bytes fail
    with pytest.raises(ComplianceBypassError):
        ApprovedOrder(
            order_id="BYPASS_2",
            proposed=unsuitable,
            decision_id="DEC_FAKE",
            approved_qty=Decimal("10"),
            _seal=b"\x01" * 32,
        )

    # 3. Claiming seal outside compliance raises
    with pytest.raises(ComplianceBypassError):
        claim_compliance_seal_issuer()

    with pytest.raises(ComplianceBypassError):
        ComplianceSealIssuer(object())

    # 4. Passing raw ProposedOrder or Order to executor raises
    with pytest.raises(ComplianceBypassError):
        executor.execute(
            [unsuitable],  # type: ignore[list-item]
            snap.prices,
            snap.adv,
            snap.step,
        )
    with pytest.raises(ComplianceBypassError):
        executor.execute(
            [Order(side=OrderSide.BUY, asset_id="EQ_SAFE", qty=Decimal("5"))],  # type: ignore[list-item]
            snap.prices,
            snap.adv,
            snap.step,
        )

    # 5. Rejected ComplianceEngine proposal yields empty approved tuple
    engine = ComplianceEngine()
    decision, approved = engine.evaluate_and_approve(acct, [unsuitable], snap, policy)
    assert not decision.approved
    assert approved == ()

    # 6. Tampering with a legitimately approved order via dataclasses.replace raises
    good_order = make_order("C1", OrderSide.BUY, "BD_GOV", Decimal("100"))
    good_dec, good_app = engine.evaluate_and_approve(acct, [good_order], snap, policy)
    assert good_dec.approved
    assert len(good_app) == 1
    with pytest.raises(ComplianceBypassError):
        replace(good_app[0], approved_qty=Decimal("99999"))
