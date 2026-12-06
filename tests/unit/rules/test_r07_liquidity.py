"""Unit tests for R7 LiquidityRule (pass, exact 5% ADV boundary, epsilon over)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from portfolio_ms.compliance.rules.r07_liquidity import LiquidityRule
from portfolio_ms.domain.models import OrderSide
from tests.unit.rules._helpers import make_account, make_order, make_policy, make_snapshot


@pytest.mark.unit
def test_r07_liquidity_pass_boundary_fail() -> None:
    rule = LiquidityRule()
    snap = make_snapshot()  # EQ_SAFE adv=10_000_000, price=100 -> 5% ADV = 500_000 = 5_000 shares
    policy = make_policy()
    acct = make_account(cash=Decimal("1000000.00"))

    # Pass: 4_000 shares = 4% ADV
    assert rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "EQ_SAFE", Decimal("4000"))], snap, policy
    ).passed

    # Exact boundary: 5_000 shares = 5.0% ADV
    assert rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "EQ_SAFE", Decimal("5000"))], snap, policy
    ).passed

    # Epsilon over boundary: 5_000.01 shares
    res = rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "EQ_SAFE", Decimal("5000.01"))], snap, policy
    )
    assert not res.passed
    assert res.code == "LIQUIDITY_CAP_BREACH"
