"""Unit tests for R3 MaxSingleAssetWeightRule (pass, boundary, fail)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from portfolio_ms.compliance.rules.r03_max_single_weight import MaxSingleAssetWeightRule
from portfolio_ms.domain.models import OrderSide
from tests.unit.rules._helpers import make_account, make_order, make_policy, make_snapshot


@pytest.mark.unit
def test_r03_max_single_weight_pass_boundary_fail() -> None:
    rule = MaxSingleAssetWeightRule()
    snap = make_snapshot()
    policy = make_policy(max_single_weight=0.25)
    # NAV = 100_000
    acct = make_account(cash=Decimal("100000.00"))

    # Pass: 200 shares * 100 = 20% <= 25%
    assert rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "EQ_SAFE", Decimal("200"))], snap, policy
    ).passed

    # Exact boundary: 250 shares * 100 = 25.0%
    assert rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "EQ_SAFE", Decimal("250"))], snap, policy
    ).passed

    # Epsilon over boundary: 250.01 shares = 25.001% > 25%
    res = rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "EQ_SAFE", Decimal("250.01"))], snap, policy
    )
    assert not res.passed
    assert res.code == "SINGLE_WEIGHT_BREACH"
