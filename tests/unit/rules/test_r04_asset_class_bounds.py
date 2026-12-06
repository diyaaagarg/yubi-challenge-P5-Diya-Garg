"""Unit tests for R4 AssetClassBoundsRule (pass, boundary, fail)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from portfolio_ms.compliance.rules.r04_asset_class_bounds import AssetClassBoundsRule
from portfolio_ms.domain.models import OrderSide
from tests.unit.rules._helpers import make_account, make_order, make_policy, make_snapshot


@pytest.mark.unit
def test_r04_asset_class_bounds_pass_boundary_fail() -> None:
    rule = AssetClassBoundsRule()
    snap = make_snapshot()
    policy = make_policy(equity_bounds=(0.10, 0.40), bond_bounds=(0.30, 0.70))
    # NAV = 100_000: 500 BD_GOV (50%), 200 EQ_SAFE (20%), 30_000 cash (30%)
    acct = make_account(
        cash=Decimal("30000.00"),
        positions={"BD_GOV": Decimal("500"), "EQ_SAFE": Decimal("200")},
    )

    # Pass: equity 20% -> 30%
    assert rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "EQ_SAFE", Decimal("100"))], snap, policy
    ).passed

    # Exact upper boundary: equity 20% -> 40%
    assert rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "EQ_SAFE", Decimal("200"))], snap, policy
    ).passed

    # Epsilon over upper boundary: equity 40.001%
    res_hi = rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "EQ_SAFE", Decimal("200.01"))], snap, policy
    )
    assert not res_hi.passed
    assert res_hi.code == "ASSET_CLASS_BOUNDS_BREACH"

    # Epsilon below lower boundary: sell equity down to 9.999% (< 10%)
    res_lo = rule.evaluate(
        acct, [make_order("C1", OrderSide.SELL, "EQ_SAFE", Decimal("100.01"))], snap, policy
    )
    assert not res_lo.passed
    assert res_lo.code == "ASSET_CLASS_BOUNDS_BREACH"
