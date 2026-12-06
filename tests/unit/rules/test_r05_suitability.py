"""Unit tests for R5 SuitabilityRule (pass, boundary, fail)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from portfolio_ms.compliance.rules.r05_suitability import SuitabilityRule
from portfolio_ms.domain.models import OrderSide
from tests.unit.rules._helpers import make_account, make_order, make_policy, make_snapshot


@pytest.mark.unit
def test_r05_suitability_pass_boundary_fail() -> None:
    rule = SuitabilityRule()
    snap = make_snapshot()
    policy = make_policy(max_risk_rating=3)

    # Exact boundary: EQ_SAFE has risk_rating == 3 == max_risk_rating -> PASS
    acct_clean = make_account(cash=Decimal("50000.00"))
    assert rule.evaluate(
        acct_clean, [make_order("C1", OrderSide.BUY, "EQ_SAFE", Decimal("10"))], snap, policy
    ).passed

    # Over limit: EQ_RISKY has risk_rating == 5 > 3 -> FAIL
    res_buy = rule.evaluate(
        acct_clean, [make_order("C1", OrderSide.BUY, "EQ_RISKY", Decimal("10"))], snap, policy
    )
    assert not res_buy.passed
    assert res_buy.code == "UNSUITABLE_BUY"

    # Full cure SELL of unsuitable holding -> PASS
    acct_holding = make_account(cash=Decimal("50000.00"), positions={"EQ_RISKY": Decimal("20")})
    assert rule.evaluate(
        acct_holding, [make_order("C1", OrderSide.SELL, "EQ_RISKY", Decimal("20"))], snap, policy
    ).passed

    # Leaving unsuitable holding uncured -> FAIL
    res_uncured = rule.evaluate(acct_holding, [], snap, policy)
    assert not res_uncured.passed
    assert res_uncured.code == "UNSUITABLE_HOLDING_UNCURED"
