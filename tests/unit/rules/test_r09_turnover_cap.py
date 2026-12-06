"""Unit tests for R9 TurnoverCapRule (pass, boundary, fail, compliance-cure exemption)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from portfolio_ms.compliance.rules.r09_turnover_cap import TurnoverCapRule
from portfolio_ms.domain.models import OrderSide
from tests.unit.rules._helpers import make_account, make_order, make_policy, make_snapshot


@pytest.mark.unit
def test_r09_turnover_cap_and_cure_sell_exemption() -> None:
    rule = TurnoverCapRule()
    snap = make_snapshot()
    policy = make_policy(max_risk_rating=3, max_turnover=0.20)
    # NAV = 100_000
    acct = make_account(cash=Decimal("50000.00"), positions={"BD_GOV": Decimal("500")})

    # Pass: 100 shares = 10% turnover <= 20%
    assert rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "EQ_SAFE", Decimal("100"))], snap, policy
    ).passed

    # Exact boundary: 200 shares = 20% turnover
    assert rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "EQ_SAFE", Decimal("200"))], snap, policy
    ).passed

    # Epsilon over boundary: 200.01 shares = 20.001% > 20%
    res = rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "EQ_SAFE", Decimal("200.01"))], snap, policy
    )
    assert not res.passed
    assert res.code == "TURNOVER_CAP_BREACH"

    # Compliance-cure SELL of unsuitable EQ_RISKY (>20% of NAV) is EXEMPT from turnover cap
    acct_unsuitable = make_account(
        cash=Decimal("40000.00"),
        positions={"EQ_RISKY": Decimal("600")},
    )
    assert rule.evaluate(
        acct_unsuitable,
        [make_order("C1", OrderSide.SELL, "EQ_RISKY", Decimal("600"))],
        snap,
        policy,
    ).passed
