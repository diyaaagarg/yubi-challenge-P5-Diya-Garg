"""Unit tests for R2 NoLeverageAndCashFloorRule (pass, boundary, fail)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from portfolio_ms.compliance.rules.r02_cash_and_leverage import NoLeverageAndCashFloorRule
from portfolio_ms.domain.models import OrderSide
from tests.unit.rules._helpers import make_account, make_order, make_policy, make_snapshot


@pytest.mark.unit
def test_r02_cash_floor_and_leverage_pass_boundary_fail() -> None:
    rule = NoLeverageAndCashFloorRule()
    snap = make_snapshot()
    policy = make_policy(min_cash_buffer=0.10)
    # NAV = 100_000 (cash 20_000 + 800 shares BD_GOV @ 100)
    acct = make_account(cash=Decimal("20000.00"), positions={"BD_GOV": Decimal("800")})

    # Pass: buy 50 shares -> cash = 15_000 (15% >= 10%)
    assert rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "BD_GOV", Decimal("50"))], snap, policy
    ).passed

    # Exact boundary: buy 100 shares -> cash = 10_000 (10.0% == 10.0%)
    assert rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "BD_GOV", Decimal("100"))], snap, policy
    ).passed

    # Epsilon over boundary: buy 100.01 shares -> cash = 9_999.00 (9.999% < 10%)
    res_buf = rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "BD_GOV", Decimal("100.01"))], snap, policy
    )
    assert not res_buf.passed
    assert res_buf.code == "CASH_BUFFER_BREACH"

    # Negative cash (leverage)
    res_lev = rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "BD_GOV", Decimal("250"))], snap, policy
    )
    assert not res_lev.passed
    assert res_lev.code == "NEGATIVE_CASH_LEVERAGE"
