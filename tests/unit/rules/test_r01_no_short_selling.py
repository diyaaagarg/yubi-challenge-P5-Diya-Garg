"""Unit tests for R1 NoShortSellingRule (pass, boundary, fail)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from portfolio_ms.compliance.rules.r01_no_short_selling import NoShortSellingRule
from portfolio_ms.domain.models import OrderSide
from tests.unit.rules._helpers import make_account, make_order, make_policy, make_snapshot


@pytest.mark.unit
def test_r01_no_short_selling_pass_boundary_fail() -> None:
    rule = NoShortSellingRule()
    snap = make_snapshot()
    policy = make_policy()
    acct = make_account(positions={"BD_GOV": Decimal("100")})

    # Pass: sell 50 leaves 50
    assert rule.evaluate(
        acct, [make_order("C1", OrderSide.SELL, "BD_GOV", Decimal("50"))], snap, policy
    ).passed

    # Exact boundary: sell all 100 leaves 0
    assert rule.evaluate(
        acct, [make_order("C1", OrderSide.SELL, "BD_GOV", Decimal("100"))], snap, policy
    ).passed

    # Epsilon over boundary: sell 100.000001 leaves negative qty -> FAIL
    res = rule.evaluate(
        acct, [make_order("C1", OrderSide.SELL, "BD_GOV", Decimal("100.000001"))], snap, policy
    )
    assert not res.passed
    assert res.code == "SHORT_POSITION"
