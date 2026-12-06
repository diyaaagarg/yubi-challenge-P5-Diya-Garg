"""Unit tests for R6 ClientRestrictionsRule (ticker, sector, ESG flag, cure sell)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from portfolio_ms.compliance.rules.r06_client_restrictions import ClientRestrictionsRule
from portfolio_ms.domain.models import OrderSide
from tests.unit.rules._helpers import make_account, make_order, make_policy, make_snapshot


@pytest.mark.unit
def test_r06_client_restrictions_ticker_sector_esg() -> None:
    rule = ClientRestrictionsRule()
    snap = make_snapshot()
    policy = make_policy(max_risk_rating=5)

    for token in ("EQ_RISKY", "ENERGY", "FOSSIL_FUEL"):
        acct = make_account(cash=Decimal("50000.00"), restrictions=frozenset({token}))
        # Restricted BUY blocked
        res = rule.evaluate(
            acct, [make_order("C1", OrderSide.BUY, "EQ_RISKY", Decimal("10"))], snap, policy
        )
        assert not res.passed
        assert res.code == "RESTRICTED_BUY"

        # Unrestricted BUY passes
        assert rule.evaluate(
            acct, [make_order("C1", OrderSide.BUY, "EQ_SAFE", Decimal("10"))], snap, policy
        ).passed

    # Full cure sell passes; uncured holding fails
    acct_held = make_account(
        cash=Decimal("50000.00"),
        positions={"EQ_RISKY": Decimal("15")},
        restrictions=frozenset({"FOSSIL_FUEL"}),
    )
    assert rule.evaluate(
        acct_held, [make_order("C1", OrderSide.SELL, "EQ_RISKY", Decimal("15"))], snap, policy
    ).passed
    res_uncured = rule.evaluate(acct_held, [], snap, policy)
    assert not res_uncured.passed
    assert res_uncured.code == "RESTRICTED_HOLDING_UNCURED"
