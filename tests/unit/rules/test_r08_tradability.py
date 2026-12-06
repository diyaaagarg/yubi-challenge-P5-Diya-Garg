"""Unit tests for R8 TradabilityRule (halted and zero-price assets)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from portfolio_ms.compliance.rules.r08_tradability import TradabilityRule
from portfolio_ms.domain.models import OrderSide
from tests.unit.rules._helpers import (
    make_account,
    make_assets,
    make_order,
    make_policy,
    make_snapshot,
)


@pytest.mark.unit
def test_r08_tradability_pass_and_halted_fail() -> None:
    rule = TradabilityRule()
    assets = make_assets()
    tradable = dict.fromkeys(assets, True)
    tradable["EQ_SAFE"] = False
    snap = make_snapshot(assets, tradable=tradable)
    policy = make_policy()
    acct = make_account(cash=Decimal("50000.00"), positions={"EQ_SAFE": Decimal("10")})

    # Tradable asset passes
    assert rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "BD_GOV", Decimal("10"))], snap, policy
    ).passed

    # Halted BUY fails
    res_buy = rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "EQ_SAFE", Decimal("5"))], snap, policy
    )
    assert not res_buy.passed
    assert res_buy.code == "ASSET_NOT_TRADABLE"

    # Halted SELL also fails
    res_sell = rule.evaluate(
        acct, [make_order("C1", OrderSide.SELL, "EQ_SAFE", Decimal("5"))], snap, policy
    )
    assert not res_sell.passed
    assert res_sell.code == "ASSET_NOT_TRADABLE"
