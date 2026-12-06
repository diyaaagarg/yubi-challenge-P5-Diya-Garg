"""Unit tests for R10 OrderSanityRule (known asset, matching client, duplicate asset)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from portfolio_ms.compliance.rules.r10_order_sanity import OrderSanityRule
from portfolio_ms.domain.models import OrderSide
from tests.unit.rules._helpers import make_account, make_order, make_policy, make_snapshot


@pytest.mark.unit
def test_r10_order_sanity_pass_and_failures() -> None:
    rule = OrderSanityRule()
    snap = make_snapshot()
    policy = make_policy()
    acct = make_account(cash=Decimal("50000.00"))

    assert rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "EQ_SAFE", Decimal("10"))], snap, policy
    ).passed

    # Unknown asset
    res_unknown = rule.evaluate(
        acct, [make_order("C1", OrderSide.BUY, "NO_SUCH_ASSET", Decimal("10"))], snap, policy
    )
    assert not res_unknown.passed
    assert res_unknown.code == "ORDER_SANITY_FAILED"

    # Client id mismatch
    res_client = rule.evaluate(
        acct, [make_order("C_OTHER", OrderSide.BUY, "EQ_SAFE", Decimal("10"))], snap, policy
    )
    assert not res_client.passed

    # Duplicate orders for same asset in one day
    res_dup = rule.evaluate(
        acct,
        [
            make_order("C1", OrderSide.BUY, "EQ_SAFE", Decimal("10")),
            make_order("C1", OrderSide.SELL, "EQ_SAFE", Decimal("5")),
        ],
        snap,
        policy,
    )
    assert not res_dup.passed
