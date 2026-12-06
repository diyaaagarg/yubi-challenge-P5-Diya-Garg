"""Hypothesis property-based tests proving compliance & projector invariants (>= 500 examples)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from portfolio_ms.app.config import load_settings
from portfolio_ms.compliance.engine import ComplianceEngine
from portfolio_ms.compliance.post_trade_audit import BreachLog, PostTradeAuditor
from portfolio_ms.compliance.projection import is_asset_restricted, is_asset_suitable
from portfolio_ms.compliance.repair import FeasibilityProjector
from portfolio_ms.domain.models import (
    ClientAccount,
    MarketSnapshot,
    Order,
    OrderSide,
    ProfilePolicy,
    ProposedOrder,
    RiskProfile,
)
from portfolio_ms.domain.money import to_money, to_qty
from portfolio_ms.domain.orders import ApprovedOrder
from portfolio_ms.market.synthetic import SyntheticMarketGenerator

_SETTINGS = load_settings(Path("config.yaml"))
_PROFILES = tuple(RiskProfile)
_ASSETS = SyntheticMarketGenerator(n_assets=20, horizon_days=10, seed=42).assets()
_ASSET_IDS = tuple(a.id for a in _ASSETS)
_ENGINE = ComplianceEngine()
_AUDITOR = PostTradeAuditor()
_PROJECTOR = FeasibilityProjector()


@st.composite
def random_scenario(
    draw: st.DrawFn,
) -> tuple[ClientAccount, ProfilePolicy, MarketSnapshot, list[ProposedOrder]]:
    profile = draw(st.sampled_from(_PROFILES))
    policy = _SETTINGS.profile_policies[profile]
    restriction_pool = ["FOSSIL_FUEL", "TOBACCO", "WEAPONS"]
    restrictions = frozenset(draw(st.sets(st.sampled_from(restriction_pool), max_size=2)))

    prices = {
        aid: to_money(draw(st.floats(min_value=10.0, max_value=300.0, allow_nan=False)), "p")
        for aid in _ASSET_IDS
    }
    cash = to_money(draw(st.floats(min_value=0.0, max_value=500_000.0)), "cash")
    positions: dict[str, Decimal] = {}
    for aid in _ASSET_IDS:
        if draw(st.booleans()):
            qty = to_qty(draw(st.floats(min_value=0.0, max_value=2000.0)))
            if qty > Decimal("0"):
                positions[aid] = qty

    account = ClientAccount(
        id="HYP_C1",
        profile=profile,
        restrictions=restrictions,
        cash=cash,
        positions=positions,
    )
    snap = MarketSnapshot(
        step=10,
        assets={a.id: a for a in _ASSETS},
        prices=prices,
        tradable=dict.fromkeys(_ASSET_IDS, True),
        adv={a.id: a.adv_notional for a in _ASSETS},
    )

    n_orders = draw(st.integers(min_value=0, max_value=5))
    orders: list[ProposedOrder] = []
    for _ in range(n_orders):
        aid = draw(st.sampled_from(_ASSET_IDS))
        side = draw(st.sampled_from([OrderSide.BUY, OrderSide.SELL]))
        qty = to_qty(draw(st.floats(min_value=0.1, max_value=3000.0)))
        if qty > Decimal("0"):
            orders.append(
                ProposedOrder(
                    client_id="HYP_C1",
                    order=Order(side=side, asset_id=aid, qty=qty),
                    reason="hypothesis_random",
                    proposed_at_step=10,
                )
            )
    return account, policy, snap, orders


def _apply_fills(
    account: ClientAccount,
    approved: tuple[ApprovedOrder, ...],
    prices: dict[str, Decimal],
) -> ClientAccount:
    pos = dict(account.positions)
    cash = account.cash
    for order in approved:
        p = prices[order.proposed.asset_id]
        notional = to_money(order.approved_qty * p)
        aid = order.proposed.asset_id
        if order.proposed.side == OrderSide.BUY:
            pos[aid] = pos.get(aid, Decimal("0")) + order.approved_qty
            cash -= notional
        else:
            pos[aid] = pos.get(aid, Decimal("0")) - order.approved_qty
            cash += notional
    return account.model_copy(update={"cash": cash, "positions": pos})


@pytest.mark.invariants
@settings(max_examples=500, deadline=None)
@given(data=random_scenario())
def test_approved_orders_always_yield_auditor_clean_state_and_determinism(
    data: tuple[ClientAccount, ProfilePolicy, MarketSnapshot, list[ProposedOrder]],
) -> None:
    account, policy, snap, orders = data
    decision1, approved1 = _ENGINE.evaluate_and_approve(account, orders, snap, policy)
    decision2, approved2 = _ENGINE.evaluate_and_approve(account, orders, snap, policy)

    # Property (c): Determinism
    assert decision1 == decision2
    assert len(approved1) == len(approved2)
    for o1, o2 in zip(approved1, approved2, strict=True):
        assert o1.order_id == o2.order_id
        assert o1.approved_qty == o2.approved_qty

    # Property (a): Approved orders applied to account ALWAYS pass PostTradeAuditor
    if decision1.approved:
        post_account = _apply_fills(account, approved1, dict(snap.prices))
        log = BreachLog()
        _AUDITOR.audit_account(post_account, snap, policy, breach_log=log)
        assert log.is_clean(), f"approved orders produced post-trade breach: {log.records}"
    else:
        assert approved1 == ()


@pytest.mark.invariants
@settings(max_examples=500, deadline=None)
@given(
    profile=st.sampled_from(_PROFILES),
    raw_weights=st.lists(
        st.floats(min_value=-2.0, max_value=3.0, allow_nan=False, allow_infinity=False),
        min_size=len(_ASSETS),
        max_size=len(_ASSETS),
    ),
    restrictions=st.sets(st.sampled_from(["FOSSIL_FUEL", "TOBACCO", "WEAPONS"]), max_size=2),
)
def test_feasibility_projector_always_satisfies_every_bound(
    profile: RiskProfile,
    raw_weights: list[float],
    restrictions: set[str],
) -> None:
    policy = _SETTINGS.profile_policies[profile]
    frozen_rest = frozenset(restrictions)
    res = _PROJECTOR.project(
        np.asarray(raw_weights, dtype=np.float64),
        assets=_ASSETS,
        policy=policy,
        restrictions=frozen_rest,
    )
    assert not res.used_fallback
    w = res.weights
    assert np.all(np.isfinite(w))
    assert np.isclose(np.sum(w), 1.0 - policy.min_cash_buffer, atol=1e-7)

    for i, asset in enumerate(_ASSETS):
        assert -1e-9 <= w[i] <= policy.max_single_weight + 1e-7
        if not is_asset_suitable(asset, policy) or is_asset_restricted(asset, frozen_rest):
            assert w[i] <= 1e-9

    for ac, (lo, hi) in policy.asset_class_bounds.items():
        cls_sum = sum(float(w[i]) for i, a in enumerate(_ASSETS) if a.asset_class == ac)
        assert lo - 1e-7 <= cls_sum <= hi + 1e-7
