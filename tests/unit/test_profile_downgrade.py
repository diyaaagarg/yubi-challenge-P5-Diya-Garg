"""Unit test proving aggressive->conservative downgrade cures same-day with zero breaches."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from portfolio_ms.app.config import load_settings
from portfolio_ms.compliance.cure import (
    apply_life_events,
    generate_orders_for_target_weights,
    needs_compliance_cure,
)
from portfolio_ms.compliance.engine import ComplianceEngine
from portfolio_ms.compliance.post_trade_audit import BreachLog, PostTradeAuditor
from portfolio_ms.compliance.repair import FeasibilityProjector
from portfolio_ms.domain.models import (
    ClientAccount,
    LifeEvent,
    MarketSnapshot,
    Order,
    OrderSide,
    ProposedOrder,
    RiskProfile,
)
from portfolio_ms.domain.money import to_money
from portfolio_ms.market.synthetic import SyntheticMarketGenerator


def _apply_approved_to_account(
    account: ClientAccount,
    orders: tuple[object, ...],
    prices: dict[str, Decimal],
) -> ClientAccount:
    from portfolio_ms.domain.orders import ApprovedOrder

    positions = dict(account.positions)
    cash = account.cash
    for item in orders:
        assert isinstance(item, ApprovedOrder)
        item.verify_integrity()
        p = prices[item.proposed.asset_id]
        notional = to_money(item.approved_qty * p)
        if item.proposed.side == OrderSide.BUY:
            positions[item.proposed.asset_id] = (
                positions.get(item.proposed.asset_id, Decimal("0")) + item.approved_qty
            )
            cash -= notional
        else:
            positions[item.proposed.asset_id] = (
                positions.get(item.proposed.asset_id, Decimal("0")) - item.approved_qty
            )
            cash += notional
    return account.model_copy(update={"cash": cash, "positions": positions})


@pytest.mark.unit
def test_aggressive_downgraded_to_conservative_cures_same_day() -> None:
    settings = load_settings(Path("config.yaml"))
    market = SyntheticMarketGenerator(n_assets=20, horizon_days=20, seed=31)
    assets = market.assets()
    prices = dict(market.prices_at(5))
    snap = MarketSnapshot(
        step=5,
        assets={a.id: a for a in assets},
        prices=prices,
        tradable=market.tradable_at(5),
        adv=market.adv_at(5),
    )

    # Start as AGGRESSIVE holding high-risk equities (risk_rating 5) + some bonds
    high_risk_eq = [a for a in assets if a.risk_rating >= 4]
    low_risk_bond = next(a for a in assets if a.risk_rating <= 2)
    initial_positions = {high_risk_eq[0].id: Decimal("2500"), high_risk_eq[1].id: Decimal("2000")}
    initial_positions[low_risk_bond.id] = Decimal("1000")

    account = ClientAccount(
        id="CLIENT_DOWNGRADE",
        profile=RiskProfile.AGGRESSIVE,
        cash=Decimal("450000.00"),
        positions=initial_positions,
        life_events=(
            LifeEvent(
                day_index=5,
                new_profile=RiskProfile.CONSERVATIVE,
                add_restrictions=frozenset({low_risk_bond.id}),
                reason="retirement downgrade + issuer restriction",
            ),
        ),
    )

    # Apply day-5 life event
    updated = apply_life_events(account, step=5)
    assert updated.profile == RiskProfile.CONSERVATIVE
    conservative_policy = settings.profile_policies[RiskProfile.CONSERVATIVE]
    assert needs_compliance_cure(updated, snap, conservative_policy)

    # Project onto conservative compliant manifold
    current_w = np.zeros(len(assets), dtype=np.float64)
    nav = float(updated.cash) + sum(
        float(updated.positions.get(a.id, Decimal("0")) * prices[a.id]) for a in assets
    )
    for i, a in enumerate(assets):
        current_w[i] = float(updated.positions.get(a.id, Decimal("0")) * prices[a.id]) / nav

    proj = FeasibilityProjector().project(
        current_w,
        assets=assets,
        policy=conservative_policy,
        restrictions=updated.restrictions,
        tradable=snap.tradable,
        current_weights=current_w,
    )
    assert not proj.used_fallback

    proposed = generate_orders_for_target_weights(
        updated,
        proj.weights,
        assets,
        snap,
        policy=conservative_policy,
        reason="downgrade_cure",
    )
    # Unsuitable & newly restricted holdings must ONLY have SELL orders
    unsuitable_ids = {high_risk_eq[0].id, high_risk_eq[1].id, low_risk_bond.id}
    for po in proposed:
        if po.asset_id in unsuitable_ids:
            assert po.side == OrderSide.SELL

    engine = ComplianceEngine()
    decision, approved = engine.evaluate_and_approve(updated, proposed, snap, conservative_policy)
    assert decision.approved, f"cure rejected: {[r for r in decision.rule_results if not r.passed]}"
    assert len(approved) == len(proposed)

    post_account = _apply_approved_to_account(updated, approved, prices)
    breach_log = BreachLog()
    PostTradeAuditor().audit_account(post_account, snap, conservative_policy, breach_log=breach_log)
    assert breach_log.is_clean(), f"unexpected post-trade breaches: {breach_log.records}"

    # Future BUY attempts on unsuitable or restricted assets are blocked forever after
    buy_unsuitable = ProposedOrder(
        client_id=post_account.id,
        order=Order(side=OrderSide.BUY, asset_id=high_risk_eq[0].id, qty=Decimal("10")),
        reason="malicious buy after downgrade",
        proposed_at_step=6,
    )
    buy_decision, buy_approved = engine.evaluate_and_approve(
        post_account, [buy_unsuitable], snap, conservative_policy
    )
    assert not buy_decision.approved
    assert buy_approved == ()
