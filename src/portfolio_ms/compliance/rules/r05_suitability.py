"""R5 Suitability: blocks BUY of unsuitable assets and requires curing tradable holdings."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from portfolio_ms.compliance.projection import is_asset_suitable, project_post_trade
from portfolio_ms.domain.models import (
    ClientAccount,
    MarketSnapshot,
    OrderSide,
    ProfilePolicy,
    ProposedOrder,
    RuleResult,
)


class SuitabilityRule:
    """Blocks purchases of assets exceeding max_risk_rating and enforces cure liquidation."""

    def name(self) -> str:
        return "R5_Suitability"

    def evaluate(
        self,
        account: ClientAccount,
        proposed_orders: Sequence[ProposedOrder],
        market_snapshot: MarketSnapshot,
        policy: ProfilePolicy,
    ) -> RuleResult:
        unsuitable_buys: list[str] = []
        for po in proposed_orders:
            if po.side != OrderSide.BUY:
                continue
            asset = market_snapshot.assets.get(po.asset_id)
            if asset is None:
                continue
            if not is_asset_suitable(asset, policy):
                unsuitable_buys.append(
                    f"{po.asset_id}(risk={asset.risk_rating}>{policy.max_risk_rating})"
                )

        if unsuitable_buys:
            return RuleResult(
                rule_name=self.name(),
                passed=False,
                code="UNSUITABLE_BUY",
                message=f"unsuitable BUY orders blocked: {', '.join(unsuitable_buys)}",
                severity="REJECT",
            )

        proj = project_post_trade(account, proposed_orders, market_snapshot)
        sell_by_asset = {po.asset_id: po.qty for po in proposed_orders if po.side == OrderSide.SELL}
        uncured: list[str] = []
        for aid, qty in sorted(proj.post_positions.items()):
            if qty <= Decimal("0"):
                continue
            asset = market_snapshot.assets.get(aid)
            if asset is None or is_asset_suitable(asset, policy):
                continue
            if not market_snapshot.tradable.get(aid, True):
                continue
            price = market_snapshot.prices.get(aid, Decimal("0"))
            adv = market_snapshot.adv.get(aid, Decimal("0"))
            max_adv_qty = (
                float(adv) * market_snapshot.max_adv_participation / float(price)
                if price > Decimal("0") and adv > Decimal("0")
                else 0.0
            )
            sold = float(sell_by_asset.get(aid, Decimal("0")))
            if sold + 1.0 < max_adv_qty:
                uncured.append(aid)
        if uncured:
            return RuleResult(
                rule_name=self.name(),
                passed=False,
                code="UNSUITABLE_HOLDING_UNCURED",
                message=f"unsuitable holdings not liquidated: {', '.join(uncured)}",
                severity="REJECT",
            )

        return RuleResult(
            rule_name=self.name(),
            passed=True,
            code="OK",
            message="all holdings and orders satisfy risk suitability",
        )
