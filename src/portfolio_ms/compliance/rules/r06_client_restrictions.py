"""R6 ClientRestrictions: blocks BUY of restricted ticker, sector, or ESG flag."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from portfolio_ms.compliance.projection import is_asset_restricted, project_post_trade
from portfolio_ms.domain.models import (
    ClientAccount,
    MarketSnapshot,
    OrderSide,
    ProfilePolicy,
    ProposedOrder,
    RuleResult,
)


class ClientRestrictionsRule:
    """Blocks purchases of client-restricted assets and requires curing tradable holdings."""

    def name(self) -> str:
        return "R6_ClientRestrictions"

    def evaluate(
        self,
        account: ClientAccount,
        proposed_orders: Sequence[ProposedOrder],
        market_snapshot: MarketSnapshot,
        policy: ProfilePolicy,
    ) -> RuleResult:
        _ = policy
        restricted_buys: list[str] = []
        for po in proposed_orders:
            if po.side != OrderSide.BUY:
                continue
            asset = market_snapshot.assets.get(po.asset_id)
            if asset is not None and is_asset_restricted(asset, account.restrictions):
                restricted_buys.append(po.asset_id)

        if restricted_buys:
            return RuleResult(
                rule_name=self.name(),
                passed=False,
                code="RESTRICTED_BUY",
                message=f"restricted BUY orders blocked: {', '.join(sorted(restricted_buys))}",
                severity="REJECT",
            )

        proj = project_post_trade(account, proposed_orders, market_snapshot)
        sell_by_asset = {po.asset_id: po.qty for po in proposed_orders if po.side == OrderSide.SELL}
        uncured: list[str] = []
        for aid, qty in sorted(proj.post_positions.items()):
            if qty <= Decimal("0"):
                continue
            asset = market_snapshot.assets.get(aid)
            if asset is None or not is_asset_restricted(asset, account.restrictions):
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
                code="RESTRICTED_HOLDING_UNCURED",
                message=f"restricted holdings not liquidated: {', '.join(uncured)}",
                severity="REJECT",
            )

        return RuleResult(
            rule_name=self.name(),
            passed=True,
            code="OK",
            message="no client restriction violations",
        )
