"""R8 Tradability: blocks orders on halted or missing-price assets."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from portfolio_ms.domain.models import (
    ClientAccount,
    MarketSnapshot,
    ProfilePolicy,
    ProposedOrder,
    RuleResult,
)


class TradabilityRule:
    """Blocks BUY or SELL orders for assets marked halted or without valid positive price."""

    def name(self) -> str:
        return "R8_Tradability"

    def evaluate(
        self,
        account: ClientAccount,
        proposed_orders: Sequence[ProposedOrder],
        market_snapshot: MarketSnapshot,
        policy: ProfilePolicy,
    ) -> RuleResult:
        _ = account, policy
        halted: list[str] = []
        for po in proposed_orders:
            is_tradable = market_snapshot.tradable.get(po.asset_id, False)
            price = market_snapshot.prices.get(po.asset_id, Decimal("0.00"))
            if not is_tradable or price <= Decimal("0.00"):
                halted.append(po.asset_id)

        if halted:
            return RuleResult(
                rule_name=self.name(),
                passed=False,
                code="ASSET_NOT_TRADABLE",
                message=f"halted/non-tradable assets blocked: {', '.join(sorted(halted))}",
                severity="REJECT",
            )
        return RuleResult(
            rule_name=self.name(),
            passed=True,
            code="OK",
            message="all ordered assets are tradable with positive prices",
        )
