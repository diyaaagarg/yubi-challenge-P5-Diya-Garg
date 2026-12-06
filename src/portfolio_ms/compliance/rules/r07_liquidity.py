"""R7 Liquidity: enforces order notional <= max_adv_participation (5%) of daily ADV."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from portfolio_ms.compliance.projection import WEIGHT_EPS
from portfolio_ms.domain.models import (
    ClientAccount,
    MarketSnapshot,
    ProfilePolicy,
    ProposedOrder,
    RuleResult,
)


class LiquidityRule:
    """Blocks orders whose dollar notional exceeds the daily ADV participation cap."""

    def name(self) -> str:
        return "R7_Liquidity"

    def evaluate(
        self,
        account: ClientAccount,
        proposed_orders: Sequence[ProposedOrder],
        market_snapshot: MarketSnapshot,
        policy: ProfilePolicy,
    ) -> RuleResult:
        _ = account, policy
        breaches: list[str] = []
        cap_ratio = market_snapshot.max_adv_participation
        for po in proposed_orders:
            price = market_snapshot.prices.get(po.asset_id, Decimal("0.00"))
            adv = market_snapshot.adv.get(po.asset_id, Decimal("0.00"))
            notional = float(po.qty * price)
            if adv <= Decimal("0.00"):
                breaches.append(f"{po.asset_id}(adv=0)")
                continue
            max_notional = cap_ratio * float(adv)
            if notional > max_notional * (1.0 + WEIGHT_EPS):
                breaches.append(f"{po.asset_id}({notional:.2f}>{max_notional:.2f})")

        if breaches:
            return RuleResult(
                rule_name=self.name(),
                passed=False,
                code="LIQUIDITY_CAP_BREACH",
                message=f"order exceeds {cap_ratio:.1%} ADV cap: {', '.join(breaches)}",
                severity="REJECT",
            )
        return RuleResult(
            rule_name=self.name(),
            passed=True,
            code="OK",
            message="all orders within daily ADV liquidity limit",
        )
