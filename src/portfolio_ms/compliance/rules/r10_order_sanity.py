"""R10 OrderSanity: positive qty, known asset, matching client, no duplicate asset orders."""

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


class OrderSanityRule:
    """Validates order structural sanity, universe membership, and per-day uniqueness."""

    def name(self) -> str:
        return "R10_OrderSanity"

    def evaluate(
        self,
        account: ClientAccount,
        proposed_orders: Sequence[ProposedOrder],
        market_snapshot: MarketSnapshot,
        policy: ProfilePolicy,
    ) -> RuleResult:
        _ = policy
        seen_assets: set[str] = set()
        errors: list[str] = []

        for po in proposed_orders:
            if po.client_id != account.id:
                errors.append(f"client mismatch {po.client_id}!={account.id}")
            if not po.qty.is_finite() or po.qty <= Decimal("0"):
                errors.append(f"non-positive qty for {po.asset_id}")
            if (
                po.asset_id not in market_snapshot.assets
                or po.asset_id not in market_snapshot.prices
            ):
                errors.append(f"unknown asset {po.asset_id}")
            if po.asset_id in seen_assets:
                errors.append(f"duplicate order for {po.asset_id}")
            seen_assets.add(po.asset_id)

        if errors:
            return RuleResult(
                rule_name=self.name(),
                passed=False,
                code="ORDER_SANITY_FAILED",
                message=f"order sanity errors: {'; '.join(errors)}",
                severity="REJECT",
            )
        return RuleResult(
            rule_name=self.name(),
            passed=True,
            code="OK",
            message="all proposed orders passed structural sanity checks",
        )
