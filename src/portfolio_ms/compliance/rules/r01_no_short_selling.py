"""R1 NoShortSelling: post-trade quantity must be >= 0 for every asset."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from portfolio_ms.compliance.projection import project_post_trade
from portfolio_ms.domain.models import (
    ClientAccount,
    MarketSnapshot,
    ProfilePolicy,
    ProposedOrder,
    RuleResult,
)


class NoShortSellingRule:
    """Enforces that no asset ends with a negative share quantity post-trade."""

    def name(self) -> str:
        return "R1_NoShortSelling"

    def evaluate(
        self,
        account: ClientAccount,
        proposed_orders: Sequence[ProposedOrder],
        market_snapshot: MarketSnapshot,
        policy: ProfilePolicy,
    ) -> RuleResult:
        _ = policy
        proj = project_post_trade(account, proposed_orders, market_snapshot)
        shorts = [
            f"{aid}={qty}" for aid, qty in sorted(proj.post_positions.items()) if qty < Decimal("0")
        ]
        if shorts:
            return RuleResult(
                rule_name=self.name(),
                passed=False,
                code="SHORT_POSITION",
                message=f"negative post-trade holdings prohibited: {', '.join(shorts)}",
                severity="REJECT",
            )
        return RuleResult(
            rule_name=self.name(),
            passed=True,
            code="OK",
            message="all post-trade quantities are non-negative",
        )
