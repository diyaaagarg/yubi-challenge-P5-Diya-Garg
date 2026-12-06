"""R3 MaxSingleAssetWeight: post-trade weight <= profile.max_single_weight."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from portfolio_ms.compliance.projection import WEIGHT_EPS, project_post_trade
from portfolio_ms.domain.models import (
    ClientAccount,
    MarketSnapshot,
    ProfilePolicy,
    ProposedOrder,
    RuleResult,
)


class MaxSingleAssetWeightRule:
    """Enforces single-name concentration ceiling per ProfilePolicy."""

    def name(self) -> str:
        return "R3_MaxSingleAssetWeight"

    def evaluate(
        self,
        account: ClientAccount,
        proposed_orders: Sequence[ProposedOrder],
        market_snapshot: MarketSnapshot,
        policy: ProfilePolicy,
    ) -> RuleResult:
        proj = project_post_trade(account, proposed_orders, market_snapshot)
        if proj.post_nav <= Decimal("0.00"):
            return RuleResult(
                rule_name=self.name(),
                passed=True,
                code="OK",
                message="zero NAV has no single-asset concentration",
            )

        nav_f = float(proj.post_nav)
        breaches: list[str] = []
        for aid, val in sorted(proj.post_asset_values.items()):
            if val <= Decimal("0.00"):
                continue
            weight = float(val) / nav_f
            if weight > policy.max_single_weight + WEIGHT_EPS:
                breaches.append(f"{aid}={weight:.6f}>{policy.max_single_weight:.6f}")

        if breaches:
            return RuleResult(
                rule_name=self.name(),
                passed=False,
                code="SINGLE_WEIGHT_BREACH",
                message=f"single-asset cap exceeded: {', '.join(breaches)}",
                severity="REJECT",
            )
        return RuleResult(
            rule_name=self.name(),
            passed=True,
            code="OK",
            message="all single-asset weights within policy limit",
        )
