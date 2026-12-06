"""R4 AssetClassBounds: post-trade exposure per AssetClass within profile (min, max)."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from portfolio_ms.compliance.projection import WEIGHT_EPS, project_post_trade
from portfolio_ms.domain.models import (
    AssetClass,
    ClientAccount,
    MarketSnapshot,
    ProfilePolicy,
    ProposedOrder,
    RuleResult,
)


class AssetClassBoundsRule:
    """Enforces asset-class allocation bands specified in ProfilePolicy."""

    def name(self) -> str:
        return "R4_AssetClassBounds"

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
                message="zero NAV skips asset-class allocation bounds",
            )

        nav_f = float(proj.post_nav)
        violations: list[str] = []
        for asset_class in AssetClass:
            class_val = proj.post_class_values.get(asset_class, Decimal("0.00"))
            weight = float(class_val) / nav_f
            bounds = policy.asset_class_bounds.get(asset_class)
            if bounds is None:
                if weight > WEIGHT_EPS:
                    violations.append(f"{asset_class.value}={weight:.6f} not permitted")
                continue
            lo, hi = bounds
            if weight < lo - WEIGHT_EPS or weight > hi + WEIGHT_EPS:
                violations.append(f"{asset_class.value}={weight:.6f} not in [{lo:.4f},{hi:.4f}]")

        if violations:
            return RuleResult(
                rule_name=self.name(),
                passed=False,
                code="ASSET_CLASS_BOUNDS_BREACH",
                message=f"asset-class bounds violated: {', '.join(violations)}",
                severity="REJECT",
            )
        return RuleResult(
            rule_name=self.name(),
            passed=True,
            code="OK",
            message="all asset-class exposures within mandate bounds",
        )
