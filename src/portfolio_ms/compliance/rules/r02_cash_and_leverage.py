"""R2 NoLeverageAndCashFloor: enforces cash buffer floor and <= 100% gross exposure."""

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


class NoLeverageAndCashFloorRule:
    """Enforces post-trade cash >= min_cash_buffer * NAV and gross exposure <= 100% NAV."""

    def name(self) -> str:
        return "R2_NoLeverageAndCashFloor"

    def evaluate(
        self,
        account: ClientAccount,
        proposed_orders: Sequence[ProposedOrder],
        market_snapshot: MarketSnapshot,
        policy: ProfilePolicy,
    ) -> RuleResult:
        proj = project_post_trade(account, proposed_orders, market_snapshot)
        if proj.post_cash < Decimal("0.00"):
            return RuleResult(
                rule_name=self.name(),
                passed=False,
                code="NEGATIVE_CASH_LEVERAGE",
                message=f"post-trade cash {proj.post_cash} is negative",
                severity="REJECT",
            )
        if proj.post_nav <= Decimal("0.00"):
            if proj.post_gross_exposure > Decimal("0.00"):
                return RuleResult(
                    rule_name=self.name(),
                    passed=False,
                    code="GROSS_EXPOSURE_BREACH",
                    message="positive gross exposure with non-positive NAV",
                    severity="REJECT",
                )
            return RuleResult(
                rule_name=self.name(),
                passed=True,
                code="OK",
                message="empty zero-NAV account has no leverage",
            )

        nav_f = float(proj.post_nav)
        cash_ratio = float(proj.post_cash) / nav_f
        gross_ratio = float(proj.post_gross_exposure) / nav_f

        if gross_ratio > 1.0 + WEIGHT_EPS:
            return RuleResult(
                rule_name=self.name(),
                passed=False,
                code="GROSS_EXPOSURE_BREACH",
                message=f"gross exposure {gross_ratio:.6f} exceeds 100% NAV",
                severity="REJECT",
            )
        if cash_ratio < policy.min_cash_buffer - WEIGHT_EPS:
            return RuleResult(
                rule_name=self.name(),
                passed=False,
                code="CASH_BUFFER_BREACH",
                message=(
                    f"post-trade cash ratio {cash_ratio:.6f} below "
                    f"min_cash_buffer {policy.min_cash_buffer:.6f}"
                ),
                severity="REJECT",
            )
        return RuleResult(
            rule_name=self.name(),
            passed=True,
            code="OK",
            message=f"cash ratio {cash_ratio:.4f}, gross exposure {gross_ratio:.4f} compliant",
        )
