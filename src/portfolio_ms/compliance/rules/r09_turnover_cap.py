"""R9 TurnoverCap: rebalance turnover <= max_turnover_per_rebalance, exempting cure trades."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal

from portfolio_ms.compliance.projection import (
    WEIGHT_EPS,
    is_asset_restricted,
    is_asset_suitable,
    project_post_trade,
)
from portfolio_ms.domain.models import (
    AssetClass,
    ClientAccount,
    MarketSnapshot,
    OrderSide,
    ProfilePolicy,
    ProposedOrder,
    RuleResult,
)


def _is_cure_sell(
    po: ProposedOrder,
    account: ClientAccount,
    market: MarketSnapshot,
    policy: ProfilePolicy,
    pre_nav_f: float,
    pre_asset_vals: Mapping[str, Decimal],
    pre_class_vals: Mapping[AssetClass, Decimal],
    cash_deficit: bool,
) -> bool:
    if po.side != OrderSide.SELL:
        return False
    asset = market.assets.get(po.asset_id)
    if asset is None:
        return False
    if not is_asset_suitable(asset, policy) or is_asset_restricted(asset, account.restrictions):
        return True
    if cash_deficit:
        return True
    if pre_nav_f <= 0.0:
        return False
    asset_w = float(pre_asset_vals.get(po.asset_id, Decimal("0.00"))) / pre_nav_f
    if asset_w > policy.max_single_weight + WEIGHT_EPS:
        return True
    bounds = policy.asset_class_bounds.get(asset.asset_class)
    if bounds is None:
        return True
    class_w = float(pre_class_vals.get(asset.asset_class, Decimal("0.00"))) / pre_nav_f
    return class_w > bounds[1] + WEIGHT_EPS


def _eligible_class_weights(
    account: ClientAccount,
    market: MarketSnapshot,
    policy: ProfilePolicy,
    pre_asset_vals: Mapping[str, Decimal],
    pre_nav_f: float,
) -> dict[AssetClass, float]:
    """Compute pre-trade class weights excluding unsuitable or restricted holdings."""
    eligible: dict[AssetClass, float] = dict.fromkeys(AssetClass, 0.0)
    if pre_nav_f <= 0.0:
        return eligible
    for aid, val in pre_asset_vals.items():
        asset = market.assets.get(aid)
        if asset is None:
            continue
        if is_asset_suitable(asset, policy) and not is_asset_restricted(
            asset, account.restrictions
        ):
            eligible[asset.asset_class] += float(val) / pre_nav_f
    return eligible


class TurnoverCapRule:
    """Enforces rebalance turnover cap while permitting compliance-cure trades."""

    def name(self) -> str:
        return "R9_TurnoverCap"

    def evaluate(
        self,
        account: ClientAccount,
        proposed_orders: Sequence[ProposedOrder],
        market_snapshot: MarketSnapshot,
        policy: ProfilePolicy,
    ) -> RuleResult:
        if not proposed_orders:
            return RuleResult(
                rule_name=self.name(),
                passed=True,
                code="OK",
                message="no orders proposed; turnover is 0",
            )

        proj = project_post_trade(account, proposed_orders, market_snapshot)
        if proj.pre_nav <= Decimal("0.00"):
            return RuleResult(
                rule_name=self.name(),
                passed=False,
                code="TURNOVER_ZERO_NAV",
                message="cannot compute turnover cap against zero NAV",
                severity="REJECT",
            )

        pre_nav_f = float(proj.pre_nav)
        eff_cash = float(proj.pre_cash - market_snapshot.pending_withdrawal)
        eff_nav = float(proj.pre_nav - market_snapshot.pending_withdrawal)
        cash_deficit = eff_nav <= 0.0 or (eff_cash / eff_nav) < policy.min_cash_buffer - WEIGHT_EPS

        eligible_cw = _eligible_class_weights(
            account, market_snapshot, policy, proj.pre_asset_values, pre_nav_f
        )
        remaining_class_deficit: dict[AssetClass, float] = {
            ac: max(0.0, (lo - eligible_cw.get(ac, 0.0)) * pre_nav_f)
            for ac, (lo, _) in policy.asset_class_bounds.items()
        }

        non_cure_notional = 0.0
        for po in proposed_orders:
            price = market_snapshot.prices.get(po.asset_id, Decimal("0.00"))
            notional = float(po.qty * price)
            if po.side == OrderSide.SELL:
                if not _is_cure_sell(
                    po,
                    account,
                    market_snapshot,
                    policy,
                    pre_nav_f,
                    proj.pre_asset_values,
                    proj.pre_class_values,
                    cash_deficit,
                ):
                    non_cure_notional += notional
            else:
                asset = market_snapshot.assets.get(po.asset_id)
                if asset is not None and asset.asset_class in remaining_class_deficit:
                    exempt = min(notional, remaining_class_deficit[asset.asset_class])
                    remaining_class_deficit[asset.asset_class] -= exempt
                    non_cure_notional += notional - exempt
                else:
                    non_cure_notional += notional

        turnover = non_cure_notional / pre_nav_f
        if turnover > policy.max_turnover_per_rebalance + WEIGHT_EPS:
            return RuleResult(
                rule_name=self.name(),
                passed=False,
                code="TURNOVER_CAP_BREACH",
                message=(
                    f"non-cure turnover {turnover:.6f} exceeds cap "
                    f"{policy.max_turnover_per_rebalance:.6f}"
                ),
                severity="REJECT",
            )
        return RuleResult(
            rule_name=self.name(),
            passed=True,
            code="OK",
            message=f"non-cure turnover {turnover:.4f} within cap",
        )
