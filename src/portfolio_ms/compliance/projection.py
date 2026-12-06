"""Pure pre-trade and post-trade state projection helpers shared across compliance rules.

Avoids duplicating position, cash, NAV, and asset-class exposure arithmetic across R1-R10.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal

from portfolio_ms.domain.models import (
    Asset,
    AssetClass,
    ClientAccount,
    MarketSnapshot,
    OrderSide,
    ProfilePolicy,
    ProposedOrder,
)
from portfolio_ms.domain.money import MONEY_QUANT, to_money

WEIGHT_EPS: float = 1e-9


@dataclass(frozen=True, slots=True)
class PostTradeProjection:
    """Immutable snapshot of pre-trade and projected post-trade portfolio valuation."""

    pre_cash: Decimal
    post_cash: Decimal
    pre_positions: dict[str, Decimal]
    post_positions: dict[str, Decimal]
    pre_nav: Decimal
    post_nav: Decimal
    post_gross_exposure: Decimal
    pre_asset_values: dict[str, Decimal]
    post_asset_values: dict[str, Decimal]
    pre_class_values: dict[AssetClass, Decimal]
    post_class_values: dict[AssetClass, Decimal]


def is_asset_restricted(asset: Asset, restrictions: frozenset[str]) -> bool:
    """Return True if asset matches any client restriction by id, sector, or ESG flag."""
    return (
        asset.id in restrictions
        or asset.sector in restrictions
        or bool(asset.esg_flags & restrictions)
    )


def is_asset_suitable(asset: Asset, policy: ProfilePolicy) -> bool:
    """Return True if asset risk rating is within the client's profile cap."""
    return asset.risk_rating <= policy.max_risk_rating


def _value_positions(
    positions: dict[str, Decimal],
    assets: Mapping[str, Asset],
    prices: Mapping[str, Decimal],
) -> tuple[dict[str, Decimal], dict[AssetClass, Decimal], Decimal]:
    asset_vals: dict[str, Decimal] = {}
    class_vals: dict[AssetClass, Decimal] = dict.fromkeys(AssetClass, Decimal("0.00"))
    gross = Decimal("0.00")
    zero = Decimal("0")
    zero_money = Decimal("0.00")
    for aid, qty in positions.items():
        if qty == zero:
            continue
        price = prices.get(aid, zero_money)
        val = (qty * price).quantize(MONEY_QUANT, rounding=ROUND_HALF_EVEN)
        asset_vals[aid] = val
        gross += abs(val)
        asset = assets.get(aid)
        if asset is not None:
            class_vals[asset.asset_class] += val
    return asset_vals, class_vals, gross


def project_post_trade(
    account: ClientAccount,
    proposed_orders: Sequence[ProposedOrder],
    market: MarketSnapshot,
) -> PostTradeProjection:
    """Compute exact Decimal pre-trade and post-trade account valuation without side effects."""
    pre_positions = account.positions
    pre_vals, pre_classes, pre_gross = _value_positions(pre_positions, market.assets, market.prices)
    pre_nav = account.cash + sum(pre_vals.values(), Decimal("0.00"))

    if not proposed_orders and market.pending_withdrawal == Decimal("0.00"):
        return PostTradeProjection(
            pre_cash=account.cash,
            post_cash=account.cash,
            pre_positions=dict(pre_positions),
            post_positions=dict(pre_positions),
            pre_nav=pre_nav,
            post_nav=pre_nav,
            post_gross_exposure=pre_gross,
            pre_asset_values=pre_vals,
            post_asset_values=pre_vals,
            pre_class_values=pre_classes,
            post_class_values=pre_classes,
        )

    post_positions = dict(pre_positions)
    post_cash = account.cash
    for po in proposed_orders:
        price = market.prices.get(po.asset_id, Decimal("0.00"))
        notional = to_money(po.qty * price, f"notional[{po.asset_id}]")
        fee = to_money(notional * market.estimated_fee_rate, f"fee[{po.asset_id}]")
        if po.side == OrderSide.BUY:
            post_positions[po.asset_id] = post_positions.get(po.asset_id, Decimal("0")) + po.qty
            post_cash -= notional + fee
        else:
            post_positions[po.asset_id] = post_positions.get(po.asset_id, Decimal("0")) - po.qty
            post_cash += notional - fee

    post_vals, post_classes, post_gross = _value_positions(
        post_positions, market.assets, market.prices
    )
    net_post_cash = post_cash - market.pending_withdrawal
    post_nav = net_post_cash + sum(post_vals.values(), Decimal("0.00"))

    return PostTradeProjection(
        pre_cash=account.cash,
        post_cash=net_post_cash,
        pre_positions=dict(pre_positions),
        post_positions=post_positions,
        pre_nav=pre_nav,
        post_nav=post_nav,
        post_gross_exposure=post_gross,
        pre_asset_values=pre_vals,
        post_asset_values=post_vals,
        pre_class_values=pre_classes,
        post_class_values=post_classes,
    )
