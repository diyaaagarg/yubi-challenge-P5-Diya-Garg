"""Life-event transitions, passive-drift detection, and compliance-cure order planning."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import ROUND_FLOOR, Decimal

import numpy as np
from numpy.typing import NDArray

from portfolio_ms.compliance.projection import (
    WEIGHT_EPS,
    PostTradeProjection,
    is_asset_restricted,
    is_asset_suitable,
    project_post_trade,
)
from portfolio_ms.domain.models import (
    Asset,
    AssetClass,
    ClientAccount,
    MarketSnapshot,
    Order,
    OrderSide,
    ProfilePolicy,
    ProposedOrder,
)
from portfolio_ms.domain.money import to_money, to_qty


def apply_life_events(account: ClientAccount, step: int) -> ClientAccount:
    """Apply any scheduled LifeEvent transitions occurring at ``step``."""
    matching = [ev for ev in account.life_events if ev.day_index == step]
    if not matching:
        return account
    profile = account.profile
    restrictions = set(account.restrictions)
    for ev in matching:
        if ev.new_profile is not None:
            profile = ev.new_profile
        restrictions.update(ev.add_restrictions)
        restrictions.difference_update(ev.remove_restrictions)
    return account.model_copy(
        update={
            "profile": profile,
            "restrictions": frozenset(restrictions),
        }
    )


def needs_compliance_cure(
    account: ClientAccount,
    market: MarketSnapshot,
    policy: ProfilePolicy,
) -> bool:
    """Return True if current holdings breach suitability, restrictions, or weight/cash caps."""
    proj = project_post_trade(account, (), market)
    for aid, qty in account.positions.items():
        if qty <= Decimal("0"):
            continue
        asset = market.assets.get(aid)
        if asset is None:
            continue
        if market.tradable.get(aid, True) and (
            not is_asset_suitable(asset, policy) or is_asset_restricted(asset, account.restrictions)
        ):
            return True

    if proj.pre_nav <= Decimal("0.00"):
        return False
    nav_f = float(proj.pre_nav)
    if float(proj.pre_cash) / nav_f < policy.min_cash_buffer - WEIGHT_EPS:
        return True
    for val in proj.pre_asset_values.values():
        if float(val) / nav_f > policy.max_single_weight + WEIGHT_EPS:
            return True
    for ac in AssetClass:
        w = float(proj.pre_class_values.get(ac, Decimal("0.00"))) / nav_f
        bounds = policy.asset_class_bounds.get(ac)
        if bounds is None:
            if w > WEIGHT_EPS:
                return True
        elif w < bounds[0] - WEIGHT_EPS or w > bounds[1] + WEIGHT_EPS:
            return True
    return False


def _floor_to_lot(qty: Decimal, lot_size: Decimal) -> Decimal:
    if lot_size <= Decimal("0"):
        return qty
    lots = (qty / lot_size).to_integral_value(rounding=ROUND_FLOOR)
    return to_qty(lots * lot_size)


def generate_orders_for_target_weights(
    account: ClientAccount,
    target_weights: NDArray[np.float64],
    assets: Sequence[Asset],
    market: MarketSnapshot,
    *,
    policy: ProfilePolicy | None = None,
    reason: str = "rebalance",
    min_notional: Decimal = Decimal("1.00"),
    lot_size: Decimal = Decimal("0"),
) -> tuple[ProposedOrder, ...]:
    """Translate target weights into SELL-first ProposedOrders respecting cash and turnover."""
    proj = project_post_trade(account, (), market)
    nav = proj.pre_nav
    if nav <= Decimal("0.00"):
        return ()

    nav_f = float(nav)
    effective_weights = _respect_turnover_budget(account, target_weights, assets, proj, policy)
    sells: list[ProposedOrder] = []
    buys: list[ProposedOrder] = []
    expected_sell_proceeds = Decimal("0.00")

    for i, asset in enumerate(assets):
        aid = asset.id
        if not market.tradable.get(aid, False):
            continue
        price = market.prices.get(aid, Decimal("0.00"))
        if price <= Decimal("0.00"):
            continue

        held_qty = account.positions.get(aid, Decimal("0"))
        target_w = float(effective_weights[i])
        max_adv_notional = (
            float(market.adv.get(aid, Decimal("0.00"))) * market.max_adv_participation
        )

        # Exact full liquidation when target weight is 0 (suitability/restriction cure)
        if target_w <= 1e-9:
            if held_qty > Decimal("0"):
                sell_qty = _cap_by_adv(held_qty, price, max_adv_notional)
                if sell_qty > Decimal("0"):
                    proceeds = to_money(sell_qty * price)
                    fee = to_money(proceeds * market.estimated_fee_rate)
                    expected_sell_proceeds += proceeds - fee
                    sells.append(
                        ProposedOrder(
                            client_id=account.id,
                            order=Order(side=OrderSide.SELL, asset_id=aid, qty=sell_qty),
                            reason=reason,
                            proposed_at_step=market.step,
                        )
                    )
            continue

        target_qty = to_qty((target_w * nav_f) / float(price))
        delta_qty = target_qty - held_qty
        if abs(delta_qty * price) < min_notional:
            continue
        if delta_qty < Decimal("0"):
            raw_sell = min(held_qty, _cap_by_adv(-delta_qty, price, max_adv_notional))
            sell_qty = _floor_to_lot(raw_sell, lot_size)
            if sell_qty > Decimal("0") and sell_qty * price >= min_notional:
                proceeds = to_money(sell_qty * price)
                fee = to_money(proceeds * market.estimated_fee_rate)
                expected_sell_proceeds += proceeds - fee
                sells.append(
                    ProposedOrder(
                        client_id=account.id,
                        order=Order(side=OrderSide.SELL, asset_id=aid, qty=sell_qty),
                        reason=reason,
                        proposed_at_step=market.step,
                    )
                )
        elif delta_qty > Decimal("0"):
            raw_buy = _cap_by_adv(delta_qty, price, max_adv_notional)
            buy_qty = _floor_to_lot(raw_buy, lot_size)
            if buy_qty > Decimal("0") and buy_qty * price >= min_notional:
                buys.append(
                    ProposedOrder(
                        client_id=account.id,
                        order=Order(side=OrderSide.BUY, asset_id=aid, qty=buy_qty),
                        reason=reason,
                        proposed_at_step=market.step,
                    )
                )

    # Trim buy quantities proportionally (never rounding BUY up) if cash buffer requires it
    if buys:
        cash_buffer = (
            Decimal(str(policy.min_cash_buffer)) * nav if policy is not None else Decimal("0")
        )
        # Keep a small 25bp cash margin when rounding whole lots so execution slippage
        # under vol spikes never dips cash below min_cash_buffer.
        extra_margin = (
            to_money(Decimal("0.0035") * nav)
            if (policy is not None and lot_size > Decimal("0"))
            else Decimal("0.00")
        )
        min_cash_keep = to_money(cash_buffer) + extra_margin
        available_cash = max(Decimal("0.00"), account.cash + expected_sell_proceeds - min_cash_keep)
        total_buy_outlay = sum(
            to_money(b.qty * market.prices[b.asset_id]) * (Decimal("1") + market.estimated_fee_rate)
            for b in buys
        )
        if total_buy_outlay > available_cash and total_buy_outlay > Decimal("0"):
            scale = float(available_cash / total_buy_outlay) * 0.998
            scaled_buys: list[ProposedOrder] = []
            for b in buys:
                raw_scaled = to_qty(float(b.qty) * max(0.0, scale))
                new_qty = _floor_to_lot(raw_scaled, lot_size)
                if new_qty > Decimal("0") and new_qty * market.prices[b.asset_id] >= min_notional:
                    scaled_buys.append(
                        ProposedOrder(
                            client_id=b.client_id,
                            order=Order(side=OrderSide.BUY, asset_id=b.asset_id, qty=new_qty),
                            reason=b.reason,
                            proposed_at_step=b.proposed_at_step,
                        )
                    )
            buys = scaled_buys

    if lot_size > Decimal("0") and policy is not None:
        sells, buys = _repair_post_lot_class_floors(
            account=account,
            sells=sells,
            buys=buys,
            assets=assets,
            market=market,
            policy=policy,
            lot_size=lot_size,
            reason=reason,
        )

    return tuple(sells + buys)


def _repair_post_lot_class_floors(
    *,
    account: ClientAccount,
    sells: list[ProposedOrder],
    buys: list[ProposedOrder],
    assets: Sequence[Asset],
    market: MarketSnapshot,
    policy: ProfilePolicy,
    lot_size: Decimal,
    reason: str,
) -> tuple[list[ProposedOrder], list[ProposedOrder]]:
    """Top up whole-lot quantities by +lot_size when floor rounding drops a class below R4 min."""
    order_map: dict[str, tuple[OrderSide, Decimal]] = {}
    for po in sells + buys:
        order_map[po.asset_id] = (po.side, po.qty)

    # Simulate post-trade positions and cash
    pos = dict(account.positions)
    cash = account.cash
    for aid, (side, qty) in order_map.items():
        price = market.prices[aid]
        notional = to_money(qty * price)
        fee = to_money(notional * market.estimated_fee_rate)
        if side == OrderSide.BUY:
            pos[aid] = pos.get(aid, Decimal("0")) + qty
            cash -= notional + fee
        else:
            pos[aid] = pos.get(aid, Decimal("0")) - qty
            cash += notional - fee

    nav = cash + sum(
        (to_money(q * market.prices.get(aid, Decimal("0"))) for aid, q in pos.items()),
        Decimal("0.00"),
    )
    if nav <= Decimal("0.00"):
        return sells, buys
    # Use max(pre_nav, post_nav) as conservative denominator: since actual fees >= 0,
    # actual post_nav <= pre_nav, so cls_val / denom >= lo guarantees cls_val / actual_nav >= lo.
    denom_nav_f = max(float(nav), float(project_post_trade(account, (), market).pre_nav))
    min_cash = Decimal(str(policy.min_cash_buffer)) * nav

    for ac, (lo, hi) in policy.asset_class_bounds.items():
        if lo <= 0.0:
            continue
        target_lo = min(lo + 0.0005, 0.5 * (lo + hi))
        cls_assets = [
            a
            for a in assets
            if a.asset_class == ac
            and market.tradable.get(a.id, False)
            and market.prices.get(a.id, Decimal("0")) > Decimal("0")
            and is_asset_suitable(a, policy)
            and not is_asset_restricted(a, account.restrictions)
        ]
        if not cls_assets:
            continue
        for _ in range(50):
            cls_val = sum(
                float(pos.get(a.id, Decimal("0")) * market.prices[a.id])
                for a in assets
                if a.asset_class == ac
            )
            if cls_val / denom_nav_f >= target_lo:
                break
            added = False
            # Prefer adding to assets with lowest current weight so R3 single cap is respected
            cls_assets_sorted = sorted(
                cls_assets,
                key=lambda a: float(pos.get(a.id, Decimal("0")) * market.prices[a.id]),
            )
            for asset in cls_assets_sorted:
                aid = asset.id
                price = market.prices[aid]
                lot_cost = to_money(lot_size * price)
                lot_fee = to_money(lot_cost * market.estimated_fee_rate)
                new_asset_val = float((pos.get(aid, Decimal("0")) + lot_size) * price)
                if new_asset_val / denom_nav_f > policy.max_single_weight - 1e-4:
                    continue
                if (cls_val + float(lot_cost)) / denom_nav_f > hi - 1e-4:
                    continue
                if cash - (lot_cost + lot_fee) < min_cash:
                    # Try freeing cash by trimming 1 lot from a slack BUY in another class
                    if not _trim_slack_buy_for_cash(
                        order_map=order_map,
                        pos=pos,
                        assets=assets,
                        market=market,
                        policy=policy,
                        exclude_class=ac,
                        needed_cash=(lot_cost + lot_fee) - (cash - min_cash),
                        lot_size=lot_size,
                        denom_nav_f=denom_nav_f,
                    ):
                        continue
                    cash = _recompute_cash(account, order_map, market)
                    if cash - (lot_cost + lot_fee) < min_cash:
                        continue
                prev = order_map.get(aid)
                if prev is not None and prev[0] == OrderSide.SELL:
                    if prev[1] > lot_size:
                        order_map[aid] = (OrderSide.SELL, prev[1] - lot_size)
                    elif prev[1] == lot_size:
                        order_map.pop(aid)
                    else:
                        continue
                else:
                    new_buy_qty = (prev[1] if prev is not None else Decimal("0")) + lot_size
                    max_adv_qty = _cap_by_adv(
                        new_buy_qty,
                        price,
                        float(market.adv.get(aid, Decimal("0"))) * market.max_adv_participation,
                    )
                    if new_buy_qty > max_adv_qty:
                        continue
                    order_map[aid] = (OrderSide.BUY, new_buy_qty)
                pos[aid] = pos.get(aid, Decimal("0")) + lot_size
                cash -= lot_cost + lot_fee
                added = True
                break
            if not added:
                break

    new_sells: list[ProposedOrder] = []
    new_buys: list[ProposedOrder] = []
    for asset in assets:
        entry = order_map.get(asset.id)
        if entry is None:
            continue
        side, qty = entry
        po = ProposedOrder(
            client_id=account.id,
            order=Order(side=side, asset_id=asset.id, qty=qty),
            reason=reason,
            proposed_at_step=market.step,
        )
        if side == OrderSide.SELL:
            new_sells.append(po)
        else:
            new_buys.append(po)
    return new_sells, new_buys


def _recompute_cash(
    account: ClientAccount,
    order_map: dict[str, tuple[OrderSide, Decimal]],
    market: MarketSnapshot,
) -> Decimal:
    cash = account.cash
    for aid, (side, qty) in order_map.items():
        notional = to_money(qty * market.prices[aid])
        fee = to_money(notional * market.estimated_fee_rate)
        if side == OrderSide.BUY:
            cash -= notional + fee
        else:
            cash += notional - fee
    return cash


def _trim_slack_buy_for_cash(
    *,
    order_map: dict[str, tuple[OrderSide, Decimal]],
    pos: dict[str, Decimal],
    assets: Sequence[Asset],
    market: MarketSnapshot,
    policy: ProfilePolicy,
    exclude_class: AssetClass,
    needed_cash: Decimal,
    lot_size: Decimal,
    denom_nav_f: float,
) -> bool:
    freed = Decimal("0.00")
    for asset in assets:
        if asset.asset_class == exclude_class:
            continue
        entry = order_map.get(asset.id)
        if entry is None or entry[0] != OrderSide.BUY or entry[1] <= lot_size:
            continue
        other_lo, _ = policy.asset_class_bounds.get(asset.asset_class, (0.0, 1.0))
        other_val = sum(
            float(pos.get(a.id, Decimal("0")) * market.prices[a.id])
            for a in assets
            if a.asset_class == asset.asset_class
        )
        lot_val = to_money(lot_size * market.prices[asset.id])
        if (other_val - float(lot_val)) / denom_nav_f < other_lo + 0.002:
            continue
        order_map[asset.id] = (OrderSide.BUY, entry[1] - lot_size)
        pos[asset.id] = pos.get(asset.id, Decimal("0")) - lot_size
        freed += lot_val
        if freed >= needed_cash:
            return True
    return freed >= needed_cash


def _cap_by_adv(qty: Decimal, price: Decimal, max_adv_notional: float) -> Decimal:
    if max_adv_notional <= 0.0 or price <= Decimal("0"):
        return Decimal("0")
    max_qty = to_qty(max_adv_notional / float(price))
    return min(qty, max_qty)


def _respect_turnover_budget(
    account: ClientAccount,
    target_weights: NDArray[np.float64],
    assets: Sequence[Asset],
    proj: PostTradeProjection,
    policy: ProfilePolicy | None,
) -> NDArray[np.float64]:
    """Scale discretionary weight deltas to fit policy.max_turnover_per_rebalance.

    Preserves full cure sells (unsuitable/restricted/overweight) and R4 lower-bound
    deficit cure buys so the resulting portfolio satisfies R1-R10 simultaneously.
    """
    if policy is None or proj.pre_nav <= Decimal("0"):
        return target_weights

    nav_f = float(proj.pre_nav)
    curr_w = np.array(
        [float(proj.pre_asset_values.get(a.id, Decimal("0"))) / nav_f for a in assets],
        dtype=np.float64,
    )
    adjusted = target_weights.copy()

    # Compute non-cure weight delta budget per asset using eligible baseline class weights
    cash_deficit = float(proj.pre_cash) / nav_f < policy.min_cash_buffer - WEIGHT_EPS
    eligible_cw: dict[AssetClass, float] = dict.fromkeys(AssetClass, 0.0)
    for asset in assets:
        if is_asset_suitable(asset, policy) and not is_asset_restricted(
            asset, account.restrictions
        ):
            eligible_cw[asset.asset_class] += (
                float(proj.pre_asset_values.get(asset.id, Decimal("0"))) / nav_f
            )
    class_deficit: dict[AssetClass, float] = {
        ac: max(0.0, lo - eligible_cw.get(ac, 0.0))
        for ac, (lo, _) in policy.asset_class_bounds.items()
    }

    # First ensure cure sells stay intact, and measure discretionary delta
    disc_deltas = np.zeros(len(assets), dtype=np.float64)
    exempt_deltas = np.zeros(len(assets), dtype=np.float64)
    rem_class_def = dict(class_deficit)
    for i, asset in enumerate(assets):
        delta = float(adjusted[i] - curr_w[i])
        if delta < 0.0:
            is_cure = (
                not is_asset_suitable(asset, policy)
                or is_asset_restricted(asset, account.restrictions)
                or cash_deficit
                or curr_w[i] > policy.max_single_weight + WEIGHT_EPS
                or (
                    asset.asset_class in policy.asset_class_bounds
                    and float(proj.pre_class_values.get(asset.asset_class, Decimal("0"))) / nav_f
                    > policy.asset_class_bounds[asset.asset_class][1] + WEIGHT_EPS
                )
            )
            if is_cure:
                exempt_deltas[i] = delta
            else:
                disc_deltas[i] = abs(delta)
        elif delta > 0.0:
            exempt = min(delta, rem_class_def.get(asset.asset_class, 0.0))
            if asset.asset_class in rem_class_def:
                rem_class_def[asset.asset_class] -= exempt
            exempt_deltas[i] = exempt
            disc_deltas[i] = delta - exempt

    total_disc = float(np.sum(disc_deltas))
    budget = policy.max_turnover_per_rebalance * 0.995
    if total_disc > budget and total_disc > 1e-12:
        scale = budget / total_disc
        for i in range(len(assets)):
            if disc_deltas[i] <= 0.0:
                continue
            delta = float(adjusted[i] - curr_w[i])
            if delta < 0.0:
                adjusted[i] = curr_w[i] - disc_deltas[i] * scale
            else:
                adjusted[i] = curr_w[i] + exempt_deltas[i] + disc_deltas[i] * scale
    return adjusted
