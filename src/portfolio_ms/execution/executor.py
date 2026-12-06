"""Simulated OrderExecutor enforcing ApprovedOrder integrity, lot floor rounding, and sell-first."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import ROUND_FLOOR, Decimal

from portfolio_ms.domain.models import Fill, OrderSide
from portfolio_ms.domain.orders import ApprovedOrder, ComplianceBypassError
from portfolio_ms.domain.protocols import CostModel
from portfolio_ms.execution.cost_model import LinearPlusSqrtImpactCost


def _round_qty_to_lot(qty: Decimal, lot_size: Decimal, side: OrderSide, reason: str) -> Decimal:
    """Round quantity down to lot_size; never rounds a BUY up above approved_qty."""
    if lot_size <= Decimal("0"):
        return qty
    if side == OrderSide.BUY:
        lots = (qty / lot_size).to_integral_value(rounding=ROUND_FLOOR)
        return lots * lot_size
    if "cure" in reason or qty < lot_size:
        # Allow exact liquidation of fractional holdings during compliance cures
        return qty
    lots = (qty / lot_size).to_integral_value(rounding=ROUND_FLOOR)
    return lots * lot_size


class SimulatedOrderExecutor:
    """Deterministic OrderExecutor executing SELLs before BUYs with CostModel charges."""

    def __init__(
        self,
        *,
        cost_model: CostModel | None = None,
        lot_size: Decimal = Decimal("1"),
        default_daily_vol: float = 0.012,
        asset_daily_vols: Mapping[str, float] | None = None,
    ) -> None:
        if lot_size < Decimal("0"):
            raise ValueError("lot_size must be non-negative")
        self._cost_model: CostModel = (
            LinearPlusSqrtImpactCost() if cost_model is None else cost_model
        )
        self._lot_size = lot_size
        self._default_vol = default_daily_vol
        self._asset_vols = dict(asset_daily_vols) if asset_daily_vols is not None else {}

    def execute(
        self,
        orders: Sequence[ApprovedOrder],
        prices: Mapping[str, Decimal],
        adv: Mapping[str, Decimal],
        step: int,
    ) -> tuple[Fill, ...]:
        """Verify compliance seals, sort SELL-first, round down to lots, and fill."""
        verified: list[ApprovedOrder] = []
        for order in orders:
            if not isinstance(order, ApprovedOrder):
                raise ComplianceBypassError(
                    f"OrderExecutor accepts ApprovedOrder only, got {type(order).__name__}"
                )
            order.verify_integrity()
            verified.append(order)

        # Sells execute before buys so sell proceeds fund subsequent purchases
        ordered = sorted(
            verified,
            key=lambda o: 0 if o.proposed.side == OrderSide.SELL else 1,
        )

        fills: list[Fill] = []
        for order in ordered:
            aid = order.proposed.asset_id
            price = prices.get(aid, Decimal("0.00"))
            if price <= Decimal("0.00"):
                continue
            filled_qty = _round_qty_to_lot(
                order.approved_qty, self._lot_size, order.proposed.side, order.proposed.reason
            )
            if filled_qty <= Decimal("0"):
                continue
            if filled_qty > order.approved_qty:
                raise ComplianceBypassError(
                    f"executor rounding overflow: {filled_qty} > {order.approved_qty}"
                )

            adv_val = adv.get(aid, Decimal("1000000.00"))
            vol = self._asset_vols.get(aid, self._default_vol)
            commission, slippage = self._cost_model.compute(
                side=order.proposed.side,
                qty=filled_qty,
                price=price,
                adv_notional=adv_val,
                daily_vol=vol,
            )
            fills.append(
                Fill(
                    order_id=order.order_id,
                    client_id=order.proposed.client_id,
                    asset_id=aid,
                    side=order.proposed.side,
                    filled_qty=filled_qty,
                    fill_price=price,
                    commission=commission,
                    slippage_cost=slippage,
                    executed_step=step,
                    decision_id=order.decision_id,
                )
            )
        return tuple(fills)
