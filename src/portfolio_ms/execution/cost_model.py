"""Transaction cost models implementing the CostModel Protocol."""

from __future__ import annotations

import math
from decimal import Decimal

from portfolio_ms.domain.models import OrderSide
from portfolio_ms.domain.money import to_money


class LinearPlusSqrtImpactCost:
    """Commission + half-spread + k * sigma * sqrt(notional / ADV) cost model."""

    def __init__(
        self,
        *,
        commission_bps: float = 2.0,
        half_spread_bps: float = 2.5,
        impact_coeff: float = 0.10,
    ) -> None:
        if commission_bps < 0.0 or half_spread_bps < 0.0 or impact_coeff < 0.0:
            raise ValueError("cost parameters must be non-negative")
        self._comm_rate = commission_bps / 10_000.0
        self._half_spread_rate = half_spread_bps / 10_000.0
        self._impact_coeff = impact_coeff

    def compute(
        self,
        *,
        side: OrderSide,
        qty: Decimal,
        price: Decimal,
        adv_notional: Decimal,
        daily_vol: float,
    ) -> tuple[Decimal, Decimal]:
        """Compute exact (commission, slippage_cost) in USD cents."""
        _ = side
        notional_f = float(qty * price)
        if notional_f <= 0.0:
            return Decimal("0.00"), Decimal("0.00")

        commission = to_money(notional_f * self._comm_rate, "commission")
        adv_f = max(float(adv_notional), 1.0)
        vol_f = max(0.0, float(daily_vol)) if math.isfinite(daily_vol) else 0.0
        participation = max(0.0, notional_f / adv_f)
        slippage_rate = self._half_spread_rate + self._impact_coeff * vol_f * math.sqrt(
            participation
        )
        slippage = to_money(notional_f * slippage_rate, "slippage_cost")
        return commission, slippage
