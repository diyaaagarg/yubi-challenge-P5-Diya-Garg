"""ComplianceAgent wrapping FeasibilityProjector + ComplianceEngine as sole ApprovedOrder source."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

import numpy as np
from numpy.typing import NDArray

from portfolio_ms.agents.bus import MessageBus
from portfolio_ms.agents.messages import ComplianceBatchMessage
from portfolio_ms.compliance.cure import generate_orders_for_target_weights
from portfolio_ms.compliance.engine import ComplianceEngine
from portfolio_ms.compliance.projection import (
    WEIGHT_EPS,
    is_asset_restricted,
    is_asset_suitable,
    project_post_trade,
)
from portfolio_ms.compliance.repair import FeasibilityProjector
from portfolio_ms.domain.models import (
    Asset,
    ClientAccount,
    MarketSnapshot,
    Order,
    OrderSide,
    ProfilePolicy,
    ProposedOrder,
)
from portfolio_ms.optimization.strategic_benchmark import StrategicBenchmarkOptimizer


class ComplianceAgent:
    """Projects targets onto feasible bounds and mints ApprovedOrders via ComplianceEngine."""

    def __init__(
        self,
        *,
        engine: ComplianceEngine | None = None,
        projector: FeasibilityProjector | None = None,
        bus: MessageBus | None = None,
        lot_size: Decimal = Decimal("1"),
        min_trade_notional: Decimal = Decimal("100.00"),
    ) -> None:
        self._engine = ComplianceEngine() if engine is None else engine
        self._projector = FeasibilityProjector() if projector is None else projector
        self._bus = bus
        self._lot_size = lot_size
        self._min_notional = min_trade_notional
        self.projector_repairs: int = 0
        self.rejections_by_rule: dict[str, int] = {}

    @property
    def engine(self) -> ComplianceEngine:
        return self._engine

    def process_target(
        self,
        *,
        account: ClientAccount,
        policy: ProfilePolicy,
        assets: Sequence[Asset],
        market: MarketSnapshot,
        raw_target_weights: NDArray[np.float64],
        current_weights: NDArray[np.float64],
        last_compliant_weights: NDArray[np.float64] | None = None,
        reason: str = "rebalance",
    ) -> ComplianceBatchMessage:
        """Project weights, generate lot-safe orders, and evaluate all compliance rules."""
        proj = self._projector.project(
            raw_target_weights,
            assets=assets,
            policy=policy,
            restrictions=account.restrictions,
            tradable=market.tradable,
            current_weights=current_weights,
            last_compliant_weights=last_compliant_weights,
        )
        if float(np.max(np.abs(proj.weights - raw_target_weights))) > 1e-4 or proj.used_fallback:
            self.projector_repairs += 1
        proposed = generate_orders_for_target_weights(
            account,
            proj.weights,
            assets,
            market,
            policy=policy,
            reason=reason,
            min_notional=self._min_notional,
            lot_size=self._lot_size,
        )
        return self.approve_proposed_batch(
            account=account,
            policy=policy,
            market=market,
            proposed=proposed,
            fallback_cure_assets=assets,
        )

    def approve_proposed_batch(
        self,
        *,
        account: ClientAccount,
        policy: ProfilePolicy,
        market: MarketSnapshot,
        proposed: Sequence[ProposedOrder],
        fallback_cure_assets: Sequence[Asset] | None = None,
    ) -> ComplianceBatchMessage:
        """Evaluate proposed orders; fall back to cure-only orders if batch fails."""
        prop_tuple = tuple(proposed)
        decision, approved = self._engine.evaluate_and_approve(account, prop_tuple, market, policy)
        if not decision.approved:
            for r in decision.rule_results:
                if not r.passed:
                    self.rejections_by_rule[r.rule_name] = (
                        self.rejections_by_rule.get(r.rule_name, 0) + 1
                    )
        if not decision.approved and fallback_cure_assets is not None:
            # First try full strategic benchmark cure (handles R4 deficits + R5/R6 cures)
            bench_orders = self._build_benchmark_cure_orders(
                account, fallback_cure_assets, market, policy
            )
            if bench_orders:
                b_dec, b_app = self._engine.evaluate_and_approve(
                    account, bench_orders, market, policy
                )
                if b_dec.approved:
                    prop_tuple, decision, approved = bench_orders, b_dec, b_app
            if not decision.approved:
                cure_only = self._build_cure_only_orders(
                    account, fallback_cure_assets, market, policy
                )
                if cure_only:
                    c_dec, c_app = self._engine.evaluate_and_approve(
                        account, cure_only, market, policy
                    )
                    if c_dec.approved:
                        prop_tuple, decision, approved = cure_only, c_dec, c_app
                else:
                    empty_dec, empty_app = self._engine.evaluate_and_approve(
                        account, (), market, policy
                    )
                    if empty_dec.approved:
                        prop_tuple, decision, approved = (), empty_dec, empty_app

        if self._bus is not None:
            self._bus.emit(
                "COMPLIANCE_DECISION",
                market.step,
                {
                    "client_id": account.id,
                    "decision_id": decision.decision_id,
                    "approved": decision.approved,
                    "n_proposed": len(prop_tuple),
                    "n_approved": len(approved),
                    "rule_results": [r.model_dump(mode="json") for r in decision.rule_results],
                },
            )

        return ComplianceBatchMessage(
            step=market.step,
            client_id=account.id,
            proposed_orders=prop_tuple,
            decision=decision,
            approved_orders=approved,
        )

    def _build_benchmark_cure_orders(
        self,
        account: ClientAccount,
        assets: Sequence[Asset],
        market: MarketSnapshot,
        policy: ProfilePolicy,
    ) -> tuple[ProposedOrder, ...]:
        proj = project_post_trade(account, (), market)
        if proj.pre_nav <= Decimal("0"):
            return ()
        nav_f = float(proj.pre_nav)
        curr_w = np.array(
            [float(proj.pre_asset_values.get(a.id, Decimal("0"))) / nav_f for a in assets],
            dtype=np.float64,
        )
        n = len(assets)
        bench_w = StrategicBenchmarkOptimizer(self._projector).optimize(
            np.zeros(n, dtype=np.float64),
            np.eye(n, dtype=np.float64) * 1e-4,
            policy,
            assets,
            curr_w,
            account.restrictions,
        )
        return generate_orders_for_target_weights(
            account,
            bench_w,
            assets,
            market,
            policy=policy,
            reason="compliance_cure",
            min_notional=Decimal("1.00"),
            lot_size=self._lot_size,
        )

    def _build_cure_only_orders(
        self,
        account: ClientAccount,
        assets: Sequence[Asset],
        market: MarketSnapshot,
        policy: ProfilePolicy,
    ) -> tuple[ProposedOrder, ...]:
        proj = project_post_trade(account, (), market)
        if proj.pre_nav <= Decimal("0"):
            return ()
        nav_f = float(proj.pre_nav)
        orders: list[ProposedOrder] = []
        for asset in assets:
            aid = asset.id
            qty = account.positions.get(aid, Decimal("0"))
            if qty <= Decimal("0") or not market.tradable.get(aid, False):
                continue
            price = market.prices.get(aid, Decimal("0"))
            if price <= Decimal("0"):
                continue
            w = float(qty * price) / nav_f
            max_adv_qty = Decimal(
                str(
                    int(
                        (float(market.adv.get(aid, Decimal("0"))) * market.max_adv_participation)
                        / float(price)
                    )
                )
            )
            if not is_asset_suitable(asset, policy) or is_asset_restricted(
                asset, account.restrictions
            ):
                sell_qty = min(qty, max(Decimal("0"), max_adv_qty))
                if sell_qty > Decimal("0"):
                    orders.append(
                        ProposedOrder(
                            client_id=account.id,
                            order=Order(side=OrderSide.SELL, asset_id=aid, qty=sell_qty),
                            reason="emergency_cure_sell",
                            proposed_at_step=market.step,
                        )
                    )
            elif w > policy.max_single_weight + WEIGHT_EPS:
                excess_val = (w - policy.max_single_weight * 0.99) * nav_f
                raw_excess = Decimal(str(int(excess_val / float(price)) + 1))
                sell_qty = min(qty, max_adv_qty, raw_excess)
                if sell_qty > Decimal("0"):
                    orders.append(
                        ProposedOrder(
                            client_id=account.id,
                            order=Order(side=OrderSide.SELL, asset_id=aid, qty=sell_qty),
                            reason="overweight_cure_sell",
                            proposed_at_step=market.step,
                        )
                    )
        return tuple(orders)
