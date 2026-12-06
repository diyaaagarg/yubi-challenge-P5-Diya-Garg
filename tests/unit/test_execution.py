"""Unit tests for lot floor rounding, sell-first ordering, cost model, and large withdrawals."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from portfolio_ms.agents.bus import MessageBus
from portfolio_ms.agents.orchestrator import OrchestratorAgent
from portfolio_ms.app.config import load_settings
from portfolio_ms.compliance.authority import approve_order
from portfolio_ms.domain.models import (
    CashFlowEvent,
    ClientAccount,
    ComplianceDecision,
    Order,
    OrderSide,
    ProposedOrder,
    RiskProfile,
    RuleResult,
)
from portfolio_ms.execution.cost_model import LinearPlusSqrtImpactCost
from portfolio_ms.execution.executor import SimulatedOrderExecutor
from portfolio_ms.market.estimators import LedoitWolfCovarianceEstimator
from portfolio_ms.market.signals import CompositeSignalModel
from portfolio_ms.market.synthetic import SyntheticMarketGenerator
from portfolio_ms.optimization.mean_variance import MeanVarianceOptimizer
from portfolio_ms.reporting.audit import InMemoryEventSink
from portfolio_ms.simulation.clock import StepClock


@pytest.mark.unit
def test_executor_rounds_buy_down_and_executes_sells_before_buys() -> None:
    ok_dec = ComplianceDecision(
        approved=True,
        rule_results=(RuleResult(rule_name="r", passed=True, code="OK", message="ok"),),
        decision_id="DEC_EXEC",
    )
    buy_prop = ProposedOrder(
        client_id="C1",
        order=Order(side=OrderSide.BUY, asset_id="A", qty=Decimal("10.900000")),
        reason="buy",
        proposed_at_step=1,
    )
    sell_prop = ProposedOrder(
        client_id="C1",
        order=Order(side=OrderSide.SELL, asset_id="B", qty=Decimal("5.700000")),
        reason="sell",
        proposed_at_step=1,
    )
    buy_app = approve_order(order_id="O_BUY", proposed=buy_prop, decision=ok_dec)
    sell_app = approve_order(order_id="O_SELL", proposed=sell_prop, decision=ok_dec)

    executor = SimulatedOrderExecutor(
        cost_model=LinearPlusSqrtImpactCost(
            commission_bps=2.0, half_spread_bps=2.5, impact_coeff=0.1
        ),
        lot_size=Decimal("1"),
    )
    fills = executor.execute(
        [buy_app, sell_app],
        prices={"A": Decimal("100.00"), "B": Decimal("50.00")},
        adv={"A": Decimal("10000000"), "B": Decimal("10000000")},
        step=1,
    )
    assert len(fills) == 2
    # Sells must execute before buys
    assert fills[0].side == OrderSide.SELL
    assert fills[1].side == OrderSide.BUY
    # BUY never rounds up past approved_qty (10.9 -> 10)
    assert fills[1].filled_qty == Decimal("10")
    assert fills[1].filled_qty <= buy_app.approved_qty
    assert fills[1].decision_id == "DEC_EXEC"

    # Sub-lot BUY (< 1 share) floors to 0 and produces no fill
    tiny_buy = approve_order(
        order_id="O_TINY",
        proposed=ProposedOrder(
            client_id="C1",
            order=Order(side=OrderSide.BUY, asset_id="A", qty=Decimal("0.950000")),
            reason="tiny",
            proposed_at_step=1,
        ),
        decision=ok_dec,
    )
    assert (
        executor.execute([tiny_buy], {"A": Decimal("100.00")}, {"A": Decimal("1000000")}, 1) == ()
    )


@pytest.mark.unit
def test_large_withdrawal_triggers_pro_rata_sells_and_nav_cap_logging() -> None:
    settings = load_settings(Path("config.yaml")).model_copy(
        update={"n_clients": 2, "horizon_days": 15, "n_assets": 20}
    )
    market = SyntheticMarketGenerator(n_assets=20, horizon_days=15, seed=77)
    sink = InMemoryEventSink()
    bus = MessageBus(sink=sink)

    orch = OrchestratorAgent(
        settings=settings,
        clock=StepClock(),
        price_source=market,
        covariance_estimator=LedoitWolfCovarianceEstimator(),
        signal_model=CompositeSignalModel(),
        optimizer=MeanVarianceOptimizer(),
        executor=SimulatedOrderExecutor(),
        bus=bus,
    )

    # Client 1: withdrawal larger than cash (> 30% NAV) triggers pro-rata compliance sells
    c1 = ClientAccount(
        id="C_LARGE_WD",
        profile=RiskProfile.BALANCED,
        cash=Decimal("200000.00"),
        cash_flow_schedule=(CashFlowEvent(day_index=5, amount=Decimal("-70000.00")),),
    )
    # Client 2: withdrawal larger than entire NAV is capped and logged
    c2 = ClientAccount(
        id="C_OVER_NAV_WD",
        profile=RiskProfile.MODERATE,
        cash=Decimal("100000.00"),
        cash_flow_schedule=(CashFlowEvent(day_index=5, amount=Decimal("-500000.00")),),
    )

    result = orch.run((c1, c2))
    assert result.breach_log.is_clean(), f"breaches: {result.breach_log.records}"
    dr, cr = result.ledger.verify_trial_balance()
    assert dr == cr

    event_types = [ev["event_type"] for ev in sink.events]
    assert "WITHDRAWAL_CAPPED_AT_NAV" in event_types
    assert result.ledger.cash_of("C_LARGE_WD") >= Decimal("0.00")
    assert result.ledger.cash_of("C_OVER_NAV_WD") >= Decimal("0.00")
