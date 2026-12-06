"""Parametrized stress tests across all 11 registered scenarios (10 clients x 252 days)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from portfolio_ms.agents.bus import MessageBus
from portfolio_ms.agents.orchestrator import OrchestratorAgent
from portfolio_ms.app.config import load_settings
from portfolio_ms.clients.generator import ClientUniverseGenerator
from portfolio_ms.execution.cost_model import LinearPlusSqrtImpactCost
from portfolio_ms.execution.executor import SimulatedOrderExecutor
from portfolio_ms.market.estimators import LedoitWolfCovarianceEstimator
from portfolio_ms.market.signals import CompositeSignalModel
from portfolio_ms.market.synthetic import SyntheticMarketGenerator
from portfolio_ms.optimization.mean_variance import MeanVarianceOptimizer
from portfolio_ms.reporting.audit import InMemoryEventSink
from portfolio_ms.simulation.clock import StepClock
from portfolio_ms.simulation.scenarios import build_scenario_registry

_SCENARIO_REGISTRY = build_scenario_registry()


@pytest.mark.stress
@pytest.mark.parametrize("scenario_name", _SCENARIO_REGISTRY.keys())
def test_adversarial_scenario_zero_breaches_and_ledger_conserved(
    scenario_name: str,
) -> None:
    settings = load_settings(Path("config.yaml")).model_copy(
        update={"n_clients": 10, "horizon_days": 252, "n_assets": 25}
    )
    base_market = SyntheticMarketGenerator(
        n_assets=settings.n_assets,
        horizon_days=settings.horizon_days,
        rng=np.random.default_rng(settings.seed),
    )
    base_clients = ClientUniverseGenerator(settings).generate(
        base_market.assets(), rng=np.random.default_rng(settings.seed + 101)
    )
    scenario = _SCENARIO_REGISTRY.create(scenario_name)
    ctx = scenario.apply(base_market, base_clients, rng=np.random.default_rng(settings.seed + 202))

    # Regenerate clients if scenario swapped the asset universe (e.g., out_of_sample CSV)
    if ctx.price_source.asset_ids() != base_market.asset_ids():
        clients = ClientUniverseGenerator(settings).generate(
            ctx.price_source.assets(), rng=np.random.default_rng(settings.seed + 101)
        )
    else:
        clients = ctx.clients

    cost_model = LinearPlusSqrtImpactCost(
        commission_bps=settings.cost_model.commission_bps,
        half_spread_bps=0.5 * settings.cost_model.slippage_bps,
        impact_coeff=settings.cost_model.market_impact_coeff,
    )
    orch = OrchestratorAgent(
        settings=settings,
        clock=StepClock(),
        price_source=ctx.price_source,
        covariance_estimator=LedoitWolfCovarianceEstimator(),
        signal_model=CompositeSignalModel(),
        optimizer=MeanVarianceOptimizer(),
        executor=SimulatedOrderExecutor(cost_model=cost_model),
        bus=MessageBus(sink=InMemoryEventSink()),
    )
    result = orch.run(clients, record_latencies=False)

    assert result.breach_log.is_clean(), (
        f"Scenario {scenario_name!r} had breaches: {result.breach_log.records}"
    )
    dr, cr = result.ledger.verify_trial_balance()
    assert dr == cr
    for acct in result.final_accounts:
        assert acct.cash >= 0
