"""Single composition root wiring Protocols and registries from Settings.

SOLID (D - Dependency Inversion): This module is the ONLY place where concrete
implementations and runtime configuration are bound together into Protocol-typed
ports for the rest of the application.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from portfolio_ms.agents.bus import MessageBus
from portfolio_ms.agents.orchestrator import OrchestratorAgent
from portfolio_ms.app.config import Settings, load_settings
from portfolio_ms.compliance.rules.registry import RuleRegistry, build_default_rule_registry
from portfolio_ms.domain.protocols import (
    Clock,
    CovarianceEstimator,
    EventSink,
    Optimizer,
    OrderExecutor,
    PriceSource,
    RiskCheck,
    SignalModel,
)
from portfolio_ms.domain.registry import Registry
from portfolio_ms.execution.cost_model import LinearPlusSqrtImpactCost
from portfolio_ms.execution.executor import SimulatedOrderExecutor
from portfolio_ms.market.csv_source import CsvPriceSource
from portfolio_ms.market.estimators import (
    EwmaCovarianceEstimator,
    LedoitWolfCovarianceEstimator,
)
from portfolio_ms.market.signals import build_signal_registry
from portfolio_ms.market.synthetic import SyntheticMarketGenerator
from portfolio_ms.optimization.registry import build_optimizer_registry
from portfolio_ms.reporting.audit import JsonlEventSink
from portfolio_ms.risk.checks import (
    DrawdownCircuitBreakerCheck,
    ExAnteVolatilityCheck,
    ParametricVarCheck,
)
from portfolio_ms.simulation.clock import StepClock
from portfolio_ms.simulation.scenarios import Scenario, build_scenario_registry


@dataclass(frozen=True, slots=True)
class AppContainer:
    """Wired runtime container holding validated settings, RNG, clock, and ports."""

    settings: Settings
    rng: np.random.Generator
    clock: Clock
    price_source: PriceSource
    covariance_estimator: CovarianceEstimator
    signal_model: SignalModel
    optimizer: Optimizer
    executor: OrderExecutor
    event_sink: EventSink
    bus: MessageBus
    orchestrator: OrchestratorAgent
    prices_csv: Path | None
    scenario: str | None
    out_dir: Path
    price_sources: Registry[PriceSource]
    covariance_estimators: Registry[CovarianceEstimator]
    signal_models: Registry[SignalModel]
    optimizers: Registry[Optimizer]
    compliance_rules: RuleRegistry
    risk_checks: Registry[RiskCheck]
    scenarios: Registry[Scenario]
    registries: dict[str, Registry[object]]


def build_price_source_registry() -> Registry[PriceSource]:
    """Create and populate the Open/Closed PriceSource registry."""
    registry: Registry[PriceSource] = Registry("price_source")
    registry.register("synthetic", SyntheticMarketGenerator)
    registry.register("csv", CsvPriceSource.from_csv)
    return registry


def build_covariance_registry() -> Registry[CovarianceEstimator]:
    """Create and populate the Open/Closed CovarianceEstimator registry."""
    registry: Registry[CovarianceEstimator] = Registry("covariance_estimator")
    registry.register("ewma", EwmaCovarianceEstimator)
    registry.register("ledoit_wolf", LedoitWolfCovarianceEstimator)
    return registry


def build_risk_check_registry() -> Registry[RiskCheck]:
    """Create and populate the Open/Closed RiskCheck registry."""
    registry: Registry[RiskCheck] = Registry("risk_check")
    registry.register("ex_ante_vol", ExAnteVolatilityCheck)
    registry.register("parametric_var_99", ParametricVarCheck)
    registry.register("drawdown_circuit_breaker", DrawdownCircuitBreakerCheck)
    return registry


def bootstrap(
    config_path: Path,
    *,
    seed_override: int | None = None,
    clients_override: int | None = None,
    days_override: int | None = None,
    prices_csv: Path | None = None,
    scenario: str | None = None,
    out_dir: Path | None = None,
) -> AppContainer:
    """Load configuration, initialize deterministic RNG, and wire all Protocol ports."""
    settings = load_settings(config_path)
    updates: dict[str, object] = {}
    if seed_override is not None:
        if seed_override < 0:
            raise ValueError("seed must be non-negative")
        updates["seed"] = seed_override
    if clients_override is not None:
        if clients_override < 1:
            raise ValueError("clients must be >= 1")
        updates["n_clients"] = clients_override
    if days_override is not None:
        if days_override < 1:
            raise ValueError("days must be >= 1")
        updates["horizon_days"] = days_override

    effective_settings = settings if not updates else settings.model_copy(update=updates)
    effective_seed = effective_settings.seed
    rng = np.random.default_rng(effective_seed)
    clock: Clock = StepClock(initial_step=0)
    resolved_out = Path("out") if out_dir is None else out_dir
    resolved_out.mkdir(parents=True, exist_ok=True)

    price_sources = build_price_source_registry()
    cov_estimators = build_covariance_registry()
    signal_models = build_signal_registry()
    optimizers = build_optimizer_registry()
    compliance_rules = build_default_rule_registry()
    risk_checks = build_risk_check_registry()
    scenarios = build_scenario_registry()

    if prices_csv is not None:
        price_source: PriceSource = price_sources.create("csv", prices_csv)
    elif effective_settings.market.source.strip().lower() == "csv":
        price_source = price_sources.create("csv", Path("data/sample_prices.csv"))
    else:
        market_rng = np.random.default_rng(effective_seed)
        price_source = price_sources.create(
            effective_settings.market.source,
            n_assets=effective_settings.n_assets,
            horizon_days=effective_settings.horizon_days,
            rng=market_rng,
        )

    cov_estimator = cov_estimators.create(effective_settings.risk.estimator)
    signal_model = signal_models.create("composite")
    optimizer = optimizers.create(effective_settings.optimization.optimizer)

    cost_model = LinearPlusSqrtImpactCost(
        commission_bps=effective_settings.cost_model.commission_bps,
        half_spread_bps=0.5 * effective_settings.cost_model.slippage_bps,
        impact_coeff=effective_settings.cost_model.market_impact_coeff,
    )
    executor: OrderExecutor = SimulatedOrderExecutor(cost_model=cost_model)
    event_sink: EventSink = JsonlEventSink(resolved_out / "audit.jsonl")
    bus = MessageBus(sink=event_sink)

    orchestrator = OrchestratorAgent(
        settings=effective_settings,
        clock=clock,
        price_source=price_source,
        covariance_estimator=cov_estimator,
        signal_model=signal_model,
        optimizer=optimizer,
        executor=executor,
        bus=bus,
    )

    registries: dict[str, Registry[object]] = {
        "order_executor": Registry("order_executor"),
        "event_sink": Registry("event_sink"),
    }
    return AppContainer(
        settings=effective_settings,
        rng=rng,
        clock=clock,
        price_source=price_source,
        covariance_estimator=cov_estimator,
        signal_model=signal_model,
        optimizer=optimizer,
        executor=executor,
        event_sink=event_sink,
        bus=bus,
        orchestrator=orchestrator,
        prices_csv=prices_csv,
        scenario=scenario,
        out_dir=resolved_out,
        price_sources=price_sources,
        covariance_estimators=cov_estimators,
        signal_models=signal_models,
        optimizers=optimizers,
        compliance_rules=compliance_rules,
        risk_checks=risk_checks,
        scenarios=scenarios,
        registries=registries,
    )
