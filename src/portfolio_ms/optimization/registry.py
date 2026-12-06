"""Open/Closed registry for Optimizer implementations."""

from __future__ import annotations

from portfolio_ms.domain.protocols import Optimizer
from portfolio_ms.domain.registry import Registry
from portfolio_ms.optimization.equal_weight import EqualWeightOptimizer
from portfolio_ms.optimization.mean_variance import MeanVarianceOptimizer
from portfolio_ms.optimization.risk_parity import RiskParityOptimizer
from portfolio_ms.optimization.strategic_benchmark import StrategicBenchmarkOptimizer


def build_optimizer_registry() -> Registry[Optimizer]:
    """Create and populate the Open/Closed Optimizer registry."""
    registry: Registry[Optimizer] = Registry("optimizer")
    registry.register("equal_weight", EqualWeightOptimizer)
    registry.register("mean_variance", MeanVarianceOptimizer)
    registry.register("risk_parity", RiskParityOptimizer)
    registry.register("strategic_benchmark", StrategicBenchmarkOptimizer)
    return registry
