"""PortfolioManagerAgent: stateless per-account optimizer + strategic benchmark blender."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from portfolio_ms.agents.messages import MarketSignalsMessage, TargetWeightsMessage
from portfolio_ms.domain.models import Asset, ClientAccount, ProfilePolicy
from portfolio_ms.domain.protocols import Optimizer
from portfolio_ms.optimization.strategic_benchmark import StrategicBenchmarkOptimizer


class PortfolioManagerAgent:
    """Stateless logical PM mapping market signals and mandate policy to target weights."""

    def __init__(
        self,
        *,
        optimizer: Optimizer,
        optimizer_name: str = "mean_variance",
        benchmark_blend: float = 0.25,
    ) -> None:
        if not (0.0 <= benchmark_blend <= 1.0):
            raise ValueError("benchmark_blend must lie in [0, 1]")
        self._optimizer = optimizer
        self._optimizer_name = optimizer_name
        self._blend = benchmark_blend
        self._benchmark = StrategicBenchmarkOptimizer()

    def propose_target(
        self,
        *,
        account: ClientAccount,
        policy: ProfilePolicy,
        assets: Sequence[Asset],
        current_weights: NDArray[np.float64],
        signals: MarketSignalsMessage,
    ) -> TargetWeightsMessage:
        """Compute blended target weights using the configured Optimizer strategy."""
        bench_w = self._benchmark.optimize(
            signals.expected_returns,
            signals.covariance,
            policy,
            assets,
            current_weights,
            account.restrictions,
        )
        opt_w = self._optimizer.optimize(
            signals.expected_returns,
            signals.covariance,
            policy,
            assets,
            current_weights,
            account.restrictions,
        )
        blended = (1.0 - self._blend) * opt_w + self._blend * bench_w
        return TargetWeightsMessage(
            step=signals.step,
            client_id=account.id,
            asset_ids=signals.asset_ids,
            target_weights=np.asarray(blended, dtype=np.float64),
            benchmark_weights=bench_w,
            optimizer_name=self._optimizer_name,
        )
