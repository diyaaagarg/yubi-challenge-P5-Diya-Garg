"""RiskParityOptimizer: equal risk contribution solver with FeasibilityProjector."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from portfolio_ms.compliance.projection import is_asset_restricted, is_asset_suitable
from portfolio_ms.compliance.repair import FeasibilityProjector
from portfolio_ms.domain.models import Asset, ProfilePolicy
from portfolio_ms.optimization.strategic_benchmark import StrategicBenchmarkOptimizer


class RiskParityOptimizer:
    """Iterative Equal Risk Contribution (ERC) optimizer over eligible universe."""

    def __init__(
        self,
        *,
        max_iters: int = 80,
        projector: FeasibilityProjector | None = None,
    ) -> None:
        self._max_iters = max_iters
        self._projector = FeasibilityProjector() if projector is None else projector
        self._benchmark = StrategicBenchmarkOptimizer(self._projector)

    def optimize(
        self,
        expected_returns: NDArray[np.float64],
        covariance: NDArray[np.float64],
        policy: ProfilePolicy,
        asset_metadata: Sequence[Asset],
        current_weights: NDArray[np.float64],
        restrictions: frozenset[str],
    ) -> NDArray[np.float64]:
        """Compute ERC weights across eligible assets and project onto mandate bounds."""
        _ = expected_returns
        n = len(asset_metadata)
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        cov = 0.5 * (covariance + covariance.T)
        cov = np.where(np.isfinite(cov), cov, 0.0) + 1e-8 * np.eye(n, dtype=np.float64)
        eligible_idx = [
            i
            for i, a in enumerate(asset_metadata)
            if is_asset_suitable(a, policy)
            and not is_asset_restricted(a, restrictions)
            and a.asset_class in policy.asset_class_bounds
        ]
        if not eligible_idx:
            return self._benchmark.optimize(
                expected_returns, cov, policy, asset_metadata, current_weights, restrictions
            )

        sub_cov = cov[np.ix_(eligible_idx, eligible_idx)]
        m = len(eligible_idx)
        vols = np.sqrt(np.maximum(np.diag(sub_cov), 1e-10))
        w_sub = (1.0 / vols) / np.sum(1.0 / vols)
        budget = np.full(m, 1.0 / float(m), dtype=np.float64)

        # Cyclical multiplicative / fixed-point ERC update
        for _ in range(self._max_iters):
            mrc = sub_cov @ w_sub
            port_var = float(w_sub @ mrc)
            if port_var <= 1e-16:
                break
            rc = w_sub * mrc / port_var
            ratio = np.sqrt(np.clip(budget / np.maximum(rc, 1e-12), 0.25, 4.0))
            w_next = w_sub * ratio
            w_next /= np.sum(w_next)
            if float(np.max(np.abs(w_next - w_sub))) < 1e-7:
                w_sub = w_next
                break
            w_sub = w_next

        raw = np.zeros(n, dtype=np.float64)
        target_sum = 1.0 - policy.min_cash_buffer
        for pos, idx in enumerate(eligible_idx):
            raw[idx] = w_sub[pos] * target_sum

        fallback = self._benchmark.optimize(
            expected_returns, cov, policy, asset_metadata, current_weights, restrictions
        )
        projected = self._projector.project(
            raw,
            assets=asset_metadata,
            policy=policy,
            restrictions=restrictions,
            current_weights=current_weights,
            last_compliant_weights=fallback,
        )
        return projected.weights
