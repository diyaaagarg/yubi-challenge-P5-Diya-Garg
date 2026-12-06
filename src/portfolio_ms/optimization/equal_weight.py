"""EqualWeightOptimizer: 1/N eligible allocation projected onto mandate constraints."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from portfolio_ms.compliance.projection import is_asset_restricted, is_asset_suitable
from portfolio_ms.compliance.repair import FeasibilityProjector
from portfolio_ms.domain.models import Asset, ProfilePolicy
from portfolio_ms.optimization.strategic_benchmark import StrategicBenchmarkOptimizer


class EqualWeightOptimizer:
    """Allocates equal weights across eligible unrestricted assets inside mandate bounds."""

    def __init__(self, projector: FeasibilityProjector | None = None) -> None:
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
        _ = expected_returns, covariance
        n = len(asset_metadata)
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        eligible = [
            i
            for i, a in enumerate(asset_metadata)
            if is_asset_suitable(a, policy)
            and not is_asset_restricted(a, restrictions)
            and a.asset_class in policy.asset_class_bounds
        ]
        raw = np.zeros(n, dtype=np.float64)
        if eligible:
            w_eq = (1.0 - policy.min_cash_buffer) / float(len(eligible))
            for idx in eligible:
                raw[idx] = w_eq

        fallback = self._benchmark.optimize(
            expected_returns, covariance, policy, asset_metadata, current_weights, restrictions
        )
        res = self._projector.project(
            raw,
            assets=asset_metadata,
            policy=policy,
            restrictions=restrictions,
            current_weights=current_weights,
            last_compliant_weights=fallback,
        )
        return res.weights
