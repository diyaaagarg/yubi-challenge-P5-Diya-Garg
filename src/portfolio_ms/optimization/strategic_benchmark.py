"""StrategicBenchmarkOptimizer: always-feasible profile-aligned baseline optimizer."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from portfolio_ms.compliance.projection import is_asset_restricted, is_asset_suitable
from portfolio_ms.compliance.repair import FeasibilityProjector
from portfolio_ms.domain.models import Asset, ProfilePolicy


class StrategicBenchmarkOptimizer:
    """Computes strategic benchmark weights aligned with ProfilePolicy class bands."""

    def __init__(self, projector: FeasibilityProjector | None = None) -> None:
        self._projector = FeasibilityProjector() if projector is None else projector

    def optimize(
        self,
        expected_returns: NDArray[np.float64],
        covariance: NDArray[np.float64],
        policy: ProfilePolicy,
        asset_metadata: Sequence[Asset],
        current_weights: NDArray[np.float64],
        restrictions: frozenset[str],
    ) -> NDArray[np.float64]:
        """Compute deterministic strategic benchmark weights projected onto feasible bounds."""
        _ = expected_returns, covariance
        n = len(asset_metadata)
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        raw = np.zeros(n, dtype=np.float64)
        for ac, (lo, hi) in policy.asset_class_bounds.items():
            eligible = [
                (i, asset)
                for i, asset in enumerate(asset_metadata)
                if asset.asset_class == ac
                and is_asset_suitable(asset, policy)
                and not is_asset_restricted(asset, restrictions)
            ]
            if not eligible:
                continue
            mid = 0.5 * (lo + hi)
            inv_risk = np.array([1.0 / float(a.risk_rating) for _, a in eligible], dtype=np.float64)
            inv_risk /= np.sum(inv_risk)
            for (idx, _), share in zip(eligible, inv_risk, strict=True):
                raw[idx] = mid * float(share)

        res = self._projector.project(
            raw,
            assets=asset_metadata,
            policy=policy,
            restrictions=restrictions,
            current_weights=current_weights,
        )
        return res.weights
