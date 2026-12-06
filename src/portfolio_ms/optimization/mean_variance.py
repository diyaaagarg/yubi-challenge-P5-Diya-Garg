"""MeanVarianceOptimizer: SciPy SLSQP long-only optimizer with turnover penalty."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from portfolio_ms.compliance.projection import is_asset_restricted, is_asset_suitable
from portfolio_ms.compliance.repair import FeasibilityProjector
from portfolio_ms.domain.models import Asset, ProfilePolicy
from portfolio_ms.optimization.strategic_benchmark import StrategicBenchmarkOptimizer


def _risk_aversion_for(policy: ProfilePolicy) -> float:
    return max(1.0, 0.25 / max(policy.target_volatility**2, 1e-4))


class MeanVarianceOptimizer:
    """Long-only mean-variance optimizer with L1 turnover penalty and FeasibilityProjector."""

    def __init__(
        self,
        *,
        turnover_penalty: float = 0.002,
        projector: FeasibilityProjector | None = None,
    ) -> None:
        self._turnover_penalty = turnover_penalty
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
        """Solve regularized mean-variance QP and project onto feasible mandate bounds."""
        n = len(asset_metadata)
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        mu = np.where(np.isfinite(expected_returns), expected_returns, 0.0)
        cov = 0.5 * (covariance + covariance.T)
        cov = np.where(np.isfinite(cov), cov, 0.0) + 1e-8 * np.eye(n, dtype=np.float64)
        ann_cov = cov * 252.0
        curr = np.where(np.isfinite(current_weights), current_weights, 0.0)

        x0 = self._benchmark.optimize(mu, cov, policy, asset_metadata, curr, restrictions)
        target_sum = 1.0 - policy.min_cash_buffer
        bounds = self._build_bounds(asset_metadata, policy, restrictions)
        if sum(hi for _, hi in bounds) < target_sum - 1e-9:
            return x0

        gamma = _risk_aversion_for(policy)
        lam_turn = self._turnover_penalty

        def objective(w: NDArray[np.float64]) -> float:
            port_var = float(w @ ann_cov @ w)
            port_ret = float(mu @ w)
            smooth_l1 = float(np.sum(np.sqrt((w - curr) ** 2 + 1e-8)))
            return 0.5 * gamma * port_var - port_ret + lam_turn * smooth_l1

        def gradient(w: NDArray[np.float64]) -> NDArray[np.float64]:
            diff = w - curr
            l1_grad = diff / np.sqrt(diff**2 + 1e-8)
            return np.asarray(gamma * (ann_cov @ w) - mu + lam_turn * l1_grad, dtype=np.float64)

        eq_jac = np.ones(n, dtype=np.float64)
        constraints: list[dict[str, object]] = [
            {
                "type": "eq",
                "fun": lambda w: float(np.sum(w)) - target_sum,
                "jac": lambda _w, g=eq_jac: g,
            }
        ]
        for ac, (lo, hi) in policy.asset_class_bounds.items():
            idxs = [i for i, a in enumerate(asset_metadata) if a.asset_class == ac]
            if not idxs:
                continue
            idx_arr = np.asarray(idxs, dtype=np.intp)
            pos_vec = np.zeros(n, dtype=np.float64)
            pos_vec[idx_arr] = 1.0
            if lo > 0.0:
                constraints.append(
                    {
                        "type": "ineq",
                        "fun": lambda w, k=idx_arr, b=lo: float(np.sum(w[k])) - b,
                        "jac": lambda _w, g=pos_vec: g,
                    }
                )
            if hi < 1.0:
                neg_vec = -pos_vec
                constraints.append(
                    {
                        "type": "ineq",
                        "fun": lambda w, k=idx_arr, b=hi: b - float(np.sum(w[k])),
                        "jac": lambda _w, g=neg_vec: g,
                    }
                )

        result = minimize(
            objective,
            x0,
            method="SLSQP",
            jac=gradient,
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 40, "ftol": 1e-6},
        )
        candidate = np.asarray(result.x, dtype=np.float64) if result.success else x0
        projected = self._projector.project(
            candidate,
            assets=asset_metadata,
            policy=policy,
            restrictions=restrictions,
            current_weights=curr,
            last_compliant_weights=x0,
        )
        return projected.weights

    def _build_bounds(
        self,
        assets: Sequence[Asset],
        policy: ProfilePolicy,
        restrictions: frozenset[str],
    ) -> list[tuple[float, float]]:
        bounds: list[tuple[float, float]] = []
        for asset in assets:
            eligible = (
                is_asset_suitable(asset, policy)
                and not is_asset_restricted(asset, restrictions)
                and asset.asset_class in policy.asset_class_bounds
            )
            bounds.append((0.0, policy.max_single_weight) if eligible else (0.0, 0.0))
        return bounds
