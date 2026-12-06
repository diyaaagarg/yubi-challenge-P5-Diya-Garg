"""Positive-semidefinite covariance estimators with strict no-look-ahead return extraction.

Implements RiskMetrics EWMA (lambda=0.94) and analytical Ledoit-Wolf shrinkage
to scaled identity, both conforming to :class:`CovarianceEstimator`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from portfolio_ms.domain.protocols import PriceSource


def _project_psd(matrix: NDArray[np.float64], min_eig: float = 1e-10) -> NDArray[np.float64]:
    """Symmetrize a covariance matrix and floor eigenvalues to guarantee PSD."""
    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, min_eig)
    reconstructed = (eigvecs * clipped) @ eigvecs.T
    return np.asarray(0.5 * (reconstructed + reconstructed.T), dtype=np.float64)


def _validate_returns_matrix(returns: NDArray[np.float64]) -> NDArray[np.float64]:
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"returns must be 2D (T x N), got shape {arr.shape}")
    if arr.shape[1] < 1:
        raise ValueError("returns must contain at least one asset column")
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns contains NaN or infinite values")
    return arr


def extract_past_returns(
    price_source: PriceSource,
    *,
    current_step: int,
    lookback: int,
) -> NDArray[np.float64]:
    """Compute historical log returns strictly using prices from steps < current_step.

    Steps ``>= current_step`` are never accessed, enforcing the no-look-ahead invariant.
    """
    if current_step < 0:
        raise ValueError("current_step must be non-negative")
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    asset_ids = price_source.asset_ids()
    n_assets = len(asset_ids)
    if current_step < 2:
        return np.zeros((0, n_assets), dtype=np.float64)

    # Strict upper bound: current_step - 1 (inclusive), so current_step is never read.
    start_step = max(0, current_step - lookback - 1)
    end_exclusive = min(current_step, price_source.total_steps())
    if end_exclusive - start_step < 2:
        return np.zeros((0, n_assets), dtype=np.float64)

    price_rows: list[list[float]] = []
    for step in range(start_step, end_exclusive):
        p_map = price_source.prices_at(step)
        price_rows.append([float(p_map[aid]) for aid in asset_ids])

    prices = np.asarray(price_rows, dtype=np.float64)
    safe_prev = np.where(prices[:-1] > 0.0, prices[:-1], 1.0)
    safe_curr = np.where(prices[1:] > 0.0, prices[1:], safe_prev)
    valid = (prices[:-1] > 0.0) & (prices[1:] > 0.0)
    log_rets = np.where(valid, np.log(safe_curr / safe_prev), 0.0)
    return np.asarray(log_rets, dtype=np.float64)


class EwmaCovarianceEstimator:
    """RiskMetrics exponentially weighted moving average covariance estimator."""

    def __init__(self, decay: float = 0.94, min_eigenvalue: float = 1e-10) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError("EWMA decay must be strictly between 0 and 1")
        self._decay = decay
        self._min_eig = min_eigenvalue

    def estimate(self, returns: NDArray[np.float64]) -> NDArray[np.float64]:
        """Estimate (N x N) PSD covariance using exponential decay weights."""
        arr = _validate_returns_matrix(returns)
        t_obs, n_assets = arr.shape
        if t_obs == 0:
            return np.asarray(1e-4 * np.eye(n_assets, dtype=np.float64), dtype=np.float64)
        if t_obs == 1:
            cov = np.outer(arr[0], arr[0]) + 1e-6 * np.eye(n_assets, dtype=np.float64)
            return _project_psd(cov, self._min_eig)

        exponents = np.arange(t_obs - 1, -1, -1, dtype=np.float64)
        weights = (1.0 - self._decay) * (self._decay**exponents)
        weights /= np.sum(weights)

        mean = weights @ arr
        centered = arr - mean
        cov = (centered * weights[:, None]).T @ centered
        return _project_psd(cov, self._min_eig)


class LedoitWolfCovarianceEstimator:
    """Analytical Ledoit-Wolf shrinkage estimator toward scaled identity matrix."""

    def __init__(self, min_eigenvalue: float = 1e-10) -> None:
        self._min_eig = min_eigenvalue

    def estimate(self, returns: NDArray[np.float64]) -> NDArray[np.float64]:
        """Estimate (N x N) PSD covariance with optimal analytical shrinkage."""
        arr = _validate_returns_matrix(returns)
        t_obs, n_assets = arr.shape
        if t_obs <= 1:
            return np.asarray(1e-4 * np.eye(n_assets, dtype=np.float64), dtype=np.float64)

        centered = arr - np.mean(arr, axis=0, keepdims=True)
        sample_cov = (centered.T @ centered) / float(t_obs)
        mu = float(np.trace(sample_cov)) / float(n_assets)
        target = mu * np.eye(n_assets, dtype=np.float64)

        sq_norms = np.sum(centered**2, axis=1)
        quad_terms = np.sum((centered @ sample_cov) * centered, axis=1)
        frob_sq = float(np.sum(sample_cov**2))
        phi = float(np.mean(sq_norms**2 - 2.0 * quad_terms + frob_sq)) / float(t_obs)
        gamma = float(np.sum((sample_cov - target) ** 2))

        shrinkage = 0.0 if gamma <= 1e-16 else float(np.clip(phi / gamma, 0.0, 1.0))
        shrunk = (1.0 - shrinkage) * sample_cov + shrinkage * target
        return _project_psd(shrunk, self._min_eig)
