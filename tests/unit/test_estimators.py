"""Unit tests for EWMA and Ledoit-Wolf covariance estimators and no-look-ahead invariant."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from portfolio_ms.domain.models import Asset
from portfolio_ms.domain.protocols import CovarianceEstimator, PriceSource
from portfolio_ms.market.estimators import (
    EwmaCovarianceEstimator,
    LedoitWolfCovarianceEstimator,
    extract_past_returns,
)
from portfolio_ms.market.synthetic import SyntheticMarketGenerator


class _MutatedFuturePriceSource:
    """Wrapper altering prices strictly for step >= cutoff to verify zero look-ahead."""

    def __init__(self, base: PriceSource, cutoff: int) -> None:
        self._base = base
        self._cutoff = cutoff

    def dates(self) -> tuple[date, ...]:
        return self._base.dates()

    def assets(self) -> tuple[Asset, ...]:
        return self._base.assets()

    def asset_ids(self) -> tuple[str, ...]:
        return self._base.asset_ids()

    def prices_at(self, step: int) -> Mapping[str, Decimal]:
        if step >= self._cutoff:
            raise AssertionError(f"look-ahead violation: accessed step {step} >= {self._cutoff}")
        return self._base.prices_at(step)

    def tradable_at(self, step: int) -> Mapping[str, bool]:
        return self._base.tradable_at(step)

    def adv_at(self, step: int) -> Mapping[str, Decimal]:
        return self._base.adv_at(step)

    def total_steps(self) -> int:
        return self._base.total_steps()


@pytest.mark.unit
@pytest.mark.parametrize(
    "estimator",
    [EwmaCovarianceEstimator(decay=0.94), LedoitWolfCovarianceEstimator()],
    ids=["ewma", "ledoit_wolf"],
)
def test_covariance_psd_symmetry_and_edge_cases(estimator: CovarianceEstimator) -> None:
    assert isinstance(estimator, CovarianceEstimator)

    rng = np.random.default_rng(7)
    returns = rng.normal(0.0, 0.015, size=(120, 12))
    # Include a constant zero-variance column to stress-test numerical stability
    returns[:, 0] = 0.0

    cov = estimator.estimate(returns)
    assert cov.shape == (12, 12)
    assert np.all(np.isfinite(cov))
    assert np.allclose(cov, cov.T, atol=1e-12)
    min_eig = float(np.min(np.linalg.eigvalsh(cov)))
    assert min_eig >= -1e-10

    # Short/empty edge cases must remain finite and PSD
    for t_len in (0, 1):
        small_cov = estimator.estimate(returns[:t_len])
        assert small_cov.shape == (12, 12)
        assert float(np.min(np.linalg.eigvalsh(small_cov))) >= -1e-10


@pytest.mark.unit
def test_estimators_have_zero_lookahead() -> None:
    base = SyntheticMarketGenerator(n_assets=10, horizon_days=100, seed=55)
    cutoff = 60
    guarded = _MutatedFuturePriceSource(base, cutoff=cutoff)

    rets_base = extract_past_returns(base, current_step=cutoff, lookback=40)
    rets_guarded = extract_past_returns(guarded, current_step=cutoff, lookback=40)
    assert rets_base.shape == (40, 10)
    assert np.array_equal(rets_base, rets_guarded)

    for est in (EwmaCovarianceEstimator(), LedoitWolfCovarianceEstimator()):
        cov_a = est.estimate(rets_base)
        cov_b = est.estimate(rets_guarded)
        assert np.array_equal(cov_a, cov_b)
