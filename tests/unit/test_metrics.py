"""Unit tests verifying CAGR, Vol, Sharpe, Sortino, MaxDD, Calmar, and TWR math."""

from __future__ import annotations

import math

import numpy as np
import pytest

from portfolio_ms.reporting.metrics import compute_return_metrics, compute_twr_returns
from portfolio_ms.reporting.stats import bootstrap_ci, paired_bootstrap_test


@pytest.mark.unit
def test_twr_and_return_metrics_match_hand_computed_values() -> None:
    # Day 0: NAV=100; Day 1: NAV=110 (flow=0 -> +10%);
    # Day 2: deposit +100, NAV=198 -> (198 - 100) / 110 - 1 = 98/110 - 1
    # Wait: pick clean exact returns: +10% on day 1, -10% on day 2 after +100 deposit!
    # Day 1 NAV = 110 -> +0.10. Day 2 before flow = 110 * 0.90 = 99, +100 flow => NAV = 199.
    navs = [100.0, 110.0, 199.0]
    flows = [100.0, 0.0, 100.0]
    rets = compute_twr_returns(navs, flows)
    assert np.allclose(rets, np.array([0.10, -0.10]), atol=1e-12)

    # Hand-computed values on [+0.10, -0.10] with rf=0.0:
    # Wealth = 1.10 * 0.90 = 0.99; CAGR = 0.99^(252/2) - 1
    # Sample std = sqrt((0.10^2 + (-0.10)^2) / 1) = sqrt(0.02) = 0.1414213562...
    # Ann vol = sqrt(0.02) * sqrt(252), mean = 0 -> Sharpe = 0.0
    # Max DD: peak 1.10 -> trough 0.99 -> (1.10 - 0.99) / 1.10 = 0.10
    metrics = compute_return_metrics(rets, annual_rf=0.0, target_volatility=0.50)
    expected_cagr = (0.99 ** (252.0 / 2.0)) - 1.0
    expected_vol = math.sqrt(0.02) * math.sqrt(252.0)

    assert math.isclose(metrics["cagr"], expected_cagr, rel_tol=1e-9)
    assert math.isclose(metrics["ann_vol"], expected_vol, rel_tol=1e-9)
    assert math.isclose(metrics["sharpe"], 0.0, abs_tol=1e-12)
    assert math.isclose(metrics["max_drawdown"], 0.10, rel_tol=1e-9)
    assert math.isclose(metrics["calmar"], expected_cagr / 0.10, rel_tol=1e-9)

    # Positive steady return series with one small down day -> positive Sharpe & Sortino
    steady = np.full(20, 0.002, dtype=np.float64)
    steady[0] = -0.001
    m_pos = compute_return_metrics(steady, annual_rf=0.0)
    assert m_pos["sharpe"] > 0.0
    assert m_pos["sortino"] > m_pos["sharpe"]
    assert m_pos["max_drawdown"] < 0.002


@pytest.mark.unit
def test_bootstrap_ci_and_paired_significance() -> None:
    active = [1.2 + 0.05 * i for i in range(20)]
    baseline = [0.6 + 0.05 * i for i in range(20)]
    ci = bootstrap_ci(active, n_resamples=500, seed=42)
    assert ci.ci_low <= ci.mean <= ci.ci_high

    sig = paired_bootstrap_test(
        active, baseline, baseline_name="StaticBH", n_resamples=500, seed=42
    )
    assert sig.mean_diff > 0.5
    assert sig.is_significant
    assert sig.p_value_one_sided == 0.0
