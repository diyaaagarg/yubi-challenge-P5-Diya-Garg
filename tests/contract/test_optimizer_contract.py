"""Liskov Substitution contract tests for all registered Optimizer strategies."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from portfolio_ms.app.config import load_settings
from portfolio_ms.compliance.projection import is_asset_restricted, is_asset_suitable
from portfolio_ms.domain.models import RiskProfile
from portfolio_ms.domain.protocols import Optimizer
from portfolio_ms.market.synthetic import SyntheticMarketGenerator
from portfolio_ms.optimization.registry import build_optimizer_registry

_REGISTRY = build_optimizer_registry()


@pytest.mark.contract
@pytest.mark.parametrize("optimizer_name", _REGISTRY.keys())
@pytest.mark.parametrize(
    "profile",
    [RiskProfile.CONSERVATIVE, RiskProfile.BALANCED, RiskProfile.AGGRESSIVE],
)
def test_optimizer_contract_compliance_determinism_and_singular_cov(
    optimizer_name: str, profile: RiskProfile
) -> None:
    settings = load_settings(Path("config.yaml"))
    policy = settings.profile_policies[profile]
    market = SyntheticMarketGenerator(n_assets=20, horizon_days=20, seed=42)
    assets = market.assets()
    n = len(assets)
    restrictions = frozenset({"FOSSIL_FUEL"})

    opt = _REGISTRY.create(optimizer_name)
    assert isinstance(opt, Optimizer)

    rng = np.random.default_rng(123)
    mu = rng.normal(0.06, 0.04, size=n)
    # Construct a deliberately singular rank-2 covariance matrix
    factor = rng.normal(0.0, 0.015, size=(n, 2))
    singular_cov = factor @ factor.T
    singular_cov[0, :] = 0.0
    singular_cov[:, 0] = 0.0
    curr_w = np.zeros(n, dtype=np.float64)

    w1 = opt.optimize(mu, singular_cov, policy, assets, curr_w, restrictions)
    w2 = opt.optimize(mu, singular_cov, policy, assets, curr_w, restrictions)

    assert w1.shape == (n,)
    assert np.all(np.isfinite(w1))
    # Determinism
    assert np.array_equal(w1, w2)
    # Long-only and single-weight bounded
    assert np.all(w1 >= -1e-9)
    assert np.all(w1 <= policy.max_single_weight + 1e-6)
    # Sum equals 1 - min_cash_buffer
    assert np.isclose(np.sum(w1), 1.0 - policy.min_cash_buffer, atol=1e-6)

    # Restricted and unsuitable assets receive zero weight
    for i, asset in enumerate(assets):
        if not is_asset_suitable(asset, policy) or is_asset_restricted(asset, restrictions):
            assert w1[i] <= 1e-9

    # Asset-class bounds respected
    for ac, (lo, hi) in policy.asset_class_bounds.items():
        cls_w = sum(float(w1[i]) for i, a in enumerate(assets) if a.asset_class == ac)
        assert lo - 1e-6 <= cls_w <= hi + 1e-6
