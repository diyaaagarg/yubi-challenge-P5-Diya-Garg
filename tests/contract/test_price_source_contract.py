"""Liskov Substitution contract tests for all registered PriceSource implementations."""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from portfolio_ms.app.bootstrap import build_price_source_registry
from portfolio_ms.domain.protocols import PriceSource


def _make_synthetic() -> PriceSource:
    reg = build_price_source_registry()
    return reg.create(
        "synthetic",
        n_assets=15,
        horizon_days=30,
        rng=np.random.default_rng(123),
    )


def _make_csv() -> PriceSource:
    reg = build_price_source_registry()
    return reg.create(
        "csv",
        Path("data/sample_prices.csv"),
        metadata_path=Path("data/sample_assets.csv"),
    )


@pytest.mark.contract
@pytest.mark.parametrize("factory", [_make_synthetic, _make_csv], ids=["synthetic", "csv"])
def test_price_source_contract(factory: Callable[[], PriceSource]) -> None:
    src_a = factory()
    src_b = factory()
    assert isinstance(src_a, PriceSource)

    dates = src_a.dates()
    asset_ids = src_a.asset_ids()
    assets = src_a.assets()
    steps = src_a.total_steps()

    assert steps > 0
    assert len(dates) == steps
    assert len(asset_ids) > 0
    assert tuple(a.id for a in assets) == asset_ids

    # Strictly monotonic dates
    for i in range(1, len(dates)):
        assert dates[i] > dates[i - 1]

    # Positive prices for tradable assets, consistent keys, and determinism
    for step in range(steps):
        p_a = src_a.prices_at(step)
        p_b = src_b.prices_at(step)
        tradable = src_a.tradable_at(step)
        adv = src_a.adv_at(step)

        assert tuple(p_a.keys()) == asset_ids or set(p_a.keys()) == set(asset_ids)
        assert set(tradable.keys()) == set(asset_ids)
        assert set(adv.keys()) == set(asset_ids)
        assert p_a == p_b
        assert adv == src_b.adv_at(step)

        for aid in asset_ids:
            if tradable[aid]:
                assert p_a[aid] > Decimal("0.00")
                assert adv[aid] >= Decimal("0.00")
