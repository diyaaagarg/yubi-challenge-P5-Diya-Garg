"""Unit tests for seeded 50-client universe generation, restrictions, and life events."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from portfolio_ms.app.config import load_settings
from portfolio_ms.clients.generator import ClientUniverseGenerator
from portfolio_ms.domain.models import RiskProfile
from portfolio_ms.market.synthetic import SyntheticMarketGenerator

_ORDERED_PROFILES: tuple[RiskProfile, ...] = (
    RiskProfile.CONSERVATIVE,
    RiskProfile.MODERATE,
    RiskProfile.BALANCED,
    RiskProfile.GROWTH,
    RiskProfile.AGGRESSIVE,
)


@pytest.mark.unit
def test_client_universe_generator_diversity_and_validity() -> None:
    settings = load_settings(Path("config.yaml"))
    market = SyntheticMarketGenerator(
        n_assets=settings.n_assets,
        horizon_days=settings.horizon_days,
        seed=settings.seed,
    )
    assets = market.assets()
    generator = ClientUniverseGenerator(settings)
    clients = generator.generate(assets, rng=np.random.default_rng(settings.seed + 1))

    assert len(clients) == 50
    client_ids = {c.id for c in clients}
    assert len(client_ids) == 50

    # Every RiskProfile represented
    profiles_seen = {c.profile for c in clients}
    assert profiles_seen == set(RiskProfile)

    # Distinct initial capitals
    capitals = {c.cash for c in clients}
    assert len(capitals) >= 40

    # All restrictions belong to universe identifiers/sectors/esg_flags
    valid_tokens = (
        {a.id for a in assets}
        | {a.sector for a in assets}
        | {flag for a in assets for flag in a.esg_flags}
    )
    for client in clients:
        assert client.restrictions.issubset(valid_tokens)
        for le in client.life_events:
            assert le.add_restrictions.issubset(valid_tokens)
            assert le.remove_restrictions.issubset(valid_tokens)

    # Cash flows include deposits (SIP) and large withdrawals
    all_flows = [cf for c in clients for cf in c.cash_flow_schedule]
    assert any(cf.amount > 0 for cf in all_flows)
    assert any(cf.amount < 0 for cf in all_flows)
    assert any(
        float(-cf.amount) >= 0.15 * float(c.cash)
        for c in clients
        for cf in c.cash_flow_schedule
        if cf.amount < 0
    )

    # Scheduled life events include both profile upgrades and downgrades + restriction changes
    upgrades = 0
    downgrades = 0
    restriction_changes = 0
    for c in clients:
        for le in c.life_events:
            if le.new_profile is not None:
                if _ORDERED_PROFILES.index(le.new_profile) > _ORDERED_PROFILES.index(c.profile):
                    upgrades += 1
                elif _ORDERED_PROFILES.index(le.new_profile) < _ORDERED_PROFILES.index(c.profile):
                    downgrades += 1
            if le.add_restrictions or le.remove_restrictions:
                restriction_changes += 1
    assert upgrades >= 1
    assert downgrades >= 1
    assert restriction_changes >= 1


@pytest.mark.unit
def test_client_universe_generator_determinism_by_seed() -> None:
    settings = load_settings(Path("config.yaml"))
    assets = SyntheticMarketGenerator(n_assets=20, horizon_days=120, seed=11).assets()
    gen = ClientUniverseGenerator(settings)

    run1 = gen.generate(assets, rng=np.random.default_rng(777))
    run2 = gen.generate(assets, rng=np.random.default_rng(777))
    run3 = gen.generate(assets, rng=np.random.default_rng(888))

    assert run1 == run2
    assert run1 != run3
