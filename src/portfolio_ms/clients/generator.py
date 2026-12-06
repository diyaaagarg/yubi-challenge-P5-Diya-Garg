"""Seeded generator for heterogeneous client accounts, cash flows, and life events.

SOLID (S - Single Responsibility): Generates valid, feasible ClientAccount mandates
parameterized by Settings and an asset universe without side effects.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

import numpy as np

from portfolio_ms.app.config import Settings
from portfolio_ms.domain.models import (
    Asset,
    CashFlowEvent,
    ClientAccount,
    LifeEvent,
    ProfilePolicy,
    RiskProfile,
)
from portfolio_ms.domain.money import to_money

_ORDERED_PROFILES: tuple[RiskProfile, ...] = (
    RiskProfile.CONSERVATIVE,
    RiskProfile.MODERATE,
    RiskProfile.BALANCED,
    RiskProfile.GROWTH,
    RiskProfile.AGGRESSIVE,
)


def _universe_tokens(assets: Sequence[Asset]) -> tuple[list[str], list[str], list[str]]:
    tickers = sorted({a.id for a in assets})
    sectors = sorted({a.sector for a in assets})
    esg_flags = sorted({flag for a in assets for flag in a.esg_flags})
    return tickers, sectors, esg_flags


def _remains_feasible(
    candidate_restrictions: frozenset[str],
    assets: Sequence[Asset],
    policies: Sequence[ProfilePolicy],
) -> bool:
    """Verify every required AssetClass has enough eligible assets to meet policy bounds."""
    for policy in policies:
        total_max_capacity = 0.0
        for asset_class, (min_w, max_w) in policy.asset_class_bounds.items():
            eligible_count = sum(
                1
                for a in assets
                if a.asset_class == asset_class
                and a.risk_rating <= policy.max_risk_rating
                and a.id not in candidate_restrictions
                and a.sector not in candidate_restrictions
                and not (a.esg_flags & candidate_restrictions)
            )
            class_capacity = eligible_count * policy.max_single_weight
            if class_capacity < min_w - 1e-9:
                return False
            total_max_capacity += min(max_w, class_capacity)
        if total_max_capacity + policy.min_cash_buffer < 1.0 - 1e-9:
            return False
    return True


class ClientUniverseGenerator:
    """Produces a deterministic, diverse population of ClientAccount mandates."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def generate(
        self,
        assets: Sequence[Asset],
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[ClientAccount, ...]:
        """Generate ``settings.n_clients`` distinct clients across all 5 risk profiles."""
        if not assets:
            raise ValueError("assets universe must not be empty")
        generator = np.random.default_rng(self._settings.seed + 101) if rng is None else rng
        n_clients = self._settings.n_clients
        profiles = self._assign_profiles(n_clients, generator)
        tickers, sectors, esg_flags = _universe_tokens(assets)
        token_pool = tickers + sectors + esg_flags

        accounts: list[ClientAccount] = []
        for idx in range(n_clients):
            profile = profiles[idx]
            initial_cash = self._sample_initial_capital(generator)
            life_events, relevant_profiles = self._build_life_events(
                idx, profile, token_pool, assets, generator
            )
            restrictions = self._sample_restrictions(
                token_pool, assets, relevant_profiles, generator
            )
            # Filter any life event restriction additions that would break feasibility
            validated_events = self._sanitize_life_events(
                life_events, restrictions, assets, relevant_profiles
            )
            cash_flows = self._build_cash_flows(idx, float(initial_cash), generator)
            accounts.append(
                ClientAccount(
                    id=f"CLIENT_{idx + 1:03d}",
                    profile=profile,
                    restrictions=restrictions,
                    cash=initial_cash,
                    positions={},
                    cash_flow_schedule=cash_flows,
                    life_events=validated_events,
                )
            )
        return tuple(accounts)

    def _assign_profiles(self, n_clients: int, rng: np.random.Generator) -> list[RiskProfile]:
        weights = np.array([0.15, 0.25, 0.30, 0.20, 0.10], dtype=np.float64)
        base: list[RiskProfile] = []
        if n_clients >= len(_ORDERED_PROFILES):
            base.extend(_ORDERED_PROFILES)
        remaining = n_clients - len(base)
        if remaining > 0:
            sampled = rng.choice(len(_ORDERED_PROFILES), size=remaining, p=weights)
            base.extend(_ORDERED_PROFILES[int(i)] for i in sampled)
        rng.shuffle(base)
        return base

    def _sample_initial_capital(self, rng: np.random.Generator) -> Decimal:
        raw = float(np.exp(rng.normal(13.1, 0.85)))
        clamped = float(np.clip(raw, 50_000.0, 25_000_000.0))
        return to_money(clamped, "cash")

    def _sample_restrictions(
        self,
        token_pool: list[str],
        assets: Sequence[Asset],
        policies: list[ProfilePolicy],
        rng: np.random.Generator,
    ) -> frozenset[str]:
        target_count = int(rng.integers(0, min(4, len(token_pool)) + 1))
        chosen: set[str] = set()
        perm = rng.permutation(len(token_pool))
        for pos in perm:
            if len(chosen) >= target_count:
                break
            candidate = frozenset(chosen | {token_pool[int(pos)]})
            if _remains_feasible(candidate, assets, policies):
                chosen.add(token_pool[int(pos)])
        return frozenset(chosen)

    def _build_life_events(
        self,
        idx: int,
        initial_profile: RiskProfile,
        token_pool: list[str],
        assets: Sequence[Asset],
        rng: np.random.Generator,
    ) -> tuple[list[LifeEvent], list[ProfilePolicy]]:
        horizon = self._settings.horizon_days
        policies = [self._settings.profile_policies[initial_profile]]
        events: list[LifeEvent] = []
        if horizon < 10:
            return events, policies

        p_idx = _ORDERED_PROFILES.index(initial_profile)
        # Ensure deterministic coverage of both downgrades and upgrades across universe
        if (idx % 4 == 0 and p_idx > 0) or (p_idx == len(_ORDERED_PROFILES) - 1 and idx % 2 == 0):
            new_p = _ORDERED_PROFILES[p_idx - 1]
            day = int(rng.integers(max(2, horizon // 4), max(3, (3 * horizon) // 4)))
            events.append(
                LifeEvent(
                    day_index=day,
                    new_profile=new_p,
                    reason="scheduled risk-profile downgrade",
                )
            )
            policies.append(self._settings.profile_policies[new_p])
        elif idx % 4 == 1 and p_idx < len(_ORDERED_PROFILES) - 1:
            new_p = _ORDERED_PROFILES[p_idx + 1]
            day = int(rng.integers(max(2, horizon // 4), max(3, (3 * horizon) // 4)))
            events.append(
                LifeEvent(
                    day_index=day,
                    new_profile=new_p,
                    reason="scheduled risk-profile upgrade",
                )
            )
            policies.append(self._settings.profile_policies[new_p])

        if idx % 3 == 0 and token_pool:
            day = int(rng.integers(max(2, horizon // 5), max(3, (4 * horizon) // 5)))
            tok = token_pool[int(rng.integers(0, len(token_pool)))]
            if _remains_feasible(frozenset({tok}), assets, policies):
                events.append(
                    LifeEvent(
                        day_index=day,
                        add_restrictions=frozenset({tok}),
                        reason="mid-horizon client restriction update",
                    )
                )

        events.sort(key=lambda e: e.day_index)
        return events, policies

    def _sanitize_life_events(
        self,
        events: list[LifeEvent],
        initial_restrictions: frozenset[str],
        assets: Sequence[Asset],
        policies: list[ProfilePolicy],
    ) -> tuple[LifeEvent, ...]:
        running = set(initial_restrictions)
        cleaned: list[LifeEvent] = []
        for event in events:
            add_ok = frozenset(
                tok
                for tok in event.add_restrictions
                if _remains_feasible(frozenset(running | {tok}), assets, policies)
            )
            rem_ok = frozenset(tok for tok in event.remove_restrictions if tok not in add_ok)
            running.update(add_ok)
            running.difference_update(rem_ok)
            if event.new_profile is not None or add_ok or rem_ok:
                cleaned.append(
                    LifeEvent(
                        day_index=event.day_index,
                        new_profile=event.new_profile,
                        add_restrictions=add_ok,
                        remove_restrictions=rem_ok,
                        reason=event.reason,
                    )
                )
        return tuple(cleaned)

    def _build_cash_flows(
        self, idx: int, initial_cash: float, rng: np.random.Generator
    ) -> tuple[CashFlowEvent, ...]:
        horizon = self._settings.horizon_days
        events: list[CashFlowEvent] = []
        # Monthly SIP deposits for ~60% of clients
        if idx % 5 in {0, 1, 2} and horizon >= 21:
            sip_amt = to_money(max(250.0, initial_cash * float(rng.uniform(0.004, 0.015))))
            for day in range(21, horizon, 21):
                events.append(CashFlowEvent(day_index=day, amount=sip_amt))

        # Moderate one-off withdrawal
        if idx % 3 == 1 and horizon >= 60:
            w_day = int(rng.integers(30, horizon - 10))
            w_amt = to_money(-max(500.0, initial_cash * float(rng.uniform(0.03, 0.08))))
            events.append(CashFlowEvent(day_index=w_day, amount=w_amt))

        # One or two LARGE withdrawals on a subset of accounts (stress-testing liquidity)
        if idx in {3, 17, 35} and horizon >= 90:
            large_day = min(horizon - 5, 180 + idx * 5)
            large_amt = to_money(-initial_cash * float(rng.uniform(0.20, 0.30)))
            events.append(CashFlowEvent(day_index=large_day, amount=large_amt))

        events.sort(key=lambda e: e.day_index)
        return tuple(events)
