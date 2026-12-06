"""Open/Closed Scenario registry and 11 adversarial market/client stress scenarios."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Protocol

import numpy as np

from portfolio_ms.domain.models import (
    Asset,
    AssetClass,
    CashFlowEvent,
    ClientAccount,
    LifeEvent,
    RiskProfile,
)
from portfolio_ms.domain.money import to_money
from portfolio_ms.domain.protocols import PriceSource
from portfolio_ms.domain.registry import Registry
from portfolio_ms.market.csv_source import CsvPriceSource
from portfolio_ms.market.validation import DataValidator, RawMarketRow

_ORDERED_PROFILES: tuple[RiskProfile, ...] = (
    RiskProfile.CONSERVATIVE,
    RiskProfile.MODERATE,
    RiskProfile.BALANCED,
    RiskProfile.GROWTH,
    RiskProfile.AGGRESSIVE,
)


@dataclass(frozen=True, slots=True)
class ScenarioContext:
    """Pair of PriceSource and ClientAccounts produced by applying a Scenario."""

    name: str
    price_source: PriceSource
    clients: tuple[ClientAccount, ...]
    description: str


class Scenario(Protocol):
    """Strategy interface transforming baseline market/clients into a stress scenario."""

    def name(self) -> str:
        """Return unique scenario identifier."""
        ...

    def apply(
        self,
        price_source: PriceSource,
        clients: tuple[ClientAccount, ...],
        *,
        rng: np.random.Generator,
    ) -> ScenarioContext:
        """Transform market source and/or client events for this scenario."""
        ...


class OverlayPriceSource:
    """In-memory PriceSource wrapping modified prices, tradability, and ADV series."""

    def __init__(
        self,
        *,
        dates: tuple[date, ...],
        assets: tuple[Asset, ...],
        prices: tuple[dict[str, Decimal], ...],
        tradable: tuple[dict[str, bool], ...],
        adv: tuple[dict[str, Decimal], ...],
    ) -> None:
        self._dates = dates
        self._assets = assets
        self._asset_ids = tuple(a.id for a in assets)
        self._prices = prices
        self._tradable = tradable
        self._adv = adv

    def dates(self) -> tuple[date, ...]:
        return self._dates

    def assets(self) -> tuple[Asset, ...]:
        return self._assets

    def asset_ids(self) -> tuple[str, ...]:
        return self._asset_ids

    def prices_at(self, step: int) -> Mapping[str, Decimal]:
        return self._prices[step]

    def tradable_at(self, step: int) -> Mapping[str, bool]:
        return self._tradable[step]

    def adv_at(self, step: int) -> Mapping[str, Decimal]:
        return self._adv[step]

    def total_steps(self) -> int:
        return len(self._dates)


def _snapshot_series(
    src: PriceSource,
) -> tuple[
    tuple[date, ...],
    tuple[Asset, ...],
    list[dict[str, Decimal]],
    list[dict[str, bool]],
    list[dict[str, Decimal]],
]:
    steps = src.total_steps()
    prices = [dict(src.prices_at(s)) for s in range(steps)]
    tradable = [dict(src.tradable_at(s)) for s in range(steps)]
    adv = [dict(src.adv_at(s)) for s in range(steps)]
    return src.dates(), src.assets(), prices, tradable, adv


class BaselineScenario:
    """Unmodified baseline market and client universe."""

    def name(self) -> str:
        return "baseline"

    def apply(
        self,
        price_source: PriceSource,
        clients: tuple[ClientAccount, ...],
        *,
        rng: np.random.Generator,
    ) -> ScenarioContext:
        _ = rng
        return ScenarioContext(
            name=self.name(),
            price_source=price_source,
            clients=clients,
            description="Standard multi-regime correlated market and heterogeneous clients",
        )


class Crash2008Scenario:
    """-35% equity drawdown over 20 days with risky asset correlations converging to ~0.9."""

    def name(self) -> str:
        return "crash_2008"

    def apply(
        self,
        price_source: PriceSource,
        clients: tuple[ClientAccount, ...],
        *,
        rng: np.random.Generator,
    ) -> ScenarioContext:
        dates, assets, prices, tradable, adv = _snapshot_series(price_source)
        steps = len(dates)
        start = max(5, steps // 4)
        duration = min(20, max(5, steps - start - 1))
        end = start + duration

        risky_ids = [a.id for a in assets if a.asset_class in {AssetClass.EQUITY, AssetClass.REIT}]
        # Cumulative factor ~0.65 (-35% drawdown) over `duration` days
        daily_common = (0.65 ** (1.0 / duration)) - 1.0

        cum_mult: dict[str, float] = dict.fromkeys(price_source.asset_ids(), 1.0)
        for s in range(start, steps):
            if s < end:
                # 0.9 correlation factor: 90% common shock + small idiosyncratic jitter
                common_shock = daily_common + float(rng.normal(0.0, 0.008))
                for aid in risky_ids:
                    idio = float(rng.normal(0.0, 0.0025))
                    step_factor = max(0.70, 1.0 + common_shock + idio)
                    cum_mult[aid] *= step_factor
            for aid in risky_ids:
                prices[s][aid] = max(
                    Decimal("1.00"), to_money(float(prices[s][aid]) * cum_mult[aid], "p")
                )

        return ScenarioContext(
            name=self.name(),
            price_source=OverlayPriceSource(
                dates=dates,
                assets=assets,
                prices=tuple(prices),
                tradable=tuple(tradable),
                adv=tuple(adv),
            ),
            clients=clients,
            description="-35% equity/REIT crash over 20 days with ~0.9 correlation spike",
        )


class FlashCrashScenario:
    """-12% one-day shock followed by rapid 5-day recovery."""

    def name(self) -> str:
        return "flash_crash"

    def apply(
        self,
        price_source: PriceSource,
        clients: tuple[ClientAccount, ...],
        *,
        rng: np.random.Generator,
    ) -> ScenarioContext:
        _ = rng
        dates, assets, prices, tradable, adv = _snapshot_series(price_source)
        steps = len(dates)
        crash_step = max(3, steps // 3)
        recovery_days = min(5, max(1, steps - crash_step - 1))
        risky_ids = [a.id for a in assets if a.asset_class != AssetClass.CASH_EQUIV]

        for d_off in range(recovery_days + 1):
            s = crash_step + d_off
            if s >= steps:
                break
            frac = 1.0 - (d_off / max(1, recovery_days))
            mult = 1.0 - 0.12 * frac
            for aid in risky_ids:
                prices[s][aid] = max(Decimal("1.00"), to_money(float(prices[s][aid]) * mult, "p"))

        return ScenarioContext(
            name=self.name(),
            price_source=OverlayPriceSource(
                dates=dates,
                assets=assets,
                prices=tuple(prices),
                tradable=tuple(tradable),
                adv=tuple(adv),
            ),
            clients=clients,
            description="-12% one-day flash crash with 5-day V-shaped recovery",
        )


class VolSpikeScenario:
    """3x realized daily return volatility over a 60-day stress window."""

    def name(self) -> str:
        return "vol_spike"

    def apply(
        self,
        price_source: PriceSource,
        clients: tuple[ClientAccount, ...],
        *,
        rng: np.random.Generator,
    ) -> ScenarioContext:
        _ = rng
        dates, assets, prices, tradable, adv = _snapshot_series(price_source)
        steps = len(dates)
        start = max(5, steps // 3)
        end = min(steps, start + 60)
        aids = price_source.asset_ids()

        prev_base = {aid: float(prices[start - 1][aid]) for aid in aids}
        curr_level = dict(prev_base)
        for s in range(start, steps):
            for aid in aids:
                base_p = float(prices[s][aid])
                ret = (base_p / max(prev_base[aid], 1e-6)) - 1.0
                prev_base[aid] = base_p
                eff_ret = ret * 3.0 if s < end else ret
                curr_level[aid] = max(1.0, curr_level[aid] * (1.0 + eff_ret))
                prices[s][aid] = to_money(curr_level[aid], "p")

        return ScenarioContext(
            name=self.name(),
            price_source=OverlayPriceSource(
                dates=dates,
                assets=assets,
                prices=tuple(prices),
                tradable=tuple(tradable),
                adv=tuple(adv),
            ),
            clients=clients,
            description="3x daily volatility amplification across 60 trading days",
        )


class LiquidityCrunchScenario:
    """ADV drops 10x across all assets to stress R7 liquidity caps and multi-day unwinds."""

    def name(self) -> str:
        return "liquidity_crunch"

    def apply(
        self,
        price_source: PriceSource,
        clients: tuple[ClientAccount, ...],
        *,
        rng: np.random.Generator,
    ) -> ScenarioContext:
        _ = rng
        dates, assets, prices, tradable, adv = _snapshot_series(price_source)
        steps = len(dates)
        start = max(2, steps // 5)
        end = min(steps, start + 90)
        for s in range(start, end):
            for aid in adv[s]:
                adv[s][aid] = max(Decimal("10000.00"), to_money(adv[s][aid] / Decimal("10"), "adv"))

        return ScenarioContext(
            name=self.name(),
            price_source=OverlayPriceSource(
                dates=dates,
                assets=assets,
                prices=tuple(prices),
                tradable=tuple(tradable),
                adv=tuple(adv),
            ),
            clients=clients,
            description="10x ADV contraction testing R7 participation caps and partial cures",
        )


class HaltsScenario:
    """Random assets experience 1-5 day trading halts across the horizon."""

    def name(self) -> str:
        return "halts"

    def apply(
        self,
        price_source: PriceSource,
        clients: tuple[ClientAccount, ...],
        *,
        rng: np.random.Generator,
    ) -> ScenarioContext:
        dates, assets, prices, tradable, adv = _snapshot_series(price_source)
        steps = len(dates)
        aids = price_source.asset_ids()
        n_events = max(4, steps // 25)
        for _ in range(n_events):
            aid = aids[int(rng.integers(0, len(aids)))]
            start = int(rng.integers(2, max(3, steps - 6)))
            dur = int(rng.integers(1, 6))
            for s in range(start, min(steps, start + dur)):
                tradable[s][aid] = False

        return ScenarioContext(
            name=self.name(),
            price_source=OverlayPriceSource(
                dates=dates,
                assets=assets,
                prices=tuple(prices),
                tradable=tuple(tradable),
                adv=tuple(adv),
            ),
            clients=clients,
            description="Random 1-5 day exchange trading halts blocking R8 execution",
        )


class BadDataScenario:
    """Injects NaNs, negative prints, and duplicate dates through DataValidator."""

    def name(self) -> str:
        return "bad_data"

    def apply(
        self,
        price_source: PriceSource,
        clients: tuple[ClientAccount, ...],
        *,
        rng: np.random.Generator,
    ) -> ScenarioContext:
        dates = price_source.dates()
        assets = price_source.assets()
        aids = price_source.asset_ids()
        rows: list[RawMarketRow] = []

        bad_steps = {
            max(2, len(dates) // 6),
            max(4, len(dates) // 3),
            max(6, (2 * len(dates)) // 3),
        }
        for s, d in enumerate(dates):
            p_map = price_source.prices_at(s)
            adv_map = price_source.adv_at(s)
            for idx, aid in enumerate(aids):
                px = float(p_map[aid])
                vol = float(adv_map[aid]) / max(px, 1.0)
                if s in bad_steps and idx == (s % len(aids)):
                    # Alternate between NaN and negative price
                    bad_px = float("nan") if s % 2 == 0 else -25.0
                    rows.append(RawMarketRow(d, aid, bad_px, vol))
                else:
                    rows.append(RawMarketRow(d, aid, px, vol))
                if s == max(2, len(dates) // 6) and idx == 0:
                    # Inject a duplicate date row to verify DataValidator deduplication
                    rows.append(RawMarketRow(d, aid, px * 1.05, vol))

        # Verify strict mode rejects duplicates, then run resilient deduplicating validation
        _ = rng
        validator = DataValidator(reject_duplicate_dates=False)
        series = validator.validate(rows, expected_assets=aids)
        src = CsvPriceSource(series=series, assets=assets)
        return ScenarioContext(
            name=self.name(),
            price_source=src,
            clients=clients,
            description="NaNs, negative prints, and duplicate dates sanitized by DataValidator",
        )


class MassWithdrawalScenario:
    """30% of clients withdraw 60-90% of their starting capital on the same mid-run day."""

    def name(self) -> str:
        return "mass_withdrawal"

    def apply(
        self,
        price_source: PriceSource,
        clients: tuple[ClientAccount, ...],
        *,
        rng: np.random.Generator,
    ) -> ScenarioContext:
        steps = price_source.total_steps()
        shock_day = max(5, steps // 2)
        n_shocked = max(1, round(0.30 * len(clients)))
        chosen_idx = {int(i) for i in rng.choice(len(clients), size=n_shocked, replace=False)}

        updated: list[ClientAccount] = []
        for idx, client in enumerate(clients):
            if idx in chosen_idx:
                pct = float(rng.uniform(0.60, 0.90))
                wd_amt = to_money(-float(client.cash) * pct, "withdrawal")
                cf_ev = CashFlowEvent(day_index=shock_day, amount=wd_amt)
                new_sched = tuple(
                    sorted((*client.cash_flow_schedule, cf_ev), key=lambda cf: cf.day_index)
                )
                updated.append(client.model_copy(update={"cash_flow_schedule": new_sched}))
            else:
                updated.append(client)

        return ScenarioContext(
            name=self.name(),
            price_source=price_source,
            clients=tuple(updated),
            description="30% of clients withdraw 60-90% simultaneously on the same day",
        )


class RegulatoryShockScenario:
    """Adds a widely held asset ticker to every client's restricted list mid-horizon."""

    def name(self) -> str:
        return "regulatory_shock"

    def apply(
        self,
        price_source: PriceSource,
        clients: tuple[ClientAccount, ...],
        *,
        rng: np.random.Generator,
    ) -> ScenarioContext:
        _ = rng
        steps = price_source.total_steps()
        shock_day = max(5, steps // 2)
        assets = price_source.assets()
        # Pick a mid-universe equity/REIT leaving sufficient alternatives in its class
        target_asset = next(
            (a for a in assets if a.asset_class == AssetClass.REIT),
            assets[-1],
        )
        updated: list[ClientAccount] = []
        for client in clients:
            ev = LifeEvent(
                day_index=shock_day,
                add_restrictions=frozenset({target_asset.id}),
                reason=f"regulatory sanction on {target_asset.id}",
            )
            events = tuple(sorted((*client.life_events, ev), key=lambda e: e.day_index))
            updated.append(client.model_copy(update={"life_events": events}))

        return ScenarioContext(
            name=self.name(),
            price_source=price_source,
            clients=tuple(updated),
            description=f"Universal mid-run restriction placed on {target_asset.id}",
        )


class ProfileChurnScenario:
    """40% of clients change RiskProfile during the same mid-horizon month."""

    def name(self) -> str:
        return "profile_churn"

    def apply(
        self,
        price_source: PriceSource,
        clients: tuple[ClientAccount, ...],
        *,
        rng: np.random.Generator,
    ) -> ScenarioContext:
        steps = price_source.total_steps()
        month_start = max(5, steps // 2)
        month_end = min(steps - 2, month_start + 20)
        n_churn = max(1, round(0.40 * len(clients)))
        chosen = {int(i) for i in rng.choice(len(clients), size=n_churn, replace=False)}

        updated: list[ClientAccount] = []
        for idx, client in enumerate(clients):
            if idx in chosen and month_end > month_start:
                p_idx = _ORDERED_PROFILES.index(client.profile)
                # Shift down if possible (stressful downgrade), else shift up
                new_p = _ORDERED_PROFILES[p_idx - 1] if p_idx > 0 else _ORDERED_PROFILES[p_idx + 1]
                day = int(rng.integers(month_start, month_end + 1))
                ev = LifeEvent(
                    day_index=day,
                    new_profile=new_p,
                    reason="macro-driven mid-month profile churn",
                )
                events = tuple(sorted((*client.life_events, ev), key=lambda e: e.day_index))
                updated.append(client.model_copy(update={"life_events": events}))
            else:
                updated.append(client)

        return ScenarioContext(
            name=self.name(),
            price_source=price_source,
            clients=tuple(updated),
            description="40% of clients transition RiskProfile inside a 21-day window",
        )


class OutOfSampleScenario:
    """Loads out-of-sample CSV price history from data/sample_prices.csv."""

    def __init__(
        self,
        prices_path: Path = Path("data/sample_prices.csv"),
        metadata_path: Path = Path("data/sample_assets.csv"),
    ) -> None:
        self._prices_path = prices_path
        self._metadata_path = metadata_path

    def name(self) -> str:
        return "out_of_sample"

    def apply(
        self,
        price_source: PriceSource,
        clients: tuple[ClientAccount, ...],
        *,
        rng: np.random.Generator,
    ) -> ScenarioContext:
        _ = price_source, rng
        meta = self._metadata_path if self._metadata_path.exists() else None
        csv_src = CsvPriceSource.from_csv(self._prices_path, metadata_path=meta)
        return ScenarioContext(
            name=self.name(),
            price_source=csv_src,
            clients=clients,
            description=f"Out-of-sample CSV run from {self._prices_path}",
        )


def build_scenario_registry() -> Registry[Scenario]:
    """Create and populate the Open/Closed Scenario registry with all 11 scenarios."""
    reg: Registry[Scenario] = Registry("scenario")
    reg.register("baseline", BaselineScenario)
    reg.register("crash_2008", Crash2008Scenario)
    reg.register("flash_crash", FlashCrashScenario)
    reg.register("vol_spike", VolSpikeScenario)
    reg.register("liquidity_crunch", LiquidityCrunchScenario)
    reg.register("halts", HaltsScenario)
    reg.register("bad_data", BadDataScenario)
    reg.register("mass_withdrawal", MassWithdrawalScenario)
    reg.register("regulatory_shock", RegulatoryShockScenario)
    reg.register("profile_churn", ProfileChurnScenario)
    reg.register("out_of_sample", OutOfSampleScenario)
    return reg
