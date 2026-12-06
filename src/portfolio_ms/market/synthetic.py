"""Seeded multi-regime correlated synthetic market generator implementing PriceSource.

Generates block-correlated returns via Cholesky decomposition, 2-state Markov regime
switching (calm vs. stressed), Merton-style Poisson jumps, and time-varying ADV.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
from numpy.typing import NDArray

from portfolio_ms.domain.models import Asset, AssetClass
from portfolio_ms.domain.money import to_money

_CLASS_PARAMETERS: dict[AssetClass, dict[str, float]] = {
    AssetClass.EQUITY: {"drift": 0.085, "vol": 0.18, "intra_corr": 0.60, "adv": 35_000_000.0},
    AssetClass.BOND: {"drift": 0.042, "vol": 0.065, "intra_corr": 0.65, "adv": 45_000_000.0},
    AssetClass.CASH_EQUIV: {"drift": 0.035, "vol": 0.008, "intra_corr": 0.45, "adv": 80_000_000.0},
    AssetClass.COMMODITY: {"drift": 0.050, "vol": 0.22, "intra_corr": 0.40, "adv": 20_000_000.0},
    AssetClass.REIT: {"drift": 0.065, "vol": 0.16, "intra_corr": 0.65, "adv": 18_000_000.0},
}

_SECTORS_BY_CLASS: dict[AssetClass, tuple[str, ...]] = {
    AssetClass.EQUITY: ("TECH", "FINANCE", "HEALTHCARE", "ENERGY", "CONSUMER", "INDUSTRIALS"),
    AssetClass.BOND: ("GOVT", "IG_CORP", "MUNI"),
    AssetClass.CASH_EQUIV: ("MONEY_MKT", "TBILL"),
    AssetClass.COMMODITY: ("METALS", "ENERGY_COMM", "AGRI"),
    AssetClass.REIT: ("COMMERCIAL_REIT", "RESIDENTIAL_REIT", "DATA_CENTER_REIT"),
}

_INTER_CLASS_CORR_CALM: dict[tuple[AssetClass, AssetClass], float] = {
    (AssetClass.EQUITY, AssetClass.BOND): -0.15,
    (AssetClass.EQUITY, AssetClass.CASH_EQUIV): 0.02,
    (AssetClass.EQUITY, AssetClass.COMMODITY): 0.18,
    (AssetClass.EQUITY, AssetClass.REIT): 0.50,
    (AssetClass.BOND, AssetClass.CASH_EQUIV): 0.15,
    (AssetClass.BOND, AssetClass.COMMODITY): -0.05,
    (AssetClass.BOND, AssetClass.REIT): 0.10,
    (AssetClass.CASH_EQUIV, AssetClass.COMMODITY): 0.00,
    (AssetClass.CASH_EQUIV, AssetClass.REIT): 0.03,
    (AssetClass.COMMODITY, AssetClass.REIT): 0.12,
}


def _trading_dates(start_date: date, count: int) -> tuple[date, ...]:
    dates: list[date] = []
    current = start_date
    while len(dates) < count:
        if current.weekday() < 5:
            dates.append(current)
        current += timedelta(days=1)
    return tuple(dates)


def _nearest_pd_cholesky(corr: NDArray[np.float64]) -> NDArray[np.float64]:
    sym = 0.5 * (corr + corr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, 1e-6)
    pd_mat = (eigvecs * clipped) @ eigvecs.T
    inv_diag = 1.0 / np.sqrt(np.diag(pd_mat))
    norm_corr = pd_mat * np.outer(inv_diag, inv_diag)
    np.fill_diagonal(norm_corr, 1.0)
    return np.linalg.cholesky(norm_corr)


def _build_asset_universe(n_assets: int) -> tuple[Asset, ...]:
    if n_assets < 5:
        raise ValueError("n_assets must be >= 5 to cover all 5 asset classes")
    classes = list(AssetClass)
    # Proportional allocation ensuring every AssetClass appears at least once
    weights = [0.35, 0.25, 0.15, 0.125, 0.125]
    counts = [max(1, round(n_assets * w)) for w in weights]
    while sum(counts) > n_assets:
        idx = int(np.argmax(counts))
        if counts[idx] > 1:
            counts[idx] -= 1
    while sum(counts) < n_assets:
        counts[0] += 1

    assets: list[Asset] = []
    for ac, cnt in zip(classes, counts, strict=True):
        sectors = _SECTORS_BY_CLASS[ac]
        base_adv = _CLASS_PARAMETERS[ac]["adv"]
        for k in range(cnt):
            sector = sectors[k % len(sectors)]
            risk_rating = _risk_rating_for(ac, k)
            esg_flags = _esg_flags_for(ac, sector, k)
            adv = to_money(base_adv * (0.7 + 0.15 * (k % 5)), "adv_notional")
            assets.append(
                Asset(
                    id=f"{ac.value[:4]}_{k + 1:02d}",
                    asset_class=ac,
                    risk_rating=risk_rating,
                    sector=sector,
                    esg_flags=esg_flags,
                    adv_notional=adv,
                )
            )
    return tuple(assets)


def _risk_rating_for(ac: AssetClass, idx: int) -> int:
    if ac == AssetClass.CASH_EQUIV:
        return 1
    if ac == AssetClass.BOND:
        return 1 + (idx % 2)
    if ac == AssetClass.REIT:
        return 2 + (idx % 3)
    if ac == AssetClass.COMMODITY:
        return 3 + (idx % 3)
    # EQUITY spans 2..5 so conservative profiles have eligible low-vol equities
    return 2 + (idx % 4)


def _esg_flags_for(ac: AssetClass, sector: str, idx: int) -> frozenset[str]:
    flags: set[str] = set()
    if sector in {"ENERGY", "ENERGY_COMM"}:
        flags.add("FOSSIL_FUEL")
    if sector == "CONSUMER" and idx % 4 == 3:
        flags.add("TOBACCO")
    if sector == "INDUSTRIALS" and idx % 5 == 4:
        flags.add("WEAPONS")
    if ac == AssetClass.CASH_EQUIV or sector == "TECH":
        flags.add("LOW_CARBON")
    return frozenset(flags)


def _build_correlation_matrix(assets: tuple[Asset, ...], stressed: bool) -> NDArray[np.float64]:
    n = len(assets)
    corr = np.eye(n, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            ai, aj = assets[i].asset_class, assets[j].asset_class
            if ai == aj:
                base = _CLASS_PARAMETERS[ai]["intra_corr"]
                val = min(0.92, base + 0.15) if stressed else base
            else:
                pair = (ai, aj) if (ai, aj) in _INTER_CLASS_CORR_CALM else (aj, ai)
                base = _INTER_CLASS_CORR_CALM.get(pair, 0.10)
                if stressed:
                    # Correlation breakdown: cross-asset correlations shift upward in stress
                    val = max(base, 0.25) if AssetClass.CASH_EQUIV not in pair else base
                else:
                    val = base
            corr[i, j] = val
            corr[j, i] = val
    return corr


class SyntheticMarketGenerator:
    """Seeded regime-switching correlated GBM + Merton jump PriceSource."""

    def __init__(
        self,
        *,
        n_assets: int = 40,
        horizon_days: int = 504,
        rng: np.random.Generator | None = None,
        seed: int = 42,
        start_date: date = date(2024, 1, 2),
    ) -> None:
        if horizon_days < 2:
            raise ValueError("horizon_days must be >= 2")
        self._rng = np.random.default_rng(seed) if rng is None else rng
        self._assets = _build_asset_universe(n_assets)
        self._asset_ids = tuple(a.id for a in self._assets)
        self._dates = _trading_dates(start_date, horizon_days)
        self._regimes, self._prices, self._advs = self._simulate(horizon_days)
        self._tradable_all: dict[str, bool] = dict.fromkeys(self._asset_ids, True)

    def _simulate(
        self, horizon_days: int
    ) -> tuple[tuple[int, ...], tuple[dict[str, Decimal], ...], tuple[dict[str, Decimal], ...]]:
        n = len(self._assets)
        dt = 1.0 / 252.0
        chol_calm = _nearest_pd_cholesky(_build_correlation_matrix(self._assets, stressed=False))
        chol_stress = _nearest_pd_cholesky(_build_correlation_matrix(self._assets, stressed=True))

        annual_drifts = np.array(
            [
                _CLASS_PARAMETERS[a.asset_class]["drift"] + 0.004 * (a.risk_rating - 2)
                for a in self._assets
            ],
            dtype=np.float64,
        )
        annual_vols = np.array(
            [
                _CLASS_PARAMETERS[a.asset_class]["vol"] * (0.9 + 0.06 * a.risk_rating)
                for a in self._assets
            ],
            dtype=np.float64,
        )
        base_advs = np.array([float(a.adv_notional) for a in self._assets], dtype=np.float64)
        jump_eligible = np.array(
            [a.asset_class != AssetClass.CASH_EQUIV for a in self._assets], dtype=bool
        )

        prices_f = np.full(n, 100.0, dtype=np.float64)
        regimes: list[int] = [0]
        price_dicts: list[dict[str, Decimal]] = []
        adv_dicts: list[dict[str, Decimal]] = []

        for step in range(horizon_days):
            if step == 0:
                regime = 0
            else:
                prev_r = regimes[-1]
                p_stay = 0.985 if prev_r == 0 else 0.920
                regime = prev_r if self._rng.random() < p_stay else (1 - prev_r)
                regimes.append(regime)

                vol_mult = 1.0 if regime == 0 else 2.2
                drift_shift = 0.0 if regime == 0 else -0.10
                chol = chol_calm if regime == 0 else chol_stress

                z = self._rng.standard_normal(n)
                corr_z = chol @ z
                step_vols = annual_vols * vol_mult
                lam = 0.0015 if regime == 0 else 0.012
                # Merton jump drift compensator keeps calm regime expected drift unbiased
                jump_comp = np.where(jump_eligible, -lam * 252.0 * (-0.020), 0.0)
                step_drifts = annual_drifts + drift_shift * (annual_vols / 0.18) + jump_comp

                jump_counts = self._rng.poisson(lam, size=n)
                jump_sizes = np.where(
                    (jump_counts > 0) & jump_eligible,
                    jump_counts * self._rng.normal(-0.020, 0.025, size=n),
                    0.0,
                )
                log_ret = (
                    (step_drifts - 0.5 * step_vols**2) * dt
                    + step_vols * np.sqrt(dt) * corr_z
                    + jump_sizes
                )
                prices_f = np.maximum(1.0, prices_f * np.exp(log_ret))

            adv_noise = np.exp(self._rng.normal(0.0, 0.18, size=n))
            step_advs = base_advs * (1.25 if regime == 1 else 1.0) * adv_noise
            price_dicts.append(
                {
                    aid: to_money(float(p), "price")
                    for aid, p in zip(self._asset_ids, prices_f, strict=True)
                }
            )
            adv_dicts.append(
                {
                    aid: to_money(float(v), "adv")
                    for aid, v in zip(self._asset_ids, step_advs, strict=True)
                }
            )

        return tuple(regimes), tuple(price_dicts), tuple(adv_dicts)

    def dates(self) -> tuple[date, ...]:
        """Return strictly increasing trading dates."""
        return self._dates

    def assets(self) -> tuple[Asset, ...]:
        """Return ordered asset metadata for the synthetic universe."""
        return self._assets

    def asset_ids(self) -> tuple[str, ...]:
        """Return ordered asset identifiers."""
        return self._asset_ids

    def prices_at(self, step: int) -> Mapping[str, Decimal]:
        """Return exact asset prices at ``step``."""
        return self._prices[step]

    def tradable_at(self, step: int) -> Mapping[str, bool]:
        """Return tradability flags at ``step``."""
        _ = self._prices[step]
        return self._tradable_all

    def adv_at(self, step: int) -> Mapping[str, Decimal]:
        """Return average daily dollar volume at ``step``."""
        return self._advs[step]

    def total_steps(self) -> int:
        """Return total number of simulated trading days."""
        return len(self._dates)

    def regimes(self) -> tuple[int, ...]:
        """Return simulated hidden Markov regime states (0=calm, 1=stressed)."""
        return self._regimes
