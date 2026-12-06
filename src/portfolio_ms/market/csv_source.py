"""Out-of-sample CSV price source implementing PriceSource."""

from __future__ import annotations

import csv
from collections.abc import Mapping
from datetime import date
from decimal import Decimal
from pathlib import Path

from portfolio_ms.domain.models import Asset, AssetClass
from portfolio_ms.domain.money import to_money
from portfolio_ms.market.validation import (
    DataQualityIssue,
    DataValidator,
    MarketDataError,
    RawMarketRow,
    ValidatedMarketSeries,
)


def _parse_float(raw: str) -> float:
    text = raw.strip()
    if not text:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _load_metadata_csv(metadata_path: Path) -> dict[str, Asset]:
    assets: dict[str, Asset] = {}
    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            aid = row["asset_id"].strip()
            flags_raw = row.get("esg_flags", "").strip()
            flags = frozenset(f.strip() for f in flags_raw.split("|") if f.strip())
            assets[aid] = Asset(
                id=aid,
                asset_class=AssetClass(row["asset_class"].strip()),
                risk_rating=int(row["risk_rating"]),
                sector=row["sector"].strip(),
                esg_flags=flags,
                adv_notional=to_money(row["adv_notional"], "adv_notional"),
            )
    return assets


def _infer_asset_metadata(
    asset_ids: tuple[str, ...], series: ValidatedMarketSeries
) -> tuple[Asset, ...]:
    inferred: list[Asset] = []
    for idx, aid in enumerate(asset_ids):
        adv_vals = [
            float(step_adv[aid])
            for step_idx, step_adv in enumerate(series.adv)
            if series.tradable[step_idx][aid] and step_adv[aid] > Decimal("0")
        ]
        median_adv = sorted(adv_vals)[len(adv_vals) // 2] if adv_vals else 1_000_000.0
        asset_class = list(AssetClass)[idx % len(AssetClass)]
        inferred.append(
            Asset(
                id=aid,
                asset_class=asset_class,
                risk_rating=min(5, max(1, (idx % 5) + 1)),
                sector=f"{asset_class.value}_GEN",
                esg_flags=frozenset(),
                adv_notional=to_money(median_adv, "adv_notional"),
            )
        )
    return tuple(inferred)


class CsvPriceSource:
    """Out-of-sample CSV reader backed by DataValidator and implementing PriceSource."""

    def __init__(
        self,
        series: ValidatedMarketSeries,
        assets: tuple[Asset, ...],
    ) -> None:
        self._series = series
        self._assets = assets

    @classmethod
    def from_csv(
        cls,
        prices_path: Path,
        *,
        metadata_path: Path | None = None,
        validator: DataValidator | None = None,
    ) -> CsvPriceSource:
        """Load price rows (date,asset_id,close,volume) and optional asset metadata CSV."""
        if not prices_path.exists():
            raise MarketDataError(f"prices CSV not found: {prices_path}")

        rows: list[RawMarketRow] = []
        with prices_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"date", "asset_id", "close", "volume"}
            if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
                raise MarketDataError(
                    f"CSV must contain columns {sorted(required)}, got {reader.fieldnames}"
                )
            for raw in reader:
                trade_date = date.fromisoformat(raw["date"].strip())
                rows.append(
                    RawMarketRow(
                        trade_date=trade_date,
                        asset_id=raw["asset_id"].strip(),
                        close=_parse_float(raw["close"]),
                        volume=_parse_float(raw["volume"]),
                    )
                )

        meta_map = _load_metadata_csv(metadata_path) if metadata_path is not None else {}
        expected = tuple(sorted(meta_map.keys())) if meta_map else None
        active_validator = DataValidator() if validator is None else validator
        series = active_validator.validate(rows, expected_assets=expected)

        if meta_map:
            assets = tuple(meta_map[aid] for aid in series.asset_ids)
        else:
            assets = _infer_asset_metadata(series.asset_ids, series)
        return cls(series=series, assets=assets)

    def dates(self) -> tuple[date, ...]:
        """Return strictly increasing trading dates."""
        return self._series.dates

    def assets(self) -> tuple[Asset, ...]:
        """Return asset metadata aligned with asset_ids()."""
        return self._assets

    def asset_ids(self) -> tuple[str, ...]:
        """Return ordered asset identifiers."""
        return self._series.asset_ids

    def prices_at(self, step: int) -> Mapping[str, Decimal]:
        """Return prices at ``step`` (halted assets carry forward prior valid close)."""
        return self._series.prices[step]

    def tradable_at(self, step: int) -> Mapping[str, bool]:
        """Return per-asset tradability flags at ``step``."""
        return self._series.tradable[step]

    def adv_at(self, step: int) -> Mapping[str, Decimal]:
        """Return daily dollar volume at ``step``."""
        return self._series.adv[step]

    def total_steps(self) -> int:
        """Return total number of trading dates."""
        return len(self._series.dates)

    def issues(self) -> tuple[DataQualityIssue, ...]:
        """Return all data quality issues flagged during CSV validation."""
        return self._series.issues
