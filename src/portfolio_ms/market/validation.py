"""Market data quality validation and anomaly flagging.

SOLID (S - Single Responsibility): DataValidator owns only structural integrity,
anomaly detection, and tradability flagging for raw market series.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Literal

from portfolio_ms.domain.money import to_money


class MarketDataError(ValueError):
    """Raised on fatal structural errors in market data (e.g., duplicate dates)."""


class IssueCode(str, Enum):
    """Categorized market data anomaly codes."""

    NON_POSITIVE_PRICE = "NON_POSITIVE_PRICE"
    NON_FINITE_VALUE = "NON_FINITE_VALUE"
    DUPLICATE_DATE = "DUPLICATE_DATE"
    DATE_GAP = "DATE_GAP"
    EXTREME_MOVE = "EXTREME_MOVE"
    MISSING_PRICE = "MISSING_PRICE"
    ZERO_VOLUME_HALTED = "ZERO_VOLUME_HALTED"


@dataclass(frozen=True, slots=True)
class RawMarketRow:
    """Single unvalidated OHLCV-subset observation for one asset on one date."""

    trade_date: date
    asset_id: str
    close: float
    volume: float


@dataclass(frozen=True, slots=True)
class DataQualityIssue:
    """Structured diagnostic emitted when a market bar violates quality thresholds."""

    step: int
    trade_date: date
    asset_id: str | None
    code: IssueCode
    message: str
    severity: Literal["WARN", "HALT"]


@dataclass(frozen=True, slots=True)
class ValidatedMarketSeries:
    """Validated, step-aligned market series with per-asset tradability flags."""

    dates: tuple[date, ...]
    asset_ids: tuple[str, ...]
    prices: tuple[dict[str, Decimal], ...]
    tradable: tuple[dict[str, bool], ...]
    adv: tuple[dict[str, Decimal], ...]
    issues: tuple[DataQualityIssue, ...]


class DataValidator:
    """Validates raw market observations and marks halted or bad-data assets non-tradable."""

    def __init__(
        self,
        *,
        extreme_move_threshold: float = 0.50,
        max_calendar_gap_days: int = 4,
        fallback_adv: Decimal = Decimal("1000000.00"),
        reject_duplicate_dates: bool = True,
    ) -> None:
        if extreme_move_threshold <= 0.0:
            raise ValueError("extreme_move_threshold must be positive")
        if max_calendar_gap_days < 1:
            raise ValueError("max_calendar_gap_days must be >= 1")
        self._extreme_move_threshold = extreme_move_threshold
        self._max_calendar_gap_days = max_calendar_gap_days
        self._fallback_adv = to_money(fallback_adv, "fallback_adv")
        self._reject_duplicate_dates = reject_duplicate_dates

    def validate(
        self,
        rows: Sequence[RawMarketRow],
        expected_assets: Sequence[str] | None = None,
    ) -> ValidatedMarketSeries:
        """Validate raw rows, reject duplicates, flag anomalies, and build step slices."""
        if not rows:
            raise MarketDataError("market data contains no rows")

        by_date, seen_assets, dup_issues = self._group_and_check_duplicates(rows)
        ordered_dates = tuple(sorted(by_date.keys()))
        asset_tuple = (
            tuple(expected_assets) if expected_assets is not None else tuple(sorted(seen_assets))
        )
        if not asset_tuple:
            raise MarketDataError("market data contains no asset identifiers")

        issues: list[DataQualityIssue] = list(dup_issues)
        last_price: dict[str, Decimal] = {}
        last_adv: dict[str, Decimal] = {}
        price_steps: list[dict[str, Decimal]] = []
        tradable_steps: list[dict[str, bool]] = []
        adv_steps: list[dict[str, Decimal]] = []

        for step, trade_date in enumerate(ordered_dates):
            if step > 0:
                gap_days = (trade_date - ordered_dates[step - 1]).days
                if gap_days > self._max_calendar_gap_days:
                    issues.append(
                        DataQualityIssue(
                            step=step,
                            trade_date=trade_date,
                            asset_id=None,
                            code=IssueCode.DATE_GAP,
                            message=f"calendar gap of {gap_days} days detected",
                            severity="WARN",
                        )
                    )
            day_rows = by_date[trade_date]
            p_map, t_map, a_map = self._validate_day(
                step, trade_date, asset_tuple, day_rows, last_price, last_adv, issues
            )
            price_steps.append(p_map)
            tradable_steps.append(t_map)
            adv_steps.append(a_map)

        return ValidatedMarketSeries(
            dates=ordered_dates,
            asset_ids=asset_tuple,
            prices=tuple(price_steps),
            tradable=tuple(tradable_steps),
            adv=tuple(adv_steps),
            issues=tuple(issues),
        )

    def _group_and_check_duplicates(
        self, rows: Sequence[RawMarketRow]
    ) -> tuple[dict[date, dict[str, RawMarketRow]], set[str], list[DataQualityIssue]]:
        by_date: dict[date, dict[str, RawMarketRow]] = {}
        seen_assets: set[str] = set()
        dup_issues: list[DataQualityIssue] = []
        for row in rows:
            aid = row.asset_id.strip()
            if not aid:
                raise MarketDataError("blank asset_id encountered in market data")
            seen_assets.add(aid)
            day_bucket = by_date.setdefault(row.trade_date, {})
            if aid in day_bucket:
                if self._reject_duplicate_dates:
                    raise MarketDataError(
                        f"duplicate date {row.trade_date.isoformat()} for asset {aid}"
                    )
                dup_issues.append(
                    DataQualityIssue(
                        step=0,
                        trade_date=row.trade_date,
                        asset_id=aid,
                        code=IssueCode.DUPLICATE_DATE,
                        message=f"duplicate bar ignored for {aid} on {row.trade_date.isoformat()}",
                        severity="WARN",
                    )
                )
                continue
            day_bucket[aid] = row
        return by_date, seen_assets, dup_issues

    def _validate_day(
        self,
        step: int,
        trade_date: date,
        asset_ids: tuple[str, ...],
        day_rows: dict[str, RawMarketRow],
        last_price: dict[str, Decimal],
        last_adv: dict[str, Decimal],
        issues: list[DataQualityIssue],
    ) -> tuple[dict[str, Decimal], dict[str, bool], dict[str, Decimal]]:
        prices: dict[str, Decimal] = {}
        tradable: dict[str, bool] = {}
        advs: dict[str, Decimal] = {}

        for aid in asset_ids:
            row = day_rows.get(aid)
            if row is None:
                issues.append(
                    DataQualityIssue(
                        step=step,
                        trade_date=trade_date,
                        asset_id=aid,
                        code=IssueCode.MISSING_PRICE,
                        message="missing bar for asset; marked non-tradable",
                        severity="HALT",
                    )
                )
                self._fill_halted(aid, last_price, last_adv, prices, tradable, advs)
                continue

            issue_code = self._check_row_health(row)
            if issue_code is not None:
                issues.append(
                    DataQualityIssue(
                        step=step,
                        trade_date=trade_date,
                        asset_id=aid,
                        code=issue_code,
                        message=(
                            f"{issue_code.value}: close={row.close!r}, "
                            f"volume={row.volume!r}; marked non-tradable"
                        ),
                        severity="HALT",
                    )
                )
                if issue_code is IssueCode.ZERO_VOLUME_HALTED and row.close > 0.0:
                    last_price[aid] = to_money(row.close, "close")
                self._fill_halted(aid, last_price, last_adv, prices, tradable, advs)
                continue

            price_dec = to_money(row.close, "close")
            if price_dec <= Decimal("0.00"):
                issues.append(
                    DataQualityIssue(
                        step=step,
                        trade_date=trade_date,
                        asset_id=aid,
                        code=IssueCode.NON_POSITIVE_PRICE,
                        message="quantized close <= 0; marked non-tradable",
                        severity="HALT",
                    )
                )
                self._fill_halted(aid, last_price, last_adv, prices, tradable, advs)
                continue

            prev = last_price.get(aid)
            if prev is not None and prev > Decimal("0"):
                rel_move = abs(float(price_dec - prev) / float(prev))
                if rel_move > self._extreme_move_threshold:
                    issues.append(
                        DataQualityIssue(
                            step=step,
                            trade_date=trade_date,
                            asset_id=aid,
                            code=IssueCode.EXTREME_MOVE,
                            message=f"one-day move of {rel_move:.1%} exceeds threshold",
                            severity="WARN",
                        )
                    )

            adv_dec = max(to_money(row.close * row.volume, "adv"), Decimal("1.00"))
            last_price[aid] = price_dec
            last_adv[aid] = adv_dec
            prices[aid] = price_dec
            tradable[aid] = True
            advs[aid] = adv_dec

        return prices, tradable, advs

    def _check_row_health(self, row: RawMarketRow) -> IssueCode | None:
        if not (math.isfinite(row.close) and math.isfinite(row.volume)):
            return IssueCode.NON_FINITE_VALUE
        if row.close <= 0.0:
            return IssueCode.NON_POSITIVE_PRICE
        if row.volume <= 0.0:
            return IssueCode.ZERO_VOLUME_HALTED
        return None

    def _fill_halted(
        self,
        aid: str,
        last_price: dict[str, Decimal],
        last_adv: dict[str, Decimal],
        prices: dict[str, Decimal],
        tradable: dict[str, bool],
        advs: dict[str, Decimal],
    ) -> None:
        prices[aid] = last_price.get(aid, Decimal("0.00"))
        tradable[aid] = False
        advs[aid] = last_adv.get(aid, Decimal("0.00"))
