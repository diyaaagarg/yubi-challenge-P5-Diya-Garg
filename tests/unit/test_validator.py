"""Unit tests for market DataValidator and CsvPriceSource anomaly handling."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from portfolio_ms.market.csv_source import CsvPriceSource
from portfolio_ms.market.validation import (
    DataValidator,
    IssueCode,
    MarketDataError,
    RawMarketRow,
)


@pytest.mark.unit
def test_validator_flags_bad_prices_nans_gaps_and_extreme_moves() -> None:
    rows = [
        # Day 0: valid baseline
        RawMarketRow(date(2025, 1, 2), "AAA", 100.0, 10000.0),
        RawMarketRow(date(2025, 1, 2), "BBB", 50.0, 5000.0),
        # Day 1: negative price for AAA, NaN for BBB
        RawMarketRow(date(2025, 1, 3), "AAA", -10.0, 10000.0),
        RawMarketRow(date(2025, 1, 3), "BBB", float("nan"), 5000.0),
        # Day 2 (after 7-day gap): zero price for AAA, >50% jump for BBB
        RawMarketRow(date(2025, 1, 10), "AAA", 0.0, 10000.0),
        RawMarketRow(date(2025, 1, 10), "BBB", 90.0, 5000.0),
        # Day 3: AAA missing, BBB volume=0 halted
        RawMarketRow(date(2025, 1, 13), "BBB", 92.0, 0.0),
    ]
    series = DataValidator().validate(rows)
    codes = {issue.code for issue in series.issues}

    assert IssueCode.NON_POSITIVE_PRICE in codes
    assert IssueCode.NON_FINITE_VALUE in codes
    assert IssueCode.DATE_GAP in codes
    assert IssueCode.EXTREME_MOVE in codes
    assert IssueCode.MISSING_PRICE in codes
    assert IssueCode.ZERO_VOLUME_HALTED in codes

    # Step 0: both tradable
    assert series.tradable[0] == {"AAA": True, "BBB": True}
    # Step 1: negative and NaN marked NOT TRADABLE
    assert series.tradable[1] == {"AAA": False, "BBB": False}
    # Step 2: AAA zero price NOT TRADABLE, BBB +80% jump flagged but tradable
    assert series.tradable[2]["AAA"] is False
    assert series.tradable[2]["BBB"] is True
    assert series.prices[2]["BBB"] == Decimal("90.00")
    # Step 3: AAA missing NOT TRADABLE, BBB zero volume NOT TRADABLE
    assert series.tradable[3] == {"AAA": False, "BBB": False}


@pytest.mark.unit
def test_validator_rejects_duplicate_dates() -> None:
    rows = [
        RawMarketRow(date(2025, 1, 2), "AAA", 100.0, 1000.0),
        RawMarketRow(date(2025, 1, 2), "AAA", 101.0, 1200.0),
    ]
    with pytest.raises(MarketDataError, match="duplicate date"):
        DataValidator().validate(rows)


@pytest.mark.unit
def test_csv_source_loads_out_of_sample_with_anomalies(tmp_path: Path) -> None:
    csv_file = tmp_path / "dirty.csv"
    csv_file.write_text(
        "\n".join(
            [
                "date,asset_id,close,volume",
                "2025-02-03,EQ1,100.0,2000",
                "2025-02-03,BD1,50.0,3000",
                "2025-02-04,EQ1,170.0,2500",
                "2025-02-04,BD1,NaN,3000",
            ]
        ),
        encoding="utf-8",
    )
    source = CsvPriceSource.from_csv(csv_file)
    assert source.total_steps() == 2
    assert source.tradable_at(1)["EQ1"] is True
    assert source.tradable_at(1)["BD1"] is False
    issue_codes = {i.code for i in source.issues()}
    assert IssueCode.EXTREME_MOVE in issue_codes
    assert IssueCode.NON_FINITE_VALUE in issue_codes
