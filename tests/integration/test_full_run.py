"""Full 50-client x 504-day end-to-end integration test with runtime budget assertion."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from portfolio_ms.app.cli import main as cli_main


@pytest.mark.integration
@pytest.mark.slow
def test_full_50_clients_504_days_zero_breaches_within_budget(tmp_path: Path) -> None:
    t0 = time.perf_counter()
    exit_code = cli_main(["run", "--config", "config.yaml", "--out", str(tmp_path)])
    elapsed = time.perf_counter() - t0

    assert exit_code == 0
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "audit.jsonl").exists()
    assert (tmp_path / "report.html").exists()
    report_text = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "COMPLIANCE BREACHES: 0" in report_text
    assert elapsed < 60.0, f"50x504 run took {elapsed:.2f}s (exceeds 60s budget)"
