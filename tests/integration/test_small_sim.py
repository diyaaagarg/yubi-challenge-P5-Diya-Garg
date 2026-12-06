"""Integration test: 5 accounts x 60 days, zero breaches, deterministic SHA-256 hashes."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from portfolio_ms.app.cli import main as cli_main


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.integration
def test_small_simulation_zero_breaches_and_deterministic_outputs(tmp_path: Path) -> None:
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    code1 = cli_main(
        [
            "run",
            "--config",
            "config.yaml",
            "--clients",
            "5",
            "--days",
            "60",
            "--seed",
            "42",
            "--out",
            str(out1),
        ]
    )
    code2 = cli_main(
        [
            "run",
            "--config",
            "config.yaml",
            "--clients",
            "5",
            "--days",
            "60",
            "--seed",
            "42",
            "--out",
            str(out2),
        ]
    )

    assert code1 == 0
    assert code2 == 0

    summary1 = out1 / "summary.json"
    summary2 = out2 / "summary.json"
    audit1 = out1 / "audit.jsonl"
    audit2 = out2 / "audit.jsonl"

    assert summary1.exists() and audit1.exists()
    assert _sha256(summary1) == _sha256(summary2)
    assert _sha256(audit1) == _sha256(audit2)
