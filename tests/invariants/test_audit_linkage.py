"""Invariant test verifying every executed fill in audit.jsonl maps to an approved decision."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from portfolio_ms.app.bootstrap import bootstrap
from portfolio_ms.clients.generator import ClientUniverseGenerator


@pytest.mark.invariants
def test_every_fill_maps_to_approved_decision_in_audit_trail(tmp_path: Path) -> None:
    container = bootstrap(
        Path("config.yaml"),
        seed_override=42,
        clients_override=5,
        days_override=45,
        out_dir=tmp_path,
    )
    try:
        clients = ClientUniverseGenerator(container.settings).generate(
            container.price_source.assets(),
            rng=np.random.default_rng(container.settings.seed + 101),
        )
        result = container.orchestrator.run(clients)
    finally:
        container.bus.close()

    assert result.total_trades > 0
    audit_path = tmp_path / "audit.jsonl"
    assert audit_path.exists()

    decisions: dict[str, dict[str, object]] = {}
    exec_audits: list[dict[str, object]] = []
    for line in audit_path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        etype = rec["event_type"]
        payload = rec["payload"]
        if etype == "COMPLIANCE_DECISION":
            decisions[str(payload["decision_id"])] = payload
        elif etype == "DECISION_EXECUTION_AUDIT":
            exec_audits.append(payload)

    assert len(exec_audits) > 0
    total_audited_fills = 0
    for audit in exec_audits:
        dec_id = str(audit["decision_id"])
        assert dec_id in decisions, f"execution audit {dec_id} missing from COMPLIANCE_DECISION"
        assert decisions[dec_id]["approved"] is True
        assert audit["approved"] is True
        proposed_assets = {str(p["asset_id"]) for p in audit["proposed"]}  # type: ignore[attr-defined]
        for fill in audit["fills"]:  # type: ignore[attr-defined]
            total_audited_fills += 1
            assert fill["decision_id"] == dec_id
            assert str(fill["asset_id"]) in proposed_assets

    assert total_audited_fills == result.total_trades
