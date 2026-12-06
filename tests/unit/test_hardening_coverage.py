"""Targeted edge-case tests ensuring >= 95% coverage on compliance, ledger, and audit."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from portfolio_ms.compliance.repair import FeasibilityProjector
from portfolio_ms.compliance.rules.r09_turnover_cap import TurnoverCapRule
from portfolio_ms.domain.models import (
    Asset,
    AssetClass,
    ClientAccount,
    ComplianceDecision,
    Fill,
    Order,
    OrderSide,
    ProfilePolicy,
    ProposedOrder,
    RiskProfile,
    RuleResult,
)
from portfolio_ms.ledger.double_entry import (
    DoubleEntryLedger,
    JournalEntry,
    JournalLine,
    LedgerAccount,
    LedgerInvariantError,
)
from portfolio_ms.reporting.audit import CompositeEventSink, InMemoryEventSink, JsonlEventSink
from portfolio_ms.simulation.benchmarks import run_benchmark_suite
from tests.unit.rules._helpers import make_account, make_order, make_policy, make_snapshot


@pytest.mark.unit
def test_ledger_error_paths_and_partial_sell_cost_basis() -> None:
    with pytest.raises(LedgerInvariantError, match="unbalanced"):
        JournalEntry(
            entry_id="BAD",
            step=0,
            client_id="C1",
            event_type="TEST",
            reference_id="REF",
            lines=(
                JournalLine(LedgerAccount.CASH, debit=Decimal("100.00")),
                JournalLine(LedgerAccount.FLOWS, credit=Decimal("50.00")),
            ),
        )

    ledger = DoubleEntryLedger()
    acct = ClientAccount(
        id="C1",
        profile=RiskProfile.BALANCED,
        cash=Decimal("10000.00"),
        positions={"A": Decimal("10")},
    )
    ledger.register_account(acct, initial_prices={"A": Decimal("100.00")}, step=0)
    with pytest.raises(LedgerInvariantError, match="already registered"):
        ledger.register_account(acct)

    # Partial sell updates cost basis and realized PnL
    sell_fill = Fill(
        order_id="O1",
        client_id="C1",
        asset_id="A",
        side=OrderSide.SELL,
        filled_qty=Decimal("4"),
        fill_price=Decimal("120.00"),
        commission=Decimal("1.00"),
        slippage_cost=Decimal("0.50"),
        executed_step=1,
        decision_id="D1",
    )
    trade = ledger.apply_fill(sell_fill)
    assert trade.realized_pnl == Decimal("80.00")
    assert ledger.positions_of("C1")["A"] == Decimal("6.000000")

    # Insufficient cash & insufficient shares raise LedgerInvariantError
    over_buy = Fill(
        order_id="O2",
        client_id="C1",
        asset_id="A",
        side=OrderSide.BUY,
        filled_qty=Decimal("1000"),
        fill_price=Decimal("100.00"),
        commission=Decimal("1.00"),
        slippage_cost=Decimal("0.00"),
        executed_step=1,
        decision_id="D2",
    )
    with pytest.raises(LedgerInvariantError, match="insufficient cash"):
        ledger.apply_fill(over_buy)

    over_sell = Fill(
        order_id="O3",
        client_id="C1",
        asset_id="A",
        side=OrderSide.SELL,
        filled_qty=Decimal("100"),
        fill_price=Decimal("100.00"),
        commission=Decimal("1.00"),
        slippage_cost=Decimal("0.00"),
        executed_step=1,
        decision_id="D3",
    )
    with pytest.raises(LedgerInvariantError, match="insufficient shares"):
        ledger.apply_fill(over_sell)

    # Non-positive deposit/withdrawal & unknown client errors
    with pytest.raises(ValueError):
        ledger.record_deposit("C1", Decimal("0"), step=1, reference_id="D0")
    with pytest.raises(ValueError):
        ledger.record_withdrawal(
            "C1", Decimal("-10"), prices={"A": Decimal("100")}, step=1, reference_id="W0"
        )
    with pytest.raises(KeyError):
        ledger.cash_of("UNKNOWN")
    assert ledger.net_flows_of("C1") == Decimal("11000.00")
    assert len(ledger.journal) >= 2


@pytest.mark.unit
def test_projector_edge_cases_and_r9_zero_nav_and_audit_sinks(tmp_path: Path) -> None:
    projector = FeasibilityProjector()
    assets = (
        Asset(
            id="A1",
            asset_class=AssetClass.EQUITY,
            risk_rating=2,
            sector="TECH",
            adv_notional=Decimal("10000000"),
        ),
        Asset(
            id="B1",
            asset_class=AssetClass.BOND,
            risk_rating=1,
            sector="GOVT",
            adv_notional=Decimal("10000000"),
        ),
    )
    policy = ProfilePolicy(
        profile=RiskProfile.MODERATE,
        max_risk_rating=3,
        asset_class_bounds={
            AssetClass.EQUITY: (0.10, 0.50),
            AssetClass.BOND: (0.30, 0.70),
        },
        max_single_weight=0.70,
        min_cash_buffer=0.10,
        max_turnover_per_rebalance=0.25,
        target_volatility=0.10,
    )

    with pytest.raises(ValueError, match="does not match"):
        projector.project(np.array([1.0]), assets=assets, policy=policy, restrictions=frozenset())

    # Halted asset pinned to current weight causing infeasible class upper bound -> fallback
    res_halted = projector.project(
        np.array([0.4, 0.5]),
        assets=assets,
        policy=policy,
        restrictions=frozenset(),
        tradable={"A1": False, "B1": True},
        current_weights=np.array([0.80, 0.10]),
        last_compliant_weights=np.array([0.30, 0.60]),
    )
    assert res_halted.used_fallback

    # R9 empty orders & zero NAV
    r9 = TurnoverCapRule()
    snap = make_snapshot()
    pol = make_policy()
    assert r9.evaluate(make_account(cash=Decimal("1000")), [], snap, pol).passed
    zero_acct = make_account(cash=Decimal("0"))
    assert not r9.evaluate(
        zero_acct, [make_order("C1", OrderSide.BUY, "BD_GOV", Decimal("1"))], snap, pol
    ).passed

    # CompositeEventSink & JsonlEventSink
    mem = InMemoryEventSink()
    jsonl = JsonlEventSink(tmp_path / "events.jsonl")
    comp = CompositeEventSink([mem, jsonl])
    comp.emit("TEST_EVT", 1, {"k": "v"})
    comp.close()
    assert len(mem.events) == 1
    assert (tmp_path / "events.jsonl").exists()
    with pytest.raises(RuntimeError):
        mem.emit("AFTER_CLOSE", 2, {})

    # Validate Decision & Order minimal sanity
    dec = ComplianceDecision(
        approved=True,
        rule_results=(RuleResult(rule_name="r", passed=True, code="OK", message="ok"),),
        decision_id="D1",
    )
    prop = ProposedOrder(
        client_id="C1",
        order=Order(side=OrderSide.BUY, asset_id="A1", qty=Decimal("1")),
        reason="t",
    )
    assert dec.approved and prop.qty == Decimal("1.000000")


@pytest.mark.unit
def test_benchmark_suite_smoke_run(tmp_path: Path) -> None:
    # Fast smoke check of run_benchmark_suite with 2 seeds & scale=1
    payload = run_benchmark_suite(
        config_path=Path("config.yaml"),
        seeds=2,
        scale=1,
        out_dir=tmp_path,
        stat_horizon_days=30,
        scale_horizon_days=15,
    )
    assert "performance" in payload
    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "results.md").exists()
