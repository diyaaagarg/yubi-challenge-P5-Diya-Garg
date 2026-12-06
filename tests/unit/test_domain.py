"""Unit tests for Phase 1 domain models, validation invariants, config, and CLI."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from portfolio_ms.app.bootstrap import bootstrap
from portfolio_ms.app.cli import main as cli_main
from portfolio_ms.app.config import load_settings
from portfolio_ms.domain.models import (
    Asset,
    AssetClass,
    CashFlowEvent,
    ClientAccount,
    ComplianceDecision,
    Fill,
    Order,
    OrderSide,
    ProfilePolicy,
    ProposedOrder,
    RiskProfile,
    RuleResult,
    Trade,
)
from portfolio_ms.domain.protocols import Clock
from portfolio_ms.domain.registry import (
    DuplicateRegistrationError,
    Registry,
    UnknownComponentError,
)
from portfolio_ms.simulation.clock import StepClock


@pytest.mark.unit
def test_asset_validation_and_immutability() -> None:
    asset = Asset(
        id="EQ_TECH_01",
        asset_class=AssetClass.EQUITY,
        risk_rating=4,
        sector="TECH",
        esg_flags=frozenset({"LOW_CARBON"}),
        adv_notional=Decimal("25000000.00"),
    )
    assert asset.id == "EQ_TECH_01"
    field_name = "risk_rating"
    with pytest.raises(ValidationError):
        setattr(asset, field_name, 2)

    for bad_rating in (0, 6):
        with pytest.raises(ValidationError):
            Asset(
                id="BAD",
                asset_class=AssetClass.EQUITY,
                risk_rating=bad_rating,
                sector="TECH",
                adv_notional=Decimal("1000"),
            )

    for bad_adv in (Decimal("0"), Decimal("-500")):
        with pytest.raises(ValidationError):
            Asset(
                id="BAD_ADV",
                asset_class=AssetClass.BOND,
                risk_rating=1,
                sector="GOVT",
                adv_notional=bad_adv,
            )

    with pytest.raises(ValidationError):
        Asset(
            id="   ",
            asset_class=AssetClass.BOND,
            risk_rating=1,
            sector="GOVT",
            adv_notional=Decimal("1000"),
        )


@pytest.mark.unit
def test_profile_policy_bounds_validation() -> None:
    valid = ProfilePolicy(
        profile=RiskProfile.BALANCED,
        max_risk_rating=4,
        asset_class_bounds={
            AssetClass.EQUITY: (0.30, 0.60),
            AssetClass.BOND: (0.20, 0.50),
            AssetClass.CASH_EQUIV: (0.05, 0.25),
        },
        max_single_weight=0.20,
        min_cash_buffer=0.05,
        max_turnover_per_rebalance=0.30,
        target_volatility=0.12,
    )
    assert valid.profile == RiskProfile.BALANCED

    # Minimums sum above 1.0
    with pytest.raises(ValidationError, match="minimums sum"):
        ProfilePolicy(
            profile=RiskProfile.GROWTH,
            max_risk_rating=5,
            asset_class_bounds={
                AssetClass.EQUITY: (0.70, 0.90),
                AssetClass.BOND: (0.40, 0.60),
            },
            max_single_weight=0.25,
            min_cash_buffer=0.02,
            max_turnover_per_rebalance=0.30,
            target_volatility=0.15,
        )

    # Minimums + cash buffer exceed 1.0
    with pytest.raises(ValidationError, match="min_cash_buffer"):
        ProfilePolicy(
            profile=RiskProfile.CONSERVATIVE,
            max_risk_rating=2,
            asset_class_bounds={
                AssetClass.BOND: (0.95, 1.00),
            },
            max_single_weight=0.25,
            min_cash_buffer=0.10,
            max_turnover_per_rebalance=0.20,
            target_volatility=0.06,
        )

    # Inverted bounds min > max
    with pytest.raises(ValidationError):
        ProfilePolicy(
            profile=RiskProfile.MODERATE,
            max_risk_rating=3,
            asset_class_bounds={
                AssetClass.EQUITY: (0.60, 0.40),
                AssetClass.BOND: (0.20, 0.60),
            },
            max_single_weight=0.20,
            min_cash_buffer=0.05,
            max_turnover_per_rebalance=0.25,
            target_volatility=0.10,
        )


@pytest.mark.unit
def test_client_account_and_order_validation() -> None:
    account = ClientAccount(
        id="CLIENT_001",
        profile=RiskProfile.MODERATE,
        restrictions=frozenset({"TOBACCO", "COAL"}),
        cash=Decimal("100000.125"),
        positions={"AAPL": Decimal("10"), "ZERO_POS": Decimal("0")},
        cash_flow_schedule=(CashFlowEvent(day_index=21, amount=Decimal("5000")),),
    )
    assert account.cash == Decimal("100000.12")
    assert account.positions == {"AAPL": Decimal("10.000000")}

    with pytest.raises(ValidationError):
        ClientAccount(
            id="CLIENT_NEG_CASH",
            profile=RiskProfile.CONSERVATIVE,
            cash=Decimal("-0.01"),
        )

    with pytest.raises(ValidationError):
        ClientAccount(
            id="CLIENT_NEG_POS",
            profile=RiskProfile.CONSERVATIVE,
            cash=Decimal("1000"),
            positions={"AAPL": Decimal("-1")},
        )

    for bad_qty in (Decimal("0"), Decimal("-5")):
        with pytest.raises(ValidationError):
            Order(side=OrderSide.BUY, asset_id="AAPL", qty=bad_qty)


@pytest.mark.unit
def test_compliance_decision_and_trade_models() -> None:
    pass_rule = RuleResult(
        rule_name="max_weight",
        passed=True,
        code="OK",
        message="within bound",
    )
    fail_rule = RuleResult(
        rule_name="suitability",
        passed=False,
        code="RISK_TOO_HIGH",
        message="asset risk rating exceeds profile limit",
        severity="REJECT",
    )

    with pytest.raises(ValidationError):
        ComplianceDecision(approved=True, rule_results=(fail_rule,), decision_id="dec-1")

    with pytest.raises(ValidationError):
        ComplianceDecision(approved=False, rule_results=(pass_rule,), decision_id="dec-2")

    decision = ComplianceDecision(approved=True, rule_results=(pass_rule,), decision_id="dec-ok")
    assert decision.approved is True

    fill = Fill(
        order_id="ord-1",
        client_id="CLIENT_001",
        asset_id="AAPL",
        side=OrderSide.BUY,
        filled_qty=Decimal("10"),
        fill_price=Decimal("150.25"),
        commission=Decimal("1.50"),
        slippage_cost=Decimal("0.75"),
        executed_step=1,
    )
    trade = Trade(
        trade_id="trd-1",
        decision_id=decision.decision_id,
        fill=fill,
        realized_pnl=Decimal("0"),
    )
    assert trade.fill.fill_price == Decimal("150.25")
    proposed = ProposedOrder(
        client_id="CLIENT_001",
        order=Order(side=OrderSide.BUY, asset_id="AAPL", qty=Decimal("10")),
        reason="rebalance",
    )
    assert proposed.asset_id == "AAPL"


@pytest.mark.unit
def test_registry_clock_config_bootstrap_and_cli(tmp_path: Path) -> None:
    reg: Registry[str] = Registry("test")
    reg.register("alpha", lambda: "ALPHA")
    assert "alpha" in reg
    assert reg.create("ALPHA") == "ALPHA"
    with pytest.raises(DuplicateRegistrationError):
        reg.register("alpha", lambda: "DUP")
    with pytest.raises(UnknownComponentError):
        reg.get("missing")

    clock = StepClock()
    assert isinstance(clock, Clock)
    assert clock.current_step() == 0
    assert clock.advance() == 1
    clock.reset()
    assert clock.current_step() == 0

    settings = load_settings(Path("config.yaml"))
    assert settings.n_clients == 50
    assert settings.horizon_days == 504

    container = bootstrap(Path("config.yaml"), seed_override=99, out_dir=tmp_path)
    assert container.settings.seed == 99

    exit_code = cli_main(
        [
            "run",
            "--config",
            "config.yaml",
            "--seed",
            "7",
            "--clients",
            "2",
            "--days",
            "5",
            "--out",
            str(tmp_path),
        ]
    )
    assert exit_code == 0
