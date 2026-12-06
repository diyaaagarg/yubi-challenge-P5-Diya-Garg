"""Unit tests for FeasibilityProjector, PostTradeAuditor, BreachLog, and RiskChecks."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from portfolio_ms.app.config import load_settings
from portfolio_ms.compliance.post_trade_audit import BreachLog, PostTradeAuditor
from portfolio_ms.compliance.repair import FeasibilityProjector
from portfolio_ms.domain.models import AssetClass, ClientAccount, RiskProfile
from portfolio_ms.domain.protocols import RiskCheck
from portfolio_ms.market.synthetic import SyntheticMarketGenerator
from portfolio_ms.risk.checks import (
    DrawdownCircuitBreakerCheck,
    ExAnteVolatilityCheck,
    ParametricVarCheck,
)
from tests.unit.rules._helpers import make_account, make_assets, make_policy, make_snapshot


@pytest.mark.unit
def test_feasibility_projector_enforces_bounds_and_fallback() -> None:
    settings = load_settings(Path("config.yaml"))
    market = SyntheticMarketGenerator(n_assets=20, horizon_days=30, seed=19)
    assets = market.assets()
    policy = settings.profile_policies[RiskProfile.CONSERVATIVE]
    restrictions = frozenset({"FOSSIL_FUEL"})
    projector = FeasibilityProjector()

    # Malicious/infeasible target weights: 100% in high-risk equity + NaNs
    raw = np.zeros(len(assets), dtype=np.float64)
    raw[0] = 2.5
    raw[1] = float("nan")
    res = projector.project(raw, assets=assets, policy=policy, restrictions=restrictions)
    assert not res.used_fallback
    w = res.weights
    assert np.isclose(np.sum(w), 1.0 - policy.min_cash_buffer, atol=1e-9)
    for i, a in enumerate(assets):
        assert 0.0 <= w[i] <= policy.max_single_weight + 1e-9
        if a.risk_rating > policy.max_risk_rating or bool(a.esg_flags & restrictions):
            assert w[i] <= 1e-12
    for ac, (lo, hi) in policy.asset_class_bounds.items():
        cls_sum = sum(float(w[i]) for i, a in enumerate(assets) if a.asset_class == ac)
        assert lo - 1e-9 <= cls_sum <= hi + 1e-9

    # Infeasible when all bonds are restricted (conservative requires min 40% bonds)
    all_bonds_restricted = frozenset(a.id for a in assets if a.asset_class == AssetClass.BOND)
    fallback_res = projector.project(
        raw,
        assets=assets,
        policy=policy,
        restrictions=all_bonds_restricted,
        last_compliant_weights=w,
    )
    assert fallback_res.used_fallback
    assert np.allclose(fallback_res.weights, w)

    cash_fallback = projector.project(
        raw,
        assets=assets,
        policy=policy,
        restrictions=all_bonds_restricted,
    )
    assert cash_fallback.used_fallback
    assert np.allclose(cash_fallback.weights, 0.0)


@pytest.mark.unit
def test_post_trade_auditor_and_risk_checks() -> None:
    snap = make_snapshot()
    policy = make_policy(max_risk_rating=3, max_single_weight=0.25, min_cash_buffer=0.10)
    auditor = PostTradeAuditor()
    log = BreachLog()

    # Compliant account -> zero breaches (policy allows max_single_weight=0.45)
    audit_policy = make_policy(max_risk_rating=3, max_single_weight=0.45, min_cash_buffer=0.10)
    good = make_account(
        cash=Decimal("20000.00"),
        positions={
            "BD_GOV": Decimal("400"),  # 40%
            "EQ_SAFE": Decimal("200"),  # 20%
            "CASH_MM": Decimal("200"),  # 20%
        },
    )
    assert auditor.audit_account(good, snap, audit_policy, breach_log=log) == ()
    assert log.is_clean()

    # Non-compliant account -> multiple breaches logged
    bad = make_account(
        cash=Decimal("1000.00"),
        positions={"EQ_RISKY": Decimal("500")},
        restrictions=frozenset({"FOSSIL_FUEL"}),
    )
    breaches = auditor.audit_account(bad, snap, policy, breach_log=log)
    codes = {b.rule_code for b in breaches}
    assert "POST_UNSUITABLE_HOLDING" in codes
    assert "POST_RESTRICTED_HOLDING" in codes
    assert "POST_SINGLE_WEIGHT" in codes
    assert "POST_CASH_BUFFER" in codes
    assert not log.is_clean()

    # RiskChecks
    assets = make_assets()
    aids = list(assets.keys())
    cov = np.diag([0.0001, 0.0040, 0.00002, 0.000001])  # EQ_RISKY has ~100% ann vol!
    vol_check = ExAnteVolatilityCheck()
    var_check = ParametricVarCheck()
    dd_check = DrawdownCircuitBreakerCheck(default_threshold=0.10)
    assert isinstance(vol_check, RiskCheck)
    assert isinstance(var_check, RiskCheck)
    assert isinstance(dd_check, RiskCheck)

    low_risk_w = {"EQ_SAFE": 0.20, "BD_GOV": 0.60, "CASH_MM": 0.10}
    high_risk_w = {"EQ_RISKY": 0.80}
    acct_dummy = ClientAccount(id="R1", profile=RiskProfile.MODERATE, cash=Decimal("80000.00"))
    assert vol_check.check(acct_dummy, low_risk_w, policy, cov, aids).passed
    assert not vol_check.check(acct_dummy, high_risk_w, policy, cov, aids).passed
    assert var_check.check(acct_dummy, low_risk_w, policy, cov, aids).passed
    assert not var_check.check(acct_dummy, high_risk_w, policy, cov, aids).passed

    assert dd_check.observe_nav("R1", 100_000.0) == 0.0
    dd = dd_check.observe_nav("R1", 80_000.0)
    assert np.isclose(dd, 0.20)
    scaled = dd_check.de_risk_weights(np.array([0.8, 0.0, 0.2, 0.0]), dd, policy)
    assert float(np.sum(scaled)) < 1.0
    assert not dd_check.check(acct_dummy, low_risk_w, policy, cov, aids).passed
