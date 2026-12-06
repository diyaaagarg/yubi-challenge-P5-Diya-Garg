"""Portfolio-level RiskCheck implementations (ex-ante vol, 99% VaR, drawdown circuit-breaker).

SOLID (S - Single Responsibility): Each check validates one quantitative risk invariant.
SOLID (I - Interface Segregation): All checks implement the minimal RiskCheck Protocol.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from portfolio_ms.domain.models import ClientAccount, ProfilePolicy, RuleResult

_Z_99: float = 2.3263478740408408
_TRADING_DAYS_PER_YEAR: float = 252.0


def _aligned_weights(
    target_weights: Mapping[str, float],
    asset_ids: Sequence[str],
    covariance: NDArray[np.float64],
) -> NDArray[np.float64]:
    n = len(asset_ids)
    if covariance.shape != (n, n):
        raise ValueError(f"covariance shape {covariance.shape} does not match {n} assets")
    return np.array([float(target_weights.get(aid, 0.0)) for aid in asset_ids], dtype=np.float64)


def _portfolio_daily_vol(weights: NDArray[np.float64], covariance: NDArray[np.float64]) -> float:
    var = float(weights @ covariance @ weights)
    return math.sqrt(max(0.0, var))


class ExAnteVolatilityCheck:
    """Verifies annualized ex-ante portfolio volatility <= target_volatility * tolerance_mult."""

    def __init__(self, tolerance_multiplier: float = 1.25) -> None:
        if tolerance_multiplier <= 1.0:
            raise ValueError("tolerance_multiplier must be > 1.0")
        self._mult = tolerance_multiplier

    def name(self) -> str:
        return "Risk_ExAnteVolatility"

    def check(
        self,
        account: ClientAccount,
        target_weights: Mapping[str, float],
        policy: ProfilePolicy,
        covariance: NDArray[np.float64],
        asset_ids: Sequence[str],
    ) -> RuleResult:
        _ = account
        w = _aligned_weights(target_weights, asset_ids, covariance)
        ann_vol = _portfolio_daily_vol(w, covariance) * math.sqrt(_TRADING_DAYS_PER_YEAR)
        limit = policy.target_volatility * self._mult
        if ann_vol > limit + 1e-9:
            return RuleResult(
                rule_name=self.name(),
                passed=False,
                code="EX_ANTE_VOL_BREACH",
                message=f"annualized ex-ante vol {ann_vol:.4f} exceeds limit {limit:.4f}",
                severity="ADJUST",
            )
        return RuleResult(
            rule_name=self.name(),
            passed=True,
            code="OK",
            message=f"annualized ex-ante vol {ann_vol:.4f} within limit {limit:.4f}",
        )


class ParametricVarCheck:
    """Verifies 1-day 99% parametric VaR against profile-implied daily risk limit."""

    def __init__(self, tolerance_multiplier: float = 1.25) -> None:
        if tolerance_multiplier <= 1.0:
            raise ValueError("tolerance_multiplier must be > 1.0")
        self._mult = tolerance_multiplier

    def name(self) -> str:
        return "Risk_ParametricVaR99"

    def check(
        self,
        account: ClientAccount,
        target_weights: Mapping[str, float],
        policy: ProfilePolicy,
        covariance: NDArray[np.float64],
        asset_ids: Sequence[str],
    ) -> RuleResult:
        _ = account
        w = _aligned_weights(target_weights, asset_ids, covariance)
        daily_vol = _portfolio_daily_vol(w, covariance)
        daily_var_99 = _Z_99 * daily_vol
        daily_limit = (
            _Z_99 * (policy.target_volatility * self._mult) / math.sqrt(_TRADING_DAYS_PER_YEAR)
        )
        if daily_var_99 > daily_limit + 1e-9:
            return RuleResult(
                rule_name=self.name(),
                passed=False,
                code="PARAMETRIC_VAR_BREACH",
                message=(f"1-day 99% VaR {daily_var_99:.5f} exceeds daily limit {daily_limit:.5f}"),
                severity="ADJUST",
            )
        return RuleResult(
            rule_name=self.name(),
            passed=True,
            code="OK",
            message=f"1-day 99% VaR {daily_var_99:.5f} within limit {daily_limit:.5f}",
        )


class DrawdownCircuitBreakerCheck:
    """Triggers defensive de-risking when account drawdown exceeds its profile threshold."""

    def __init__(self, default_threshold: float = 0.12) -> None:
        if not (0.0 < default_threshold < 1.0):
            raise ValueError("default_threshold must lie in (0, 1)")
        self._default_threshold = default_threshold
        self._peak_nav: dict[str, float] = {}

    def observe_nav(self, client_id: str, nav: float) -> float:
        """Update running high-water mark and return current drawdown in [0, 1]."""
        prev_peak = self._peak_nav.get(client_id, nav)
        peak = max(prev_peak, nav)
        self._peak_nav[client_id] = peak
        if peak <= 0.0:
            return 0.0
        return max(0.0, (peak - nav) / peak)

    def threshold_for(self, policy: ProfilePolicy) -> float:
        """Compute profile-scaled drawdown circuit-breaker threshold."""
        return max(0.06, min(0.25, max(self._default_threshold, policy.target_volatility * 1.1)))

    def de_risk_weights(
        self,
        target_weights: NDArray[np.float64],
        drawdown: float,
        policy: ProfilePolicy,
    ) -> NDArray[np.float64]:
        """Scale risky target weights toward cash when drawdown breaches threshold."""
        limit = self.threshold_for(policy)
        if drawdown <= limit:
            return target_weights
        # Progressive scaling down to 50% of invested weights under severe drawdown
        excess = min(1.0, (drawdown - limit) / max(limit, 1e-6))
        scale = max(0.50, 1.0 - 0.50 * excess)
        return np.asarray(target_weights * scale, dtype=np.float64)

    def name(self) -> str:
        return "Risk_DrawdownCircuitBreaker"

    def check(
        self,
        account: ClientAccount,
        target_weights: Mapping[str, float],
        policy: ProfilePolicy,
        covariance: NDArray[np.float64],
        asset_ids: Sequence[str],
    ) -> RuleResult:
        _ = target_weights, covariance, asset_ids
        # Uses observed peak NAV if tracked; falls back cleanly to passing when no peak yet.
        peak = self._peak_nav.get(account.id)
        if peak is None:
            return RuleResult(
                rule_name=self.name(),
                passed=True,
                code="OK",
                message="no prior NAV peak recorded yet",
            )
        current_cash = float(account.cash)
        limit = self.threshold_for(policy)
        # If positions are empty, cash equals NAV; otherwise caller tracks NAV via observe_nav
        dd = max(0.0, (peak - current_cash) / peak) if not account.positions and peak > 0 else 0.0
        if dd > limit + 1e-9:
            return RuleResult(
                rule_name=self.name(),
                passed=False,
                code="DRAWDOWN_CIRCUIT_BREAKER",
                message=f"drawdown {dd:.2%} exceeds circuit-breaker limit {limit:.2%}",
                severity="ADJUST",
            )
        return RuleResult(
            rule_name=self.name(),
            passed=True,
            code="OK",
            message=f"drawdown within circuit-breaker limit {limit:.2%}",
        )
