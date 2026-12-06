"""RiskAgent enforcing ex-ante volatility, 99% VaR, and drawdown circuit-breaker limits."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from portfolio_ms.agents.messages import (
    MarketSignalsMessage,
    RiskAdjustedTargetMessage,
    TargetWeightsMessage,
)
from portfolio_ms.domain.models import ClientAccount, ProfilePolicy, RuleResult
from portfolio_ms.risk.checks import (
    DrawdownCircuitBreakerCheck,
    ExAnteVolatilityCheck,
    ParametricVarCheck,
)


class RiskAgent:
    """Applies quantitative RiskChecks and scales down excess risk toward benchmark/cash."""

    def __init__(
        self,
        *,
        vol_check: ExAnteVolatilityCheck | None = None,
        var_check: ParametricVarCheck | None = None,
        drawdown_check: DrawdownCircuitBreakerCheck | None = None,
    ) -> None:
        self._vol = ExAnteVolatilityCheck() if vol_check is None else vol_check
        self._var = ParametricVarCheck() if var_check is None else var_check
        self._dd = DrawdownCircuitBreakerCheck() if drawdown_check is None else drawdown_check

    def review(
        self,
        *,
        account: ClientAccount,
        policy: ProfilePolicy,
        current_nav: float,
        target_msg: TargetWeightsMessage,
        signals: MarketSignalsMessage,
    ) -> RiskAdjustedTargetMessage:
        """Check ex-ante risk and de-risk target weights whenever limits or drawdowns trigger."""
        drawdown = self._dd.observe_nav(account.id, current_nav)
        weights = target_msg.target_weights.copy()
        de_risked = False

        if drawdown > self._dd.threshold_for(policy):
            weights = self._dd.de_risk_weights(weights, drawdown, policy)
            de_risked = True

        # Iteratively blend toward strategic benchmark (or scale) if vol or VaR exceeds limit
        for _ in range(10):
            w_map = _to_weight_map(signals.asset_ids, weights)
            vol_res = self._vol.check(account, w_map, policy, signals.covariance, signals.asset_ids)
            var_res = self._var.check(account, w_map, policy, signals.covariance, signals.asset_ids)
            if vol_res.passed and var_res.passed:
                break
            de_risked = True
            weights = 0.65 * weights + 0.35 * target_msg.benchmark_weights
            # If benchmark itself still exceeds vol under crisis cov, scale down risky exposure
            w_map = _to_weight_map(signals.asset_ids, weights)
            if not self._vol.check(
                account, w_map, policy, signals.covariance, signals.asset_ids
            ).passed:
                weights *= 0.85

        final_map = _to_weight_map(signals.asset_ids, weights)
        results: tuple[RuleResult, ...] = (
            self._vol.check(account, final_map, policy, signals.covariance, signals.asset_ids),
            self._var.check(account, final_map, policy, signals.covariance, signals.asset_ids),
            self._dd.check(account, final_map, policy, signals.covariance, signals.asset_ids),
        )
        return RiskAdjustedTargetMessage(
            step=target_msg.step,
            client_id=account.id,
            asset_ids=target_msg.asset_ids,
            target_weights=weights,
            risk_results=results,
            de_risked=de_risked,
        )


def _to_weight_map(asset_ids: Sequence[str], weights: NDArray[np.float64]) -> dict[str, float]:
    return {aid: float(weights[i]) for i, aid in enumerate(asset_ids)}
