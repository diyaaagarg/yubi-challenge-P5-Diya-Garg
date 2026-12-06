"""MarketResearchAgent producing expected-return signals and PSD covariance < t."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from portfolio_ms.agents.messages import MarketSignalsMessage
from portfolio_ms.domain.protocols import CovarianceEstimator, PriceSource, SignalModel
from portfolio_ms.market.estimators import extract_past_returns


class MarketResearchAgent:
    """Computes return forecasts and covariance strictly from prices prior to step t."""

    def __init__(
        self,
        *,
        signal_model: SignalModel,
        covariance_estimator: CovarianceEstimator,
        lookback_days: int = 63,
    ) -> None:
        self._signal_model = signal_model
        self._cov_estimator = covariance_estimator
        self._lookback = lookback_days

    def analyze(self, price_source: PriceSource, step: int) -> MarketSignalsMessage:
        """Analyze market history strictly up to ``step - 1`` (zero look-ahead)."""
        asset_ids = price_source.asset_ids()
        n_assets = len(asset_ids)
        returns = extract_past_returns(price_source, current_step=step, lookback=self._lookback)
        covariance = self._cov_estimator.estimate(returns)

        if step < 2:
            expected_returns: NDArray[np.float64] = np.zeros(n_assets, dtype=np.float64)
        else:
            start = max(0, step - 252)
            rows = [
                [float(price_source.prices_at(s)[aid]) for aid in asset_ids]
                for s in range(start, step)
            ]
            window = np.asarray(rows, dtype=np.float64)
            expected_returns = self._signal_model.predict(window, step)

        return MarketSignalsMessage(
            step=step,
            asset_ids=asset_ids,
            expected_returns=expected_returns,
            covariance=covariance,
        )
