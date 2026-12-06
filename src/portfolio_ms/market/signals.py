"""Expected-return SignalModel strategies operating strictly on historical price windows < t."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from portfolio_ms.domain.protocols import SignalModel
from portfolio_ms.domain.registry import Registry


class Momentum12_1SignalModel:  # noqa: N801
    """12-1 month time-series momentum signal (252d return skipping most recent 21d)."""

    def predict(self, prices_window: NDArray[np.float64], step: int) -> NDArray[np.float64]:
        _ = step
        t_len, n_assets = prices_window.shape
        if t_len < 30:
            return np.zeros(n_assets, dtype=np.float64)
        skip = min(21, max(1, t_len // 6))
        end_idx = max(1, t_len - skip)
        start_idx = max(0, t_len - 252)
        if end_idx <= start_idx:
            return np.zeros(n_assets, dtype=np.float64)
        p_start = np.maximum(prices_window[start_idx], 1e-6)
        p_end = np.maximum(prices_window[end_idx], 1e-6)
        raw = (p_end / p_start) - 1.0
        return np.asarray(np.clip(raw * 0.25, -0.15, 0.20), dtype=np.float64)


class LowVolatilitySignalModel:
    """Defensive low-volatility factor favoring lower realized daily variance assets."""

    def predict(self, prices_window: NDArray[np.float64], step: int) -> NDArray[np.float64]:
        _ = step
        t_len, n_assets = prices_window.shape
        if t_len < 10:
            return np.zeros(n_assets, dtype=np.float64)
        p0 = np.maximum(prices_window[:-1], 1e-6)
        p1 = np.maximum(prices_window[1:], 1e-6)
        rets = np.log(p1 / p0)
        vols = np.std(rets, axis=0) * np.sqrt(252.0)
        inv_vol = 1.0 / np.maximum(vols, 0.02)
        centered = inv_vol - float(np.mean(inv_vol))
        norm = max(float(np.std(centered)), 1e-6)
        return np.asarray(np.clip(0.03 * (centered / norm), -0.08, 0.08), dtype=np.float64)


class MeanReversionZScoreSignalModel:
    """Short-horizon 21-day mean-reversion z-score expected return signal."""

    def predict(self, prices_window: NDArray[np.float64], step: int) -> NDArray[np.float64]:
        _ = step
        t_len, n_assets = prices_window.shape
        if t_len < 15:
            return np.zeros(n_assets, dtype=np.float64)
        window = prices_window[-min(21, t_len) :]
        mean_p = np.mean(window, axis=0)
        std_p = np.maximum(np.std(window, axis=0), 1e-6)
        z = (window[-1] - mean_p) / std_p
        return np.asarray(np.clip(-0.02 * z, -0.06, 0.06), dtype=np.float64)


class CompositeSignalModel:
    """Weighted ensemble of 12-1 momentum, low-volatility, and mean-reversion signals."""

    def __init__(self) -> None:
        self._mom = Momentum12_1SignalModel()
        self._low_vol = LowVolatilitySignalModel()
        self._mr = MeanReversionZScoreSignalModel()

    def predict(self, prices_window: NDArray[np.float64], step: int) -> NDArray[np.float64]:
        s_mom = self._mom.predict(prices_window, step)
        s_lv = self._low_vol.predict(prices_window, step)
        s_mr = self._mr.predict(prices_window, step)
        return np.asarray(0.45 * s_mom + 0.35 * s_lv + 0.20 * s_mr, dtype=np.float64)


def build_signal_registry() -> Registry[SignalModel]:
    """Create and populate the Open/Closed SignalModel registry."""
    reg: Registry[SignalModel] = Registry("signal_model")
    reg.register("momentum_12_1", Momentum12_1SignalModel)
    reg.register("low_vol", LowVolatilitySignalModel)
    reg.register("mean_reversion", MeanReversionZScoreSignalModel)
    reg.register("composite", CompositeSignalModel)
    return reg
