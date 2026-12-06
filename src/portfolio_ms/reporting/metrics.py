"""Quantitative performance, risk-adjusted return, and compliance telemetry metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from portfolio_ms.app.config import Settings
from portfolio_ms.domain.models import ProfilePolicy, RiskProfile
from portfolio_ms.domain.protocols import PriceSource
from portfolio_ms.optimization.strategic_benchmark import StrategicBenchmarkOptimizer

if TYPE_CHECKING:
    from portfolio_ms.agents.orchestrator import SimulationResult

_TRADING_DAYS = 252.0


@dataclass(frozen=True, slots=True)
class AccountMetrics:
    """Quantitative and compliance summary metrics for a single client account."""

    client_id: str
    profile: RiskProfile
    final_nav: float
    cagr: float
    annualized_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    annualized_turnover: float
    total_costs: float
    tracking_error: float
    pct_days_in_vol_band: float
    n_trades: int
    n_cures: int


@dataclass(frozen=True, slots=True)
class AggregateReport:
    """Aggregated portfolio metrics, profile curves, and compliance counters."""

    account_metrics: tuple[AccountMetrics, ...]
    mean_cagr: float
    mean_sharpe: float
    mean_sortino: float
    mean_max_drawdown: float
    mean_calmar: float
    total_final_nav: float
    total_costs: float
    breach_count: int
    total_trades: int
    total_cures: int
    projector_repairs: int
    rejections_by_rule: dict[str, int]
    profile_wealth_curves: dict[RiskProfile, tuple[float, ...]]
    profile_drawdown_curves: dict[RiskProfile, tuple[float, ...]]


def compute_twr_returns(navs: Sequence[float], flows: Sequence[float]) -> NDArray[np.float64]:
    """Compute daily Time-Weighted Returns stripping external deposits/withdrawals."""
    n = len(navs)
    if n < 2:
        return np.zeros(0, dtype=np.float64)
    if len(flows) != n:
        raise ValueError("navs and flows must have identical length")
    rets = np.zeros(n - 1, dtype=np.float64)
    for t in range(1, n):
        prev_nav = float(navs[t - 1])
        if prev_nav <= 1e-9:
            rets[t - 1] = 0.0
        else:
            rets[t - 1] = ((float(navs[t]) - float(flows[t])) / prev_nav) - 1.0
    return rets


def compute_return_metrics(
    returns: NDArray[np.float64],
    *,
    annual_rf: float = 0.035,
    benchmark_returns: NDArray[np.float64] | None = None,
    target_volatility: float = 0.12,
) -> dict[str, float]:
    """Compute CAGR, vol, Sharpe, Sortino, Max Drawdown, Calmar, TE, and vol-band %."""
    t_len = len(returns)
    if t_len == 0:
        return {
            "cagr": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_drawdown": 0.0,
            "calmar": 0.0,
            "tracking_error": 0.0,
            "pct_days_in_vol_band": 100.0,
        }

    wealth = np.cumprod(1.0 + returns)
    total_growth = max(1e-12, float(wealth[-1]))
    cagr = (total_growth ** (_TRADING_DAYS / float(t_len))) - 1.0

    ddof = 1 if t_len > 1 else 0
    ann_vol = float(np.std(returns, ddof=ddof)) * math.sqrt(_TRADING_DAYS)

    daily_rf = annual_rf / _TRADING_DAYS
    excess = returns - daily_rf
    mean_excess = float(np.mean(excess))
    std_excess = float(np.std(excess, ddof=ddof))
    sharpe = (mean_excess / std_excess) * math.sqrt(_TRADING_DAYS) if std_excess > 1e-12 else 0.0

    downside = np.minimum(0.0, excess)
    downside_dev = math.sqrt(float(np.mean(downside**2)))
    sortino = (
        (mean_excess / downside_dev) * math.sqrt(_TRADING_DAYS) if downside_dev > 1e-12 else 0.0
    )

    wealth_with_start = np.concatenate(([1.0], wealth))
    peaks = np.maximum.accumulate(wealth_with_start)
    drawdowns = (peaks - wealth_with_start) / np.maximum(peaks, 1e-12)
    max_dd = float(np.max(drawdowns))
    calmar = cagr / max_dd if max_dd > 1e-9 else 0.0

    if benchmark_returns is not None and len(benchmark_returns) == t_len and t_len > 1:
        tracking_error = float(np.std(returns - benchmark_returns, ddof=1)) * math.sqrt(
            _TRADING_DAYS
        )
    else:
        tracking_error = 0.0

    # Rolling 21-day realized vol within [0, target_volatility * 1.25]
    win = min(21, t_len)
    if t_len < 2:
        pct_in_band = 100.0
    else:
        upper = target_volatility * 1.25
        in_band = 0
        total_wins = max(1, t_len - win + 1)
        for i in range(total_wins):
            sub = returns[i : i + win]
            r_vol = float(np.std(sub, ddof=1 if len(sub) > 1 else 0)) * math.sqrt(_TRADING_DAYS)
            if r_vol <= upper + 1e-9:
                in_band += 1
        pct_in_band = 100.0 * float(in_band) / float(total_wins)

    return {
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "tracking_error": tracking_error,
        "pct_days_in_vol_band": pct_in_band,
    }


def _benchmark_daily_returns(
    price_source: PriceSource,
    policy: ProfilePolicy,
    horizon: int,
) -> NDArray[np.float64]:
    assets = price_source.assets()
    n = len(assets)
    bench_w = StrategicBenchmarkOptimizer().optimize(
        np.zeros(n, dtype=np.float64),
        np.eye(n, dtype=np.float64) * 1e-4,
        policy,
        assets,
        np.zeros(n, dtype=np.float64),
        frozenset(),
    )
    aids = price_source.asset_ids()
    rets = np.zeros(max(0, horizon - 1), dtype=np.float64)
    prev_p = np.array([float(price_source.prices_at(0)[aid]) for aid in aids], dtype=np.float64)
    for t in range(1, horizon):
        curr_p = np.array([float(price_source.prices_at(t)[aid]) for aid in aids], dtype=np.float64)
        asset_ret = (curr_p / np.maximum(prev_p, 1e-9)) - 1.0
        rets[t - 1] = float(bench_w @ asset_ret)
        prev_p = curr_p
    return rets


def build_aggregate_report(
    result: SimulationResult,
    *,
    settings: Settings,
    price_source: PriceSource,
) -> AggregateReport:
    """Compute per-account and aggregated performance and compliance metrics."""
    horizon = min(settings.horizon_days, price_source.total_steps())
    rf = settings.market.annual_risk_free_rate
    bench_cache: dict[RiskProfile, NDArray[np.float64]] = {
        p: _benchmark_daily_returns(price_source, settings.profile_policies[p], horizon)
        for p in RiskProfile
    }

    acct_metrics: list[AccountMetrics] = []
    wealth_by_profile: dict[RiskProfile, list[NDArray[np.float64]]] = {p: [] for p in RiskProfile}
    dd_by_profile: dict[RiskProfile, list[NDArray[np.float64]]] = {p: [] for p in RiskProfile}

    for acct in result.final_accounts:
        navs = [float(x) for x in result.nav_histories[acct.id]]
        flows = [float(x) for x in result.flow_histories[acct.id]]
        rets = compute_twr_returns(navs, flows)
        policy = settings.profile_policies[acct.profile]
        stats = compute_return_metrics(
            rets,
            annual_rf=rf,
            benchmark_returns=bench_cache[acct.profile],
            target_volatility=policy.target_volatility,
        )

        wealth = np.concatenate(([1.0], np.cumprod(1.0 + rets))) if len(rets) > 0 else np.ones(1)
        peaks = np.maximum.accumulate(wealth)
        dd_curve = (peaks - wealth) / np.maximum(peaks, 1e-12)
        wealth_by_profile[acct.profile].append(wealth)
        dd_by_profile[acct.profile].append(dd_curve)

        mean_nav = max(1.0, float(np.mean(navs))) if navs else 1.0
        ann_turn = (float(result.turnover_notional.get(acct.id, 0)) / mean_nav) * (
            _TRADING_DAYS / max(1, len(rets))
        )
        fees = float(result.ledger.total_fees_of(acct.id))

        acct_metrics.append(
            AccountMetrics(
                client_id=acct.id,
                profile=acct.profile,
                final_nav=navs[-1] if navs else 0.0,
                cagr=stats["cagr"],
                annualized_vol=stats["ann_vol"],
                sharpe=stats["sharpe"],
                sortino=stats["sortino"],
                max_drawdown=stats["max_drawdown"],
                calmar=stats["calmar"],
                annualized_turnover=ann_turn,
                total_costs=fees,
                tracking_error=stats["tracking_error"],
                pct_days_in_vol_band=stats["pct_days_in_vol_band"],
                n_trades=result.trade_counts.get(acct.id, 0),
                n_cures=result.cure_counts.get(acct.id, 0),
            )
        )

    profile_wealth: dict[RiskProfile, tuple[float, ...]] = {}
    profile_dd: dict[RiskProfile, tuple[float, ...]] = {}
    for prof in RiskProfile:
        if wealth_by_profile[prof]:
            mean_w = np.mean(np.vstack(wealth_by_profile[prof]), axis=0)
            mean_d = np.mean(np.vstack(dd_by_profile[prof]), axis=0)
            profile_wealth[prof] = tuple(float(x) for x in mean_w)
            profile_dd[prof] = tuple(float(x) for x in mean_d)

    n_accts = max(1, len(acct_metrics))
    return AggregateReport(
        account_metrics=tuple(acct_metrics),
        mean_cagr=sum(m.cagr for m in acct_metrics) / n_accts,
        mean_sharpe=sum(m.sharpe for m in acct_metrics) / n_accts,
        mean_sortino=sum(m.sortino for m in acct_metrics) / n_accts,
        mean_max_drawdown=sum(m.max_drawdown for m in acct_metrics) / n_accts,
        mean_calmar=sum(m.calmar for m in acct_metrics) / n_accts,
        total_final_nav=sum(m.final_nav for m in acct_metrics),
        total_costs=sum(m.total_costs for m in acct_metrics),
        breach_count=len(result.breach_log),
        total_trades=result.total_trades,
        total_cures=sum(result.cure_counts.values()),
        projector_repairs=result.projector_repairs,
        rejections_by_rule=dict(result.rejections_by_rule),
        profile_wealth_curves=profile_wealth,
        profile_drawdown_curves=profile_dd,
    )
