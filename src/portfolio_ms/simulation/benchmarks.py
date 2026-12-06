"""Latency, throughput, memory, 10x scale, and 20-seed statistical validation benchmarks."""

from __future__ import annotations

import json
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from portfolio_ms.agents.bus import MessageBus
from portfolio_ms.agents.orchestrator import OrchestratorAgent, SimulationResult
from portfolio_ms.app.config import Settings, load_settings
from portfolio_ms.clients.generator import ClientUniverseGenerator
from portfolio_ms.domain.protocols import Optimizer
from portfolio_ms.execution.cost_model import LinearPlusSqrtImpactCost
from portfolio_ms.execution.executor import SimulatedOrderExecutor
from portfolio_ms.market.estimators import LedoitWolfCovarianceEstimator
from portfolio_ms.market.signals import CompositeSignalModel
from portfolio_ms.market.synthetic import SyntheticMarketGenerator
from portfolio_ms.optimization.equal_weight import EqualWeightOptimizer
from portfolio_ms.optimization.mean_variance import MeanVarianceOptimizer
from portfolio_ms.optimization.strategic_benchmark import StrategicBenchmarkOptimizer
from portfolio_ms.reporting.audit import InMemoryEventSink
from portfolio_ms.reporting.metrics import build_aggregate_report
from portfolio_ms.reporting.stats import bootstrap_ci, paired_bootstrap_test
from portfolio_ms.simulation.clock import StepClock
from portfolio_ms.simulation.triggers import (
    CalendarTrigger,
    ComplianceCureTrigger,
    CompositeRebalanceTrigger,
    EventTrigger,
)


@dataclass(frozen=True, slots=True)
class PerfMetrics:
    """Measured latency, throughput, and peak memory for a simulation run."""

    label: str
    n_clients: int
    horizon_days: int
    wall_seconds: float
    account_days_per_sec: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    peak_memory_mb: float
    breach_count: int
    total_trades: int


def _run_once(
    settings: Settings,
    *,
    seed: int,
    n_clients: int,
    horizon_days: int,
    optimizer_kind: str = "mean_variance",
    buy_and_hold: bool = False,
) -> tuple[SimulationResult, SyntheticMarketGenerator]:
    run_settings = settings.model_copy(
        update={
            "seed": seed,
            "n_clients": n_clients,
            "horizon_days": horizon_days,
            "optimization": settings.optimization.model_copy(update={"optimizer": optimizer_kind}),
        }
    )
    market = SyntheticMarketGenerator(
        n_assets=run_settings.n_assets,
        horizon_days=horizon_days,
        rng=np.random.default_rng(seed),
    )
    clients = ClientUniverseGenerator(run_settings).generate(
        market.assets(), rng=np.random.default_rng(seed + 101)
    )
    opt: Optimizer
    if optimizer_kind == "strategic_benchmark":
        opt = StrategicBenchmarkOptimizer()
    elif optimizer_kind == "equal_weight":
        opt = EqualWeightOptimizer()
    else:
        opt = MeanVarianceOptimizer()

    cost_model = LinearPlusSqrtImpactCost(
        commission_bps=run_settings.cost_model.commission_bps,
        half_spread_bps=0.5 * run_settings.cost_model.slippage_bps,
        impact_coeff=run_settings.cost_model.market_impact_coeff,
    )
    orch = OrchestratorAgent(
        settings=run_settings,
        clock=StepClock(),
        price_source=market,
        covariance_estimator=LedoitWolfCovarianceEstimator(),
        signal_model=CompositeSignalModel(),
        optimizer=opt,
        executor=SimulatedOrderExecutor(cost_model=cost_model),
        bus=MessageBus(sink=InMemoryEventSink()),
    )
    if buy_and_hold:
        orch._trigger = CompositeRebalanceTrigger(
            triggers=(ComplianceCureTrigger(), EventTrigger(), CalendarTrigger(10_000))
        )
    return orch.run(clients), market


def _profile_run(
    label: str, settings: Settings, *, n_clients: int, horizon_days: int
) -> PerfMetrics:
    # Measure true wall time and per-decision latency without tracemalloc allocation overhead
    t0 = time.perf_counter()
    res, _ = _run_once(settings, seed=settings.seed, n_clients=n_clients, horizon_days=horizon_days)
    wall = time.perf_counter() - t0

    # Separate quick tracemalloc pass (<= 22 days covering rebalance + EOD audit) for peak memory
    mem_days = min(horizon_days, 25)
    tracemalloc.start()
    _run_once(settings, seed=settings.seed, n_clients=n_clients, horizon_days=mem_days)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    lats_ms = np.asarray(res.decision_latencies_ns, dtype=np.float64) / 1e6
    if len(lats_ms) > 0:
        p50, p95, p99 = (float(x) for x in np.percentile(lats_ms, [50.0, 95.0, 99.0]))
    else:
        p50 = p95 = p99 = 0.0

    return PerfMetrics(
        label=label,
        n_clients=n_clients,
        horizon_days=horizon_days,
        wall_seconds=round(wall, 3),
        account_days_per_sec=round((n_clients * horizon_days) / max(wall, 1e-6), 1),
        p50_latency_ms=round(p50, 3),
        p95_latency_ms=round(p95, 3),
        p99_latency_ms=round(p99, 3),
        peak_memory_mb=round(peak_bytes / (1024.0 * 1024.0), 2),
        breach_count=len(res.breach_log),
        total_trades=res.total_trades,
    )


def run_benchmark_suite(
    *,
    config_path: Path,
    seeds: int = 20,
    scale: int = 10,
    out_dir: Path = Path("benchmarks"),
    stat_horizon_days: int = 252,
    scale_horizon_days: int = 63,
) -> dict[str, object]:
    """Run baseline + 10x scale perf benchmarks and N-seed statistical validation."""
    settings = load_settings(config_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_perf = _profile_run(
        "baseline_50x504",
        settings,
        n_clients=settings.n_clients,
        horizon_days=settings.horizon_days,
    )
    scale_clients = settings.n_clients * max(1, scale)
    scale_perf = _profile_run(
        f"scale_{scale}x_{scale_clients}x{scale_horizon_days}",
        settings,
        n_clients=scale_clients,
        horizon_days=scale_horizon_days,
    )

    active_sharpes: list[float] = []
    active_mdds: list[float] = []
    bh_sharpes: list[float] = []
    bh_mdds: list[float] = []
    ew_sharpes: list[float] = []
    ew_mdds: list[float] = []

    stat_clients = min(10, settings.n_clients)
    for idx in range(seeds):
        seed_val = settings.seed + idx * 17
        res_act, mkt_act = _run_once(
            settings,
            seed=seed_val,
            n_clients=stat_clients,
            horizon_days=stat_horizon_days,
            optimizer_kind="mean_variance",
        )
        rep_act = build_aggregate_report(
            res_act,
            settings=settings.model_copy(
                update={"n_clients": stat_clients, "horizon_days": stat_horizon_days}
            ),
            price_source=mkt_act,
        )
        active_sharpes.append(rep_act.mean_sharpe)
        active_mdds.append(rep_act.mean_max_drawdown)

        res_bh, mkt_bh = _run_once(
            settings,
            seed=seed_val,
            n_clients=stat_clients,
            horizon_days=stat_horizon_days,
            optimizer_kind="strategic_benchmark",
            buy_and_hold=True,
        )
        rep_bh = build_aggregate_report(
            res_bh,
            settings=settings.model_copy(
                update={"n_clients": stat_clients, "horizon_days": stat_horizon_days}
            ),
            price_source=mkt_bh,
        )
        bh_sharpes.append(rep_bh.mean_sharpe)
        bh_mdds.append(rep_bh.mean_max_drawdown)

        res_ew, mkt_ew = _run_once(
            settings,
            seed=seed_val,
            n_clients=stat_clients,
            horizon_days=stat_horizon_days,
            optimizer_kind="equal_weight",
        )
        rep_ew = build_aggregate_report(
            res_ew,
            settings=settings.model_copy(
                update={"n_clients": stat_clients, "horizon_days": stat_horizon_days}
            ),
            price_source=mkt_ew,
        )
        ew_sharpes.append(rep_ew.mean_sharpe)
        ew_mdds.append(rep_ew.mean_max_drawdown)

    sig_bh = paired_bootstrap_test(
        active_sharpes, bh_sharpes, baseline_name="StaticStrategicBuyAndHold"
    )
    sig_ew = paired_bootstrap_test(active_sharpes, ew_sharpes, baseline_name="EqualWeightMonthly")

    payload: dict[str, object] = {
        "performance": {
            "baseline": asdict(baseline_perf),
            "scale_10x": asdict(scale_perf),
        },
        "statistical_validation": {
            "n_seeds": seeds,
            "horizon_days": stat_horizon_days,
            "clients_per_seed": stat_clients,
            "active_sharpe": asdict(bootstrap_ci(active_sharpes)),
            "active_max_drawdown": asdict(bootstrap_ci(active_mdds)),
            "static_benchmark_sharpe": asdict(bootstrap_ci(bh_sharpes)),
            "static_benchmark_max_drawdown": asdict(bootstrap_ci(bh_mdds)),
            "equal_weight_sharpe": asdict(bootstrap_ci(ew_sharpes)),
            "equal_weight_max_drawdown": asdict(bootstrap_ci(ew_mdds)),
            "paired_diff_vs_static_benchmark": asdict(sig_bh),
            "paired_diff_vs_equal_weight": asdict(sig_ew),
        },
    }

    (out_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "results.md").write_text(
        _format_markdown(baseline_perf, scale_perf, payload["statistical_validation"]),
        encoding="utf-8",
    )
    return payload


def _format_markdown(base: PerfMetrics, scale: PerfMetrics, stat: object) -> str:
    assert isinstance(stat, dict)
    act_s = stat["active_sharpe"]
    bh_s = stat["static_benchmark_sharpe"]
    ew_s = stat["equal_weight_sharpe"]
    act_d = stat["active_max_drawdown"]
    sig_bh = stat["paired_diff_vs_static_benchmark"]
    sig_ew = stat["paired_diff_vs_equal_weight"]

    lines = [
        "# Benchmark & Quantitative Validation Results",
        "",
        "## System Performance",
        "",
        (
            "| Run | Clients | Days | Wall (s) | Acct-Days/s | p50 (ms) | p95 (ms) "
            "| p99 (ms) | Peak Mem (MB) | Breaches |"
        ),
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| {base.label} | {base.n_clients} | {base.horizon_days} | "
            f"{base.wall_seconds:.2f} | {base.account_days_per_sec:.1f} | "
            f"{base.p50_latency_ms:.2f} | {base.p95_latency_ms:.2f} | "
            f"{base.p99_latency_ms:.2f} | {base.peak_memory_mb:.2f} | {base.breach_count} |"
        ),
        (
            f"| {scale.label} | {scale.n_clients} | {scale.horizon_days} | "
            f"{scale.wall_seconds:.2f} | {scale.account_days_per_sec:.1f} | "
            f"{scale.p50_latency_ms:.2f} | {scale.p95_latency_ms:.2f} | "
            f"{scale.p99_latency_ms:.2f} | {scale.peak_memory_mb:.2f} | {scale.breach_count} |"
        ),
        "",
        f"## Statistical Validation ({stat['n_seeds']} Seeds)",
        "",
        "| Strategy | Mean Sharpe | 95% Sharpe CI | Mean Max DD |",
        "| :--- | ---: | ---: | ---: |",
        (
            f"| Active Multi-Agent | {act_s['mean']:.3f} | "
            f"[{act_s['ci_low']:.3f}, {act_s['ci_high']:.3f}] | "
            f"{act_d['mean'] * 100:.2f}% |"
        ),
        (
            f"| Static Buy-and-Hold | {bh_s['mean']:.3f} | "
            f"[{bh_s['ci_low']:.3f}, {bh_s['ci_high']:.3f}] | "
            f"{stat['static_benchmark_max_drawdown']['mean'] * 100:.2f}% |"
        ),
        (
            f"| Equal-Weight Monthly | {ew_s['mean']:.3f} | "
            f"[{ew_s['ci_low']:.3f}, {ew_s['ci_high']:.3f}] | "
            f"{stat['equal_weight_max_drawdown']['mean'] * 100:.2f}% |"
        ),
        "",
        (
            f"- **Paired Sharpe Diff vs Static Buy-and-Hold**: `{sig_bh['mean_diff']:+.4f}` "
            f"(95% CI `[{sig_bh['ci_low']:+.4f}, {sig_bh['ci_high']:+.4f}]`, "
            f"p={sig_bh['p_value_one_sided']:.4f}, significant={sig_bh['is_significant']})"
        ),
        (
            f"- **Paired Sharpe Diff vs Equal-Weight Monthly**: `{sig_ew['mean_diff']:+.4f}` "
            f"(95% CI `[{sig_ew['ci_low']:+.4f}, {sig_ew['ci_high']:+.4f}]`, "
            f"p={sig_ew['p_value_one_sided']:.4f}, significant={sig_ew['is_significant']})"
        ),
        "",
    ]
    return "\n".join(lines)
