"""Command-line interface for running simulations and benchmarks."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from portfolio_ms.agents.orchestrator import OrchestratorAgent
from portfolio_ms.app.bootstrap import bootstrap
from portfolio_ms.clients.generator import ClientUniverseGenerator
from portfolio_ms.reporting.html_report import ScenarioSummaryRow, generate_html_report
from portfolio_ms.reporting.metrics import build_aggregate_report
from portfolio_ms.simulation.benchmarks import run_benchmark_suite


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="portfolio_ms",
        description="Autonomous Multi-Agent Portfolio Management System",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run portfolio management simulation")
    run_parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    run_parser.add_argument("--prices", type=Path, default=None)
    run_parser.add_argument("--seed", type=int, default=None)
    run_parser.add_argument("--clients", type=int, default=None)
    run_parser.add_argument("--days", type=int, default=None)
    run_parser.add_argument("--scenario", type=str, default=None)
    run_parser.add_argument("--out", type=Path, default=Path("out"))

    bench_parser = subparsers.add_parser(
        "bench", help="Run latency/scale benchmarks and multi-seed statistical validation"
    )
    bench_parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    bench_parser.add_argument("--seeds", type=int, default=20)
    bench_parser.add_argument("--scale", type=int, default=10)
    bench_parser.add_argument("--out", type=Path, default=Path("benchmarks"))
    return parser


def _handle_run(args: argparse.Namespace) -> int:
    container = bootstrap(
        args.config,
        seed_override=args.seed,
        clients_override=args.clients,
        days_override=args.days,
        prices_csv=args.prices,
        scenario=args.scenario,
        out_dir=args.out,
    )
    try:
        base_clients = ClientUniverseGenerator(container.settings).generate(
            container.price_source.assets(),
            rng=np.random.default_rng(container.settings.seed + 101),
        )
        scenario_name = (args.scenario or "baseline").strip().lower()
        scenario_obj = container.scenarios.create(scenario_name)
        scen_ctx = scenario_obj.apply(
            container.price_source,
            base_clients,
            rng=np.random.default_rng(container.settings.seed + 202),
        )
        # Re-generate clients if scenario swapped asset universe (e.g. out_of_sample CSV)
        if scen_ctx.price_source.asset_ids() != container.price_source.asset_ids():
            scen_clients = ClientUniverseGenerator(container.settings).generate(
                scen_ctx.price_source.assets(),
                rng=np.random.default_rng(container.settings.seed + 101),
            )
            scen_price_source = scen_ctx.price_source
        else:
            scen_clients = scen_ctx.clients
            scen_price_source = scen_ctx.price_source

        if scenario_name == "baseline" and args.prices is None:
            result = container.orchestrator.run(scen_clients)
        else:
            orch = OrchestratorAgent(
                settings=container.settings,
                clock=container.clock,
                price_source=scen_price_source,
                covariance_estimator=container.covariance_estimator,
                signal_model=container.signal_model,
                optimizer=container.optimizer,
                executor=container.executor,
                bus=container.bus,
            )
            result = orch.run(scen_clients)

        report = build_aggregate_report(
            result,
            settings=container.settings,
            price_source=scen_price_source,
        )
        generate_html_report(
            report,
            output_path=container.out_dir / "report.html",
            scenario_rows=(
                ScenarioSummaryRow(
                    name=scenario_name,
                    breaches=report.breach_count,
                    total_trades=report.total_trades,
                    final_nav=report.total_final_nav,
                    passed=(report.breach_count == 0),
                ),
            ),
        )
    finally:
        container.bus.close()

    summary = dict(result.summary)
    summary["scenario"] = scenario_name
    summary["mean_cagr"] = round(report.mean_cagr, 6)
    summary["mean_sharpe"] = round(report.mean_sharpe, 4)
    summary["mean_max_drawdown"] = round(report.mean_max_drawdown, 6)
    summary["total_costs"] = round(report.total_costs, 2)
    summary["projector_repairs"] = report.projector_repairs

    summary_path = container.out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    summary_line = (
        f"| Scenario: {scenario_name} | Clients: {summary['n_clients']} "
        f"| Days: {summary['horizon_days']} | Trades: {report.total_trades} "
        f"| Mean CAGR: {report.mean_cagr * 100:.2f}% | Mean Sharpe: {report.mean_sharpe:.2f} "
        f"| Max DD: {report.mean_max_drawdown * 100:.2f}% "
        f"| Total NAV: ${report.total_final_nav:,.2f} |"
    )
    breach_line = f"COMPLIANCE BREACHES: {report.breach_count}"
    (container.out_dir / "summary.txt").write_text(
        f"{summary_line}\n{breach_line}\n", encoding="utf-8"
    )
    print(summary_line)
    print(breach_line)
    return 0 if report.breach_count == 0 else 1


def _handle_bench(args: argparse.Namespace) -> int:
    payload = run_benchmark_suite(
        config_path=args.config,
        seeds=args.seeds,
        scale=args.scale,
        out_dir=args.out,
    )
    print(json.dumps(payload["performance"], sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "run":
        return _handle_run(args)
    if args.command == "bench":
        return _handle_bench(args)
    parser.error(f"unsupported command: {args.command}")
    return 2
