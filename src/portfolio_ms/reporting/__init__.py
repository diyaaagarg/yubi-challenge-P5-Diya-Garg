"""Structured JSONL audit sinks, TWR metrics, statistical validation, and HTML report."""

from portfolio_ms.reporting.audit import (
    CompositeEventSink,
    InMemoryEventSink,
    JsonlEventSink,
)
from portfolio_ms.reporting.html_report import ScenarioSummaryRow, generate_html_report
from portfolio_ms.reporting.metrics import (
    AccountMetrics,
    AggregateReport,
    build_aggregate_report,
    compute_return_metrics,
    compute_twr_returns,
)
from portfolio_ms.reporting.stats import (
    BootstrapCI,
    PairedSignificance,
    bootstrap_ci,
    paired_bootstrap_test,
)

__all__ = [
    "AccountMetrics",
    "AggregateReport",
    "BootstrapCI",
    "CompositeEventSink",
    "InMemoryEventSink",
    "JsonlEventSink",
    "PairedSignificance",
    "ScenarioSummaryRow",
    "bootstrap_ci",
    "build_aggregate_report",
    "compute_return_metrics",
    "compute_twr_returns",
    "generate_html_report",
    "paired_bootstrap_test",
]
