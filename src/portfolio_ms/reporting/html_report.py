"""Self-contained HTML5 report generator with inline Python SVG charts (zero external JS)."""

from __future__ import annotations

import html
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from portfolio_ms.domain.models import RiskProfile
from portfolio_ms.reporting.metrics import AggregateReport

_PROFILE_COLORS: dict[RiskProfile, str] = {
    RiskProfile.CONSERVATIVE: "#1f77b4",
    RiskProfile.MODERATE: "#2ca02c",
    RiskProfile.BALANCED: "#9467bd",
    RiskProfile.GROWTH: "#ff7f0e",
    RiskProfile.AGGRESSIVE: "#d62728",
}


@dataclass(frozen=True, slots=True)
class ScenarioSummaryRow:
    """Single row in the HTML scenario verification matrix."""

    name: str
    breaches: int
    total_trades: int
    final_nav: float
    passed: bool


def _render_svg_chart(
    curves: dict[RiskProfile, tuple[float, ...]],
    *,
    title: str,
    y_suffix: str = "",
    invert_pct: bool = False,
) -> str:
    width, height = 760, 260
    pad_l, pad_r, pad_t, pad_b = 58, 20, 32, 36
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_vals = [(-v * 100.0 if invert_pct else v) for series in curves.values() for v in series]
    if not all_vals:
        return f"<svg width='{width}' height='{height}'></svg>"

    y_min = min(all_vals)
    y_max = max(all_vals)
    if abs(y_max - y_min) < 1e-9:
        y_min -= 0.1
        y_max += 0.1
    span = y_max - y_min

    lines_svg: list[str] = [
        (
            f"<svg viewBox='0 0 {width} {height}' width='100%' "
            "style='background:#fff;border:1px solid #e2e8f0;border-radius:8px;'>"
        ),
        (
            f"<text x='{pad_l}' y='20' font-size='13' font-weight='700' "
            f"fill='#1e293b'>{html.escape(title)}</text>"
        ),
    ]

    for k in range(5):
        frac = k / 4.0
        y_val = y_min + frac * span
        y_px = pad_t + plot_h - frac * plot_h
        lines_svg.append(
            f"<line x1='{pad_l}' y1='{y_px:.1f}' x2='{width - pad_r}' "
            f"y2='{y_px:.1f}' stroke='#e2e8f0' stroke-dasharray='3,3'/>"
        )
        lines_svg.append(
            f"<text x='{pad_l - 6}' y='{y_px + 4:.1f}' font-size='10' "
            f"text-anchor='end' fill='#64748b'>{y_val:.2f}{html.escape(y_suffix)}</text>"
        )

    for profile, series in curves.items():
        if len(series) < 2:
            continue
        color = _PROFILE_COLORS.get(profile, "#334155")
        pts: list[str] = []
        n = len(series)
        for idx, raw_v in enumerate(series):
            val = -raw_v * 100.0 if invert_pct else raw_v
            x_px = pad_l + (idx / (n - 1)) * plot_w
            y_px = pad_t + plot_h - ((val - y_min) / span) * plot_h
            pts.append(f"{x_px:.1f},{y_px:.1f}")
        lines_svg.append(
            f"<polyline fill='none' stroke='{color}' stroke-width='2' points='{' '.join(pts)}'/>"
        )

    lx = pad_l
    for profile in RiskProfile:
        if profile not in curves:
            continue
        color = _PROFILE_COLORS[profile]
        lines_svg.append(
            f"<rect x='{lx}' y='{height - 16}' width='10' height='10' fill='{color}' rx='2'/>"
        )
        lines_svg.append(
            f"<text x='{lx + 14}' y='{height - 7}' font-size='10' "
            f"fill='#334155'>{profile.value}</text>"
        )
        lx += 120

    lines_svg.append("</svg>")
    return "\n".join(lines_svg)


def _card(label: str, value: str) -> str:
    return (
        "<div class='card'>"
        f"<div class='label'>{html.escape(label)}</div>"
        f"<div class='value'>{html.escape(value)}</div>"
        "</div>"
    )


def generate_html_report(
    report: AggregateReport,
    *,
    output_path: Path,
    scenario_rows: Sequence[ScenarioSummaryRow] = (),
) -> Path:
    """Write a self-contained HTML report with SVG NAV/drawdown charts and compliance table."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wealth_svg = _render_svg_chart(
        report.profile_wealth_curves,
        title="Normalized TWR Wealth Index by Risk Profile",
        y_suffix="x",
    )
    dd_svg = _render_svg_chart(
        report.profile_drawdown_curves,
        title="Portfolio Drawdown (%) by Risk Profile",
        y_suffix="%",
        invert_pct=True,
    )

    badge_color = "#16a34a" if report.breach_count == 0 else "#dc2626"
    rule_rows_html = (
        "\n".join(
            f"<tr><td>{html.escape(rule)}</td><td>{cnt}</td></tr>"
            for rule, cnt in sorted(report.rejections_by_rule.items())
        )
        or "<tr><td colspan='2'>Zero pre-trade rejections</td></tr>"
    )

    client_rows_html = "\n".join(
        "<tr>"
        f"<td>{html.escape(m.client_id)}</td>"
        f"<td>{m.profile.value}</td>"
        f"<td>${m.final_nav:,.2f}</td>"
        f"<td>{m.cagr * 100:.2f}%</td>"
        f"<td>{m.annualized_vol * 100:.2f}%</td>"
        f"<td>{m.sharpe:.2f}</td>"
        f"<td>{m.max_drawdown * 100:.2f}%</td>"
        f"<td>{m.n_trades}</td>"
        f"<td>{m.n_cures}</td>"
        f"<td>${m.total_costs:,.2f}</td>"
        "</tr>"
        for m in report.account_metrics
    )

    scen_rows_html = "\n".join(
        "<tr>"
        f"<td>{html.escape(s.name)}</td>"
        f"<td>{'PASS' if s.passed else 'FAIL'}</td>"
        f"<td>{s.breaches}</td>"
        f"<td>{s.total_trades}</td>"
        f"<td>${s.final_nav:,.2f}</td>"
        "</tr>"
        for s in scenario_rows
    ) or (
        "<tr><td>baseline</td>"
        f"<td>{'PASS' if report.breach_count == 0 else 'FAIL'}</td>"
        f"<td>{report.breach_count}</td>"
        f"<td>{report.total_trades}</td>"
        f"<td>${report.total_final_nav:,.2f}</td></tr>"
    )

    cards_html = "\n    ".join(
        [
            _card("Clients", str(len(report.account_metrics))),
            _card("Total Final NAV", f"${report.total_final_nav:,.2f}"),
            _card("Mean CAGR", f"{report.mean_cagr * 100:.2f}%"),
            _card("Mean Sharpe", f"{report.mean_sharpe:.2f}"),
            _card("Mean Max DD", f"{report.mean_max_drawdown * 100:.2f}%"),
            _card("Trades / Cures", f"{report.total_trades} / {report.total_cures}"),
            _card("Projector Repairs", str(report.projector_repairs)),
            _card("Total Costs", f"${report.total_costs:,.2f}"),
        ]
    )

    css = (
        "body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;"
        " margin: 24px; background: #f8fafc; color: #0f172a; }\n"
        "h1, h2 { margin: 0 0 12px 0; }\n"
        ".grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));"
        " gap: 12px; margin-bottom: 20px; }\n"
        ".card { background: #fff; border: 1px solid #e2e8f0;"
        " border-radius: 8px; padding: 14px; }\n"
        ".label { font-size: 12px; color: #64748b; text-transform: uppercase; }\n"
        ".value { font-size: 20px; font-weight: 700; margin-top: 4px; }\n"
        ".charts { display: grid; grid-template-columns: 1fr 1fr;"
        " gap: 16px; margin-bottom: 24px; }\n"
        "table { width: 100%; border-collapse: collapse; background: #fff;"
        " border: 1px solid #e2e8f0; margin-bottom: 24px; font-size: 13px; }\n"
        "th, td { padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }\n"
        "th { background: #f1f5f9; font-weight: 600; }\n"
        f".badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; color: #fff;"
        f" background: {badge_color}; font-weight: 700; }}\n"
        "@media (max-width: 1000px) { .charts { grid-template-columns: 1fr; } }"
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Autonomous Portfolio Management Report</title>
<style>
{css}
</style>
</head>
<body>
  <h1>Autonomous Portfolio Management System — Execution &amp; Compliance Report</h1>
  <p><span class="badge">COMPLIANCE BREACHES: {report.breach_count}</span></p>
  <div class="grid">
    {cards_html}
  </div>
  <div class="charts">
    <div>{wealth_svg}</div>
    <div>{dd_svg}</div>
  </div>
  <h2>Compliance Dashboard — Pre-Trade Rejections by Rule</h2>
  <table>
    <thead><tr><th>Rule</th><th>Rejections</th></tr></thead>
    <tbody>{rule_rows_html}</tbody>
  </table>
  <h2>Scenario Verification Matrix</h2>
  <table>
    <thead>
      <tr><th>Scenario</th><th>Status</th><th>Breaches</th><th>Trades</th><th>Final NAV</th></tr>
    </thead>
    <tbody>{scen_rows_html}</tbody>
  </table>
  <h2>Per-Client Portfolio Drill-Down</h2>
  <table>
    <thead>
      <tr>
        <th>Client</th><th>Profile</th><th>Final NAV</th><th>CAGR</th><th>Ann Vol</th>
        <th>Sharpe</th><th>Max DD</th><th>Trades</th><th>Cures</th><th>Costs</th>
      </tr>
    </thead>
    <tbody>{client_rows_html}</tbody>
  </table>
</body>
</html>
"""
    output_path.write_text(doc, encoding="utf-8")
    return output_path
