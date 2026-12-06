# Autonomous Portfolio Management System (`portfolio_ms`)

> **Zero-Breach Multi-Agent Asset Management Engine** — Executes continuous portfolio management across **50 distinct client accounts** over a **two-year (504-trading-day) horizon** with strict SOLID modularity, cryptographic compliance gating, balanced double-entry accounting, and bitwise determinism.

---

## Highlights & Verified Results

- **Zero Compliance Breaches (`COMPLIANCE BREACHES: 0`)**: Proven across the full `50 × 504` baseline (`34,665` trades), `500`-account 10x scale (`60,023` trades), all **11 adversarial stress scenarios**, and **500-example Hypothesis property-based tests**.
- **Type-Level + Cryptographic No-Bypass Gate**: `ApprovedOrder` requires a 32-byte process-local HMAC-SHA256 seal issued exclusively inside `portfolio_ms.compliance.authority`; unapproved or tampered orders raise `ComplianceBypassError`.
- **High-Throughput & Deterministic**: `519.5` account-days/sec (`48.50s` baseline, `23.92ms` p50 decision latency; `36.05s` CLI run), scaling to `1,163.9` account-days/sec on `500` accounts (`27.07s`), with bit-identical `summary.json` and `audit.jsonl` SHA-256 hashes across runs.
- **Engineering Rigor**: `ruff check` & `ruff format` clean, `mypy --strict` clean across 108 files, **94.94% test coverage** (`98%` on `DoubleEntryLedger`), pinned Python 3.11 + SHA-256 `requirements.lock`, and non-root slim Docker image.

---

## Multi-Agent Architecture & Daily Cycle

```mermaid
flowchart LR
    PS["PriceSource (Synthetic / CSV)"] --> OR["OrchestratorAgent (Daily Clock t)"]
    OR --> CF["Cash Flows & Life Events"]
    CF --> TR["RebalanceTrigger (Calendar / Drift / Event / Cure)"]
    TR --> MR["MarketResearchAgent (Signals & Cov < t)"]
    MR --> PM["PortfolioManagerAgent (Optimizer Blend)"]
    PM --> RA["RiskAgent (Vol / VaR / Drawdown)"]
    RA --> CA["ComplianceAgent (FeasibilityProjector + ComplianceEngine R1-R10)"]
    CA -->|"ApprovedOrder (HMAC Sealed)"| EA["ExecutionAgent (OrderExecutor + CostModel)"]
    EA --> LG["DoubleEntryLedger (Cash / Positions / Fees / Flows / P&L)"]
    LG --> PA["PostTradeAuditor (Independent EOD Check -> BreachLog = 0)"]
    CA & EA --> MB["MessageBus (EventSink -> audit.jsonl)"]
```

### Daily Execution Flow (Step `t`)

1. **Market Ingestion & Validation**: Load `prices`, `tradable`, and `adv` for step `t`. `CsvPriceSource` validates out-of-sample rows via `DataValidator`, rejecting duplicate dates (in strict mode) and marking NaNs, non-positive prints, and zero-volume bars `tradable=False`.
2. **External Cash Flows**: Deposits credit `CASH`/`FLOWS`. Withdrawals exceeding cash trigger pro-rata `SELL` orders routed through `ComplianceAgent -> ExecutionAgent -> DoubleEntryLedger`; withdrawals exceeding NAV or constrained by halts/ADV are capped and logged.
3. **Mid-Horizon Mandate Life Events**: Scheduled `LifeEvent` profile upgrades/downgrades and restriction updates are applied before rebalancing.
4. **Pluggable Rebalance Triggers**: Rebalances fire on `CalendarTrigger` (21d), `DriftTrigger` (>5% class weight drift), `EventTrigger` (>2% cash flow or life event), or `ComplianceCureTrigger`.
5. **Specialist Agent Pipeline**:
   - **`MarketResearchAgent`**: Computes 12-1 momentum, low-volatility, mean-reversion z-score signals, and Ledoit-Wolf / EWMA PSD covariance strictly from `< t` history (zero look-ahead).
   - **`PortfolioManagerAgent`**: Blends the configured `Optimizer` (`mean_variance` SLSQP with analytical Jacobians, `risk_parity`, `equal_weight`, or `strategic_benchmark`) with the profile strategic benchmark.
   - **`RiskAgent`**: Enforces ex-ante volatility (`<= target_vol * 1.25`), 1-day 99% parametric VaR, and drawdown circuit breakers.
   - **`ComplianceAgent`**: Projects weights via `O(N)` two-level bisection `FeasibilityProjector`, floors `BUY` lots (`lot_size=1`), evaluates **all** `R1`–`R10` rules without short-circuiting, and mints sealed `ApprovedOrder` batches.
   - **`ExecutionAgent`**: Executes `SELL`s before `BUY`s via `SimulatedOrderExecutor`, charges `LinearPlusSqrtImpactCost`, settles balanced journal lines into `DoubleEntryLedger`, and logs linked `decision_id` fills to `out/audit.jsonl`.
6. **Defense-in-Depth EOD Audit**: `PostTradeAuditor` independently checks every account's settled state and records any violation in `BreachLog` (target: `0`).

---

## Quickstart & Run Commands

### One-Command Docker End-to-End (`< 3 min`)

```bash
make run
```

Builds `Dockerfile` (`python:3.11.12-slim-bookworm` + `pip install --require-hashes -r requirements.lock` as non-root `appuser`), runs the full `50 × 504` simulation, and writes reports to `out/`.

### Local Execution (Windows PowerShell & Linux/macOS)

```powershell
# 1. Install Python 3.11 environment & pinned dependencies (Linux/WSL/macOS: `make install`)
uv venv --python 3.11 .venv
uv pip install --python .venv -r requirements.lock -e ".[dev]"

# 2. Run full 50-client x 504-day baseline simulation (Windows; use `.venv/bin/python` on POSIX)
.venv\Scripts\python.exe -m portfolio_ms run --config config.yaml --out out

# 3. Run on out-of-sample CSV market data
.venv\Scripts\python.exe -m portfolio_ms run --config config.yaml --prices data/sample_prices.csv --out out/csv

# 4. Run a specific adversarial scenario
.venv\Scripts\python.exe -m portfolio_ms run --config config.yaml --scenario crash_2008 --out out/crash_2008

# 5. Run latency, 10x-scale (500 accounts), and 20-seed bootstrap benchmarks
.venv\Scripts\python.exe -m portfolio_ms bench --config config.yaml --seeds 20 --scale 10 --out benchmarks
```

---

## Configuration Reference (`config.yaml`)

| Section | Key Parameters | Purpose |
| :--- | :--- | :--- |
| Top-level | `seed`, `n_clients` (`50`), `horizon_days` (`504`), `n_assets` (`40`) | Simulation horizon, universe size, and root RNG seed |
| `rebalance` | `frequency_days` (`21`), `drift_threshold` (`0.03`), `min_trade_notional` (`100.0`) | Periodic cadence and dust-trade filter |
| `cost_model` | `commission_bps` (`2.0`), `slippage_bps` (`5.0`), `market_impact_coeff` (`0.10`), `max_adv_participation` (`0.05`) | Transaction costs and `R7` ADV participation limit |
| `market` | `source` (`synthetic` \| `csv`), `annual_risk_free_rate` (`0.035`) | Market data adapter and Sharpe risk-free rate |
| `risk` | `estimator` (`ledoit_wolf` \| `ewma`), `lookback_days` (`63`) | Covariance estimator and trailing window (`< t`) |
| `optimization` | `optimizer` (`mean_variance` \| `risk_parity` \| `equal_weight` \| `strategic_benchmark`) | Portfolio weight solver |
| `profile_policies` | `CONSERVATIVE`, `MODERATE`, `BALANCED`, `GROWTH`, `AGGRESSIVE` | `max_risk_rating`, `asset_class_bounds`, `max_single_weight`, `min_cash_buffer`, `max_turnover_per_rebalance`, `target_volatility` |

---

## Out-of-Sample CSV Format

Pass any out-of-sample market history CSV via `--prices path/to/prices.csv` with required header:

```csv
date,asset_id,close,volume
2025-01-02,EQUI_01,100.00,342500.00
2025-01-02,BOND_01,100.00,451200.00
```

Shipped sample dataset: [`data/sample_prices.csv`](data/sample_prices.csv) + [`data/sample_assets.csv`](data/sample_assets.csv).

---

## Extending the System: Add a Compliance Rule in 3 Steps

1. **Implement `ComplianceRule`** in `src/portfolio_ms/compliance/rules/r11_max_sector.py`:
   ```python
   class MaxSectorExposureRule:
       def name(self) -> str:
           return "R11_MaxSectorExposure"

       def evaluate(self, account, proposed_orders, market_snapshot, policy) -> RuleResult:
           proj = project_post_trade(account, proposed_orders, market_snapshot)
           # Sum post_asset_values by asset.sector and check <= 0.25 * post_nav
           ...
   ```
2. **Register in `RuleRegistry`** inside [`src/portfolio_ms/compliance/rules/registry.py`](src/portfolio_ms/compliance/rules/registry.py):
   ```python
   registry.register("r11_max_sector", MaxSectorExposureRule)
   ```
   *(Zero edits required in `ComplianceEngine` or `OrchestratorAgent`.)*
3. **Add boundary tests** in `tests/unit/rules/test_r11_max_sector.py` covering pass, exact `0.25` boundary, and `0.2501` rejection.

---

## Benchmarks & Quantitative Summary

Measured on AMD Ryzen 7 5800HS (8C/16T), 15.4 GB RAM, Python 3.11.18 (full data in [`benchmarks/results.json`](benchmarks/results.json) & [`benchmarks/results.md`](benchmarks/results.md)):

| Benchmark Run | Clients | Days | Wall Time | Throughput | p50 / p95 / p99 Decision Latency | Peak Mem | Breaches |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_50x504` | 50 | 504 | 48.50s | 519.5 acct-days/s | 23.92 / 34.96 / 42.74 ms | 8.94 MB | **0** |
| `scale_10x_500x63` | 500 | 63 | 27.07s | 1,163.9 acct-days/s | 9.05 / 12.41 / 13.67 ms | 82.66 MB | **0** |

**20-Seed Paired Bootstrap Validation (`252` days):**
- **Active Multi-Agent**: Mean Sharpe `0.124` (`95% CI [-0.296, 0.575]`), Mean Max Drawdown **`7.74%`**
- **Static Buy-and-Hold**: Mean Sharpe `0.116` (`95% CI [-0.353, 0.607]`), Mean Max Drawdown `9.09%`
- **Equal-Weight Monthly**: Mean Sharpe `0.146` (`95% CI [-0.346, 0.662]`), Mean Max Drawdown `8.85%`

---

## Test Matrix & Verification

| Suite | Command | Coverage / Scope |
| :--- | :--- | :--- |
| Lint & Format | `ruff check src tests && ruff format --check src tests` | Zero lint/style violations across 108 files |
| Strict Typing | `mypy --strict src tests` | Zero type errors across 108 files |
| Unit & Rule Boundaries | `pytest tests/unit -q` | Domain validation, `ApprovedOrder` guard, validator, estimators, R1–R10 boundaries, execution, metrics |
| LSP Contract Suites | `pytest tests/contract -q` | `PriceSource` & `Optimizer` behavioral contracts |
| Invariants (Hypothesis) | `pytest tests/invariants -q --hypothesis-seed=0` | 500-example compliance/projector bounds, no-bypass, ledger conservation, audit linkage |
| 11 Stress Scenarios | `pytest tests/stress -q -n auto` | `baseline`, `crash_2008`, `flash_crash`, `vol_spike`, `liquidity_crunch`, `halts`, `bad_data`, `mass_withdrawal`, `regulatory_shock`, `profile_churn`, `out_of_sample` |
| End-to-End Integration | `pytest tests/integration -v` | Dual-run SHA-256 determinism (`5x60`) & full `50x504` `< 60s` run |
| Full Coverage Gate | `pytest -q --cov=portfolio_ms --cov-fail-under=90` | **94.94%** total coverage (`98%` ledger) |

---

## Output Artifacts & Project Documentation

- **HTML Report UI**: [`out/report.html`](out/report.html) — self-contained dashboard with SVG wealth/drawdown charts, rule rejection table, scenario matrix, and 50-client drill-down.
- **Audit & Summaries**: [`out/summary.json`](out/summary.json), [`out/summary.txt`](out/summary.txt), and [`out/audit.jsonl`](out/audit.jsonl).
- **Benchmarks**: [`benchmarks/results.json`](benchmarks/results.json) and [`benchmarks/results.md`](benchmarks/results.md).
- **Challenge Docs**: [`SUBMISSION.md`](SUBMISSION.md) (`<= 800` words), [`INVARIANTS.md`](INVARIANTS.md) (`I1`–`I10` + determinism), [`DEFENSE.md`](DEFENSE.md) (15 Q&As + 5 live-change drills), and [`scripts/verify.sh`](scripts/verify.sh) (fresh-clone Docker verification).
