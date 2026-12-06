# Technical Defense & Live-Change Drills (`DEFENSE.md`)

## 15 Panel Questions & Crisp Answers

1. **How do you guarantee no agent or execution path can bypass compliance?**
   `ApprovedOrder` in `src/portfolio_ms/domain/orders.py` requires a 32-byte HMAC-SHA256 seal computed from a process-local random secret (`_PROCESS_HMAC_KEY`) whose minting capability (`claim_compliance_seal_issuer`) can be claimed once at import time solely by `portfolio_ms.compliance.authority`. Both direct instantiation and `dataclasses.replace` tampering raise `ComplianceBypassError`, and `SimulatedOrderExecutor` re-verifies `verify_integrity()` on every order.

2. **Why use `Decimal` for cash/shares and `float64` for weights/covariance?**
   Cash conservation and double-entry trial balances across 25,200+ client-days require exact cent precision (`ROUND_HALF_EVEN`) with zero binary floating-point drift, while matrix algebra (`eigh`, `SLSQP`, `Cholesky`) operates natively on `float64` with an explicit `1e-6` tolerance.

3. **How does `FeasibilityProjector` work and what is its complexity?**
   Two-level exact Euclidean projection (`src/portfolio_ms/compliance/repair.py`): (1) project onto per-asset box constraints `[l_i, u_i]` and grand sum `1 - min_cash_buffer` via 52-step bisection on the Lagrange multiplier; (2) if any asset class violates `[L_c, U_c]`, project the 5-element class totals via bisection and re-project each class slice onto its allocated total. Time complexity is `O(N)` with `< 1e-13` residual; infeasible states fall back to `last_compliant_weights` or cash.

4. **Why did whole-lot rounding cause a post-trade class floor breach during development, and how did you solve it?**
   Flooring `BUY` quantities to whole lots (`lot_size=1`) across multiple assets in a class can drop the realized class weight ~0.05–0.3% below `lo` (`0.6499` vs `0.65`). `generate_orders_for_target_weights` runs `_repair_post_lot_class_floors` against `max(pre_nav, post_nav)` to top up underweight classes by `+lot_size` (trimming slack buys in other classes if cash is tight) before `ComplianceEngine` evaluates.

5. **How do you handle a client downgraded from `AGGRESSIVE` to `CONSERVATIVE`?**
   `apply_life_events` updates the profile; `SuitabilityRule` blocks any `BUY` of `risk_rating > 2`; `TurnoverCapRule` (`R9`) exempts both cure `SELL`s of unsuitable holdings and minimum-deficit cure `BUY`s required to satisfy `R4` lower bounds (`BOND >= 40%`). The account ends the same day compliant with `BreachLog = 0`.

6. **What happens during a 60–90% `mass_withdrawal` exceeding cash?**
   `OrchestratorAgent._process_cash_flows` sets `pending_withdrawal` on `MarketSnapshot`, generates pro-rata `SELL` orders across tradable holdings (respecting `5% ADV`), routes them through `ComplianceAgent` -> `ExecutionAgent` -> `DoubleEntryLedger`, and settles the withdrawal. Withdrawals exceeding NAV or constrained by halts/ADV are capped and logged (`WITHDRAWAL_CAPPED_AT_NAV` / `WITHDRAWAL_CAPPED_AT_CASH`).

7. **How do you prevent look-ahead bias in research and risk models?**
   `extract_past_returns` (`src/portfolio_ms/market/estimators.py`) and `MarketResearchAgent` slice prices strictly across `[start, current_step - 1]`. `test_estimators.py` wraps `PriceSource` with `_MutatedFuturePriceSource` that raises `AssertionError` if any step `>= cutoff` is accessed.

8. **Why does `ComplianceEngine` never short-circuit?**
   Running every registered rule (`R1`–`R10`) ensures the `audit.jsonl` trail captures every failing constraint on rejected batches for regulatory auditability and post-mortem diagnostics.

9. **Why is `PostTradeAuditor` a separate module from `ComplianceRule`s?**
   Defense in depth: `PostTradeAuditor` (`compliance/post_trade_audit.py`) independently computes holdings, weights, and suitability directly from settled `ClientAccount` state at end-of-day rather than trusting pre-trade projections.

10. **How does `MessageBus` support scaling to Kafka/Redpanda?**
    `MessageBus` implements the `EventSink` Protocol (`emit`, `close`), decoupling agents from transport. Swapping `JsonlEventSink` for a Kafka producer requires a single adapter registered in `bootstrap.py` with zero changes to agent logic.

11. **Why were `MeanVarianceOptimizer` SLSQP solves slow initially (`0.42s` per call), and how did you optimize them?**
    SciPy SLSQP was numerically finite-differencing 9 linear constraints across 40 assets (`135k` calls per 22 solves). Supplying analytical `jac` vectors for both the smooth-L1 turnover objective and all linear constraints cut `5x60` runtime from `10.8s` to `1.14s` and `50x504` to `48.5s`.

12. **How do you ensure `R8` halts and `R7` 5% ADV caps don't trigger false breaches during `liquidity_crunch`?**
    If a cure `SELL` is legally capped at `5% ADV` (`R7`) or blocked by an exchange halt (`R8`), `R5`/`R6` permit the maximum legally tradable cure sell, `OrchestratorAgent` tracks `max_adv_cured_assets`, and the remaining shares unwind automatically on subsequent days.

13. **Why did `500`-account 10x scale initially fail for `CLIENT_118`?**
    `ClientUniverseGenerator._remains_feasible` checked only `>= 1` eligible asset per class rather than `eligible_count * max_single_weight >= min_w`. Restricting two bond sectors left `CLIENT_118` with `3` bonds (`3 * 0.12 = 0.36 < 0.40`). Updating `_remains_feasible` to check capacity feasibility yielded `0` breaches across 500 accounts.

14. **Why do you evaluate performance using Time-Weighted Return (TWR) instead of raw NAV change?**
    Clients have monthly SIP deposits and 20–90% withdrawals; raw `NAV_t / NAV_0` conflates external cash flows with manager alpha. TWR strips `Flow_t` daily (`(NAV_t - Flow_t) / NAV_{t-1} - 1`) before computing CAGR, Sharpe, Sortino, and Max Drawdown.

15. **How do you make the system deterministic across Docker and local runs?**
    Pinned `requirements.lock` with SHA-256 hashes, explicit `np.random.Generator` seeded per component (zero global `random` calls), deterministic JSON key sorting, and no wall-clock timestamps in `summary.json` or `audit.jsonl` (verified by identical SHA-256 hashes across runs).

---

## Five Live-Change Drills (< 10 Minutes Each)

### Drill (a): Add a New Rule `"Max 25% Per Sector"`
1. Create `src/portfolio_ms/compliance/rules/r11_max_sector_exposure.py` implementing `ComplianceRule`: sum post-trade asset values by `asset.sector` via `project_post_trade` and fail with `SECTOR_CAP_BREACH` if `sector_val / post_nav > 0.25 + WEIGHT_EPS`.
2. Register in `src/portfolio_ms/compliance/rules/registry.py` inside `build_default_rule_registry()`:
   `registry.register("r11_max_sector", MaxSectorExposureRule)`.
3. Add `tests/unit/rules/test_r11_max_sector.py` testing pass, `0.25` boundary, and `0.2501` fail; run `pytest tests/unit/rules/`.

### Drill (b): Change Liquidity Limit to `2% ADV` via Config
1. Edit `config.yaml`: set `cost_model.max_adv_participation: 0.02`.
2. Re-run `.venv\Scripts\python.exe -m portfolio_ms run --config config.yaml --out out/liq2pct` (`OrchestratorAgent` reads `settings.cost_model.max_adv_participation` directly into `MarketSnapshot`, which `R7_Liquidity` enforces).

### Drill (c): Add a New Client Profile `"ULTRA_CONSERVATIVE"`
1. Add `ULTRA_CONSERVATIVE = "ULTRA_CONSERVATIVE"` to `RiskProfile` enum in `src/portfolio_ms/domain/models.py` (and `_ORDERED_PROFILES` in `src/portfolio_ms/clients/generator.py` + `simulation/scenarios.py` if churned).
2. Add `ULTRA_CONSERVATIVE` policy block in `config.yaml` under `profile_policies` (e.g., `max_risk_rating: 1`, `BOND: [0.55, 0.80]`, `CASH_EQUIV: [0.15, 0.40]`, `min_cash_buffer: 0.15`, `target_volatility: 0.04`).
3. Add color in `src/portfolio_ms/reporting/html_report.py` (`_PROFILE_COLORS`); run `pytest tests/unit/test_domain.py tests/unit/test_client_generator.py`.

### Drill (d): Swap Optimizer to Risk Parity for All Accounts
1. Edit `config.yaml`: change `optimization.optimizer: "risk_parity"`.
2. Run `.venv\Scripts\python.exe -m portfolio_ms run --config config.yaml --out out/rp` (`bootstrap.py` resolves `"risk_parity"` via `build_optimizer_registry()` with zero code edits).

### Drill (e): Run on a Panel-Supplied Out-of-Sample CSV
1. Inspect CSV columns (`date,asset_id,close,volume`, optional metadata CSV).
2. Run:
   `.venv\Scripts\python.exe -m portfolio_ms run --config config.yaml --prices /path/to/panel.csv --out out/panel_csv`
3. Check `out/panel_csv/summary.txt` (`COMPLIANCE BREACHES: 0`) and open `out/panel_csv/report.html`.
