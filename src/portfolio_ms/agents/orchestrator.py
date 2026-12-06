"""OrchestratorAgent driving the deterministic multi-agent daily portfolio lifecycle."""

from __future__ import annotations

import time
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal

import numpy as np
from numpy.typing import NDArray

from portfolio_ms.agents.bus import MessageBus
from portfolio_ms.agents.compliance_agent import ComplianceAgent
from portfolio_ms.agents.execution_agent import ExecutionAgent
from portfolio_ms.agents.messages import MarketSignalsMessage
from portfolio_ms.agents.pm import PortfolioManagerAgent
from portfolio_ms.agents.research import MarketResearchAgent
from portfolio_ms.agents.risk_agent import RiskAgent
from portfolio_ms.app.config import Settings
from portfolio_ms.compliance.cure import apply_life_events
from portfolio_ms.compliance.post_trade_audit import BreachLog, PostTradeAuditor
from portfolio_ms.compliance.projection import project_post_trade
from portfolio_ms.domain.models import (
    Asset,
    AssetClass,
    ClientAccount,
    MarketSnapshot,
    Order,
    OrderSide,
    ProfilePolicy,
    ProposedOrder,
    Trade,
)
from portfolio_ms.domain.money import to_money
from portfolio_ms.domain.protocols import (
    Clock,
    CovarianceEstimator,
    Optimizer,
    OrderExecutor,
    PriceSource,
    SignalModel,
)
from portfolio_ms.ledger.double_entry import DoubleEntryLedger
from portfolio_ms.simulation.triggers import CompositeRebalanceTrigger, RebalanceContext


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Complete deterministic simulation output, telemetry, and audit artifacts."""

    summary: dict[str, object]
    breach_log: BreachLog
    ledger: DoubleEntryLedger
    final_accounts: tuple[ClientAccount, ...]
    nav_histories: dict[str, tuple[Decimal, ...]]
    flow_histories: dict[str, tuple[Decimal, ...]]
    trade_counts: dict[str, int]
    cure_counts: dict[str, int]
    turnover_notional: dict[str, Decimal]
    rejections_by_rule: dict[str, int]
    projector_repairs: int
    decision_latencies_ns: tuple[int, ...]
    total_trades: int


def _strategic_class_targets(policy: ProfilePolicy) -> dict[AssetClass, float]:
    mids = {ac: 0.5 * (lo + hi) for ac, (lo, hi) in policy.asset_class_bounds.items()}
    total = sum(mids.values())
    investable = 1.0 - policy.min_cash_buffer
    if total <= 0.0:
        return mids
    return {ac: val * (investable / total) for ac, val in mids.items()}


def _class_weights_from_array(
    weights: NDArray[np.float64], assets: tuple[Asset, ...], policy: ProfilePolicy
) -> dict[AssetClass, float]:
    cw: dict[AssetClass, float] = dict.fromkeys(policy.asset_class_bounds, 0.0)
    for i, asset in enumerate(assets):
        if asset.asset_class in cw:
            cw[asset.asset_class] += float(weights[i])
    return cw


def _current_weights(
    account: ClientAccount, assets: tuple[Asset, ...], market: MarketSnapshot
) -> NDArray[np.float64]:
    proj = project_post_trade(account, (), market)
    n = len(assets)
    if proj.pre_nav <= Decimal("0.00"):
        return np.zeros(n, dtype=np.float64)
    nav_f = float(proj.pre_nav)
    return np.array(
        [float(proj.pre_asset_values.get(a.id, Decimal("0.00"))) / nav_f for a in assets],
        dtype=np.float64,
    )


class OrchestratorAgent:
    """Coordinates Research, PM, Risk, Compliance, Execution, Ledger, and PostTradeAudit."""

    def __init__(
        self,
        *,
        settings: Settings,
        clock: Clock,
        price_source: PriceSource,
        covariance_estimator: CovarianceEstimator,
        signal_model: SignalModel,
        optimizer: Optimizer,
        executor: OrderExecutor,
        bus: MessageBus,
        lot_size: Decimal = Decimal("1"),
    ) -> None:
        self._settings = settings
        self._clock = clock
        self._price_source = price_source
        self._bus = bus
        self._ledger = DoubleEntryLedger()
        self._auditor = PostTradeAuditor()
        self._breach_log = BreachLog()
        self._research = MarketResearchAgent(
            signal_model=signal_model,
            covariance_estimator=covariance_estimator,
            lookback_days=settings.risk.lookback_days,
        )
        self._pm = PortfolioManagerAgent(
            optimizer=optimizer,
            optimizer_name=settings.optimization.optimizer,
        )
        self._risk = RiskAgent()
        self._compliance = ComplianceAgent(
            bus=bus,
            lot_size=lot_size,
            min_trade_notional=to_money(settings.rebalance.min_trade_notional),
        )
        self._execution = ExecutionAgent(executor=executor, ledger=self._ledger, bus=bus)
        self._trigger = CompositeRebalanceTrigger(triggers=None)

    def run(
        self,
        clients: tuple[ClientAccount, ...],
        *,
        record_latencies: bool = True,
    ) -> SimulationResult:
        """Execute the full multi-day multi-client autonomous management simulation."""
        self._clock.reset()
        assets = self._price_source.assets()
        asset_map = {a.id: a for a in assets}
        horizon = min(self._settings.horizon_days, self._price_source.total_steps())

        step0_prices = self._price_source.prices_at(0)
        accounts = list(clients)
        for acct in accounts:
            self._ledger.register_account(acct, initial_prices=step0_prices, step=0)

        nav_histories: dict[str, list[Decimal]] = {a.id: [] for a in accounts}
        flow_histories: dict[str, list[Decimal]] = {a.id: [] for a in accounts}
        trade_counts: dict[str, int] = {a.id: 0 for a in accounts}
        cure_counts: dict[str, int] = {a.id: 0 for a in accounts}
        turnover_notional: dict[str, Decimal] = {a.id: Decimal("0.00") for a in accounts}
        latencies_ns: list[int] = []
        last_compliant: dict[str, NDArray[np.float64]] = {}
        target_class_map: dict[str, dict[AssetClass, float]] = {}
        total_trades = 0

        bps_sum = self._settings.cost_model.commission_bps + self._settings.cost_model.slippage_bps
        est_fee_rate = Decimal(str(max(0.0008, (bps_sum / 10_000.0) * 1.25)))

        for step in range(horizon):
            prices = self._price_source.prices_at(step)
            tradable = self._price_source.tradable_at(step)
            adv = self._price_source.adv_at(step)
            market = MarketSnapshot(
                step=step,
                assets=asset_map,
                prices=prices,
                tradable=tradable,
                adv=adv,
                max_adv_participation=self._settings.cost_model.max_adv_participation,
                estimated_fee_rate=est_fee_rate,
            )

            signals: MarketSignalsMessage | None = None
            for idx, acct in enumerate(accounts):
                acct = self._ledger.snapshot_account(acct)

                # 1. Process scheduled external cash flows (deposits & withdrawals)
                net_flow, flow_trades, flow_notional = self._process_cash_flows(acct, market)
                total_trades += len(flow_trades)
                trade_counts[acct.id] += len(flow_trades)
                turnover_notional[acct.id] += flow_notional
                flow_histories[acct.id].append(net_flow)
                acct = self._ledger.snapshot_account(acct)

                # 2. Apply scheduled mid-horizon life events (profile / restriction changes)
                updated_acct = apply_life_events(acct, step)
                had_life_event = updated_acct != acct
                if had_life_event:
                    self._bus.emit(
                        "LIFE_EVENT",
                        step,
                        {
                            "client_id": updated_acct.id,
                            "new_profile": updated_acct.profile.value,
                            "restrictions": sorted(updated_acct.restrictions),
                        },
                    )
                acct = updated_acct
                policy = self._settings.profile_policies[acct.profile]

                # 3. Check rebalance triggers (calendar, drift >5%, event >2%, compliance cure)
                active_class_targets = target_class_map.get(
                    acct.id, _strategic_class_targets(policy)
                )
                ctx = RebalanceContext(
                    step=step,
                    account=acct,
                    policy=policy,
                    market=market,
                    target_class_weights=active_class_targets,
                    net_cash_flow=net_flow,
                    had_life_event=had_life_event,
                    is_initial_step=(step == 0),
                )
                reasons = self._trigger.triggered_reasons(ctx)
                max_adv_cured: set[str] = set()
                if reasons:
                    t_dec_0 = time.perf_counter_ns() if record_latencies else 0
                    if signals is None:
                        signals = self._research.analyze(self._price_source, step)
                    curr_w = _current_weights(acct, assets, market)
                    nav_val = float(self._ledger.compute_nav(acct.id, prices))
                    pm_msg = self._pm.propose_target(
                        account=acct,
                        policy=policy,
                        assets=assets,
                        current_weights=curr_w,
                        signals=signals,
                    )
                    risk_msg = self._risk.review(
                        account=acct,
                        policy=policy,
                        current_nav=nav_val,
                        target_msg=pm_msg,
                        signals=signals,
                    )
                    reason_str = ",".join(reasons)
                    if "compliance_cure" in reasons:
                        cure_counts[acct.id] += 1
                    comp_msg = self._compliance.process_target(
                        account=acct,
                        policy=policy,
                        assets=assets,
                        market=market,
                        raw_target_weights=risk_msg.target_weights,
                        current_weights=curr_w,
                        last_compliant_weights=last_compliant.get(acct.id),
                        reason=reason_str,
                    )
                    _, trades = self._execution.execute_batch(
                        batch=comp_msg, prices=prices, adv=adv
                    )
                    if record_latencies:
                        latencies_ns.append(time.perf_counter_ns() - t_dec_0)
                    total_trades += len(trades)
                    trade_counts[acct.id] += len(trades)
                    for tr in trades:
                        turnover_notional[acct.id] += to_money(
                            tr.fill.filled_qty * tr.fill.fill_price
                        )
                        if tr.fill.side == OrderSide.SELL:
                            max_adv = (
                                float(adv.get(tr.fill.asset_id, Decimal("0")))
                                * market.max_adv_participation
                            )
                            filled_val = float(tr.fill.filled_qty * tr.fill.fill_price)
                            if max_adv > 0.0 and filled_val >= 0.90 * max_adv:
                                max_adv_cured.add(tr.fill.asset_id)

                    acct = self._ledger.snapshot_account(acct)
                    post_w = _current_weights(acct, assets, market)
                    last_compliant[acct.id] = post_w
                    target_class_map[acct.id] = _class_weights_from_array(post_w, assets, policy)

                # 4. End-of-day independent compliance state audit
                self._auditor.audit_account(
                    acct,
                    market,
                    policy,
                    breach_log=self._breach_log,
                    max_adv_cured_assets=frozenset(max_adv_cured),
                )
                nav_histories[acct.id].append(self._ledger.compute_nav(acct.id, prices))
                accounts[idx] = acct

            if step + 1 < horizon:
                self._clock.advance()

        debits, credits = self._ledger.verify_trial_balance()
        final_prices = self._price_source.prices_at(horizon - 1)
        per_client_nav = {a.id: str(self._ledger.compute_nav(a.id, final_prices)) for a in accounts}
        total_nav = sum(
            (self._ledger.compute_nav(a.id, final_prices) for a in accounts),
            Decimal("0.00"),
        )
        summary: dict[str, object] = {
            "seed": self._settings.seed,
            "n_clients": len(accounts),
            "horizon_days": horizon,
            "n_assets": len(assets),
            "breach_count": len(self._breach_log),
            "total_trades": total_trades,
            "final_total_nav": str(total_nav),
            "trial_balance_debits": str(debits),
            "trial_balance_credits": str(credits),
            "per_client_final_nav": per_client_nav,
        }
        return SimulationResult(
            summary=summary,
            breach_log=self._breach_log,
            ledger=self._ledger,
            final_accounts=tuple(accounts),
            nav_histories={k: tuple(v) for k, v in nav_histories.items()},
            flow_histories={k: tuple(v) for k, v in flow_histories.items()},
            trade_counts=trade_counts,
            cure_counts=cure_counts,
            turnover_notional=turnover_notional,
            rejections_by_rule=dict(self._compliance.rejections_by_rule),
            projector_repairs=self._compliance.projector_repairs,
            decision_latencies_ns=tuple(latencies_ns),
            total_trades=total_trades,
        )

    def _process_cash_flows(
        self, account: ClientAccount, market: MarketSnapshot
    ) -> tuple[Decimal, tuple[Trade, ...], Decimal]:
        step = market.step
        todays_flows = [cf for cf in account.cash_flow_schedule if cf.day_index == step]
        if not todays_flows:
            return Decimal("0.00"), (), Decimal("0.00")

        net_flow = Decimal("0.00")
        all_trades: list[Trade] = []
        traded_notional = Decimal("0.00")
        policy = self._settings.profile_policies[account.profile]

        for idx, cf in enumerate(todays_flows):
            if cf.amount > Decimal("0.00"):
                amt = self._ledger.record_deposit(
                    account.id, cf.amount, step=step, reference_id=f"CF_{step}_{idx}"
                )
                net_flow += amt
                continue

            requested = -cf.amount
            nav = self._ledger.compute_nav(account.id, market.prices)
            if requested > nav:
                self._bus.emit(
                    "WITHDRAWAL_CAPPED_AT_NAV",
                    step,
                    {
                        "client_id": account.id,
                        "requested": str(requested),
                        "nav": str(nav),
                    },
                )
            target_withdraw = min(requested, max(Decimal("0.00"), nav))
            if target_withdraw <= Decimal("0.00"):
                continue

            acct_now = self._ledger.snapshot_account(account)
            rem_nav_est = max(Decimal("0.00"), nav - target_withdraw)
            min_buf_after = to_money(Decimal(str(policy.min_cash_buffer)) * rem_nav_est)

            if acct_now.cash - target_withdraw < min_buf_after:
                shortfall = target_withdraw - acct_now.cash + min_buf_after
                market_wd = market.model_copy(update={"pending_withdrawal": target_withdraw})
                pro_rata_sells = self._build_pro_rata_sells(acct_now, market_wd, shortfall)
                if pro_rata_sells:
                    comp = self._compliance.approve_proposed_batch(
                        account=acct_now,
                        policy=policy,
                        market=market_wd,
                        proposed=pro_rata_sells,
                        fallback_cure_assets=tuple(market.assets.values()),
                    )
                    _, trades = self._execution.execute_batch(
                        batch=comp, prices=market.prices, adv=market.adv
                    )
                    all_trades.extend(trades)
                    for tr in trades:
                        traded_notional += to_money(tr.fill.filled_qty * tr.fill.fill_price)

            acct_post = self._ledger.snapshot_account(account)
            nav_post = self._ledger.compute_nav(account.id, market.prices)
            if target_withdraw >= nav_post - Decimal("1.00"):
                payable = min(target_withdraw, acct_post.cash)
            else:
                # Preserve min_cash_buffer on remaining NAV if ADV/halts constrained liquidation
                buf_coeff = Decimal(str(policy.min_cash_buffer))
                denom = max(Decimal("0.01"), Decimal("1.00") - buf_coeff)
                max_compliant_wd = to_money((acct_post.cash - buf_coeff * nav_post) / denom)
                payable = min(target_withdraw, max(Decimal("0.00"), max_compliant_wd))

            settled = Decimal("0.00")
            if payable > Decimal("0.00"):
                res = self._ledger.record_withdrawal(
                    account.id,
                    payable,
                    prices=market.prices,
                    step=step,
                    reference_id=f"WD_{step}_{idx}",
                )
                settled = res.settled
                net_flow -= settled

            if settled < target_withdraw:
                self._bus.emit(
                    "WITHDRAWAL_CAPPED_AT_CASH",
                    step,
                    {
                        "client_id": account.id,
                        "requested": str(requested),
                        "settled": str(settled),
                    },
                )

        return net_flow, tuple(all_trades), traded_notional

    def _build_pro_rata_sells(
        self,
        account: ClientAccount,
        market: MarketSnapshot,
        cash_needed: Decimal,
    ) -> tuple[ProposedOrder, ...]:
        tradable_vals: list[tuple[str, Decimal, Decimal]] = []
        total_tradable = Decimal("0.00")
        for aid, qty in sorted(account.positions.items()):
            if qty <= Decimal("0") or not market.tradable.get(aid, False):
                continue
            price = market.prices.get(aid, Decimal("0.00"))
            if price <= Decimal("0.00"):
                continue
            val = to_money(qty * price)
            tradable_vals.append((aid, qty, price))
            total_tradable += val

        if total_tradable <= Decimal("0.00"):
            return ()
        ratio = min(1.0, (float(cash_needed) * 1.02) / float(total_tradable))
        orders: list[ProposedOrder] = []
        for aid, qty, price in tradable_vals:
            max_adv_qty = Decimal(
                str(
                    int(
                        (float(market.adv.get(aid, Decimal("0"))) * market.max_adv_participation)
                        / float(price)
                    )
                )
            )
            raw_sell = Decimal(str(float(qty) * ratio))
            sell_qty = min(qty, max_adv_qty, raw_sell.to_integral_value(rounding=ROUND_FLOOR))
            if sell_qty <= Decimal("0") and ratio >= 0.99:
                sell_qty = min(qty, max_adv_qty)
            if sell_qty > Decimal("0"):
                orders.append(
                    ProposedOrder(
                        client_id=account.id,
                        order=Order(side=OrderSide.SELL, asset_id=aid, qty=sell_qty),
                        reason="withdrawal_pro_rata_sell",
                        proposed_at_step=market.step,
                    )
                )
        return tuple(orders)
