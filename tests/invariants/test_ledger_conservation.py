"""Hypothesis invariant tests for DoubleEntryLedger NAV conservation & trial balance."""

from __future__ import annotations

from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from portfolio_ms.compliance.authority import approve_order
from portfolio_ms.domain.models import (
    ClientAccount,
    ComplianceDecision,
    Order,
    OrderSide,
    ProposedOrder,
    RiskProfile,
    RuleResult,
)
from portfolio_ms.domain.money import to_money
from portfolio_ms.execution.cost_model import LinearPlusSqrtImpactCost
from portfolio_ms.execution.executor import SimulatedOrderExecutor
from portfolio_ms.ledger.double_entry import DoubleEntryLedger


@st.composite
def ledger_event_sequence(
    draw: st.DrawFn,
) -> tuple[Decimal, list[tuple[str, float, float, float]]]:
    initial_cash = to_money(draw(st.floats(min_value=50_000.0, max_value=500_000.0)))
    n_steps = draw(st.integers(min_value=3, max_value=15))
    events: list[tuple[str, float, float, float]] = []
    for _ in range(n_steps):
        kind = draw(st.sampled_from(["DEPOSIT", "WITHDRAW", "BUY", "SELL", "PRICE_MOVE"]))
        p_a = draw(st.floats(min_value=20.0, max_value=250.0))
        p_b = draw(st.floats(min_value=20.0, max_value=250.0))
        amt = draw(st.floats(min_value=100.0, max_value=25_000.0))
        events.append((kind, p_a, p_b, amt))
    return initial_cash, events


@pytest.mark.invariants
@settings(max_examples=200, deadline=None)
@given(data=ledger_event_sequence())
def test_ledger_nav_conservation_and_trial_balance(
    data: tuple[Decimal, list[tuple[str, float, float, float]]],
) -> None:
    initial_cash, events = data
    ledger = DoubleEntryLedger()
    account = ClientAccount(id="C_LEDGER", profile=RiskProfile.BALANCED, cash=initial_cash)
    prices = {"A": Decimal("100.00"), "B": Decimal("100.00")}
    adv = {"A": Decimal("10000000.00"), "B": Decimal("10000000.00")}
    ledger.register_account(account, initial_prices=prices, step=0)

    executor = SimulatedOrderExecutor(
        cost_model=LinearPlusSqrtImpactCost(
            commission_bps=2.0, half_spread_bps=2.5, impact_coeff=0.1
        )
    )
    ok_dec = ComplianceDecision(
        approved=True,
        rule_results=(RuleResult(rule_name="test", passed=True, code="OK", message="ok"),),
        decision_id="DEC_OK",
    )

    prev_nav = ledger.compute_nav("C_LEDGER", prices)
    prev_prices = dict(prices)

    for step, (kind, raw_pa, raw_pb, raw_amt) in enumerate(events, start=1):
        new_prices = {"A": to_money(raw_pa), "B": to_money(raw_pb)}
        # Market P&L from holding previous positions across price change
        prev_pos = ledger.positions_of("C_LEDGER")
        market_pnl = sum(
            (to_money(qty * new_prices[aid]) - to_money(qty * prev_prices[aid]))
            for aid, qty in prev_pos.items()
        )
        net_flow = Decimal("0.00")
        step_costs = Decimal("0.00")

        if kind == "DEPOSIT":
            amt = to_money(raw_amt)
            net_flow += ledger.record_deposit("C_LEDGER", amt, step=step, reference_id=f"D{step}")
        elif kind == "WITHDRAW":
            wd_res = ledger.record_withdrawal(
                "C_LEDGER", to_money(raw_amt), prices=new_prices, step=step, reference_id=f"W{step}"
            )
            net_flow -= wd_res.settled
        elif kind == "BUY":
            cash_avail = ledger.cash_of("C_LEDGER")
            max_shares = int(float(cash_avail) * 0.40 / float(new_prices["A"]))
            if max_shares >= 1:
                prop = ProposedOrder(
                    client_id="C_LEDGER",
                    order=Order(side=OrderSide.BUY, asset_id="A", qty=Decimal(max_shares)),
                    reason="hyp",
                    proposed_at_step=step,
                )
                app = approve_order(order_id=f"OB_{step}", proposed=prop, decision=ok_dec)
                fills = executor.execute([app], new_prices, adv, step)
                for fill in fills:
                    ledger.apply_fill(fill)
                    step_costs += fill.commission + fill.slippage_cost
        elif kind == "SELL":
            held = ledger.positions_of("C_LEDGER").get("A", Decimal("0"))
            sell_shares = int(float(held) * 0.5)
            if sell_shares >= 1:
                prop = ProposedOrder(
                    client_id="C_LEDGER",
                    order=Order(side=OrderSide.SELL, asset_id="A", qty=Decimal(sell_shares)),
                    reason="hyp",
                    proposed_at_step=step,
                )
                app = approve_order(order_id=f"OS_{step}", proposed=prop, decision=ok_dec)
                fills = executor.execute([app], new_prices, adv, step)
                for fill in fills:
                    ledger.apply_fill(fill)
                    step_costs += fill.commission + fill.slippage_cost

        curr_nav = ledger.compute_nav("C_LEDGER", new_prices)
        expected_nav = prev_nav + market_pnl + net_flow - step_costs
        assert abs(float(curr_nav - expected_nav)) <= 1e-6

        dr, cr = ledger.verify_trial_balance("C_LEDGER")
        assert dr == cr
        assert ledger.cash_of("C_LEDGER") >= Decimal("0.00")

        prev_nav = curr_nav
        prev_prices = new_prices
