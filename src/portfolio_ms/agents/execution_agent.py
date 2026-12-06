"""ExecutionAgent routing ApprovedOrders to OrderExecutor, DoubleEntryLedger, and Audit."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal

from portfolio_ms.agents.bus import MessageBus
from portfolio_ms.agents.messages import ComplianceBatchMessage, ExecutionReportMessage
from portfolio_ms.domain.models import Trade
from portfolio_ms.domain.protocols import OrderExecutor
from portfolio_ms.ledger.double_entry import DoubleEntryLedger


class ExecutionAgent:
    """Executes compliance-approved batches, settles Ledger trades, and emits JSONL audit."""

    def __init__(
        self,
        *,
        executor: OrderExecutor,
        ledger: DoubleEntryLedger,
        bus: MessageBus | None = None,
    ) -> None:
        self._executor = executor
        self._ledger = ledger
        self._bus = bus

    def execute_batch(
        self,
        *,
        batch: ComplianceBatchMessage,
        prices: Mapping[str, Decimal],
        adv: Mapping[str, Decimal],
    ) -> tuple[ExecutionReportMessage, tuple[Trade, ...]]:
        """Execute approved orders, settle fills in ledger, and log full audit linkage."""
        if not batch.decision.approved or not batch.approved_orders:
            return (
                ExecutionReportMessage(
                    step=batch.step,
                    client_id=batch.client_id,
                    decision_id=batch.decision.decision_id,
                    fills=(),
                ),
                (),
            )

        fills = self._executor.execute(batch.approved_orders, prices, adv, batch.step)
        trades = tuple(self._ledger.apply_fill(fill) for fill in fills)
        total_costs = sum(
            (fill.commission + fill.slippage_cost for fill in fills),
            Decimal("0.00"),
        )

        if self._bus is not None:
            self._bus.emit(
                "DECISION_EXECUTION_AUDIT",
                batch.step,
                {
                    "account_id": batch.client_id,
                    "day": batch.step,
                    "decision_id": batch.decision.decision_id,
                    "approved": batch.decision.approved,
                    "proposed": [
                        {
                            "asset_id": p.asset_id,
                            "side": p.side.value,
                            "qty": str(p.qty),
                            "reason": p.reason,
                        }
                        for p in batch.proposed_orders
                    ],
                    "rule_results": [
                        r.model_dump(mode="json") for r in batch.decision.rule_results
                    ],
                    "fills": [
                        {
                            "order_id": f.order_id,
                            "decision_id": f.decision_id,
                            "asset_id": f.asset_id,
                            "side": f.side.value,
                            "filled_qty": str(f.filled_qty),
                            "fill_price": str(f.fill_price),
                            "commission": str(f.commission),
                            "slippage_cost": str(f.slippage_cost),
                        }
                        for f in fills
                    ],
                    "total_costs": str(total_costs),
                },
            )

        return (
            ExecutionReportMessage(
                step=batch.step,
                client_id=batch.client_id,
                decision_id=batch.decision.decision_id,
                fills=fills,
            ),
            trades,
        )
