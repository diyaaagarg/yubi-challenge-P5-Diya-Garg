"""Balanced double-entry accounting ledger across cash, positions, fees, flows, and P&L.

SOLID (S - Single Responsibility): The ledger only accounts for balances, cost basis,
double-entry journal lines, and valuation conservation. It never decides trades or checks rules.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum

from portfolio_ms.domain.models import ClientAccount, Fill, OrderSide, Trade
from portfolio_ms.domain.money import to_money, to_qty


class LedgerInvariantError(RuntimeError):
    """Raised if a double-entry journal entry is unbalanced or violates cash/qty invariants."""


class LedgerAccount(str, Enum):
    """Double-entry nominal ledger accounts."""

    CASH = "CASH"
    POSITIONS = "POSITIONS"
    FEES = "FEES"
    FLOWS = "FLOWS"
    PNL = "PNL"


@dataclass(frozen=True, slots=True)
class JournalLine:
    """Single debit or credit posting on a LedgerAccount."""

    account: LedgerAccount
    debit: Decimal = Decimal("0.00")
    credit: Decimal = Decimal("0.00")


@dataclass(frozen=True, slots=True)
class JournalEntry:
    """Balanced journal transaction where sum(debits) == sum(credits)."""

    entry_id: str
    step: int
    client_id: str
    event_type: str
    reference_id: str
    lines: tuple[JournalLine, ...]

    def __post_init__(self) -> None:
        total_dr = sum((line.debit for line in self.lines), Decimal("0.00"))
        total_cr = sum((line.credit for line in self.lines), Decimal("0.00"))
        if total_dr != total_cr:
            raise LedgerInvariantError(
                f"unbalanced journal entry {self.entry_id}: debits={total_dr} != credits={total_cr}"
            )


@dataclass
class _ClientBook:
    cash: Decimal
    positions: dict[str, Decimal]
    cost_basis: dict[str, Decimal]
    total_fees: Decimal = Decimal("0.00")
    net_flows: Decimal = Decimal("0.00")
    realized_pnl: Decimal = Decimal("0.00")


@dataclass(frozen=True, slots=True)
class WithdrawalResult:
    """Outcome of settling a scheduled withdrawal against cash and NAV limits."""

    requested: Decimal
    settled: Decimal
    capped_at_nav: bool
    capped_at_cash: bool


class DoubleEntryLedger:
    """Tracks per-client cash, positions, cost basis, fees, flows, P&L, and journal entries."""

    def __init__(self) -> None:
        self._books: dict[str, _ClientBook] = {}
        self._journal: list[JournalEntry] = []
        self._seq: int = 0

    def register_account(
        self,
        account: ClientAccount,
        *,
        initial_prices: Mapping[str, Decimal] | None = None,
        step: int = 0,
    ) -> None:
        """Initialize a client book and post balanced opening entries."""
        if account.id in self._books:
            raise LedgerInvariantError(f"client {account.id} already registered")
        pos_copy = {
            aid: to_qty(qty) for aid, qty in account.positions.items() if qty > Decimal("0")
        }
        cost_basis: dict[str, Decimal] = {}
        pos_total = Decimal("0.00")
        for aid, qty in pos_copy.items():
            price = (
                initial_prices.get(aid, Decimal("0.00"))
                if initial_prices is not None
                else Decimal("0.00")
            )
            basis = to_money(qty * price)
            cost_basis[aid] = basis
            pos_total += basis

        self._books[account.id] = _ClientBook(
            cash=account.cash,
            positions=pos_copy,
            cost_basis=cost_basis,
            net_flows=account.cash + pos_total,
        )
        lines: list[JournalLine] = []
        if account.cash > Decimal("0.00"):
            lines.append(JournalLine(LedgerAccount.CASH, debit=account.cash))
        if pos_total > Decimal("0.00"):
            lines.append(JournalLine(LedgerAccount.POSITIONS, debit=pos_total))
        opening_total = account.cash + pos_total
        if opening_total > Decimal("0.00"):
            lines.append(JournalLine(LedgerAccount.FLOWS, credit=opening_total))
            self._post(step, account.id, "OPENING_BALANCE", account.id, tuple(lines))

    def apply_fill(self, fill: Fill) -> Trade:
        """Settle an executed Fill into cash, positions, fees, P&L, and balanced journal lines."""
        book = self._book(fill.client_id)
        principal = to_money(fill.filled_qty * fill.fill_price, "principal")
        total_fee = fill.commission + fill.slippage_cost
        lines: list[JournalLine] = []

        if fill.side == OrderSide.BUY:
            total_outflow = principal + total_fee
            if book.cash < total_outflow:
                raise LedgerInvariantError(
                    f"insufficient cash for BUY fill {fill.order_id}: "
                    f"cash={book.cash} < {total_outflow}"
                )
            book.cash -= total_outflow
            book.positions[fill.asset_id] = (
                book.positions.get(fill.asset_id, Decimal("0")) + fill.filled_qty
            )
            book.cost_basis[fill.asset_id] = (
                book.cost_basis.get(fill.asset_id, Decimal("0.00")) + principal
            )
            lines.append(JournalLine(LedgerAccount.POSITIONS, debit=principal))
            lines.append(JournalLine(LedgerAccount.CASH, credit=principal))
            realized = Decimal("0.00")
        else:
            held = book.positions.get(fill.asset_id, Decimal("0"))
            if held < fill.filled_qty:
                raise LedgerInvariantError(
                    f"insufficient shares for SELL fill {fill.order_id}: "
                    f"held={held} < {fill.filled_qty}"
                )
            prev_basis = book.cost_basis.get(fill.asset_id, Decimal("0.00"))
            if fill.filled_qty == held:
                basis_sold = prev_basis
            else:
                basis_sold = to_money(prev_basis * (fill.filled_qty / held), "basis_sold")
            realized = principal - basis_sold
            new_qty = held - fill.filled_qty
            if new_qty == Decimal("0"):
                book.positions.pop(fill.asset_id, None)
                book.cost_basis.pop(fill.asset_id, None)
            else:
                book.positions[fill.asset_id] = new_qty
                book.cost_basis[fill.asset_id] = prev_basis - basis_sold

            if book.cash + principal < total_fee:
                raise LedgerInvariantError(f"negative cash after SELL fee on {fill.order_id}")
            book.cash += principal - total_fee
            book.realized_pnl += realized

            lines.append(JournalLine(LedgerAccount.CASH, debit=principal))
            if basis_sold > Decimal("0.00"):
                lines.append(JournalLine(LedgerAccount.POSITIONS, credit=basis_sold))
            if realized > Decimal("0.00"):
                lines.append(JournalLine(LedgerAccount.PNL, credit=realized))
            elif realized < Decimal("0.00"):
                lines.append(JournalLine(LedgerAccount.PNL, debit=-realized))

        if total_fee > Decimal("0.00"):
            book.total_fees += total_fee
            lines.append(JournalLine(LedgerAccount.FEES, debit=total_fee))
            lines.append(JournalLine(LedgerAccount.CASH, credit=total_fee))

        self._post(fill.executed_step, fill.client_id, "FILL", fill.order_id, tuple(lines))
        return Trade(
            trade_id=f"TRD_{self._seq:06d}",
            decision_id=fill.decision_id or fill.order_id,
            fill=fill,
            realized_pnl=realized,
        )

    def record_deposit(
        self, client_id: str, amount: Decimal, *, step: int, reference_id: str
    ) -> Decimal:
        """Record an external positive cash deposit."""
        amt = to_money(amount, "deposit")
        if amt <= Decimal("0.00"):
            raise ValueError("deposit amount must be positive")
        book = self._book(client_id)
        book.cash += amt
        book.net_flows += amt
        self._post(
            step,
            client_id,
            "DEPOSIT",
            reference_id,
            (
                JournalLine(LedgerAccount.CASH, debit=amt),
                JournalLine(LedgerAccount.FLOWS, credit=amt),
            ),
        )
        return amt

    def record_withdrawal(
        self,
        client_id: str,
        requested_amount: Decimal,
        *,
        prices: Mapping[str, Decimal],
        step: int,
        reference_id: str,
    ) -> WithdrawalResult:
        """Settle a withdrawal capped at NAV and available settled cash."""
        req = to_money(requested_amount, "withdrawal")
        if req <= Decimal("0.00"):
            raise ValueError("withdrawal amount must be positive")
        book = self._book(client_id)
        nav = self.compute_nav(client_id, prices)
        capped_at_nav = req > nav
        capped_req = min(req, max(Decimal("0.00"), nav))
        capped_at_cash = capped_req > book.cash
        settled = min(capped_req, book.cash)

        if settled > Decimal("0.00"):
            book.cash -= settled
            book.net_flows -= settled
            self._post(
                step,
                client_id,
                "WITHDRAWAL",
                reference_id,
                (
                    JournalLine(LedgerAccount.FLOWS, debit=settled),
                    JournalLine(LedgerAccount.CASH, credit=settled),
                ),
            )
        return WithdrawalResult(
            requested=req,
            settled=settled,
            capped_at_nav=capped_at_nav,
            capped_at_cash=capped_at_cash,
        )

    def compute_nav(self, client_id: str, prices: Mapping[str, Decimal]) -> Decimal:
        """Compute exact mark-to-market Net Asset Value in USD cents."""
        book = self._book(client_id)
        pos_val = sum(
            (
                to_money(qty * prices.get(aid, Decimal("0.00")))
                for aid, qty in book.positions.items()
            ),
            Decimal("0.00"),
        )
        return book.cash + pos_val

    def cash_of(self, client_id: str) -> Decimal:
        """Return current cash balance of ``client_id``."""
        return self._book(client_id).cash

    def positions_of(self, client_id: str) -> dict[str, Decimal]:
        """Return copy of current share positions of ``client_id``."""
        return dict(self._book(client_id).positions)

    def total_fees_of(self, client_id: str) -> Decimal:
        """Return cumulative transaction costs paid by ``client_id``."""
        return self._book(client_id).total_fees

    def net_flows_of(self, client_id: str) -> Decimal:
        """Return cumulative external net cash flows for ``client_id``."""
        return self._book(client_id).net_flows

    def snapshot_account(self, base: ClientAccount) -> ClientAccount:
        """Project current ledger balances back onto an immutable ClientAccount snapshot."""
        book = self._book(base.id)
        return base.model_copy(update={"cash": book.cash, "positions": dict(book.positions)})

    def verify_trial_balance(self, client_id: str | None = None) -> tuple[Decimal, Decimal]:
        """Verify debits == credits across all recorded journal entries."""
        total_dr = Decimal("0.00")
        total_cr = Decimal("0.00")
        for entry in self._journal:
            if client_id is not None and entry.client_id != client_id:
                continue
            for line in entry.lines:
                total_dr += line.debit
                total_cr += line.credit
        if total_dr != total_cr:
            raise LedgerInvariantError(
                f"trial balance mismatch: debits={total_dr} != credits={total_cr}"
            )
        return total_dr, total_cr

    @property
    def journal(self) -> tuple[JournalEntry, ...]:
        """Return immutable view of all posted journal entries."""
        return tuple(self._journal)

    def _book(self, client_id: str) -> _ClientBook:
        if client_id not in self._books:
            raise KeyError(f"unregistered client_id {client_id!r}")
        return self._books[client_id]

    def _post(
        self,
        step: int,
        client_id: str,
        event_type: str,
        reference_id: str,
        lines: tuple[JournalLine, ...],
    ) -> None:
        self._seq += 1
        self._journal.append(
            JournalEntry(
                entry_id=f"JE_{self._seq:07d}",
                step=step,
                client_id=client_id,
                event_type=event_type,
                reference_id=reference_id,
                lines=lines,
            )
        )
