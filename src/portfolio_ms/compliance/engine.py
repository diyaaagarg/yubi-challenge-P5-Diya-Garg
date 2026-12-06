"""Pre-trade ComplianceEngine running all registered rules and minting ApprovedOrders.

SOLID (S - Single Responsibility): Evaluates all rules without short-circuiting and
delegates order sealing exclusively to ``portfolio_ms.compliance.authority``.
SOLID (O - Open/Closed): Accepts any ComplianceRule sequence from RuleRegistry.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from portfolio_ms.compliance.authority import approve_order
from portfolio_ms.compliance.rules.registry import build_default_rule_registry
from portfolio_ms.domain.models import (
    ClientAccount,
    ComplianceDecision,
    MarketSnapshot,
    ProfilePolicy,
    ProposedOrder,
    RuleResult,
)
from portfolio_ms.domain.orders import ApprovedOrder
from portfolio_ms.domain.protocols import ComplianceRule


def _build_decision_id(
    account: ClientAccount,
    proposed_orders: Sequence[ProposedOrder],
    step: int,
    results: tuple[RuleResult, ...],
) -> str:
    h = hashlib.sha256()
    h.update(f"{step}|{account.id}|{account.profile.value}".encode())
    for po in proposed_orders:
        h.update(f"|{po.asset_id}:{po.side.value}:{po.qty}".encode())
    for res in results:
        h.update(f"|{res.rule_name}:{int(res.passed)}:{res.code}".encode())
    return f"DEC_{step:04d}_{account.id}_{h.hexdigest()[:12]}"


class ComplianceEngine:
    """Evaluates all registered ComplianceRules and mints ApprovedOrder batches."""

    def __init__(self, rules: Sequence[ComplianceRule] | None = None) -> None:
        if rules is None:
            self._rules: tuple[ComplianceRule, ...] = (
                build_default_rule_registry().instantiate_all()
            )
        else:
            self._rules = tuple(rules)
        if not self._rules:
            raise ValueError("ComplianceEngine requires at least one ComplianceRule")

    @property
    def rules(self) -> tuple[ComplianceRule, ...]:
        """Return ordered tuple of active ComplianceRule instances."""
        return self._rules

    def evaluate_only(
        self,
        account: ClientAccount,
        proposed_orders: Sequence[ProposedOrder],
        market_snapshot: MarketSnapshot,
        policy: ProfilePolicy,
    ) -> ComplianceDecision:
        """Evaluate every registered rule (no short-circuit) and return a decision."""
        results = tuple(
            rule.evaluate(account, proposed_orders, market_snapshot, policy) for rule in self._rules
        )
        approved = all(result.passed for result in results)
        decision_id = _build_decision_id(account, proposed_orders, market_snapshot.step, results)
        return ComplianceDecision(
            approved=approved,
            rule_results=results,
            decision_id=decision_id,
        )

    def evaluate_and_approve(
        self,
        account: ClientAccount,
        proposed_orders: Sequence[ProposedOrder],
        market_snapshot: MarketSnapshot,
        policy: ProfilePolicy,
    ) -> tuple[ComplianceDecision, tuple[ApprovedOrder, ...]]:
        """Evaluate all rules and mint ApprovedOrders iff every rule passes."""
        decision = self.evaluate_only(account, proposed_orders, market_snapshot, policy)
        if not decision.approved:
            return decision, ()

        approved_orders = tuple(
            approve_order(
                order_id=f"ORD_{decision.decision_id}_{idx:03d}",
                proposed=po,
                decision=decision,
            )
            for idx, po in enumerate(proposed_orders)
        )
        return decision, approved_orders
