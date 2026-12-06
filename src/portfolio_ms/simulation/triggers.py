"""Pluggable Strategy-pattern RebalanceTriggers (calendar, drift, event, compliance cure)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from portfolio_ms.compliance.cure import needs_compliance_cure
from portfolio_ms.compliance.projection import project_post_trade
from portfolio_ms.domain.models import AssetClass, ClientAccount, MarketSnapshot, ProfilePolicy


@dataclass(frozen=True, slots=True)
class RebalanceContext:
    """Daily account context evaluated by RebalanceTrigger strategies."""

    step: int
    account: ClientAccount
    policy: ProfilePolicy
    market: MarketSnapshot
    target_class_weights: dict[AssetClass, float]
    net_cash_flow: Decimal
    had_life_event: bool
    is_initial_step: bool


class RebalanceTrigger(Protocol):
    """Strategy interface deciding whether an account requires rebalancing at step ``t``."""

    def name(self) -> str:
        """Return unique trigger name."""
        ...

    def should_rebalance(self, ctx: RebalanceContext) -> bool:
        """Return True iff this trigger fires for ``ctx``."""
        ...


class CalendarTrigger:
    """Triggers periodic rebalancing every ``frequency_days`` trading days (and day 0)."""

    def __init__(self, frequency_days: int = 21) -> None:
        if frequency_days < 1:
            raise ValueError("frequency_days must be >= 1")
        self._freq = frequency_days

    def name(self) -> str:
        return "calendar"

    def should_rebalance(self, ctx: RebalanceContext) -> bool:
        return ctx.is_initial_step or (ctx.step % self._freq == 0)


class DriftTrigger:
    """Triggers when any AssetClass drifts away from strategic target by > threshold (5%)."""

    def __init__(self, drift_threshold: float = 0.05) -> None:
        if drift_threshold < 0.0:
            raise ValueError("drift_threshold must be non-negative")
        self._threshold = drift_threshold

    def name(self) -> str:
        return "drift"

    def should_rebalance(self, ctx: RebalanceContext) -> bool:
        proj = project_post_trade(ctx.account, (), ctx.market)
        if proj.pre_nav <= Decimal("0"):
            return False
        nav_f = float(proj.pre_nav)
        for ac, target_w in ctx.target_class_weights.items():
            actual_w = float(proj.pre_class_values.get(ac, Decimal("0"))) / nav_f
            if abs(actual_w - target_w) > self._threshold:
                return True
        return False


class EventTrigger:
    """Triggers on material external cash flows (> 2% NAV) or life-event mandate changes."""

    def __init__(self, cash_flow_threshold: float = 0.02) -> None:
        if cash_flow_threshold < 0.0:
            raise ValueError("cash_flow_threshold must be non-negative")
        self._cf_threshold = cash_flow_threshold

    def name(self) -> str:
        return "event"

    def should_rebalance(self, ctx: RebalanceContext) -> bool:
        if ctx.had_life_event:
            return True
        if ctx.net_cash_flow == Decimal("0"):
            return False
        proj = project_post_trade(ctx.account, (), ctx.market)
        if proj.pre_nav <= Decimal("0"):
            return True
        flow_ratio = abs(float(ctx.net_cash_flow)) / float(proj.pre_nav)
        return flow_ratio > self._cf_threshold


class ComplianceCureTrigger:
    """Triggers same-day rebalance whenever account holdings violate any policy bound."""

    def name(self) -> str:
        return "compliance_cure"

    def should_rebalance(self, ctx: RebalanceContext) -> bool:
        return needs_compliance_cure(ctx.account, ctx.market, ctx.policy)


class CompositeRebalanceTrigger:
    """Evaluates pluggable RebalanceTriggers and returns firing reason labels."""

    def __init__(self, triggers: Sequence[RebalanceTrigger] | None = None) -> None:
        if triggers is None:
            self._triggers: tuple[RebalanceTrigger, ...] = (
                ComplianceCureTrigger(),
                EventTrigger(),
                DriftTrigger(),
                CalendarTrigger(),
            )
        else:
            self._triggers = tuple(triggers)

    def triggered_reasons(self, ctx: RebalanceContext) -> tuple[str, ...]:
        """Return tuple of all trigger names that fired for ``ctx``."""
        return tuple(t.name() for t in self._triggers if t.should_rebalance(ctx))
