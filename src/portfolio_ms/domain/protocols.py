"""Segregated Protocol interfaces for all core system capabilities.

SOLID (I - Interface Segregation): Each Protocol has a minimal, single-purpose
contract so implementations and high-level agents never depend on unused methods.
SOLID (D - Dependency Inversion): High-level orchestration and agents depend solely
on these Protocols, never on concrete market, optimizer, or executor classes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from decimal import Decimal
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from portfolio_ms.domain.models import (
    Asset,
    ClientAccount,
    Fill,
    MarketSnapshot,
    OrderSide,
    ProfilePolicy,
    ProposedOrder,
    RuleResult,
)
from portfolio_ms.domain.orders import ApprovedOrder


@runtime_checkable
class Clock(Protocol):
    """Deterministic simulation step clock."""

    def current_step(self) -> int:
        """Return the current discrete simulation step index."""
        ...

    def advance(self) -> int:
        """Advance the clock by one step and return the new step index."""
        ...

    def reset(self) -> None:
        """Reset the clock back to step zero."""
        ...


@runtime_checkable
class PriceSource(Protocol):
    """Read-only market price and liquidity provider over simulation steps."""

    def dates(self) -> tuple[date, ...]:
        """Return strictly increasing trading dates aligned with step indices."""
        ...

    def assets(self) -> tuple[Asset, ...]:
        """Return ordered asset master metadata covered by this source."""
        ...

    def asset_ids(self) -> tuple[str, ...]:
        """Return ordered asset identifiers covered by this source."""
        ...

    def prices_at(self, step: int) -> Mapping[str, Decimal]:
        """Return exact asset prices at the given step index."""
        ...

    def tradable_at(self, step: int) -> Mapping[str, bool]:
        """Return whether each asset is tradable (not halted/missing) at ``step``."""
        ...

    def adv_at(self, step: int) -> Mapping[str, Decimal]:
        """Return average daily dollar volume (ADV) at the given step index."""
        ...

    def total_steps(self) -> int:
        """Return total number of steps available from this source."""
        ...


@runtime_checkable
class CovarianceEstimator(Protocol):
    """Statistical estimator producing a positive-semidefinite covariance matrix."""

    def estimate(self, returns: NDArray[np.float64]) -> NDArray[np.float64]:
        """Estimate (N x N) asset return covariance from a (T x N) return matrix."""
        ...


@runtime_checkable
class SignalModel(Protocol):
    """Expected-return forecaster operating on rolling historical price windows."""

    def predict(self, prices_window: NDArray[np.float64], step: int) -> NDArray[np.float64]:
        """Return expected annualized or per-period return vector of length N."""
        ...


@runtime_checkable
class Optimizer(Protocol):
    """Portfolio weight solver respecting mandate bounds and client restrictions."""

    def optimize(
        self,
        expected_returns: NDArray[np.float64],
        covariance: NDArray[np.float64],
        policy: ProfilePolicy,
        asset_metadata: Sequence[Asset],
        current_weights: NDArray[np.float64],
        restrictions: frozenset[str],
    ) -> NDArray[np.float64]:
        """Compute feasible target portfolio weights aligned with asset_metadata."""
        ...


@runtime_checkable
class ComplianceRule(Protocol):
    """Pre-trade suitability or policy constraint evaluator for proposed orders."""

    def name(self) -> str:
        """Return unique identifier of this compliance rule."""
        ...

    def evaluate(
        self,
        account: ClientAccount,
        proposed_orders: Sequence[ProposedOrder],
        market_snapshot: MarketSnapshot,
        policy: ProfilePolicy,
    ) -> RuleResult:
        """Evaluate proposed orders purely against account, market, and mandate policy."""
        ...


@runtime_checkable
class RiskCheck(Protocol):
    """Portfolio-level risk invariant check on proposed target weights."""

    def name(self) -> str:
        """Return unique identifier of this risk check."""
        ...

    def check(
        self,
        account: ClientAccount,
        target_weights: Mapping[str, float],
        policy: ProfilePolicy,
        covariance: NDArray[np.float64],
        asset_ids: Sequence[str],
    ) -> RuleResult:
        """Verify portfolio-level risk bounds for proposed target weights."""
        ...


@runtime_checkable
class CostModel(Protocol):
    """Transaction cost model computing commission and market impact slippage."""

    def compute(
        self,
        *,
        side: OrderSide,
        qty: Decimal,
        price: Decimal,
        adv_notional: Decimal,
        daily_vol: float,
    ) -> tuple[Decimal, Decimal]:
        """Return ``(commission, slippage_cost)`` in exact monetary cents."""
        ...


@runtime_checkable
class OrderExecutor(Protocol):
    """Order execution venue accepting ONLY compliance-approved orders."""

    def execute(
        self,
        orders: Sequence[ApprovedOrder],
        prices: Mapping[str, Decimal],
        adv: Mapping[str, Decimal],
        step: int,
    ) -> tuple[Fill, ...]:
        """Execute approved orders and return resulting fills."""
        ...


@runtime_checkable
class EventSink(Protocol):
    """Structured audit event consumer."""

    def emit(self, event_type: str, step: int, payload: Mapping[str, object]) -> None:
        """Record a structured audit event at a simulation step."""
        ...

    def close(self) -> None:
        """Flush and release any underlying sink resources."""
        ...
