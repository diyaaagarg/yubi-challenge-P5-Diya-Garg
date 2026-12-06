"""Typed immutable inter-agent messages passed across the in-process MessageBus."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from portfolio_ms.domain.models import (
    ComplianceDecision,
    Fill,
    ProposedOrder,
    RuleResult,
)
from portfolio_ms.domain.orders import ApprovedOrder


@dataclass(frozen=True, slots=True)
class MarketSignalsMessage:
    """Daily research output produced strictly from data up to t-1."""

    step: int
    asset_ids: tuple[str, ...]
    expected_returns: NDArray[np.float64]
    covariance: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class TargetWeightsMessage:
    """PM-proposed portfolio weights before risk overlay."""

    step: int
    client_id: str
    asset_ids: tuple[str, ...]
    target_weights: NDArray[np.float64]
    benchmark_weights: NDArray[np.float64]
    optimizer_name: str


@dataclass(frozen=True, slots=True)
class RiskAdjustedTargetMessage:
    """Risk-checked and drawdown-adjusted target weights passed to ComplianceAgent."""

    step: int
    client_id: str
    asset_ids: tuple[str, ...]
    target_weights: NDArray[np.float64]
    risk_results: tuple[RuleResult, ...]
    de_risked: bool


@dataclass(frozen=True, slots=True)
class ComplianceBatchMessage:
    """Compliance evaluation verdict and sealed ApprovedOrder batch."""

    step: int
    client_id: str
    proposed_orders: tuple[ProposedOrder, ...]
    decision: ComplianceDecision
    approved_orders: tuple[ApprovedOrder, ...]


@dataclass(frozen=True, slots=True)
class ExecutionReportMessage:
    """Execution fills and transaction cost summary emitted by ExecutionAgent."""

    step: int
    client_id: str
    decision_id: str
    fills: tuple[Fill, ...]
