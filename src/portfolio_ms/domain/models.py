"""Immutable, validated domain models for assets, client mandates, orders, and trades.

SOLID (S - Single Responsibility): Each model owns only structural validation and
immutable representation of a single domain concept. Execution, pricing, and
compliance evaluation live in dedicated modules.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from decimal import Decimal
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from portfolio_ms.domain.money import to_money, to_qty


class AssetClass(str, Enum):
    """Supported investable asset classes."""

    EQUITY = "EQUITY"
    BOND = "BOND"
    CASH_EQUIV = "CASH_EQUIV"
    COMMODITY = "COMMODITY"
    REIT = "REIT"


class RiskProfile(str, Enum):
    """Client suitability risk tiers from most conservative to most aggressive."""

    CONSERVATIVE = "CONSERVATIVE"
    MODERATE = "MODERATE"
    BALANCED = "BALANCED"
    GROWTH = "GROWTH"
    AGGRESSIVE = "AGGRESSIVE"


class OrderSide(str, Enum):
    """Trade direction."""

    BUY = "BUY"
    SELL = "SELL"


class Asset(BaseModel):
    """Immutable security master record with liquidity and suitability attributes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    asset_class: AssetClass
    risk_rating: int = Field(ge=1, le=5)
    sector: str = Field(min_length=1)
    esg_flags: frozenset[str] = Field(default_factory=frozenset)
    adv_notional: Decimal

    @field_validator("id", "sector")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("identifier must not be blank")
        return stripped

    @field_validator("esg_flags")
    @classmethod
    def _validate_esg_flags(cls, flags: frozenset[str]) -> frozenset[str]:
        cleaned = frozenset(flag.strip() for flag in flags)
        if "" in cleaned:
            raise ValueError("esg_flags must not contain blank entries")
        return cleaned

    @field_validator("adv_notional", mode="before")
    @classmethod
    def _validate_adv(cls, value: Decimal | int | float | str) -> Decimal:
        adv = to_money(value, "adv_notional")
        if adv <= Decimal("0"):
            raise ValueError("adv_notional must be strictly positive")
        return adv


class ProfilePolicy(BaseModel):
    """Mandate policy bounds and risk limits associated with a RiskProfile."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    profile: RiskProfile
    max_risk_rating: int = Field(ge=1, le=5)
    asset_class_bounds: dict[AssetClass, tuple[float, float]]
    max_single_weight: float = Field(gt=0.0, le=1.0)
    min_cash_buffer: float = Field(ge=0.0, lt=1.0)
    max_turnover_per_rebalance: float = Field(gt=0.0, le=2.0)
    target_volatility: float = Field(gt=0.0, le=2.0)

    @model_validator(mode="after")
    def _validate_bounds_consistency(self) -> ProfilePolicy:
        if not self.asset_class_bounds:
            raise ValueError("asset_class_bounds must not be empty")
        min_sum = 0.0
        max_sum = 0.0
        for asset_class, (lo, hi) in self.asset_class_bounds.items():
            if not (math.isfinite(lo) and math.isfinite(hi)):
                raise ValueError(f"bounds for {asset_class.value} must be finite")
            if lo < 0.0 or hi > 1.0 or lo > hi:
                raise ValueError(
                    f"invalid bounds for {asset_class.value}: ({lo}, {hi}); "
                    "expected 0 <= min <= max <= 1"
                )
            min_sum += lo
            max_sum += hi
        if min_sum > 1.0 + 1e-9:
            raise ValueError(f"asset_class_bounds minimums sum to {min_sum:.6f}, exceeding 1.0")
        if min_sum + self.min_cash_buffer > 1.0 + 1e-9:
            raise ValueError(
                f"sum of minimum weights ({min_sum:.6f}) + min_cash_buffer "
                f"({self.min_cash_buffer:.6f}) exceeds 1.0"
            )
        if max_sum + self.min_cash_buffer < 1.0 - 1e-9:
            raise ValueError(
                f"sum of maximum weights ({max_sum:.6f}) + min_cash_buffer "
                f"({self.min_cash_buffer:.6f}) is below 1.0; policy is infeasible"
            )
        return self


class CashFlowEvent(BaseModel):
    """Scheduled external client deposit (> 0) or withdrawal (< 0)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    day_index: int = Field(ge=0)
    amount: Decimal

    @field_validator("amount", mode="before")
    @classmethod
    def _validate_amount(cls, value: Decimal | int | float | str) -> Decimal:
        amt = to_money(value, "amount")
        if amt == Decimal("0.00"):
            raise ValueError("cash flow event amount must be non-zero")
        return amt


class LifeEvent(BaseModel):
    """Scheduled mid-horizon client mandate transition (profile or restriction change)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    day_index: int = Field(ge=1)
    new_profile: RiskProfile | None = None
    add_restrictions: frozenset[str] = Field(default_factory=frozenset)
    remove_restrictions: frozenset[str] = Field(default_factory=frozenset)
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_non_empty_change(self) -> LifeEvent:
        if self.new_profile is None and not self.add_restrictions and not self.remove_restrictions:
            raise ValueError("LifeEvent must specify a profile or restriction change")
        overlap = self.add_restrictions & self.remove_restrictions
        if overlap:
            raise ValueError(
                f"LifeEvent cannot both add and remove restrictions: {sorted(overlap)}"
            )
        return self


class ClientAccount(BaseModel):
    """Immutable snapshot of a client account's mandate, cash, holdings, and schedules."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    profile: RiskProfile
    restrictions: frozenset[str] = Field(default_factory=frozenset)
    cash: Decimal
    positions: dict[str, Decimal] = Field(default_factory=dict)
    cash_flow_schedule: tuple[CashFlowEvent, ...] = Field(default_factory=tuple)
    life_events: tuple[LifeEvent, ...] = Field(default_factory=tuple)

    @field_validator("id")
    @classmethod
    def _strip_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("client id must not be blank")
        return stripped

    @field_validator("restrictions")
    @classmethod
    def _validate_restrictions(cls, values: frozenset[str]) -> frozenset[str]:
        cleaned = frozenset(v.strip() for v in values)
        if "" in cleaned:
            raise ValueError("restrictions must not contain blank tokens")
        return cleaned

    @field_validator("cash", mode="before")
    @classmethod
    def _validate_cash(cls, value: Decimal | int | float | str) -> Decimal:
        cash = to_money(value, "cash")
        if cash < Decimal("0.00"):
            raise ValueError("cash balance must be non-negative")
        return cash

    @field_validator("positions", mode="before")
    @classmethod
    def _validate_positions(cls, raw: dict[str, Decimal | int | float | str]) -> dict[str, Decimal]:
        validated: dict[str, Decimal] = {}
        for asset_id, qty_raw in raw.items():
            key = asset_id.strip()
            if not key:
                raise ValueError("position asset_id must not be blank")
            qty = to_qty(qty_raw, f"positions[{key}]")
            if qty < Decimal("0"):
                raise ValueError(f"position quantity for {key} must be non-negative")
            if qty > Decimal("0"):
                validated[key] = qty
        return validated


class Order(BaseModel):
    """Unvalidated trade intent expressing side, asset, and strictly positive quantity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    side: OrderSide
    asset_id: str = Field(min_length=1)
    qty: Decimal

    @field_validator("asset_id")
    @classmethod
    def _strip_asset_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("asset_id must not be blank")
        return stripped

    @field_validator("qty", mode="before")
    @classmethod
    def _validate_qty(cls, value: Decimal | int | float | str) -> Decimal:
        qty = to_qty(value, "qty")
        if qty <= Decimal("0"):
            raise ValueError("order qty must be strictly positive")
        return qty


class ProposedOrder(BaseModel):
    """Order proposal produced by an optimization/rebalance agent before compliance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    client_id: str = Field(min_length=1)
    order: Order
    reason: str = Field(min_length=1)
    proposed_at_step: int = Field(default=0, ge=0)

    @property
    def side(self) -> OrderSide:
        return self.order.side

    @property
    def asset_id(self) -> str:
        return self.order.asset_id

    @property
    def qty(self) -> Decimal:
        return self.order.qty


class RuleResult(BaseModel):
    """Outcome emitted by evaluating a single ComplianceRule or RiskCheck."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_name: str = Field(min_length=1)
    passed: bool
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    severity: Literal["INFO", "ADJUST", "REJECT"] = "INFO"


class ComplianceDecision(BaseModel):
    """Aggregate compliance verdict tied to an immutable decision identifier."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    approved: bool
    rule_results: tuple[RuleResult, ...]
    decision_id: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_verdict_consistency(self) -> ComplianceDecision:
        if self.approved and any(not result.passed for result in self.rule_results):
            raise ValueError("approved ComplianceDecision cannot contain failed RuleResults")
        if not self.approved and all(result.passed for result in self.rule_results):
            raise ValueError("rejected ComplianceDecision must include at least one failed rule")
        return self


class Fill(BaseModel):
    """Executed fill record returned by an OrderExecutor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    order_id: str = Field(min_length=1)
    client_id: str = Field(min_length=1)
    asset_id: str = Field(min_length=1)
    side: OrderSide
    filled_qty: Decimal
    fill_price: Decimal
    commission: Decimal
    slippage_cost: Decimal
    executed_step: int = Field(ge=0)
    decision_id: str = Field(default="")

    @field_validator("filled_qty", mode="before")
    @classmethod
    def _validate_filled_qty(cls, value: Decimal | int | float | str) -> Decimal:
        qty = to_qty(value, "filled_qty")
        if qty <= Decimal("0"):
            raise ValueError("filled_qty must be strictly positive")
        return qty

    @field_validator("fill_price", mode="before")
    @classmethod
    def _validate_fill_price(cls, value: Decimal | int | float | str) -> Decimal:
        price = to_money(value, "fill_price")
        if price <= Decimal("0"):
            raise ValueError("fill_price must be strictly positive")
        return price

    @field_validator("commission", "slippage_cost", mode="before")
    @classmethod
    def _validate_non_negative_cost(cls, value: Decimal | int | float | str) -> Decimal:
        cost = to_money(value, "cost")
        if cost < Decimal("0"):
            raise ValueError("execution cost must be non-negative")
        return cost


class Trade(BaseModel):
    """Settled ledger trade linking an approved compliance decision to a fill."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trade_id: str = Field(min_length=1)
    decision_id: str = Field(min_length=1)
    fill: Fill
    realized_pnl: Decimal = Decimal("0.00")

    @field_validator("realized_pnl", mode="before")
    @classmethod
    def _validate_realized_pnl(cls, value: Decimal | int | float | str) -> Decimal:
        return to_money(value, "realized_pnl")


class MarketSnapshot(BaseModel):
    """Point-in-time read-only market state passed to compliance rules."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step: int = Field(ge=0)
    assets: Mapping[str, Asset]
    prices: Mapping[str, Decimal]
    tradable: Mapping[str, bool]
    adv: Mapping[str, Decimal]
    max_adv_participation: float = Field(default=0.05, gt=0.0, le=1.0)
    estimated_fee_rate: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))
    pending_withdrawal: Decimal = Field(default=Decimal("0.00"), ge=Decimal("0.00"))
