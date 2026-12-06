"""Compliance rules, engine, feasibility projector, post-trade audit, and order gate."""

from portfolio_ms.compliance.authority import approve_order
from portfolio_ms.compliance.cure import (
    apply_life_events,
    generate_orders_for_target_weights,
    needs_compliance_cure,
)
from portfolio_ms.compliance.engine import ComplianceEngine
from portfolio_ms.compliance.post_trade_audit import (
    BreachLog,
    BreachRecord,
    PostTradeAuditor,
)
from portfolio_ms.compliance.repair import FeasibilityProjector, ProjectionResult
from portfolio_ms.compliance.rules import (
    AssetClassBoundsRule,
    ClientRestrictionsRule,
    LiquidityRule,
    MaxSingleAssetWeightRule,
    NoLeverageAndCashFloorRule,
    NoShortSellingRule,
    OrderSanityRule,
    RuleRegistry,
    SuitabilityRule,
    TradabilityRule,
    TurnoverCapRule,
    build_default_rule_registry,
)

__all__ = [
    "AssetClassBoundsRule",
    "BreachLog",
    "BreachRecord",
    "ClientRestrictionsRule",
    "ComplianceEngine",
    "FeasibilityProjector",
    "LiquidityRule",
    "MaxSingleAssetWeightRule",
    "NoLeverageAndCashFloorRule",
    "NoShortSellingRule",
    "OrderSanityRule",
    "PostTradeAuditor",
    "ProjectionResult",
    "RuleRegistry",
    "SuitabilityRule",
    "TradabilityRule",
    "TurnoverCapRule",
    "apply_life_events",
    "approve_order",
    "build_default_rule_registry",
    "generate_orders_for_target_weights",
    "needs_compliance_cure",
]
