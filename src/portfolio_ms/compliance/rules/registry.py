"""Open/Closed registry for ComplianceRule implementations."""

from __future__ import annotations

from portfolio_ms.compliance.rules.r01_no_short_selling import NoShortSellingRule
from portfolio_ms.compliance.rules.r02_cash_and_leverage import NoLeverageAndCashFloorRule
from portfolio_ms.compliance.rules.r03_max_single_weight import MaxSingleAssetWeightRule
from portfolio_ms.compliance.rules.r04_asset_class_bounds import AssetClassBoundsRule
from portfolio_ms.compliance.rules.r05_suitability import SuitabilityRule
from portfolio_ms.compliance.rules.r06_client_restrictions import ClientRestrictionsRule
from portfolio_ms.compliance.rules.r07_liquidity import LiquidityRule
from portfolio_ms.compliance.rules.r08_tradability import TradabilityRule
from portfolio_ms.compliance.rules.r09_turnover_cap import TurnoverCapRule
from portfolio_ms.compliance.rules.r10_order_sanity import OrderSanityRule
from portfolio_ms.domain.protocols import ComplianceRule
from portfolio_ms.domain.registry import Registry


class RuleRegistry(Registry[ComplianceRule]):
    """Registry holding ComplianceRule factories ordered deterministically by key."""

    def __init__(self) -> None:
        super().__init__("compliance_rule")

    def instantiate_all(self) -> tuple[ComplianceRule, ...]:
        """Instantiate every registered compliance rule in sorted registration order."""
        return tuple(self.create(key) for key in self.keys())


def build_default_rule_registry() -> RuleRegistry:
    """Create a RuleRegistry pre-populated with standard rules R1..R10."""
    registry = RuleRegistry()
    registry.register("r01_no_short_selling", NoShortSellingRule)
    registry.register("r02_cash_and_leverage", NoLeverageAndCashFloorRule)
    registry.register("r03_max_single_weight", MaxSingleAssetWeightRule)
    registry.register("r04_asset_class_bounds", AssetClassBoundsRule)
    registry.register("r05_suitability", SuitabilityRule)
    registry.register("r06_client_restrictions", ClientRestrictionsRule)
    registry.register("r07_liquidity", LiquidityRule)
    registry.register("r08_tradability", TradabilityRule)
    registry.register("r09_turnover_cap", TurnoverCapRule)
    registry.register("r10_order_sanity", OrderSanityRule)
    return registry
