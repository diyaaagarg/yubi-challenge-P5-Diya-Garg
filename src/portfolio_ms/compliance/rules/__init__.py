"""Modular compliance rules R1..R10 and Open/Closed RuleRegistry."""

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
from portfolio_ms.compliance.rules.registry import RuleRegistry, build_default_rule_registry

__all__ = [
    "AssetClassBoundsRule",
    "ClientRestrictionsRule",
    "LiquidityRule",
    "MaxSingleAssetWeightRule",
    "NoLeverageAndCashFloorRule",
    "NoShortSellingRule",
    "OrderSanityRule",
    "RuleRegistry",
    "SuitabilityRule",
    "TradabilityRule",
    "TurnoverCapRule",
    "build_default_rule_registry",
]
