"""Validated Pydantic v2 application settings loaded from config.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from portfolio_ms.domain.models import ProfilePolicy, RiskProfile


class RebalanceSettings(BaseModel):
    """Rebalancing cadence, drift threshold, and minimum order notional."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    frequency_days: int = Field(ge=1)
    drift_threshold: float = Field(ge=0.0, le=1.0)
    min_trade_notional: float = Field(ge=0.0)


class CostModelSettings(BaseModel):
    """Execution transaction cost and liquidity participation parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    commission_bps: float = Field(ge=0.0)
    slippage_bps: float = Field(ge=0.0)
    market_impact_coeff: float = Field(ge=0.0)
    max_adv_participation: float = Field(gt=0.0, le=1.0)


class MarketSettings(BaseModel):
    """Market data source selection and risk-free rate settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str = Field(min_length=1)
    annual_risk_free_rate: float = Field(ge=-0.05, le=0.25)


class RiskSettings(BaseModel):
    """Covariance estimator and lookback window settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    estimator: str = Field(min_length=1)
    lookback_days: int = Field(ge=2)


class OptimizationSettings(BaseModel):
    """Portfolio optimizer selection settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    optimizer: str = Field(min_length=1)


class Settings(BaseModel):
    """Top-level validated configuration for the portfolio management simulation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = Field(ge=0)
    n_clients: int = Field(ge=1, default=50)
    horizon_days: int = Field(ge=1, default=504)
    n_assets: int = Field(ge=1, default=20)
    rebalance: RebalanceSettings
    cost_model: CostModelSettings
    market: MarketSettings
    risk: RiskSettings
    optimization: OptimizationSettings
    profile_policies: dict[RiskProfile, ProfilePolicy]

    @model_validator(mode="after")
    def _validate_all_profiles_present(self) -> Settings:
        missing = set(RiskProfile) - set(self.profile_policies.keys())
        if missing:
            names = ", ".join(sorted(p.value for p in missing))
            raise ValueError(f"profile_policies missing required RiskProfile entries: {names}")
        for key, policy in self.profile_policies.items():
            if key != policy.profile:
                raise ValueError(
                    f"profile_policies key {key.value} does not match policy.profile "
                    f"{policy.profile.value}"
                )
        return self


def load_settings(config_path: Path) -> Settings:
    """Load and validate Settings from a YAML file."""
    raw_text = config_path.read_text(encoding="utf-8")
    loaded: Any = yaml.safe_load(raw_text)
    if not isinstance(loaded, dict):
        raise ValueError(f"config file {config_path} must deserialize to a mapping")
    return Settings.model_validate(loaded)
