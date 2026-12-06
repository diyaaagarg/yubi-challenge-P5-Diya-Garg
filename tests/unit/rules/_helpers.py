"""Shared fixtures for compliance rule boundary unit tests."""

from __future__ import annotations

from decimal import Decimal

from portfolio_ms.domain.models import (
    Asset,
    AssetClass,
    ClientAccount,
    MarketSnapshot,
    Order,
    OrderSide,
    ProfilePolicy,
    ProposedOrder,
    RiskProfile,
)


def make_assets() -> dict[str, Asset]:
    return {
        "EQ_SAFE": Asset(
            id="EQ_SAFE",
            asset_class=AssetClass.EQUITY,
            risk_rating=3,
            sector="TECH",
            esg_flags=frozenset({"LOW_CARBON"}),
            adv_notional=Decimal("10000000.00"),
        ),
        "EQ_RISKY": Asset(
            id="EQ_RISKY",
            asset_class=AssetClass.EQUITY,
            risk_rating=5,
            sector="ENERGY",
            esg_flags=frozenset({"FOSSIL_FUEL"}),
            adv_notional=Decimal("10000000.00"),
        ),
        "BD_GOV": Asset(
            id="BD_GOV",
            asset_class=AssetClass.BOND,
            risk_rating=1,
            sector="GOVT",
            esg_flags=frozenset(),
            adv_notional=Decimal("20000000.00"),
        ),
        "CASH_MM": Asset(
            id="CASH_MM",
            asset_class=AssetClass.CASH_EQUIV,
            risk_rating=1,
            sector="MONEY_MKT",
            esg_flags=frozenset({"LOW_CARBON"}),
            adv_notional=Decimal("50000000.00"),
        ),
    }


def make_policy(
    *,
    max_risk_rating: int = 3,
    max_single_weight: float = 0.25,
    min_cash_buffer: float = 0.10,
    max_turnover: float = 0.30,
    equity_bounds: tuple[float, float] = (0.0, 0.50),
    bond_bounds: tuple[float, float] = (0.20, 0.80),
) -> ProfilePolicy:
    return ProfilePolicy(
        profile=RiskProfile.MODERATE,
        max_risk_rating=max_risk_rating,
        asset_class_bounds={
            AssetClass.EQUITY: equity_bounds,
            AssetClass.BOND: bond_bounds,
            AssetClass.CASH_EQUIV: (0.0, 0.50),
        },
        max_single_weight=max_single_weight,
        min_cash_buffer=min_cash_buffer,
        max_turnover_per_rebalance=max_turnover,
        target_volatility=0.10,
    )


def make_snapshot(
    assets: dict[str, Asset] | None = None,
    *,
    prices: dict[str, Decimal] | None = None,
    tradable: dict[str, bool] | None = None,
    adv: dict[str, Decimal] | None = None,
    step: int = 1,
) -> MarketSnapshot:
    a_map = make_assets() if assets is None else assets
    p_map = dict.fromkeys(a_map, Decimal("100.00")) if prices is None else prices
    t_map = dict.fromkeys(a_map, True) if tradable is None else tradable
    adv_map = {aid: asset.adv_notional for aid, asset in a_map.items()} if adv is None else adv
    return MarketSnapshot(
        step=step,
        assets=a_map,
        prices=p_map,
        tradable=t_map,
        adv=adv_map,
        max_adv_participation=0.05,
    )


def make_order(
    client_id: str,
    side: OrderSide,
    asset_id: str,
    qty: Decimal,
) -> ProposedOrder:
    return ProposedOrder(
        client_id=client_id,
        order=Order(side=side, asset_id=asset_id, qty=qty),
        reason="test",
        proposed_at_step=1,
    )


def make_account(
    *,
    cash: Decimal = Decimal("10000.00"),
    positions: dict[str, Decimal] | None = None,
    restrictions: frozenset[str] = frozenset(),
    profile: RiskProfile = RiskProfile.MODERATE,
) -> ClientAccount:
    return ClientAccount(
        id="C1",
        profile=profile,
        restrictions=restrictions,
        cash=cash,
        positions={} if positions is None else positions,
    )
