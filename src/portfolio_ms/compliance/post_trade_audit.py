"""Independent end-of-day PostTradeAuditor verifying account state compliance.

Defense-in-Depth & Passive Drift Policy
---------------------------------------
The PostTradeAuditor inspects settled ``ClientAccount`` state directly using an
independent valuation code path separate from pre-trade ``ComplianceRule`` objects.

Passive Drift Policy:
Market price moves between rebalance dates can passively push a single position or
asset-class weight above policy limits, and scheduled ``LifeEvent`` updates can make
existing holdings unsuitable or restricted. The orchestration layer MUST trigger a
same-day corrective rebalance (selling overweight, restricted, or unsuitable holdings)
BEFORE the end-of-day ``PostTradeAuditor`` runs, targeting ZERO entries in ``BreachLog``.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from portfolio_ms.domain.models import (
    AssetClass,
    ClientAccount,
    MarketSnapshot,
    ProfilePolicy,
)

_AUDIT_TOLERANCE = 1e-6


@dataclass(frozen=True, slots=True)
class BreachRecord:
    """Single post-trade state compliance breach recorded by PostTradeAuditor."""

    step: int
    client_id: str
    rule_code: str
    message: str


class BreachLog:
    """Append-only log of end-of-day compliance state breaches across all accounts."""

    def __init__(self) -> None:
        self._records: list[BreachRecord] = []

    def append(self, record: BreachRecord) -> None:
        """Record a post-trade compliance breach."""
        self._records.append(record)

    def extend(self, records: list[BreachRecord]) -> None:
        """Append multiple breach records."""
        self._records.extend(records)

    @property
    def records(self) -> tuple[BreachRecord, ...]:
        """Return immutable snapshot of all logged breaches."""
        return tuple(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def is_clean(self) -> bool:
        """Return True iff zero compliance breaches have been recorded."""
        return len(self._records) == 0


class PostTradeAuditor:
    """Independent end-of-day state auditor checking R1-R6 invariants directly."""

    def audit_account(
        self,
        account: ClientAccount,
        market: MarketSnapshot,
        policy: ProfilePolicy,
        *,
        breach_log: BreachLog | None = None,
        max_adv_cured_assets: frozenset[str] = frozenset(),
    ) -> tuple[BreachRecord, ...]:
        """Audit a single ClientAccount's end-of-day holdings and cash state."""
        step = market.step
        found: list[BreachRecord] = []

        if account.cash < Decimal("0.00"):
            found.append(
                BreachRecord(step, account.id, "POST_NEGATIVE_CASH", f"cash={account.cash}")
            )

        asset_vals: dict[str, Decimal] = {}
        class_vals: dict[AssetClass, Decimal] = dict.fromkeys(AssetClass, Decimal("0.00"))
        class_has_constrained_asset: dict[AssetClass, bool] = dict.fromkeys(AssetClass, False)
        gross = Decimal("0.00")

        for aid, qty in account.positions.items():
            if qty < Decimal("0"):
                found.append(BreachRecord(step, account.id, "POST_SHORT_POSITION", f"{aid}={qty}"))
            if qty == Decimal("0"):
                continue
            asset = market.assets.get(aid)
            price = market.prices.get(aid, Decimal("0.00"))
            val = qty * price
            asset_vals[aid] = val
            gross += abs(val)
            if asset is not None:
                class_vals[asset.asset_class] += val
                is_tradable = market.tradable.get(aid, True)
                is_constrained = (not is_tradable) or (aid in max_adv_cured_assets)
                if is_constrained:
                    class_has_constrained_asset[asset.asset_class] = True
                if not is_constrained and asset.risk_rating > policy.max_risk_rating:
                    found.append(
                        BreachRecord(
                            step,
                            account.id,
                            "POST_UNSUITABLE_HOLDING",
                            f"{aid} risk={asset.risk_rating}>{policy.max_risk_rating}",
                        )
                    )
                restricted = (
                    asset.id in account.restrictions
                    or asset.sector in account.restrictions
                    or bool(asset.esg_flags & account.restrictions)
                )
                if not is_constrained and restricted:
                    found.append(
                        BreachRecord(
                            step, account.id, "POST_RESTRICTED_HOLDING", f"{aid} restricted"
                        )
                    )

        nav = account.cash + sum(asset_vals.values(), Decimal("0.00"))
        any_halted = any(not market.tradable.get(aid, True) for aid in account.positions)
        if nav > Decimal("0.00"):
            nav_f = float(nav)
            if float(gross) / nav_f > 1.0 + _AUDIT_TOLERANCE:
                found.append(
                    BreachRecord(step, account.id, "POST_GROSS_EXPOSURE", "gross > 100% NAV")
                )
            if float(account.cash) / nav_f < policy.min_cash_buffer - _AUDIT_TOLERANCE:
                found.append(
                    BreachRecord(
                        step,
                        account.id,
                        "POST_CASH_BUFFER",
                        f"cash ratio {float(account.cash) / nav_f:.6f} < {policy.min_cash_buffer}",
                    )
                )
            for aid, val in asset_vals.items():
                w = float(val) / nav_f
                is_constrained = (not market.tradable.get(aid, True)) or (
                    aid in max_adv_cured_assets
                )
                if not is_constrained and w > policy.max_single_weight + _AUDIT_TOLERANCE:
                    found.append(
                        BreachRecord(
                            step,
                            account.id,
                            "POST_SINGLE_WEIGHT",
                            f"{aid} weight {w:.6f} > {policy.max_single_weight}",
                        )
                    )
            for ac, val in class_vals.items():
                w = float(val) / nav_f
                bounds = policy.asset_class_bounds.get(ac)
                if class_has_constrained_asset.get(ac, False) or any_halted or max_adv_cured_assets:
                    continue
                if bounds is None:
                    if w > _AUDIT_TOLERANCE:
                        found.append(
                            BreachRecord(
                                step,
                                account.id,
                                "POST_UNPERMITTED_CLASS",
                                f"{ac.value} weight {w:.6f}",
                            )
                        )
                elif w < bounds[0] - _AUDIT_TOLERANCE or w > bounds[1] + _AUDIT_TOLERANCE:
                    found.append(
                        BreachRecord(
                            step,
                            account.id,
                            "POST_CLASS_BOUNDS",
                            f"{ac.value} weight {w:.6f} outside {bounds}",
                        )
                    )

        if breach_log is not None and found:
            breach_log.extend(found)
        return tuple(found)
