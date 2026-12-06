"""Exact numeric representations for cash, share quantities, and optimizer weights.

Cash and share quantities use :class:`decimal.Decimal` (quantized to cents for cash and
6 decimal places for fractional shares) so 504-day double-entry ledger conservation
invariants hold with zero binary floating-point rounding drift. Covariance matrices and
optimizer target weights use IEEE-754 ``float64`` with an explicit ``1e-6`` tolerance.
"""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation

MONEY_QUANT = Decimal("0.01")
QTY_QUANT = Decimal("0.000001")
WEIGHT_TOLERANCE: float = 1e-6


def _parse_finite_decimal(value: Decimal | int | float | str, field_name: str) -> Decimal:
    """Convert a scalar input to a finite Decimal or raise ValueError."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be a bool")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field_name} is not a valid decimal: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return dec


def to_money(value: Decimal | int | float | str, field_name: str = "amount") -> Decimal:
    """Quantize a monetary value to exact cents (2 decimal places, round-half-even)."""
    dec = _parse_finite_decimal(value, field_name)
    return dec.quantize(MONEY_QUANT, rounding=ROUND_HALF_EVEN)


def to_qty(value: Decimal | int | float | str, field_name: str = "qty") -> Decimal:
    """Quantize a share quantity to 6 decimal places (round-half-even)."""
    dec = _parse_finite_decimal(value, field_name)
    return dec.quantize(QTY_QUANT, rounding=ROUND_HALF_EVEN)
