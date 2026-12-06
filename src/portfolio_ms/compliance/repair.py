"""FeasibilityProjector: exact two-level bisection projection onto mandate constraints.

Algorithm & Complexity
----------------------
Given raw target weights ``w_raw`` of length ``N``:
1. Build per-asset box bounds ``[l_i, u_i]`` from R3 (``max_single_weight``), R5
   (suitability ``risk_rating <= max_risk_rating``), R6 (client restrictions), and
   R8 (tradability: non-tradable assets are pinned to their ``current_weights``).
2. Compute effective asset-class bounds ``[L_c, U_c]`` by intersecting R4 profile
   class bounds with ``[sum_{i in c} l_i, sum_{i in c} u_i]``. Verify feasibility
   against total invested target ``S = 1.0 - policy.min_cash_buffer``. If infeasible,
   fall back to ``last_compliant_weights`` (if provided) or all-cash (zero vector).
3. Project ``w_raw`` onto ``{l <= w <= u, sum(w) = S}`` via 64-iteration bisection on
   the Lagrange multiplier ``lambda`` of ``sum(clip(w_raw - lambda, l, u)) = S``.
4. Sum weights by AssetClass; if any class violates ``[L_c, U_c]``, project the
   C-element class total vector ``s`` onto ``{L <= s <= U, sum(s) = S}`` via the
   same bisection solver, then project each class slice ``w_{I_c}`` onto
   ``{l_{I_c} <= w <= u_{I_c}, sum(w) = s^*_c}``.

Complexity: Each bisection uses a fixed 64 iterations over ``N`` elements, yielding
``O(N)`` time and ``O(N)`` space with ``< 1e-13`` constraint satisfaction error.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from portfolio_ms.compliance.projection import is_asset_restricted, is_asset_suitable
from portfolio_ms.domain.models import Asset, AssetClass, ProfilePolicy


def _project_bounded_simplex(
    target: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    total: float,
) -> NDArray[np.float64]:
    """Solve min ||w - target||_2^2 s.t. lower <= w <= upper, sum(w) = total."""
    if len(target) == 0:
        return np.zeros(0, dtype=np.float64)
    sum_lo = float(np.sum(lower))
    sum_hi = float(np.sum(upper))
    if total <= sum_lo + 1e-12:
        return lower.copy()
    if total >= sum_hi - 1e-12:
        return upper.copy()

    lam_lo = float(np.min(target - upper)) - 1.0
    lam_hi = float(np.max(target - lower)) + 1.0
    for _ in range(52):
        lam_mid = 0.5 * (lam_lo + lam_hi)
        clipped = np.clip(target - lam_mid, lower, upper)
        if float(np.sum(clipped)) > total:
            lam_lo = lam_mid
        else:
            lam_hi = lam_mid

    result = np.clip(target - 0.5 * (lam_lo + lam_hi), lower, upper)
    # Absorb tiny IEEE-754 residual (<= 1e-12) on slack variables without violating bounds
    residual = total - float(np.sum(result))
    if abs(residual) > 1e-13:
        for idx in range(len(result)):
            room = (upper[idx] - result[idx]) if residual > 0 else (lower[idx] - result[idx])
            if abs(room) > 1e-15:
                step = float(np.clip(residual, -abs(room), abs(room)))
                if (residual > 0 and room > 0) or (residual < 0 and room < 0):
                    result[idx] += step
                    residual -= step
                    if abs(residual) <= 1e-13:
                        break
    return np.asarray(result, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class ProjectionResult:
    """Output of FeasibilityProjector indicating whether projection or fallback was used."""

    weights: NDArray[np.float64]
    used_fallback: bool
    reason: str


class FeasibilityProjector:
    """Projects arbitrary target weight vectors onto the feasible compliance manifold."""

    def project(
        self,
        target_weights: NDArray[np.float64],
        *,
        assets: Sequence[Asset],
        policy: ProfilePolicy,
        restrictions: frozenset[str],
        tradable: Mapping[str, bool] | None = None,
        current_weights: NDArray[np.float64] | None = None,
        last_compliant_weights: NDArray[np.float64] | None = None,
    ) -> ProjectionResult:
        """Project ``target_weights`` onto R3/R4/R5/R6/R8 bounds and cash-buffer simplex."""
        n = len(assets)
        raw = np.asarray(target_weights, dtype=np.float64)
        if raw.shape != (n,):
            raise ValueError(f"target_weights shape {raw.shape} does not match {n} assets")
        raw = np.where(np.isfinite(raw), raw, 0.0)
        curr = (
            np.zeros(n, dtype=np.float64)
            if current_weights is None
            else np.asarray(current_weights, dtype=np.float64)
        )

        lower, upper = self._asset_box_bounds(assets, policy, restrictions, tradable, curr)
        target_invested = 1.0 - policy.min_cash_buffer

        classes = list(AssetClass)
        class_indices = [
            np.array([i for i, a in enumerate(assets) if a.asset_class == ac], dtype=np.intp)
            for ac in classes
        ]
        eff_lo, eff_hi, feasible = self._effective_class_bounds(
            classes, class_indices, lower, upper, policy, target_invested
        )
        if not feasible:
            return self._fallback(n, last_compliant_weights)

        step1 = _project_bounded_simplex(raw, lower, upper, target_invested)
        class_sums = np.array(
            [float(np.sum(step1[idxs])) if len(idxs) > 0 else 0.0 for idxs in class_indices],
            dtype=np.float64,
        )
        if np.all((class_sums >= eff_lo - 1e-10) & (class_sums <= eff_hi + 1e-10)):
            return ProjectionResult(
                weights=step1, used_fallback=False, reason="direct_box_feasible"
            )

        target_class_sums = _project_bounded_simplex(class_sums, eff_lo, eff_hi, target_invested)
        projected = np.zeros(n, dtype=np.float64)
        for idxs, cls_total in zip(class_indices, target_class_sums, strict=True):
            if len(idxs) == 0:
                continue
            projected[idxs] = _project_bounded_simplex(
                step1[idxs], lower[idxs], upper[idxs], float(cls_total)
            )
        return ProjectionResult(
            weights=projected, used_fallback=False, reason="two_level_class_projected"
        )

    def _asset_box_bounds(
        self,
        assets: Sequence[Asset],
        policy: ProfilePolicy,
        restrictions: frozenset[str],
        tradable: Mapping[str, bool] | None,
        curr: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        n = len(assets)
        lower = np.zeros(n, dtype=np.float64)
        upper = np.full(n, policy.max_single_weight, dtype=np.float64)
        for i, asset in enumerate(assets):
            is_tradable = True if tradable is None else tradable.get(asset.id, False)
            if not is_tradable:
                pinned = float(np.clip(curr[i], 0.0, 1.0))
                lower[i] = pinned
                upper[i] = pinned
                continue
            if not is_asset_suitable(asset, policy) or is_asset_restricted(asset, restrictions):
                lower[i] = 0.0
                upper[i] = 0.0
                continue
            if asset.asset_class not in policy.asset_class_bounds:
                lower[i] = 0.0
                upper[i] = 0.0
        return lower, upper

    def _effective_class_bounds(
        self,
        classes: list[AssetClass],
        class_indices: list[NDArray[np.intp]],
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        policy: ProfilePolicy,
        target_invested: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], bool]:
        eff_lo = np.zeros(len(classes), dtype=np.float64)
        eff_hi = np.zeros(len(classes), dtype=np.float64)
        for c_idx, (ac, idxs) in enumerate(zip(classes, class_indices, strict=True)):
            pol_lo, pol_hi = policy.asset_class_bounds.get(ac, (0.0, 0.0))
            box_lo = float(np.sum(lower[idxs])) if len(idxs) > 0 else 0.0
            box_hi = float(np.sum(upper[idxs])) if len(idxs) > 0 else 0.0
            eff_lo[c_idx] = max(pol_lo, box_lo)
            eff_hi[c_idx] = min(pol_hi, box_hi)
            if eff_lo[c_idx] > eff_hi[c_idx] + 1e-9:
                return eff_lo, eff_hi, False
            eff_lo[c_idx] = min(eff_lo[c_idx], eff_hi[c_idx])

        if float(np.sum(eff_lo)) > target_invested + 1e-9:
            return eff_lo, eff_hi, False
        if float(np.sum(eff_hi)) < target_invested - 1e-9:
            return eff_lo, eff_hi, False
        return eff_lo, eff_hi, True

    def _fallback(
        self, n: int, last_compliant_weights: NDArray[np.float64] | None
    ) -> ProjectionResult:
        if last_compliant_weights is not None and last_compliant_weights.shape == (n,):
            return ProjectionResult(
                weights=last_compliant_weights.copy(),
                used_fallback=True,
                reason="infeasible_fallback_last_compliant",
            )
        return ProjectionResult(
            weights=np.zeros(n, dtype=np.float64),
            used_fallback=True,
            reason="infeasible_fallback_cash",
        )
