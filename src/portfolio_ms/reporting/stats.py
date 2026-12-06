"""Bootstrap confidence intervals and paired significance tests across seeds."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    """Sample mean and 95% percentile bootstrap confidence interval."""

    mean: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True, slots=True)
class PairedSignificance:
    """Paired bootstrap difference test comparing active strategy vs a baseline."""

    baseline_name: str
    mean_diff: float
    ci_low: float
    ci_high: float
    p_value_one_sided: float
    is_significant: bool


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 12345,
) -> BootstrapCI:
    """Compute sample mean and 95% bootstrap CI using an explicit seeded Generator."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return BootstrapCI(mean=0.0, ci_low=0.0, ci_high=0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return BootstrapCI(
        mean=float(np.mean(arr)),
        ci_low=float(np.percentile(means, 2.5)),
        ci_high=float(np.percentile(means, 97.5)),
    )


def paired_bootstrap_test(
    active_values: Sequence[float],
    baseline_values: Sequence[float],
    *,
    baseline_name: str,
    n_resamples: int = 2000,
    seed: int = 12345,
) -> PairedSignificance:
    """Test H1: mean(active - baseline) > 0 via paired seed-level bootstrap."""
    a = np.asarray(active_values, dtype=np.float64)
    b = np.asarray(baseline_values, dtype=np.float64)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("active and baseline sequences must be non-empty and equal length")
    diffs = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    boot_means = np.mean(diffs[idx], axis=1)
    ci_lo = float(np.percentile(boot_means, 2.5))
    ci_hi = float(np.percentile(boot_means, 97.5))
    p_val = float(np.mean(boot_means <= 0.0))
    return PairedSignificance(
        baseline_name=baseline_name,
        mean_diff=float(np.mean(diffs)),
        ci_low=ci_lo,
        ci_high=ci_hi,
        p_value_one_sided=p_val,
        is_significant=(ci_lo > 0.0) or (p_val < 0.05),
    )
