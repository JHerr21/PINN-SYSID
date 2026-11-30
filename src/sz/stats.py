"""Statistics (plan, Evaluation: statistics).

    Intervals    bootstrap 95% CIs (2000 resamples, percentile method) on means;
                 Wilson score intervals on success and convergence rates
    PINN vs UKF  Wilcoxon signed-rank test on paired errors (two-sided), Holm
                 correction across the tests of one family; the median paired
                 difference is the effect size
    Null results a test that is not significant after correction is reported
                 as "no difference", not dropped
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np
from scipy import stats as _st


def bootstrap_mean_ci(x: Sequence[float], n_boot: int = 2000, level: float = 0.95,
                      rng: Optional[np.random.Generator] = None) -> Dict[str, float]:
    """Mean of x with a percentile bootstrap CI.

    Returns dict(mean, lo, hi, n). NaNs are dropped; an empty input gives NaNs.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = rng if rng is not None else np.random.default_rng(0)
    idx = rng.integers(0, x.size, size=(int(n_boot), x.size))
    means = x[idx].mean(axis=1)
    a = (1.0 - level) / 2.0
    return {"mean": float(x.mean()), "lo": float(np.quantile(means, a)),
            "hi": float(np.quantile(means, 1.0 - a)), "n": int(x.size)}


def wilson_interval(k: int, n: int, level: float = 0.95) -> Dict[str, float]:
    """Rate k / n with its Wilson score interval. Returns dict(rate, lo, hi, k, n)."""
    if n <= 0:
        return {"rate": float("nan"), "lo": float("nan"), "hi": float("nan"), "k": int(k), "n": int(n)}
    z = float(_st.norm.ppf(1.0 - (1.0 - level) / 2.0))
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"rate": float(p), "lo": float(max(0.0, centre - half)), "hi": float(min(1.0, centre + half)),
            "k": int(k), "n": int(n)}


def wilcoxon_paired(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Two-sided Wilcoxon signed-rank test on paired values a - b.

    Returns dict(n, n_nonzero, statistic, p, median_diff) with median_diff
    the median of a - b (the effect size). Pairs with a NaN are dropped; if
    every difference is zero the test is undefined and p = 1.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("a and b must be paired (same shape)")
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    nz = int(np.count_nonzero(d))
    med = float(np.median(d)) if d.size else float("nan")
    if nz == 0:
        return {"n": int(d.size), "n_nonzero": 0, "statistic": float("nan"), "p": 1.0, "median_diff": med}
    res = _st.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    return {"n": int(d.size), "n_nonzero": nz, "statistic": float(res.statistic),
            "p": float(res.pvalue), "median_diff": med}


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
