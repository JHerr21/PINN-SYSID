"""Evaluation metrics (plan, Evaluation: metric definitions).

Identification (H1):
    relative parameter error   |theta_hat - theta| / theta per parameter, and their mean
    hidden-state error         RMSE of each state, normalized by that state's SD
    converged                  mean relative error < 10%
"""

from __future__ import annotations

from typing import Dict, Mapping, Sequence

import numpy as np

CONVERGED_TOL = 0.10


def relative_errors(
    theta_hat: Mapping[str, float], theta_true: Mapping[str, float], names: Sequence[str]
) -> Dict[str, float]:
    """|theta_hat - theta| / theta for each name, plus their mean under "mean"."""
    out = {n: abs(float(theta_hat[n]) - float(theta_true[n])) / abs(float(theta_true[n])) for n in names}
    out["mean"] = float(np.mean([out[n] for n in names]))
    return out


def converged(rel: Mapping[str, float], tol: float = CONVERGED_TOL) -> bool:
    """True if the mean relative parameter error is below tol (NaN counts as not converged)."""
    m = float(rel["mean"])
    return bool(np.isfinite(m) and m < tol)


def state_nrmse(x_hat: np.ndarray, x_true: np.ndarray) -> np.ndarray:
    """Per-state RMSE normalized by the true state's SD.

    x_hat and x_true have shape (..., n_obs, 6) (e.g. (R, n_obs, 6)); all
    leading axes and time are pooled. Returns shape (6,).
    """
    x_hat = np.asarray(x_hat, dtype=np.float64).reshape(-1, np.shape(x_true)[-1])
    x_true = np.asarray(x_true, dtype=np.float64).reshape(-1, np.shape(x_true)[-1])
    rmse = np.sqrt(np.mean((x_hat - x_true) ** 2, axis=0))
    return rmse / x_true.std(axis=0)
