"""Evaluation metrics (plan, Evaluation: metric definitions).

Identification (H1):
    relative parameter error   |theta_hat - theta| / theta per parameter, and their mean
    hidden-state error         RMSE of each state, normalized by that state's SD
    converged                  mean relative error < 10%

Control (H2), all on the plant's clean EEG y = y1 - y2 at 256 Hz (the noisy
EEG only feeds the estimator; at 10 dB its noise alone would raise line-length
above any healthy threshold):
    window series              a measure in every 1 s window (stride one sample): line-length
                               LL = sum of |y[n] - y[n-1]|, or seizure-band power (Welch, 2-7 Hz, T1.4)
    suppression threshold      healthy-regime mean + 3 SD of that measure, over non-overlapping
                               1 s windows of healthy trials
    success                    the measure below threshold in every 1 s window inside the final 2 s
    time to suppression        from controller onset until the measure first stays below
                               threshold for 1 s; censored at the end of the trial (7 s)
    suppression depth          % drop in seizure-band power over the final 2 s vs. the
                               no-stimulation trial
    stimulation energy         E = sum of u^2 / fs over the control period

Deviation from the plan (Gate 3, T5.4): the plan defines success and time to
suppression with line-length. With the in-loop estimator, the oracle removes
the seizure rhythm (2-7 Hz power below the healthy level) but leaves fast,
low-amplitude activity from estimation noise in the stimulation, which keeps
LL above the healthy threshold. Success and time to suppression therefore
use seizure-band power ("band" measure); the LL versions are still computed
and reported.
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


# ---------------------------------------------------------------------------
# Control metrics (H2)
# ---------------------------------------------------------------------------

def line_length(y: np.ndarray, fs: float = 256.0, window_s: float = 1.0) -> np.ndarray:
    """Trailing-window line-length.

    LL[i] is the sum of |y[n] - y[n-1]| over the window of w = window_s * fs
    differences ending at sample n = w + i, so LL[i] covers samples
    i ... i + w. Shape (len(y) - w,).
    """
    y = np.asarray(y, dtype=np.float64)
    w = int(round(window_s * fs))
    d = np.abs(np.diff(y))
    c = np.concatenate([[0.0], np.cumsum(d)])
    return c[w:] - c[:-w]


def band_power_series(y: np.ndarray, fs: float = 256.0, band: Sequence[float] = (2.0, 7.0),
                      window_s: float = 1.0) -> np.ndarray:
    """Seizure-band power of every window of w = window_s * fs samples.

    BP[i] is band_power(y[i : i + w]) (one Welch segment per window), so
    BP[i], like LL[i], belongs to the window starting at sample i.
    Shape (len(y) - w,).
    """
    y = np.asarray(y, dtype=np.float64)
    w = int(round(window_s * fs))
    return np.array([band_power(y[i:i + w], fs, band, nperseg=w) for i in range(len(y) - w)])


def window_series(y: np.ndarray, measure: str, fs: float = 256.0, window_s: float = 1.0,
                  band: Sequence[float] = (2.0, 7.0)) -> np.ndarray:
    """The per-window measure: "ll" (line-length) or "band" (seizure-band power)."""
    if measure == "ll":
        return line_length(y, fs, window_s)
    if measure == "band":
        return band_power_series(y, fs, band, window_s)
    raise ValueError(f"Unknown measure {measure!r}; expected 'll' or 'band'")


def healthy_threshold(healthy_y: Sequence[np.ndarray], measure: str, fs: float = 256.0,
                      window_s: float = 1.0, n_sd: float = 3.0,
                      band: Sequence[float] = (2.0, 7.0)) -> float:
    """Healthy mean + n_sd SD of the measure over non-overlapping windows of healthy traces."""
    w = int(round(window_s * fs))
    vals = []
    for y in healthy_y:
        ser = window_series(y, measure, fs, window_s, band)
        vals.extend(ser[0::w].tolist())
    vals = np.asarray(vals)
    return float(vals.mean() + n_sd * vals.std())


def ll_threshold(healthy_y: Sequence[np.ndarray], fs: float = 256.0, window_s: float = 1.0,
                 n_sd: float = 3.0) -> float:
    """Healthy LL mean + n_sd SD, over non-overlapping windows of the healthy traces."""
    return healthy_threshold(healthy_y, "ll", fs, window_s, n_sd)


def success_from_series(series: np.ndarray, n: int, threshold: float, fs: float = 256.0,
                        final_s: float = 2.0) -> bool:
    """True if every window inside the final final_s of an n-sample trace is below threshold."""
    start = n - int(round(final_s * fs))
    tail = np.asarray(series)[start:]
    return bool(tail.size > 0 and np.all(tail < threshold))


def time_from_series(series: np.ndarray, n: int, onset: int, threshold: float, fs: float = 256.0,
                     window_s: float = 1.0, hold_s: float = 1.0):
    """Seconds from onset until the measure first stays below threshold for hold_s.

    Only windows starting at or after onset count. The time is that of the
    end of the first below-threshold window after which the measure stays
    below for a further hold_s. Returns (time_s, censored); censored trials
    get the time from onset to the end of the trace.
    """
    w, h = int(round(window_s * fs)), int(round(hold_s * fs))
    below = np.asarray(series) < threshold
    for i in range(onset, len(below) - h):
        if below[i] and np.all(below[i:i + h + 1]):
            return float((i + w - onset) / fs), False
    return float((n - 1 - onset) / fs), True


def suppression_success(y: np.ndarray, threshold: float, fs: float = 256.0,
                        window_s: float = 1.0, final_s: float = 2.0, measure: str = "ll",
                        band: Sequence[float] = (2.0, 7.0)) -> bool:
    """True if the measure is below threshold in every window inside the final final_s of y."""
    return success_from_series(window_series(y, measure, fs, window_s, band), len(y), threshold, fs, final_s)


def time_to_suppression(y: np.ndarray, onset: int, threshold: float, fs: float = 256.0,
                        window_s: float = 1.0, hold_s: float = 1.0, measure: str = "ll",
                        band: Sequence[float] = (2.0, 7.0)):
    """Seconds from `onset` (sample index) until the measure first stays below threshold
    for hold_s; see time_from_series. Returns (time_s, censored)."""
    return time_from_series(window_series(y, measure, fs, window_s, band), len(y), onset, threshold,
                            fs, window_s, hold_s)


def band_power(y: np.ndarray, fs: float = 256.0, band: Sequence[float] = (2.0, 7.0),
               nperseg: int = 256) -> float:
    """Welch power of y (mean removed) in [band[0], band[1]] Hz."""
    from scipy.signal import welch
    f, P = welch(np.asarray(y, dtype=np.float64), fs=fs, nperseg=min(nperseg, len(y)), detrend="constant")
    m = (f >= band[0]) & (f <= band[1])
    return float(np.trapezoid(P[m], f[m]))


def suppression_depth(power_controlled: float, power_none: float) -> float:
    """% drop in seizure-band power vs. the no-stimulation trial."""
    return float(100.0 * (1.0 - power_controlled / power_none))


def stimulation_energy(u: np.ndarray, fs: float = 256.0) -> float:
    """E = sum of u^2 / fs (u in Hz, so E in Hz^2 s)."""
    u = np.asarray(u, dtype=np.float64)
    return float(np.sum(u ** 2) / fs)
