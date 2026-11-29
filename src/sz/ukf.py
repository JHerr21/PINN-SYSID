"""T3.3: unscented Kalman filter, RTS smoother and the joint (state + parameter) UKF.

Everything runs in float64 on the CPU (decisions D1, D12).

Generic filter. UKF(fx, hx, Q, R, points) follows filterpy's
UnscentedKalmanFilter step for step, so the two can be checked against
each other (tests/test_ukf.py):
    predict  sigma points from (x, P); propagate them, sigmas_f = fx(sigmas, k);
             x-, P- = unscented transform of sigmas_f, plus Q; then redraw
             the sigma points from (x-, P-), so they carry Q (as filterpy does)
    update   sigmas_h = hx(redrawn points);
             S = UT covariance + R; Pxz = cross covariance; K = Pxz S^-1;
             x = x- + K (z - z-); P = P- - K S K^T
Sigma points are van der Merwe's scaled points (alpha, beta, kappa), with the
square root from the Cholesky factor of (n + lambda) P, as in filterpy.

The filter starts with an update at the first observation (the prior is
for that time), then predicts and updates at every later observation.

RTS smoother. The unscented RTS smoother (Sarkka, 2008) needs, for each
step k -> k + 1, the prediction (x-, P-) from the filtered state at k and
the cross covariance C = sum Wc (sigma - x_k)(sigmas_f - x-)^T. The forward
pass stores these, so the backward pass needs no extra model runs; this
gives the same result as filterpy's rts_smoother.

Joint UKF (plan, Methods 4). Augmented state z = [y0, ..., y5, log theta]
for the estimated parameters. Prediction from observation k to k + 1 runs
RK4 with 8 sub-steps of 1/2048 s, with the realized input p(t) held over
each sub-step (decision D2); log theta follows a random walk. Measurement
y = y1 - y2 with R = the known observation-noise variance. Process noise
    Q = diag(q_state * inc_sd^2, q_param * 1)
with inc_sd each state's typical change over 1/256 s, so q_state is
dimensionless. alpha, q_state and q_param are tuned once on held-out
seeds and frozen (experiments/06_ukf_tuning.py, configs/ukf.yaml).

Estimates (decision D11): the parameters are the final filtered mean of
log theta after the forward pass; the hidden states come from the RTS
smoother.

Several records (H1 training-data cells) are filtered one after another
(sz.identify): the final parameter mean and covariance of one record become
the parameter prior of the next (param_prior), and the states restart from
the reference prior at each record.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from sz.integrate import DECIM, FS_SIM, rk4
from sz.model import N_STATES, output

DTYPE = torch.float64


class MerweScaledSigmaPoints:
    """Van der Merwe's scaled sigma points, matching filterpy's MerweScaledSigmaPoints."""

    def __init__(self, n: int, alpha: float, beta: float = 2.0, kappa: float = 0.0):
        self.n, self.alpha, self.beta, self.kappa = int(n), float(alpha), float(beta), float(kappa)
        lam = self.alpha ** 2 * (self.n + self.kappa) - self.n
        self.lam = lam
        c = 0.5 / (self.n + lam)
        Wm = torch.full((2 * self.n + 1,), c, dtype=DTYPE)
        Wc = Wm.clone()
        Wm[0] = lam / (self.n + lam)
        Wc[0] = lam / (self.n + lam) + (1.0 - self.alpha ** 2 + self.beta)
        self.Wm, self.Wc = Wm, Wc

    def sigma_points(self, x: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        """Sigma points, shape (2n + 1, n): x, x + columns of L, x - columns of L,
        with L the lower Cholesky factor of (n + lambda) P."""
        L = torch.linalg.cholesky((self.n + self.lam) * P)
        U = L.T                                  # rows of U = filterpy's upper factor rows
        return torch.cat([x[None, :], x[None, :] + U, x[None, :] - U], dim=0)


def unscented_transform(
    sigmas: torch.Tensor, Wm: torch.Tensor, Wc: torch.Tensor, noise: Optional[torch.Tensor] = None
):
    """Weighted mean and covariance of sigma points (2n + 1, d)."""
    mean = Wm @ sigmas
    d = sigmas - mean
    cov = (d.T * Wc) @ d
    if noise is not None:
        cov = cov + noise
    return mean, cov


def _sym(P: torch.Tensor) -> torch.Tensor:
    return 0.5 * (P + P.T)


class UKF:
    """Unscented Kalman filter with stored quantities for the RTS smoother.

    fx(sigmas, k) propagates sigma points (2n + 1, n) from observation k to
    k + 1; hx(sigmas) maps them to measurements (2n + 1, m).
    """

    def __init__(
        self,
        fx: Callable[[torch.Tensor, int], torch.Tensor],
        hx: Callable[[torch.Tensor], torch.Tensor],
        Q: torch.Tensor,
        R: torch.Tensor,
        points: MerweScaledSigmaPoints,
    ):
        self.fx, self.hx = fx, hx
        self.Q = torch.as_tensor(Q, dtype=DTYPE)
        self.R = torch.as_tensor(R, dtype=DTYPE)
        self.points = points

    def _update(self, x_pred, P_pred, sigmas_f, z):
        Wm, Wc = self.points.Wm, self.points.Wc
        sigmas_h = self.hx(sigmas_f)
        zp, S = unscented_transform(sigmas_h, Wm, Wc, self.R)
        Pxz = ((sigmas_f - x_pred).T * Wc) @ (sigmas_h - zp)
        K = torch.linalg.solve(S, Pxz.T).T       # Pxz S^-1 (S symmetric)
        x = x_pred + K @ (z - zp)
        P = _sym(P_pred - K @ S @ K.T)
        return x, P

    def run(self, zs: torch.Tensor, x0: torch.Tensor, P0: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Filter the measurements zs, shape (N, m).

        Returns dict with
            x, P          filtered means (N, n) and covariances (N, n, n)
            x_pred, P_pred  predictions for steps 1..N-1 (index k holds the
                            prediction of step k; index 0 is the prior)
            C             cross covariances for steps 1..N-1 (index 0 unused)
        """
        zs = torch.as_tensor(zs, dtype=DTYPE)
        N = zs.shape[0]
        n = x0.shape[0]
        Wm, Wc = self.points.Wm, self.points.Wc
        xs = torch.empty(N, n, dtype=DTYPE); Ps = torch.empty(N, n, n, dtype=DTYPE)
        xp = torch.empty(N, n, dtype=DTYPE); Pp = torch.empty(N, n, n, dtype=DTYPE)
        Cs = torch.zeros(N, n, n, dtype=DTYPE)

        x = torch.as_tensor(x0, dtype=DTYPE)
        P = torch.as_tensor(P0, dtype=DTYPE)
        xp[0], Pp[0] = x, P
        x, P = self._update(x, P, self.points.sigma_points(x, P), zs[0])
        xs[0], Ps[0] = x, P
        for k in range(1, N):
            sig = self.points.sigma_points(x, P)
            sig_f = self.fx(sig, k - 1)
            x_pred, P_pred = unscented_transform(sig_f, Wm, Wc, self.Q)
            Cs[k] = ((sig - x).T * Wc) @ (sig_f - x_pred)
            xp[k], Pp[k] = x_pred, P_pred
            x, P = self._update(x_pred, P_pred, self.points.sigma_points(x_pred, P_pred), zs[k])
            xs[k], Ps[k] = x, P
        return {"x": xs, "P": Ps, "x_pred": xp, "P_pred": Pp, "C": Cs}


def rts_smoother(run: Mapping[str, torch.Tensor]):
    """Unscented RTS smoother from a stored forward pass (UKF.run output).

    Returns (x_smooth (N, n), P_smooth (N, n, n)).
    """
    xs, Ps = run["x"].clone(), run["P"].clone()
    N = xs.shape[0]
    for k in range(N - 2, -1, -1):
        G = torch.linalg.solve(run["P_pred"][k + 1], run["C"][k + 1].T).T   # C P-^-1
        xs[k] = xs[k] + G @ (xs[k + 1] - run["x_pred"][k + 1])
        Ps[k] = _sym(Ps[k] + G @ (Ps[k + 1] - run["P_pred"][k + 1]) @ G.T)
    return xs, Ps


# ---------------------------------------------------------------------------
# Joint UKF for the Jansen-Rit model
# ---------------------------------------------------------------------------

def joint_ukf(
    y: np.ndarray,
    p: np.ndarray,
    noise_sd: float,
    theta_fixed: Mapping[str, float],
    estimated: Sequence[str],
    init: Mapping[str, float],
    scales: Mapping[str, np.ndarray],
    cfg: Mapping[str, Any],
    param_prior: Optional[Tuple[np.ndarray, np.ndarray]] = None
) -> Dict[str, Any]:
    """Joint state and parameter estimation on one record.

    Args:
        y: noisy observations of one record, shape (n_obs,).
        p: realized input of that record at 2048 Hz, shape (n_sim,).
        noise_sd: observation-noise SD (R = noise_sd^2).
        theta_fixed: values of every parameter not estimated.
        estimated: names of the estimated parameters.
        init: initial value of each estimated parameter.
        scales: state_mean, state_sd and inc_sd (sz.identify.reference_scales).
        cfg: UKF settings (configs/ukf.yaml): alpha, beta, kappa, q_state,
            q_param, p0_log_sd.
        param_prior: optional (mean, cov) of log theta, shapes (n_est,) and
            (n_est, n_est), replacing the prior from init and p0_log_sd
            (used to carry the parameter estimate from one record to the next).

    Returns:
        dict with theta_hat, x_hat (n_obs, 6) smoothed states, x_filt
        (n_obs, 6) filtered states, theta_trace (n_obs, n_est) filtered
        parameter means, param_mean (n_est,) and param_cov (n_est, n_est),
        the final filtered mean and covariance of log theta, ok (False if
        the filter broke down), error, runtime_s.
    """
    t0 = time.perf_counter()
    y = torch.as_tensor(np.asarray(y, dtype=np.float64))
    p = torch.as_tensor(np.asarray(p, dtype=np.float64))
    n_obs = y.shape[0]
    if p.shape[0] < 1 + DECIM * (n_obs - 1):
        raise ValueError("p is too short for the observations")
    n_est = len(estimated)
    n = N_STATES + n_est
    fixed = {k: float(v) for k, v in theta_fixed.items() if k not in estimated}
    dt = 1.0 / FS_SIM

    def fx(sig: torch.Tensor, k: int) -> torch.Tensor:
        th = dict(fixed)
        for j, name in enumerate(estimated):
            th[name] = torch.exp(sig[:, N_STATES + j])
        p_sub = p[1 + DECIM * k: 1 + DECIM * (k + 1)]      # inputs from observation k to k + 1
        x_next = rk4(sig[:, :N_STATES], th, p_sub, dt=dt)[-1]
        return torch.cat([x_next, sig[:, N_STATES:]], dim=1)

    def hx(sig: torch.Tensor) -> torch.Tensor:
        return output(sig[:, :N_STATES])[:, None]

    inc = torch.as_tensor(scales["inc_sd"], dtype=DTYPE)
    Q = torch.diag(torch.cat([float(cfg["q_state"]) * inc ** 2,
                              torch.full((n_est,), float(cfg["q_param"]), dtype=DTYPE)]))
    R = torch.tensor([[float(noise_sd) ** 2]], dtype=DTYPE)
    pts = MerweScaledSigmaPoints(n, float(cfg["alpha"]), float(cfg.get("beta", 2.0)), float(cfg.get("kappa", 0.0)))
    x0 = torch.cat([torch.as_tensor(scales["state_mean"], dtype=DTYPE),
                    torch.log(torch.tensor([float(init[nm]) for nm in estimated], dtype=DTYPE))])
    P0 = torch.diag(torch.cat([torch.as_tensor(scales["state_sd"], dtype=DTYPE) ** 2,
                               torch.full((n_est,), float(cfg["p0_log_sd"]) ** 2, dtype=DTYPE)]))
    if param_prior is not None:
        m_pr = torch.as_tensor(np.asarray(param_prior[0], dtype=np.float64)).reshape(n_est)
        P_pr = torch.as_tensor(np.asarray(param_prior[1], dtype=np.float64)).reshape(n_est, n_est)
        x0[N_STATES:] = m_pr
        P0[N_STATES:, N_STATES:] = P_pr

    filt = UKF(fx, hx, Q, R, pts)
    try:
        run = filt.run(y[:, None], x0, P0)
        xs, _ = rts_smoother(run)
        ok = bool(torch.isfinite(run["x"]).all() and torch.isfinite(xs).all())
        err = None if ok else "non-finite estimate"
    except (RuntimeError, torch.linalg.LinAlgError) as e:   # e.g. covariance no longer positive definite
        ok, err = False, f"{type(e).__name__}: {e}"
    if not ok:
        nan = np.full((n_obs, N_STATES), np.nan)
        return {"theta_hat": {nm: float("nan") for nm in estimated}, "x_hat": nan, "x_filt": nan,
                "theta_trace": np.full((n_obs, n_est), np.nan), "ok": False, "error": err,
                "param_mean": np.full(n_est, np.nan), "param_cov": np.full((n_est, n_est), np.nan),
                "runtime_s": time.perf_counter() - t0}

    log_th = run["x"][-1, N_STATES:]
    return {
        "theta_hat": {nm: float(torch.exp(log_th[j])) for j, nm in enumerate(estimated)},
        "x_hat": xs[:, :N_STATES].numpy(),
        "x_filt": run["x"][:, :N_STATES].numpy(),
        "theta_trace": torch.exp(run["x"][:, N_STATES:]).numpy(),
        "param_mean": log_th.numpy().copy(),
        "param_cov": run["P"][-1, N_STATES:, N_STATES:].numpy().copy(),
        "ok": True, "error": None,
        "runtime_s": time.perf_counter() - t0,
    }
