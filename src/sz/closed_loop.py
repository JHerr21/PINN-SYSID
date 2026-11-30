"""T5.3-T5.5: closed-loop trial runner (plant + estimator + controller).

Trial protocol (plan, Methods 6). The plant is the Jansen-Rit model with the
TRUE parameters, simulated by Euler-Maruyama at 2048 Hz exactly as the
datasets are (p_k = p_bar + sigma * z_k * sqrt(2048), sz.integrate), from the
zero state. After a transient (transient_s, dropped), the trial records
off_s of uncontrolled seizure, then the controller is on for on_s:
3 s + 7 s = 10 s at the 256 Hz control rate (decision D6). Stimulation u is
held over each 1/256 s (8 plant steps) and added to p (decision D7).

Observation. y_obs = y1 - y2 of the plant state at each control instant
plus white noise. Its SD gives snr_db against the clean output's variance
over the uncontrolled part of the same trial (as the datasets do per record).
The uncontrolled part does not depend on the controller, so it is simulated
first and the noise SD fixed from it before the estimator runs.

Estimator (T5.3). A UKF with FIXED parameters (the controller's model, oracle
or identified) estimates the six states from y_obs. It does not see the
realized input: it predicts with p = p_bar and the applied u, RK4 with 8
sub-steps per 1/256 s. Its process noise is
    Q = q_state * diag(inc_sd^2) + (A * a * sigma)^2 / 256 on y4
where the second term is the variance the unseen input fluctuations add to
y4 over one control interval (the input enters dy4/dt as A * a * sigma * dW),
and inc_sd is each state's typical change over 1/256 s, from a reference
simulation of the model with p_bar plus input noise of the known sigma (a
fixed seed no dataset or trial uses). R = the observation-noise variance.
The prior is the reference simulation's state mean and SD. The filter uses
sz.ukf's sigma points and unscented transform, step by step.

Each control step k: observe y_obs[k], update the estimate to x_hat[k], set
u[k] = controller(k, x_hat[k]) (0 before onset), apply u[k] over the next
interval, predict.

Controllers: "none" (u = 0), "lqr" (sz.control.LQRController on the
estimate), "open_loop" (a fixed schedule u[k] given in advance; no
estimator is needed, so none is run).
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, Mapping, Optional

import numpy as np
import torch

from sz.identify import MEAN_INPUT_SCALE_SEED, reference_scales
from sz.integrate import DECIM, FS_OBS, FS_SIM, rk4
from sz.model import N_STATES, output, vector_field
from sz.ukf import MerweScaledSigmaPoints, unscented_transform

DTYPE = torch.float64


class FixedParamUKF:
    """Step-by-step UKF on the model with fixed parameters and input p_bar (see module docstring)."""

    def __init__(self, theta: Mapping[str, Any], p_bar: float, sigma: float, noise_sd: float,
                 cfg: Mapping[str, Any], n_ref: int):
        self.th = {k: float(v) for k, v in theta.items()}
        self.p_bar = float(p_bar)
        z = torch.randn(n_ref, dtype=DTYPE, generator=torch.Generator().manual_seed(MEAN_INPUT_SCALE_SEED)).numpy()
        sc = reference_scales(self.th, self.p_bar + float(sigma) * z * math.sqrt(FS_SIM))
        q = float(cfg["q_state"]) * sc["inc_sd"] ** 2
        q[4] += (self.th["A"] * self.th["a"] * float(sigma)) ** 2 / FS_OBS
        self.Q = torch.diag(torch.as_tensor(q, dtype=DTYPE))
        self.R = torch.tensor([[float(noise_sd) ** 2]], dtype=DTYPE)
        self.pts = MerweScaledSigmaPoints(N_STATES, float(cfg["alpha"]), float(cfg.get("beta", 2.0)),
                                          float(cfg.get("kappa", 0.0)))
        self.x = torch.as_tensor(sc["state_mean"], dtype=DTYPE)
        self.P = torch.diag(torch.as_tensor(sc["state_sd"], dtype=DTYPE) ** 2)
        self.scales = sc

    def predict(self, u: float) -> None:
        sig = self.pts.sigma_points(self.x, self.P)
        p_sub = torch.full((DECIM,), self.p_bar, dtype=DTYPE)
        u_sub = torch.full((DECIM,), float(u), dtype=DTYPE)
        sig_f = rk4(sig, self.th, p_sub, u=u_sub, dt=1.0 / FS_SIM)[-1]
        self.x, self.P = unscented_transform(sig_f, self.pts.Wm, self.pts.Wc, self.Q)

    def update(self, y: float) -> np.ndarray:
        sig = self.pts.sigma_points(self.x, self.P)
        sh = output(sig)[:, None]
        zp, S = unscented_transform(sh, self.pts.Wm, self.pts.Wc, self.R)
        Pxz = ((sig - self.x).T * self.pts.Wc) @ (sh - zp)
        K = torch.linalg.solve(S, Pxz.T).T
        self.x = self.x + K @ (torch.tensor([float(y)], dtype=DTYPE) - zp)
        self.P = self.P - K @ S @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return self.x.numpy().copy()


def _plant_step_block(x: torch.Tensor, th: Mapping[str, float], p_block: torch.Tensor, u: float) -> torch.Tensor:
    """8 Euler-Maruyama plant steps (one control interval) with u held."""
    dt = 1.0 / FS_SIM
    for j in range(p_block.shape[0]):
        x = x + dt * vector_field(x, th, p_block[j], u)
    return x


def run_trial(
    plant_theta: Mapping[str, Any],
    kind: str,
    cfg: Mapping[str, Any],
    input_seed: int,
    obs_seed: int,
    model_theta: Optional[Mapping[str, Any]] = None,
    controller: Optional[Callable[[np.ndarray], float]] = None,
    schedule: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """One closed-loop trial.

    Args:
        plant_theta: true parameters (the plant).
        kind: "none", "lqr" or "open_loop".
        cfg: trial settings: p_bar, sigma, transient_s, off_s, on_s, snr_db,
            estimator (alpha, beta, kappa, q_state).
        input_seed, obs_seed: seeds of the plant input noise and the
            observation noise.
        model_theta: the controller's model (needed for "lqr": the estimator
            runs on it).
        controller: callable x_hat -> u (for "lqr").
        schedule: u per control sample over the on period, shape
            (on_s * 256,) (for "open_loop").

    Returns dict (arrays at 256 Hz over off_s + on_s):
        y_clean, y_obs, u, x (true states), x_hat (estimates, or None),
        onset (index of the first controlled sample), noise_sd, runtime_s.
    """
    t0 = time.perf_counter()
    th = {k: float(v) for k, v in plant_theta.items()}
    p_bar, sigma = float(cfg["p_bar"]), float(cfg["sigma"])
    n_tr = int(round(float(cfg["transient_s"]) * FS_SIM))
    n_off = int(round(float(cfg["off_s"]) * FS_OBS))
    n_on = int(round(float(cfg["on_s"]) * FS_OBS))
    n_obs = n_off + n_on
    if kind not in ("none", "lqr", "open_loop"):
        raise ValueError(f"Unknown controller kind {kind!r}")
    if kind == "lqr" and (controller is None or model_theta is None):
        raise ValueError("kind 'lqr' needs controller and model_theta")
    if kind == "open_loop":
        schedule = np.asarray(schedule, dtype=np.float64)
        if schedule.shape != (n_on,):
            raise ValueError(f"schedule must have shape ({n_on},)")

    z = torch.randn(n_tr + DECIM * n_obs, dtype=DTYPE, generator=torch.Generator().manual_seed(int(input_seed)))
    p_all = p_bar + sigma * z * math.sqrt(FS_SIM)

    # transient from rest
    x = torch.zeros(N_STATES, dtype=DTYPE)
    dt = 1.0 / FS_SIM
    for j in range(n_tr):
        x = x + dt * vector_field(x, th, p_all[j], 0.0)
    p_rec = p_all[n_tr:].reshape(n_obs, DECIM)

    X = np.zeros((n_obs, N_STATES))
    U = np.zeros(n_obs)
    # uncontrolled part: independent of the controller, simulated first
    for k in range(n_off):
        X[k] = x.numpy()
        x = _plant_step_block(x, th, p_rec[k], 0.0)
    y_off = X[:n_off, 1] - X[:n_off, 2]
    noise_sd = math.sqrt(float(np.var(y_off)) / 10.0 ** (float(cfg["snr_db"]) / 10.0))
    noise = np.random.default_rng(int(obs_seed)).standard_normal(n_obs) * noise_sd

    est = None
    X_hat = None
    if kind == "lqr":
        est = FixedParamUKF(model_theta, p_bar, sigma, noise_sd, cfg["estimator"], n_ref=n_tr + DECIM * n_obs)
        X_hat = np.zeros((n_obs, N_STATES))
        for k in range(n_off):                     # estimator follows the uncontrolled part
            if k > 0:
                est.predict(0.0)
            X_hat[k] = est.update(X[k, 1] - X[k, 2] + noise[k])

    for k in range(n_off, n_obs):
        X[k] = x.numpy()
        y_k = X[k, 1] - X[k, 2] + noise[k]
        if kind == "lqr":
            est.predict(U[k - 1])
            X_hat[k] = est.update(y_k)
            U[k] = float(controller(X_hat[k]))
        elif kind == "open_loop":
            U[k] = float(schedule[k - n_off])
        x = _plant_step_block(x, th, p_rec[k], U[k])

    y_clean = X[:, 1] - X[:, 2]
    return {"y_clean": y_clean, "y_obs": y_clean + noise, "u": U, "x": X, "x_hat": X_hat,
            "onset": n_off, "noise_sd": noise_sd, "runtime_s": time.perf_counter() - t0}


def pulse_schedule(freq_hz: float, amplitude: float, n_on: int, pulse_samples: int = 1,
                   u_max: float = float("inf")) -> np.ndarray:
    """Periodic positive pulses for the open-loop baseline (T5.5).

    A pulse of `pulse_samples` control samples (1/256 s each) starts at every
    sample where floor(k * freq / 256) increases (k = 0 starts the first),
    with amplitude clipped to u_max. Shape (n_on,).
    """
    u = np.zeros(n_on)
    k = np.arange(n_on)
    starts = np.nonzero(np.diff(np.floor(k * float(freq_hz) / FS_OBS), prepend=-1.0) > 0)[0]
    for s in starts:
        u[s:s + pulse_samples] = min(float(amplitude), float(u_max))
    return u


def pulse_amplitude_for_energy(freq_hz: float, energy: float, n_on: int, pulse_samples: int = 1) -> float:
    """Amplitude giving the pulse train `energy` = sum u^2 / 256 over n_on samples (before clipping)."""
    n_high = float(np.count_nonzero(pulse_schedule(freq_hz, 1.0, n_on, pulse_samples)))
    return math.sqrt(float(energy) * FS_OBS / n_high)


def matched_pulse_schedule(freq_hz: float, energy: float, n_on: int, u_max: float):
    """Open-loop pulse train with the given energy, inside the actuator limit (T5.5).

    Uses the narrowest pulse width k (in 1/256 s samples) whose amplitude at
    the target energy fits under u_max. Widths are capped one sample below the
    smallest gap between pulse starts, so pulses never merge; if even that
    width needs more than u_max, the amplitude is clipped and the train
    carries less energy (energy_matched False).

    Returns (schedule (n_on,), amplitude, pulse_samples, energy_matched).
    """
    starts = np.nonzero(pulse_schedule(freq_hz, 1.0, n_on, 1))[0]
    gap = int(np.min(np.diff(starts))) if starts.size > 1 else n_on
    k_max = max(1, gap - 1)
    for k in range(1, k_max + 1):
        amp = pulse_amplitude_for_energy(freq_hz, energy, n_on, k)
        if amp <= u_max:
            return pulse_schedule(freq_hz, amp, n_on, k, u_max), amp, k, True
    return pulse_schedule(freq_hz, u_max, n_on, k_max, u_max), float(u_max), k_max, False
