"""T3.1-T3.2: windowed physics-informed neural network (PINN) for parameter identification.

Inverse formulation (plan, Methods 3). Each record is split into 0.5 s
windows (decision D4). Each window has its own small network mapping time
to the six Jansen-Rit states; all windows share one vector of estimated
parameters, and torch.func.vmap evaluates every window's network together.

Window layout. Observation m of a record is at t_m = m / 256 s. With L =
window_s * 256 intervals per window, window w of a record covers
observations L*w ... L*w + L (L + 1 points). The last window of a record
may be shorter; its unused points are masked. Consecutive windows share
their boundary observation: it counts once in the data loss (it belongs to
the earlier window) and the continuity loss ties the two networks there.

Network (decision D8). Local time tau = a * (t - t_start), i.e. time
nondimensionalized by 1/a. Random Fourier features [sin(2 pi f tau / a),
cos(2 pi f tau / a)] with fixed frequencies f ~ N(0, ff_sigma_hz^2) Hz, shared
by all windows, then n_layers hidden layers of `hidden` tanh units and a
linear layer to 6 outputs. Outputs are scaled to each state's typical
range: x = mean + sd * out.

Parameters (decision D10). theta = lo + (hi - lo) * sigmoid(phi), so the
estimates stay inside their bounds.

Losses.
    data        mean over observations of (y1 - y2 - y_obs)^2 / var(y_obs)
                (with center_data, each window's mean is removed from both
                first: for data without a DC level, such as scalp EEG, T7)
    physics     integral form of the ODE over each 1/256 s interval:
                    r_m = x(t_{m+1}) - x(t_m) - int f(x, theta, p) dt
                The input enters only dy4/dt, linearly, as A * a * p(t), and
                p(t) is piecewise constant at 2048 Hz, so its integral
                P_m = sum of the 8 realized p values * (1/2048 s) is exact.
                The rest of f is integrated with the trapezoid rule on the
                network states at t_m and t_{m+1}. Each component of r is
                divided by that state's typical change over one interval,
                and the loss is the mean square over states and intervals.
                (A pointwise collocation residual with the realized white-
                noise p biased A by -18% even on the true states; the
                integral form recovered it within 0.1%.)
    continuity  mean square of (x_w(end) - x_{w+1}(start)) / sd over
                consecutive windows of the same record

Training (decision D9). Adam with a warm-up on the data loss alone, then
the physics weight ramps up linearly to its final value; L-BFGS
(strong-Wolfe line search) polishes at the end with the final weights. If
L-BFGS produces a non-finite loss, the Adam result is kept and this is
recorded.

Hidden-state estimates come straight from the network outputs at the
observation times.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, stack_module_state, vmap

from sz.integrate import DECIM, FS_OBS, FS_SIM
from sz.model import N_STATES, vector_field

Y4 = 4  # index of the state whose derivative the input p enters


# ---------------------------------------------------------------------------
# Data layout
# ---------------------------------------------------------------------------

def integrated_input(p: np.ndarray, n_obs: int) -> np.ndarray:
    """Integral of the realized input over each 1/256 s interval.

    Args:
        p: realized input of one record at 2048 Hz, shape (n_sim,), with
           p[j] held over 2048 Hz step n_drop + j (see sz.data).
        n_obs: number of observations in the record.

    Returns:
        P, shape (n_obs - 1,): P[m] = (1/2048) * sum(p[1 + 8m : 9 + 8m]),
        the integral of p from observation m to observation m + 1.
    """
    p = np.asarray(p, dtype=np.float64)
    need = 1 + DECIM * (n_obs - 1)
    if p.shape[0] < need:
        raise ValueError(f"p has {p.shape[0]} samples; {need} needed for {n_obs} observations")
    return p[1:need].reshape(n_obs - 1, DECIM).sum(axis=1) / FS_SIM


def make_windows(y: np.ndarray, p: np.ndarray, window_s: float) -> Dict[str, Any]:
    """Split records into windows.

    Args:
        y: observations, shape (R, n_obs).
        p: realized input at 2048 Hz, shape (R, n_sim).
        window_s: window length in s (a whole number of 1/256 s intervals).

    Returns:
        dict with (W = total number of windows, L = intervals per window)
            y            (W, L + 1)  observations, 0 where padded
            P            (W, L)      integrated input per interval, 0 where padded
            data_mask    (W, L + 1)  bool, observations counted in the data loss
                                     (each observation exactly once)
            int_mask     (W, L)      bool, valid intervals
            record       (W,)        record index of each window
            start        (W,)        observation index of each window's first point
            n_points     (W,)        valid points per window
            cont         (K, 2)      pairs (w, w + 1) of consecutive windows in a record
            L, n_obs, n_records
    """
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    if y.ndim != 2 or p.ndim != 2 or y.shape[0] != p.shape[0]:
        raise ValueError("y must be (R, n_obs) and p (R, n_sim) with the same R")
    L = int(round(window_s * FS_OBS))
    if L < 1 or abs(L - window_s * FS_OBS) > 1e-9:
        raise ValueError("window_s must be a positive multiple of 1/256 s")
    R, n_obs = y.shape
    if n_obs < 2:
        raise ValueError("A record needs at least 2 observations")
    n_win = math.ceil((n_obs - 1) / L)

    ys, Ps, dm, im, rec, start, npts, cont = [], [], [], [], [], [], [], []
    for r in range(R):
        P_r = integrated_input(p[r], n_obs)
        for w in range(n_win):
            s = L * w
            e = min(s + L, n_obs - 1)          # last observation index in the window
            n = e - s + 1
            yw = np.zeros(L + 1)
            yw[:n] = y[r, s:e + 1]
            Pw = np.zeros(L)
            Pw[:n - 1] = P_r[s:e]
            d = np.zeros(L + 1, dtype=bool)
            d[:n] = True
            if w > 0:
                d[0] = False                   # owned by the previous window
            i = np.zeros(L, dtype=bool)
            i[:n - 1] = True
            idx = len(ys)
            if w > 0:
                cont.append((idx - 1, idx))
            ys.append(yw); Ps.append(Pw); dm.append(d); im.append(i)
            rec.append(r); start.append(s); npts.append(n)

    return {
        "y": np.stack(ys), "P": np.stack(Ps),
        "data_mask": np.stack(dm), "int_mask": np.stack(im),
        "record": np.asarray(rec), "start": np.asarray(start),
        "n_points": np.asarray(npts),
        "cont": np.asarray(cont, dtype=np.int64).reshape(-1, 2),
        "L": L, "n_obs": n_obs, "n_records": R,
    }


def stitch_states(X: np.ndarray, win: Mapping[str, Any]) -> np.ndarray:
    """Assemble per-window states (W, L + 1, 6) into records (R, n_obs, 6).

    Each observation is taken from the window that owns it in the data loss.
    """
    out = np.full((win["n_records"], win["n_obs"], N_STATES), np.nan)
    for w in range(X.shape[0]):
        r, s = int(win["record"][w]), int(win["start"][w])
        own = np.nonzero(win["data_mask"][w])[0]
        out[r, s + own] = X[w, own]
    return out


# ---------------------------------------------------------------------------
# Model pieces
# ---------------------------------------------------------------------------

def _logit(u: float) -> float:
    return math.log(u / (1.0 - u))


class BoundedParams(nn.Module):
    """Estimated parameters theta = lo + (hi - lo) * sigmoid(phi)."""

    def __init__(
        self,
        names: Sequence[str],
        bounds: Mapping[str, Sequence[float]],
        init: Mapping[str, float],
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.names = list(names)
        lo, hi, phi = [], [], []
        for n in self.names:
            l, h = (float(v) for v in bounds[n])
            v = float(init[n])
            if not l < v < h:
                raise ValueError(f"Initial {n} = {v} is not inside its bounds ({l}, {h})")
            lo.append(l); hi.append(h); phi.append(_logit((v - l) / (h - l)))
        self.register_buffer("lo", torch.tensor(lo, dtype=dtype))
        self.register_buffer("hi", torch.tensor(hi, dtype=dtype))
        self.phi = nn.Parameter(torch.tensor(phi, dtype=dtype))

    def values(self) -> torch.Tensor:
        return self.lo + (self.hi - self.lo) * torch.sigmoid(self.phi)

    def forward(self) -> Dict[str, torch.Tensor]:
        v = self.values()
        return {n: v[i] for i, n in enumerate(self.names)}


def _mlp(n_in: int, hidden: int, n_layers: int, n_out: int) -> nn.Sequential:
    layers: List[nn.Module] = []
    d = n_in
    for _ in range(n_layers):
        layers += [nn.Linear(d, hidden), nn.Tanh()]
        d = hidden
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


class WindowedNetworks(nn.Module):
    """One Fourier-feature MLP per window, evaluated together with vmap.

    forward() returns the states at every window's L + 1 local grid points,
    shape (W, L + 1, 6).
    """

    def __init__(
        self,
        n_windows: int,
        L: int,
        a: float,
        state_mean: Sequence[float],
        state_sd: Sequence[float],
        n_features: int = 64,
        ff_sigma_hz: float = 20.0,
        hidden: int = 64,
        n_layers: int = 3,
        generator: Optional[torch.Generator] = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        tau = float(a) * torch.arange(L + 1, dtype=torch.float64) / FS_OBS
        freq = torch.randn(n_features, generator=generator, dtype=torch.float64) * ff_sigma_hz / float(a)
        arg = 2.0 * math.pi * tau[:, None] * freq[None, :]
        self.register_buffer("features", torch.cat([torch.sin(arg), torch.cos(arg)], dim=-1).to(dtype))
        self.register_buffer("mean", torch.as_tensor(state_mean, dtype=dtype))
        self.register_buffer("sd", torch.as_tensor(state_sd, dtype=dtype))

        nets = []
        for _ in range(n_windows):
            net = _mlp(2 * n_features, hidden, n_layers, N_STATES)
            if generator is not None:
                with torch.no_grad():
                    for prm in net.parameters():
                        if prm.ndim == 2:
                            bound = 1.0 / math.sqrt(prm.shape[1])
                            prm.copy_(torch.rand(prm.shape, generator=generator, dtype=torch.float64)
                                      .mul(2 * bound).sub(bound))
                        else:
                            prm.zero_()
            nets.append(net.to(dtype))
        stacked, _ = stack_module_state(nets)
        self._keys = list(stacked.keys())
        self.weights = nn.ParameterList([nn.Parameter(stacked[k].detach().clone()) for k in self._keys])
        base = copy.deepcopy(nets[0]).to("meta")
        object.__setattr__(self, "_base", base)   # not registered: holds no data

    def forward(self) -> torch.Tensor:
        params = {k: w for k, w in zip(self._keys, self.weights)}
        base = self._base

        def one(prm, feats):
            return functional_call(base, prm, (feats,))

        out = vmap(one, in_dims=(0, None))(params, self.features)   # (W, L + 1, 6)
        return self.mean + self.sd * out


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def physics_residual(
    X: torch.Tensor,
    theta: Mapping[str, Any],
    P: torch.Tensor,
) -> torch.Tensor:
    """Integral-form residual over each 1/256 s interval.

    Args:
        X: states at the grid points, shape (W, L + 1, 6).
        theta: full parameter mapping (fixed values and estimates).
        P: integrated input per interval, shape (W, L).

    Returns:
        r, shape (W, L, 6): x(t_{m+1}) - x(t_m) - int f dt, with the input
        term A * a * P exact and the rest by the trapezoid rule.
    """
    h = 1.0 / FS_OBS
    f0 = vector_field(X, theta, 0.0)                         # f without the input
    trap = 0.5 * h * (f0[:, 1:] + f0[:, :-1])
    drive = theta["A"] * theta["a"] * P                       # exact input integral
    zeros = torch.zeros_like(drive)
    p_term = torch.stack([zeros, zeros, zeros, zeros, drive, zeros], dim=-1)
    return (X[:, 1:] - X[:, :-1]) - trap - p_term


def pinn_losses(
    X: torch.Tensor,
    theta: Mapping[str, Any],
    tensors: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Data, physics and continuity losses (see the module docstring).

    tensors holds the window tensors on the training device: y, P,
    data_mask, int_mask (as float), cont (long), y_var, inc_sd, state_sd.
    """
    y_hat = X[..., 1] - X[..., 2]
    dm = tensors["data_mask"]
    data = ((y_hat - tensors["y"]) ** 2 * dm).sum() / dm.sum() / tensors["y_var"]

    r = physics_residual(X, theta, tensors["P"]) / tensors["inc_sd"]
    im = tensors["int_mask"]
    phys = ((r ** 2).sum(dim=-1) * im).sum() / (N_STATES * im.sum())

    cont_idx = tensors["cont"]
    if cont_idx.shape[0] > 0:
        L = X.shape[1] - 1
        gap = (X[cont_idx[:, 0], L] - X[cont_idx[:, 1], 0]) / tensors["state_sd"]
        cont = (gap ** 2).mean()
    else:
        cont = torch.zeros((), dtype=X.dtype, device=X.device)
    return {"data": data, "physics": phys, "continuity": cont}


# ---------------------------------------------------------------------------
# Training (T3.2)
# ---------------------------------------------------------------------------

def physics_weight(it: int, cfg: Mapping[str, Any]) -> float:
    """Physics weight at Adam iteration `it`: 0 during warm-up, then a
    linear ramp over ramp_iters to w_physics, then constant."""
    warm, ramp, w = int(cfg["warmup_iters"]), int(cfg["ramp_iters"]), float(cfg["w_physics"])
    if it < warm:
        return 0.0
    if ramp <= 0:
        return w
    return w * min(1.0, (it - warm + 1) / ramp)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def fit_pinn(
    y: np.ndarray,
    p: np.ndarray,
    theta_fixed: Mapping[str, float],
    estimated: Sequence[str],
    init: Mapping[str, float],
    scales: Mapping[str, np.ndarray],
    cfg: Mapping[str, Any],
    seed: int = 0,
) -> Dict[str, Any]:
    """Fit the windowed PINN to one dataset.

    Args:
        y: noisy observations, shape (R, n_obs).
        p: realized input at 2048 Hz, shape (R, n_sim).
        theta_fixed: values of every parameter not estimated.
        estimated: names of the estimated parameters.
        init: initial value of each estimated parameter.
        scales: dict with state_mean (6,), state_sd (6,) and inc_sd (6,),
            the typical value, spread and change over 1/256 s of each state
            (from sz.identify.reference_scales).
        cfg: PINN settings (configs/pinn.yaml).
        seed: seeds the Fourier frequencies and network initialization.

    Returns:
        dict with theta_hat (estimated parameters), x_hat (R, n_obs, 6),
        history (loss terms logged during training), lbfgs_ok, runtime_s,
        device.
    """
    t0 = time.perf_counter()
    device = resolve_device(str(cfg.get("device", "auto")))
    dtype = {"float32": torch.float32, "float64": torch.float64}[str(cfg.get("dtype", "float32"))]
    gen = torch.Generator().manual_seed(int(seed))

    win = make_windows(y, p, float(cfg["window_s"]))
    W, L = win["y"].shape[0], win["L"]
    tens = {
        "y": torch.as_tensor(win["y"], dtype=dtype, device=device),
        "P": torch.as_tensor(win["P"], dtype=dtype, device=device),
        "data_mask": torch.as_tensor(win["data_mask"], dtype=dtype, device=device),
        "int_mask": torch.as_tensor(win["int_mask"], dtype=dtype, device=device),
        "cont": torch.as_tensor(win["cont"], dtype=torch.long, device=device),
        "y_var": torch.tensor(float(np.var(np.asarray(y))), dtype=dtype, device=device),
        "inc_sd": torch.as_tensor(scales["inc_sd"], dtype=dtype, device=device),
        "state_sd": torch.as_tensor(scales["state_sd"], dtype=dtype, device=device),
    }

    fixed = {k: torch.tensor(float(v), dtype=dtype, device=device)
             for k, v in theta_fixed.items() if k not in estimated}
    params = BoundedParams(estimated, cfg["bounds"], init, dtype=dtype).to(device)
    nets = WindowedNetworks(
        W, L, float(theta_fixed["a"]) if "a" not in estimated else float(init["a"]),
        scales["state_mean"], scales["state_sd"],
        n_features=int(cfg["n_features"]), ff_sigma_hz=float(cfg["ff_sigma_hz"]),
        hidden=int(cfg["hidden"]), n_layers=int(cfg["n_layers"]),
        generator=gen, dtype=dtype,
    ).to(device)

    def evaluate(w_phys: float):
        X = nets()
        th = {**fixed, **params()}
        terms = pinn_losses(X, th, tens)
        total = terms["data"] + w_phys * terms["physics"] + float(cfg["w_continuity"]) * terms["continuity"]
        return total, terms

    history: Dict[str, List[float]] = {"iter": [], "stage": [], "total": [], "data": [],
                                       "physics": [], "continuity": [], "w_physics": []}
    for n in estimated:
        history[n] = []

    def log(it: int, stage: str, total, terms, w_phys: float):
        history["iter"].append(int(it)); history["stage"].append(stage)
        history["total"].append(float(total)); history["w_physics"].append(float(w_phys))
        for k in ("data", "physics", "continuity"):
            history[k].append(float(terms[k]))
        vals = params.values().detach().cpu().numpy()
        for i, n in enumerate(estimated):
            history[n].append(float(vals[i]))

    # Adam: warm-up on the data loss, then the physics weight ramps up
    opt = torch.optim.Adam([
        {"params": nets.parameters(), "lr": float(cfg["lr_net"])},
        {"params": params.parameters(), "lr": float(cfg["lr_theta"])},
    ])
    n_adam, every = int(cfg["adam_iters"]), int(cfg["log_every"])
    for it in range(n_adam):
        w_phys = physics_weight(it, cfg)
        opt.zero_grad(set_to_none=True)
        total, terms = evaluate(w_phys)
        total.backward()
        opt.step()
        if it % every == 0 or it == n_adam - 1:
            log(it, "adam", total.detach(), {k: v.detach() for k, v in terms.items()}, w_phys)

    # L-BFGS polish with the final weights
    w_final = float(cfg["w_physics"])
    lbfgs_ok = True
    n_lbfgs = int(cfg["lbfgs_steps"])
    if n_lbfgs > 0:
        saved = ({k: v.detach().clone() for k, v in nets.state_dict().items()},
                 {k: v.detach().clone() for k, v in params.state_dict().items()})
        lbfgs = torch.optim.LBFGS(
            list(nets.parameters()) + list(params.parameters()),
            lr=1.0, max_iter=int(cfg["lbfgs_max_iter"]), history_size=int(cfg["lbfgs_history"]),
            tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe",
        )

        def closure():
            lbfgs.zero_grad(set_to_none=True)
            total, _ = evaluate(w_final)
            total.backward()
            return total

        for step in range(n_lbfgs):
            lbfgs.step(closure)
            with torch.no_grad():
                total, terms = evaluate(w_final)
            if not torch.isfinite(total):
                lbfgs_ok = False
                nets.load_state_dict(saved[0]); params.load_state_dict(saved[1])
                break
            log(n_adam + step, "lbfgs", total, terms, w_final)

    with torch.no_grad():
        X = nets().detach().cpu().double().numpy()
        vals = params.values().detach().cpu().double().numpy()
    theta_hat = {n: float(vals[i]) for i, n in enumerate(estimated)}
    return {
        "theta_hat": theta_hat,
        "x_hat": stitch_states(X, win),
        "history": history,
        "lbfgs_ok": lbfgs_ok,
        "runtime_s": time.perf_counter() - t0,
        "device": str(device),
    }
