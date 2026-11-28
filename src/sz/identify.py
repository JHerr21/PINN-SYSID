"""T3.4: common interface for the two identification methods.

    identify(data, cfg) -> IdentifyResult(theta_hat, x_hat, runtime, info)

Both methods get the same inputs and the same starting point:
    - the noisy observations y and the realized input p(t) (decision D2)
    - the estimated parameters from configs/parameters.yaml (Gate 1); every
      other parameter is held at its true value
    - the same initial guess: each estimated parameter starts at
      truth * (1 + s * offset), with the sign s = +1 or -1 drawn from the
      dataset's seed index, so both methods see the same start (paired)
    - the same reference scales, from a simulation of the model at the
      initial guess driven by the record's realized input (no use of the
      true states)

Shared helpers (initial_guess, reference_scales) live here so the PINN and
UKF modules take them as plain inputs.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Sequence, Tuple, Union

import numpy as np
import torch

from sz.config import load_config
from sz.data import load_dataset
from sz.integrate import DECIM, FS_SIM, euler
from sz.model import N_STATES, make_params
from sz.runs import REPO_ROOT

DEFAULT_PARAMETERS = REPO_ROOT / "configs" / "parameters.yaml"


class IdentifyResult(NamedTuple):
    theta_hat: Dict[str, float]     # estimated parameters
    x_hat: np.ndarray               # (R, n_obs, 6) hidden-state estimates at the observation times
    runtime: float                  # wall-clock seconds of the fit
    info: Dict[str, Any]            # method diagnostics (initial guess, ok flags, history)


def estimated_parameters(path: Union[str, Path] = DEFAULT_PARAMETERS) -> List[str]:
    """The Gate 1 parameter set (configs/parameters.yaml)."""
    return [str(n) for n in load_config(path)["estimated"]]


def initial_guess(
    theta_true: Mapping[str, float],
    estimated: Sequence[str],
    offset: float,
    seed_index: int,
    init_seed: int = 0,
) -> Tuple[Dict[str, float], Dict[str, int]]:
    """Initial values truth * (1 + sign * offset), one random sign per parameter.

    The signs come from a generator seeded by (init_seed, seed_index), so a
    dataset's start depends only on its seed index and is the same for both
    methods.

    Returns (init, signs).
    """
    rng = np.random.default_rng([int(init_seed), int(seed_index)])
    s = rng.choice([-1, 1], size=len(estimated))
    signs = {n: int(s[i]) for i, n in enumerate(estimated)}
    init = {n: float(theta_true[n]) * (1.0 + signs[n] * float(offset)) for n in estimated}
    return init, signs


def reference_scales(
    theta: Mapping[str, Any],
    p: np.ndarray,
    transient_s: float = 2.0,
    duration_s: float = 10.0,
) -> Dict[str, np.ndarray]:
    """Typical value, spread and change over 1/256 s of each state.

    Simulates the model at `theta` from the zero state at 2048 Hz (forward
    Euler, as in sz.data), driven by the realized input p repeated as often
    as needed to cover transient_s + duration_s, drops the transient and
    measures the states at the 256 Hz observation times.

    Returns dict with state_mean, state_sd and inc_sd, each shape (6,).
    """
    p = np.asarray(p, dtype=np.float64).ravel()
    n_need = int(round((transient_s + duration_s) * FS_SIM))
    reps = int(np.ceil(n_need / p.shape[0]))
    p_run = torch.as_tensor(np.tile(p, reps)[:n_need])
    x0 = torch.zeros(N_STATES, dtype=torch.float64)
    th = {k: float(v) for k, v in theta.items()}
    X = euler(x0, th, p_run).numpy()[1:]                         # state after each step
    Xo = X[::DECIM][int(round(transient_s * FS_SIM)) // DECIM:]  # 256 Hz, transient dropped
    sd = Xo.std(axis=0)
    inc = np.diff(Xo, axis=0).std(axis=0)
    floor = 1e-6
    return {"state_mean": Xo.mean(axis=0),
            "state_sd": np.maximum(sd, floor),
            "inc_sd": np.maximum(inc, floor)}


def identify(
    data: Union[str, Path, Tuple[Mapping[str, np.ndarray], Mapping[str, Any]]],
    cfg: Mapping[str, Any],
) -> IdentifyResult:
    """Identify the estimated parameters and hidden states of one dataset.

    Args:
        data: a dataset path (see sz.data.load_dataset) or its (arrays, meta).
        cfg: dict with
            method      "pinn" or "ukf"
            init        {offset: relative offset, seed: sign seed (default 0)}
            pinn / ukf  the method's settings (configs/pinn.yaml, configs/ukf.yaml)
            estimated   optional list of parameter names; default from
                        configs/parameters.yaml (or the path in `parameters`)
            seed        optional, seeds the PINN networks (default 0)

    Returns:
        IdentifyResult(theta_hat, x_hat (R, n_obs, 6), runtime in s, info).
        runtime covers the fit itself; the shared setup (initial guess and
        reference scales) is the same for both methods and not counted.
    """
    if isinstance(data, (str, Path)):
        arrays, meta = load_dataset(data)
    else:
        arrays, meta = data
    estimated = list(cfg.get("estimated") or estimated_parameters(cfg.get("parameters", DEFAULT_PARAMETERS)))
    theta_true = {k: float(v) for k, v in meta["theta_true"].items()}
    init_cfg = cfg["init"]
    init, signs = initial_guess(theta_true, estimated, float(init_cfg["offset"]),
                                int(meta["seed_index"]), int(init_cfg.get("seed", 0)))
    p = np.asarray(arrays["p"])
    y = np.asarray(arrays["y"])
    scales = reference_scales({**theta_true, **init}, p[0])
    info: Dict[str, Any] = {"method": cfg["method"], "estimated": estimated, "init": init, "signs": signs}

    method = cfg["method"]
    if method == "pinn":
        from sz.pinn import fit_pinn
        out = fit_pinn(y, p, theta_true, estimated, init, scales, cfg["pinn"], seed=int(cfg.get("seed", 0)))
        x_hat = out["x_hat"]
        info.update({"ok": bool(np.all(np.isfinite(list(out["theta_hat"].values())))),
                     "lbfgs_ok": out["lbfgs_ok"], "device": out["device"], "history": out["history"]})
    elif method == "ukf":
        from sz.ukf import joint_ukf
        if y.shape[0] != 1:
            raise NotImplementedError("The joint UKF handles one record per dataset; "
                                      "multi-record datasets are not supported yet")
        out = joint_ukf(y[0], p[0], float(meta["noise_sd_mV"][0]), theta_true, estimated, init,
                        scales, cfg["ukf"])
        x_hat = out["x_hat"][None]
        info.update({"ok": out["ok"], "error": out["error"], "theta_trace": out["theta_trace"]})
    else:
        raise ValueError(f"Unknown method {method!r}; expected 'pinn' or 'ukf'")
    return IdentifyResult(out["theta_hat"], x_hat, float(out["runtime_s"]), info)
