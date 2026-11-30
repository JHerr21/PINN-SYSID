"""T5.1-T5.2: operating point, linearization, discretization, LQR and saturation.

Operating point (plan, Methods 5). Fixed points of f(x, theta, p_bar, u = 0).
At a fixed point y3 = y4 = y5 = 0 and, with v = y1 - y2,
    y0 = (A / a) S(v)
    y1 = (A / a) (p_bar + C2 S(C1 y0))
    y2 = (B / b) C4 S(C3 y0)
so every fixed point is a root of the scalar equation g(v) = y1(v) - y2(v) - v.
fixed_points() brackets every sign change of g on a fine grid over the range
v can take (S is bounded by 2 e0) and refines each root with Brent's method.
In the seizure regime (A = 3.75-4.5 at p_bar = 90 Hz) there is one fixed point,
an unstable focus inside the spike-wave limit cycle; in the healthy regime
(A = 3.25) there are three. The controller's target is the upper fixed point
(largest v), which is the seizure regime's only one (decision D5).

Linearization. A_c = df/dx and B_c = df/du at (x*, p_bar, u = 0), with
torch.func.jacfwd. Stimulation u enters dy4/dt next to p (decision D7), so
B_c = A * a * e4.

Discretization. Zero-order hold at the 256 Hz control rate (u is held over
each 1/256 s, i.e. over 8 plant steps): exp([[A_c, B_c], [0, 0]] / 256) =
[[A_d, B_d], [0, 1]].

LQR (decision D13). Discrete Riccati equation by scipy.linalg.solve_discrete_are
with Q = C^T C + q_state * I (C picks the EEG output y1 - y2; q_state is the
small state term) and scalar R. K = (R + B_d^T P B_d)^-1 B_d^T P A_d and
    u = sat(-K (x_hat - x*)),  sat(.) = clip to [-u_max, u_max] (decision D14).

Stabilizability. pbh() reports, for each open-loop eigenvalue with
nonnegative real part, the smallest singular value of [lambda I - A_c, B_c]
(the Popov-Belevitch-Hautus test: zero would mean that mode cannot be
moved). The Kalman controllability matrix is badly conditioned here (its
columns span many orders of magnitude), so its numerical rank is not used.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import scipy.linalg as sl
import scipy.optimize as so
import torch
from torch.func import jacfwd

from sz.integrate import FS_OBS
from sz.model import N_STATES, connectivity, sigmoid, vector_field

C_OUT = np.array([[0.0, 1.0, -1.0, 0.0, 0.0, 0.0]])   # y = y1 - y2


def _floats(theta: Mapping[str, Any]) -> Dict[str, float]:
    return {k: float(v) for k, v in theta.items()}


def _state_of_v(v: float, th: Mapping[str, float], p: float) -> np.ndarray:
    C1, C2, C3, C4 = connectivity(th["C"])
    S = lambda z: float(sigmoid(torch.tensor(z, dtype=torch.float64), th["e0"], th["v0"], th["r"]))
    y0 = th["A"] / th["a"] * S(v)
    y1 = th["A"] / th["a"] * (p + C2 * S(C1 * y0))
    y2 = th["B"] / th["b"] * C4 * S(C3 * y0)
    return np.array([y0, y1, y2, 0.0, 0.0, 0.0])


def fixed_points(theta: Mapping[str, Any], p: float, n_grid: int = 20001) -> List[np.ndarray]:
    """Every fixed point of the model at constant input p (u = 0), sorted by v = y1 - y2.

    Returns a list of (6,) state vectors.
    """
    th = _floats(theta)
    C1, C2, C3, C4 = connectivity(th["C"])
    smax = 2.0 * th["e0"]
    v_lo = th["A"] / th["a"] * min(p, 0.0) - th["B"] / th["b"] * C4 * smax - 1.0
    v_hi = th["A"] / th["a"] * (max(p, 0.0) + C2 * smax) + 1.0
    g = lambda v: (lambda x: x[1] - x[2] - v)(_state_of_v(v, th, p))
    vs = np.linspace(v_lo, v_hi, n_grid)
    gv = np.array([g(v) for v in vs])
    roots = []
    for i in np.nonzero(np.sign(gv[:-1]) * np.sign(gv[1:]) <= 0)[0]:
        if gv[i] == 0.0:
            roots.append(vs[i])
        elif gv[i + 1] != 0.0:
            roots.append(so.brentq(g, vs[i], vs[i + 1], xtol=1e-14, rtol=4 * np.finfo(float).eps))
    roots = sorted(set(np.round(roots, 12)))
    return [_state_of_v(v, th, p) for v in roots]


def operating_point(theta: Mapping[str, Any], p: float) -> np.ndarray:
    """The controller's target: the upper fixed point (largest v = y1 - y2)."""
    fps = fixed_points(theta, p)
    if not fps:
        raise RuntimeError("No fixed point found")
    return fps[-1]


def linearize(theta: Mapping[str, Any], x_star: np.ndarray, p: float):
    """Continuous-time Jacobians (A_c (6, 6), B_c (6, 1)) at (x*, p, u = 0)."""
    th = {k: torch.tensor(float(v), dtype=torch.float64) for k, v in theta.items()}
    xs = torch.as_tensor(np.asarray(x_star, dtype=np.float64))
    Ac = jacfwd(lambda z: vector_field(z, th, p, 0.0))(xs)
    Bc = jacfwd(lambda u: vector_field(xs, th, p, u))(torch.tensor(0.0, dtype=torch.float64))
    return Ac.numpy(), Bc.numpy().reshape(N_STATES, 1)


def discretize(Ac: np.ndarray, Bc: np.ndarray, fs: float = FS_OBS):
    """Zero-order-hold discretization at rate fs: (A_d, B_d)."""
    n, m = Bc.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n], M[:n, n:] = Ac, Bc
    E = sl.expm(M / fs)
    return E[:n, :n], E[:n, n:]


def pbh(Ac: np.ndarray, Bc: np.ndarray) -> List[Dict[str, Any]]:
    """PBH test at each open-loop eigenvalue with Re >= 0."""
    out = []
    for lam in np.linalg.eigvals(Ac):
        if lam.real >= 0:
            s = np.linalg.svd(np.hstack([lam * np.eye(Ac.shape[0]) - Ac, Bc.astype(complex)]),
                              compute_uv=False)
            out.append({"eig": [float(lam.real), float(lam.imag)],
                        "min_sv": float(s[-1]), "min_sv_relative": float(s[-1] / s[0])})
    return out


def lqr_gain(Ad: np.ndarray, Bd: np.ndarray, Q: np.ndarray, R: float):
    """Discrete LQR: (K (1, 6), P (6, 6))."""
    Rm = np.array([[float(R)]])
    P = sl.solve_discrete_are(Ad, Bd, Q, Rm)
    K = np.linalg.solve(Rm + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return K, P


def saturate(u: float, u_max: float) -> float:
    return float(np.clip(u, -u_max, u_max))


def design_lqr(
    theta: Mapping[str, Any],
    p_bar: float,
    R: float,
    q_state: float = 1e-6,
    u_max: float = float("inf"),
    fs: float = FS_OBS,
) -> Dict[str, Any]:
    """LQR around the upper fixed point of the model `theta` (the oracle's or an identified one).

    Returns dict with x_star, Ac, Bc, Ad, Bd, K, P, R, q_state, u_max,
    eig_open (continuous, complex), eig_closed (discrete, of A_d - B_d K),
    rho_closed (largest |eig_closed|), stable (rho_closed < 1), pbh, n_fixed_points.
    """
    x_star = operating_point(theta, p_bar)
    Ac, Bc = linearize(theta, x_star, p_bar)
    Ad, Bd = discretize(Ac, Bc, fs)
    Q = C_OUT.T @ C_OUT + float(q_state) * np.eye(N_STATES)
    K, P = lqr_gain(Ad, Bd, Q, R)
    eig_cl = np.linalg.eigvals(Ad - Bd @ K)
    return {
        "x_star": x_star, "Ac": Ac, "Bc": Bc, "Ad": Ad, "Bd": Bd, "K": K, "P": P,
        "R": float(R), "q_state": float(q_state), "u_max": float(u_max),
        "eig_open": np.linalg.eigvals(Ac), "eig_closed": eig_cl,
        "rho_closed": float(np.abs(eig_cl).max()), "stable": bool(np.abs(eig_cl).max() < 1.0),
        "pbh": pbh(Ac, Bc), "n_fixed_points": len(fixed_points(theta, p_bar)),
    }


class LQRController:
    """u_k = sat(-K (x_hat_k - x*)), from a design_lqr result."""

    def __init__(self, design: Mapping[str, Any]):
        self.K = np.asarray(design["K"], dtype=np.float64).reshape(-1)
        self.x_star = np.asarray(design["x_star"], dtype=np.float64)
        self.u_max = float(design["u_max"])

    def __call__(self, x_hat: np.ndarray) -> float:
        return saturate(-float(self.K @ (np.asarray(x_hat) - self.x_star)), self.u_max)
