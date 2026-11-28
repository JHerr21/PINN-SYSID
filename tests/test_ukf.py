"""T3.3: UKF and RTS smoother against filterpy, and the joint UKF on Jansen-Rit."""

import numpy as np
import pytest
import torch
from filterpy.kalman import MerweScaledSigmaPoints as FPPoints
from filterpy.kalman import UnscentedKalmanFilter

from sz.ukf import UKF, MerweScaledSigmaPoints, joint_ukf, rts_smoother, unscented_transform

DT = 0.05


def _fx_np(x, dt):
    """Toy nonlinear system: damped pendulum, angle and angular velocity."""
    return np.array([x[0] + dt * x[1], x[1] - dt * (np.sin(x[0]) + 0.1 * x[1])])


def _hx_np(x):
    return np.array([np.sin(x[0]) + 0.5 * x[0]])


def _toy_data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    x = np.array([1.2, 0.0]); zs = []
    for _ in range(n):
        zs.append(_hx_np(x) + 0.05 * rng.standard_normal(1))
        x = _fx_np(x, DT) + rng.normal(0, [1e-3, 1e-2])
    return np.array(zs)


def _filterpy_run(zs, alpha, Q, R, x0, P0):
    pts = FPPoints(2, alpha=alpha, beta=2.0, kappa=0.0)
    f = UnscentedKalmanFilter(dim_x=2, dim_z=1, dt=DT, hx=_hx_np, fx=_fx_np, points=pts)
    f.x, f.P, f.Q, f.R = x0.copy(), P0.copy(), Q, R
    xs, Ps = [], []
    f.sigmas_f = pts.sigma_points(f.x, f.P)       # first step: update only, at the prior
    f.update(zs[0]); xs.append(f.x.copy()); Ps.append(f.P.copy())
    for z in zs[1:]:
        f.predict(); f.update(z)
        xs.append(f.x.copy()); Ps.append(f.P.copy())
    xs, Ps = np.array(xs), np.array(Ps)
    xs_s, Ps_s, _ = f.rts_smoother(xs, Ps)
    return xs, Ps, xs_s, Ps_s


def _ours(zs, alpha, Q, R, x0, P0):
    def fx(sig, k):
        return torch.stack([sig[:, 0] + DT * sig[:, 1],
                            sig[:, 1] - DT * (torch.sin(sig[:, 0]) + 0.1 * sig[:, 1])], dim=1)

    def hx(sig):
        return (torch.sin(sig[:, 0]) + 0.5 * sig[:, 0])[:, None]

    f = UKF(fx, hx, torch.tensor(Q), torch.tensor(R), MerweScaledSigmaPoints(2, alpha))
    run = f.run(torch.tensor(zs), torch.tensor(x0), torch.tensor(P0))
    xs_s, Ps_s = rts_smoother(run)
    return run["x"].numpy(), run["P"].numpy(), xs_s.numpy(), Ps_s.numpy()


@pytest.mark.parametrize("alpha", [0.1, 0.5, 1.0])
def test_sigma_points_and_weights_match_filterpy(alpha):
    rng = np.random.default_rng(1)
    M = rng.standard_normal((4, 4)); P = M @ M.T + 4 * np.eye(4); x = rng.standard_normal(4)
    ref = FPPoints(4, alpha=alpha, beta=2.0, kappa=0.0)
    ours = MerweScaledSigmaPoints(4, alpha)
    np.testing.assert_allclose(ours.sigma_points(torch.tensor(x), torch.tensor(P)).numpy(),
                               ref.sigma_points(x, P), rtol=0, atol=1e-12)
    np.testing.assert_allclose(ours.Wm.numpy(), ref.Wm, atol=1e-12)
    np.testing.assert_allclose(ours.Wc.numpy(), ref.Wc, atol=1e-12)


def test_unscented_transform_is_exact_for_linear_maps():
    pts = MerweScaledSigmaPoints(3, 0.5)
    x = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    P = torch.tensor([[2.0, 0.3, 0.0], [0.3, 1.0, 0.2], [0.0, 0.2, 0.5]], dtype=torch.float64)
    Hm = torch.tensor([[1.0, 2.0, -1.0], [0.0, 1.0, 3.0]], dtype=torch.float64)
    m, C = unscented_transform(pts.sigma_points(x, P) @ Hm.T, pts.Wm, pts.Wc)
    torch.testing.assert_close(m, Hm @ x)
    torch.testing.assert_close(C, Hm @ P @ Hm.T)


@pytest.mark.parametrize("alpha", [0.1, 1.0])
def test_filter_and_smoother_match_filterpy(alpha):
    zs = _toy_data()
    Q = np.diag([1e-6, 1e-4]); R = np.array([[0.05 ** 2]])
    x0 = np.array([1.0, 0.1]); P0 = np.diag([0.1, 0.1])
    ref = _filterpy_run(zs, alpha, Q, R, x0, P0)
    ours = _ours(zs, alpha, Q, R, x0, P0)
    for a, b in zip(ours, ref):
        np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-10)


def test_smoother_improves_on_filter_for_toy_system():
    rng = np.random.default_rng(3)
    x = np.array([1.2, 0.0]); truth, zs = [], []
    for _ in range(200):
        truth.append(x); zs.append(_hx_np(x) + 0.05 * rng.standard_normal(1))
        x = _fx_np(x, DT) + rng.normal(0, [1e-3, 1e-2])
    truth = np.array(truth)
    xs, _, xs_s, _ = _ours(np.array(zs), 0.5, np.diag([1e-6, 1e-4]), np.array([[0.05 ** 2]]),
                           np.array([1.0, 0.1]), np.diag([0.1, 0.1]))
    err_f = np.sqrt(((xs - truth) ** 2).mean()); err_s = np.sqrt(((xs_s - truth) ** 2).mean())
    assert err_s < err_f


def test_joint_ukf_tracks_a_clean_jansen_rit_record():
    """Short noise-free-dynamics check: the joint UKF moves A and B from a
    +10% start toward the truth on a simulated record."""
    from sz.data import add_observation_noise, simulate_records
    from sz.identify import reference_scales
    from sz.model import make_params
    rec = simulate_records([4.0], [7], 90.0, 1.326, duration_s=3.0, transient_s=1.0)
    y, sd = add_observation_noise(rec["y_clean"][0], 20.0, 11)
    th = make_params(A=4.0)
    init = {"A": 4.4, "B": 24.2}
    sc = reference_scales({**th, **init}, rec["p"][0], transient_s=1.0, duration_s=3.0)
    cfg = {"alpha": 0.5, "q_state": 1e-4, "q_param": 1e-7, "p0_log_sd": 0.3}
    out = joint_ukf(y, rec["p"][0], sd, th, ["A", "B"], init, sc, cfg)
    assert out["ok"]
    assert out["x_hat"].shape == (y.shape[0], 6)
    for nm in ("A", "B"):
        assert abs(out["theta_hat"][nm] / th[nm] - 1) < abs(init[nm] / th[nm] - 1)
