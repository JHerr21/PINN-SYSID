"""T3.1-T3.2: PINN windows, bounded parameters, residual and training."""

import numpy as np
import pytest
import torch

from sz.data import simulate_records
from sz.identify import reference_scales
from sz.integrate import DECIM, FS_SIM
from sz.model import make_params
from sz.pinn import (BoundedParams, WindowedNetworks, fit_pinn, integrated_input, make_windows,
                     physics_residual, physics_weight, stitch_states)


@pytest.fixture(scope="module")
def record():
    rec = simulate_records([4.0], [3], 90.0, 1.326, duration_s=2.0, transient_s=1.0)
    return rec


def test_integrated_input_sums_each_interval():
    n_obs = 5
    p = np.arange(1 + DECIM * (n_obs - 1) + 3, dtype=float)
    P = integrated_input(p, n_obs)
    assert P.shape == (n_obs - 1,)
    for m in range(n_obs - 1):
        assert P[m] == pytest.approx(p[1 + 8 * m: 9 + 8 * m].sum() / FS_SIM)


def test_windows_cover_every_observation_once():
    n_obs, L = 300, 128
    y = np.random.default_rng(0).standard_normal((2, n_obs))
    p = np.zeros((2, DECIM * n_obs))
    win = make_windows(y, p, L / 256)
    assert win["L"] == L
    assert len(win["start"]) == 2 * 3                     # ceil(299 / 128) = 3 per record
    X = np.zeros((len(win["start"]), L + 1, 6))
    for w in range(X.shape[0]):
        n = win["n_points"][w]
        X[w, :n, 0] = y[win["record"][w], win["start"][w]: win["start"][w] + n]
    out = stitch_states(X, win)
    np.testing.assert_array_equal(out[..., 0], y)          # every observation, from its owner
    assert win["data_mask"].sum() == y.size
    assert win["int_mask"].sum() == 2 * (n_obs - 1)
    assert win["cont"].tolist() == [[0, 1], [1, 2], [3, 4], [4, 5]]


def test_bounded_params_start_at_init_and_stay_in_bounds():
    bp = BoundedParams(["A", "B"], {"A": [1.5, 7.0], "B": [10, 40]}, {"A": 5.0, "B": 16.5}, dtype=torch.float64)
    v = {k: float(t.detach()) for k, t in bp().items()}
    assert v["A"] == pytest.approx(5.0) and v["B"] == pytest.approx(16.5)
    with torch.no_grad():
        bp.phi.copy_(torch.tensor([50.0, -50.0], dtype=torch.float64))
    v = bp.values()
    assert 1.5 <= float(v[0]) <= 7.0 and 10.0 <= float(v[1]) <= 40.0
    with pytest.raises(ValueError):
        BoundedParams(["A"], {"A": [1.5, 7.0]}, {"A": 8.0})


def test_residual_small_at_true_parameters_on_true_states(record):
    y, x, p = record["y_clean"], record["x"], record["p"]
    win = make_windows(y, p, 0.5)
    Xt = np.zeros((len(win["start"]), win["L"] + 1, 6))
    for w in range(Xt.shape[0]):
        n = win["n_points"][w]
        Xt[w, :n] = x[0, win["start"][w]: win["start"][w] + n]
    sc = reference_scales(make_params(A=4.0), p[0], transient_s=1.0, duration_s=2.0)
    im = torch.as_tensor(win["int_mask"], dtype=torch.float64)

    def loss(theta):
        th = {k: torch.tensor(float(v), dtype=torch.float64) for k, v in theta.items()}
        r = physics_residual(torch.as_tensor(Xt), th, torch.as_tensor(win["P"])) / torch.as_tensor(sc["inc_sd"])
        return float(((r ** 2).sum(-1) * im).sum() / (6 * im.sum()))

    true = loss(make_params(A=4.0))
    assert true < 1e-2
    assert loss(make_params(A=5.0)) > 50 * true
    assert loss(make_params(A=4.0, B=27.5)) > 10 * true     # B enters only the y5 equation


def test_networks_output_shape_and_scaling():
    g = torch.Generator().manual_seed(0)
    nets = WindowedNetworks(3, 16, 100.0, [1.0] * 6, [2.0] * 6, n_features=8, hidden=8, generator=g,
                            dtype=torch.float64)
    X = nets()
    assert X.shape == (3, 17, 6)
    assert len(list(nets.parameters())) == 8               # 4 linear layers x (weight, bias), stacked
    assert not torch.allclose(X[0], X[1])                  # windows have their own networks


def test_physics_weight_schedule():
    cfg = {"warmup_iters": 10, "ramp_iters": 5, "w_physics": 2.0}
    assert physics_weight(0, cfg) == 0.0 and physics_weight(9, cfg) == 0.0
    assert physics_weight(10, cfg) == pytest.approx(0.4)
    assert physics_weight(14, cfg) == pytest.approx(2.0) and physics_weight(100, cfg) == 2.0


def test_loss_terms_decrease_on_clean_nominal_data(record):
    """T3.1 done-when: every loss term falls on clean data."""
    y, p = record["y_clean"], record["p"]
    th = make_params(A=4.0)
    init = {"A": 5.0, "B": 27.5}
    sc = reference_scales({**th, **init}, p[0], transient_s=1.0, duration_s=2.0)
    cfg = dict(window_s=0.5, n_features=32, ff_sigma_hz=20.0, hidden=32, n_layers=3,
               bounds={"A": [1.5, 7.0], "B": [10.0, 40.0]}, w_physics=1.0, w_continuity=1.0,
               adam_iters=300, warmup_iters=50, ramp_iters=50, lr_net=1e-3, lr_theta=1e-2,
               lbfgs_steps=2, lbfgs_max_iter=10, lbfgs_history=20, log_every=10,
               device="cpu", dtype="float64")
    out = fit_pinn(y, p, th, ["A", "B"], init, sc, cfg, seed=0)
    h = out["history"]
    first_full = h["iter"].index(next(i for i, w in zip(h["iter"], h["w_physics"]) if w == 1.0))
    for term in ("data", "physics", "continuity"):
        assert h[term][-1] < h[term][first_full], term
    assert h["data"][-1] < h["data"][0]
    assert out["lbfgs_ok"]
    assert out["x_hat"].shape == (1, y.shape[1], 6) and np.isfinite(out["x_hat"]).all()
