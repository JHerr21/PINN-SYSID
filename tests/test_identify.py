"""T3.4: common identification interface and metrics."""

import numpy as np
import pytest

from sz.data import add_observation_noise, simulate_records
from sz.identify import IdentifyResult, estimated_parameters, identify, initial_guess, reference_scales
from sz.metrics import converged, relative_errors, state_nrmse
from sz.model import make_params


@pytest.fixture(scope="module")
def dataset():
    rec = simulate_records([4.0], [5], 90.0, 1.326, duration_s=1.0, transient_s=1.0)
    y, sd = add_observation_noise(rec["y_clean"][0], 10.0, 9)
    arrays = {"y": y[None], "y_clean": rec["y_clean"], "x": rec["x"], "p": rec["p"]}
    meta = {"theta_true": make_params(A=4.0), "seed_index": 3, "noise_sd_mV": [sd]}
    return arrays, meta


def test_estimated_parameters_reads_gate1_file():
    assert estimated_parameters() == ["A", "B"]


def test_initial_guess_signs_depend_only_on_seed_index():
    th = make_params(A=4.0)
    i1, s1 = initial_guess(th, ["A", "B"], 0.25, seed_index=3)
    i2, s2 = initial_guess(make_params(A=3.25), ["A", "B"], 0.25, seed_index=3)
    assert s1 == s2 and set(s1.values()) <= {-1, 1}
    for n in ("A", "B"):
        assert i1[n] == pytest.approx(th[n] * (1 + 0.25 * s1[n]))
    signs = {tuple(initial_guess(th, ["A", "B"], 0.25, k)[1].values()) for k in range(10)}
    assert len(signs) > 1


def test_reference_scales_are_positive(dataset):
    arrays, meta = dataset
    sc = reference_scales(meta["theta_true"], arrays["p"][0])
    for k in ("state_sd", "inc_sd"):
        assert sc[k].shape == (6,) and (sc[k] > 0).all()


@pytest.mark.parametrize("method", ["ukf", "pinn"])
def test_identify_runs_both_methods_with_the_same_start(dataset, method):
    cfg = {"method": method, "init": {"offset": 0.25, "seed": 0},
           "ukf": {"alpha": 0.5, "q_state": 1e-4, "q_param": 1e-7, "p0_log_sd": 0.3},
           "pinn": dict(window_s=0.5, n_features=8, ff_sigma_hz=20.0, hidden=8, n_layers=2,
                        bounds={"A": [1.5, 7.0], "B": [10.0, 40.0]}, w_physics=1.0, w_continuity=1.0,
                        adam_iters=20, warmup_iters=5, ramp_iters=5, lr_net=1e-3, lr_theta=1e-2,
                        lbfgs_steps=1, lbfgs_max_iter=3, lbfgs_history=5, log_every=5,
                        device="cpu", dtype="float64")}
    res = identify(dataset, cfg)
    assert isinstance(res, IdentifyResult)
    assert set(res.theta_hat) == {"A", "B"}
    assert res.x_hat.shape == dataset[0]["x"].shape
    assert res.runtime > 0 and res.info["ok"]
    assert res.info["init"] == initial_guess(dataset[1]["theta_true"], ["A", "B"], 0.25, 3)[0]


def test_unknown_method_raises(dataset):
    with pytest.raises(ValueError):
        identify(dataset, {"method": "em", "init": {"offset": 0.25}})


def test_metrics():
    rel = relative_errors({"A": 4.4, "B": 22.0}, make_params(A=4.0), ["A", "B"])
    assert rel["A"] == pytest.approx(0.1) and rel["B"] == 0.0 and rel["mean"] == pytest.approx(0.05)
    assert converged(rel) and not converged({"mean": 0.2}) and not converged({"mean": float("nan")})
    x = np.random.default_rng(0).standard_normal((1, 100, 6))
    np.testing.assert_allclose(state_nrmse(x, x), 0.0)
    np.testing.assert_allclose(state_nrmse(np.zeros_like(x), x), np.sqrt((x ** 2).mean((0, 1))) / x.reshape(-1, 6).std(0))
