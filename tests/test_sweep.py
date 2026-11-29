"""T4.1: sweep runner (09_sweep.py), sequential multi-record UKF and the mean-input mode."""

import importlib.util
import json

import numpy as np
import pytest

from sz.data import add_observation_noise, save_dataset, simulate_records
from sz.identify import identify
from sz.model import make_params
from sz.runs import REPO_ROOT

_spec = importlib.util.spec_from_file_location("sweep09", REPO_ROOT / "experiments" / "09_sweep.py")
sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sweep)

UKF_CFG = {"alpha": 0.1, "beta": 2.0, "kappa": 0.0, "q_state": 1e-4, "q_param": 1e-5, "p0_log_sd": 0.3}
PINN_CFG = dict(window_s=0.5, n_features=8, ff_sigma_hz=20.0, hidden=8, n_layers=2,
                bounds={"A": [1.5, 7.0], "B": [10.0, 40.0]}, w_physics=1.0, w_continuity=1.0,
                adam_iters=10, warmup_iters=2, ramp_iters=2, lr_net=1e-3, lr_theta=1e-2,
                lbfgs_steps=1, lbfgs_max_iter=2, lbfgs_history=5, log_every=5,
                device="cpu", dtype="float64")


def _dataset(n_rec, seed_index=3, duration=1.0):
    rec = simulate_records([4.0] * n_rec, [100 + r for r in range(n_rec)], 90.0, 1.326,
                           duration_s=duration, transient_s=1.0)
    ys, sds = [], []
    for r in range(n_rec):
        y, sd = add_observation_noise(rec["y_clean"][r], 10.0, 500 + r)
        ys.append(y); sds.append(sd)
    arrays = {"t": np.arange(rec["y_clean"].shape[1]) / 256, "y": np.stack(ys), "y_clean": rec["y_clean"],
              "x": rec["x"], "p": rec["p"]}
    meta = {"theta_true": make_params(A=4.0), "seed_index": seed_index, "noise_sd_mV": sds,
            "p_mean_Hz": 90.0, "sigma_Hz_sqrt_s": 1.326, "n_records": n_rec}
    return arrays, meta


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    for cell, n_rec in (("nominal", 1), ("records_2", 2)):
        arrays, meta = _dataset(n_rec)
        save_dataset(root / cell / "A4.00_seed3", arrays, meta)
    return root


def _cfg(data_dir):
    return {"seed": 0, "data_dir": str(data_dir), "A_values": [4.0], "seed_indices": [3],
            "methods": ["pinn", "ukf"], "init_seed": 0, "save_states": True,
            "cells": {"nominal": {"data": "nominal", "offset": 0.25, "input": "known"},
                      "records_2": {"data": "records_2", "offset": 0.25, "input": "known"},
                      "mean_input": {"data": "nominal", "offset": 0.25, "input": "mean"},
                      "broken": {"data": "nominal", "offset": 0.25, "input": "bogus"}}}


def test_sequential_ukf_uses_every_record():
    arrays, meta = _dataset(2)
    res = identify((arrays, meta), {"method": "ukf", "ukf": UKF_CFG, "init": {"offset": 0.25},
                                    "estimated": ["A", "B"]})
    assert res.info["ok"]
    n = arrays["y"].shape[1]
    assert res.x_hat.shape == (2, n, 6)
    assert res.info["theta_trace"].shape == (2 * n, 2)
    # the second record starts from the first record's final parameter mean
    np.testing.assert_allclose(res.info["theta_trace"][n - 1], res.info["theta_trace"][n], rtol=0.2)


def test_mean_input_mode_replaces_the_input():
    arrays, meta = _dataset(1)
    seen = {}
    import sz.ukf as ukf_mod
    orig = ukf_mod.joint_ukf

    def spy(y, p, *a, **k):
        seen["p"] = np.asarray(p)
        return orig(y, p, *a, **k)

    ukf_mod.joint_ukf = spy
    try:
        res = identify((arrays, meta), {"method": "ukf", "ukf": UKF_CFG, "init": {"offset": 0.25},
                                        "estimated": ["A", "B"], "input": "mean"})
    finally:
        ukf_mod.joint_ukf = orig
    assert res.info["input"] == "mean"
    np.testing.assert_array_equal(seen["p"], np.full_like(arrays["p"][0], 90.0))
    with pytest.raises(ValueError):
        identify((arrays, meta), {"method": "ukf", "ukf": UKF_CFG, "init": {"offset": 0.25},
                                  "estimated": ["A", "B"], "input": "bogus"})


def test_build_jobs_covers_the_grid(data_dir):
    cfg = _cfg(data_dir)
    jobs = sweep.build_jobs(cfg, ["nominal", "records_2"], ["pinn", "ukf"])
    assert len(jobs) == 2 * 1 * 1 * 2
    assert len(set(jobs)) == len(jobs)


@pytest.mark.parametrize("cell,method", [("nominal", "ukf"), ("records_2", "ukf"),
                                         ("mean_input", "ukf"), ("nominal", "pinn")])
def test_run_fit_writes_a_result(tmp_path, data_dir, cell, method):
    cfg = _cfg(data_dir)
    mcfg = UKF_CFG if method == "ukf" else PINN_CFG
    rec = sweep.run_fit((cell, method, 4.0, 3), cfg, mcfg, ["A", "B"], str(tmp_path), "abc", True)
    jpath, npath = sweep.fit_paths(tmp_path, cell, method, "A4.00_seed3")
    saved = json.loads(jpath.read_text())
    assert saved["status"] == "ok" and rec["status"] == "ok"
    assert set(saved["theta_hat"]) == {"A", "B"} and len(saved["state_nrmse"]) == 6
    z = np.load(npath)
    assert z["x_hat"].dtype == np.float32
    assert ("theta_trace" in z.files) == (method == "ukf")
    assert ("history_data" in z.files) == (method == "pinn")
    assert not list(tmp_path.rglob("*.tmp"))


def test_errors_are_recorded_not_dropped(tmp_path, data_dir):
    cfg = _cfg(data_dir)
    rec = sweep.run_fit(("broken", "ukf", 4.0, 3), cfg, UKF_CFG, ["A", "B"], str(tmp_path), "abc", True)
    assert rec["status"] == "error" and "bogus" in rec["error"] and "Traceback" in rec["traceback"]
    jpath, _ = sweep.fit_paths(tmp_path, "broken", "ukf", "A4.00_seed3")
    assert jpath.exists()
    sweep.run_fit(("nominal", "ukf", 4.0, 3), cfg, UKF_CFG, ["A", "B"], str(tmp_path), "abc", False)
    rows = sweep.collect(tmp_path, ["A", "B"])
    assert sorted(r["status"] for r in rows) == ["error", "ok"]
    assert (tmp_path / "runs.csv").exists()
