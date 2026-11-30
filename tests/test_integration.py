"""T6.1: integration runner (12_integration.py) - trials, failure records, collection."""

import importlib.util
import json

import numpy as np
import pytest

from sz.config import load_config
from sz.runs import REPO_ROOT

_spec = importlib.util.spec_from_file_location("integ12", REPO_ROOT / "experiments" / "12_integration.py")
integ = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(integ)


@pytest.fixture(scope="module")
def ccfg():
    c = load_config(REPO_ROOT / "configs" / "control.yaml")
    c["trial"] = {"transient_s": 0.5, "off_s": 1.0, "on_s": 1.0, "snr_db": 10.0}
    c["metrics"] = {**c["metrics"], "final_s": 0.5, "hold_s": 0.25, "window_s": 0.25}
    return c


THR = {"band": 0.05, "ll": 20.0}


def _job(ccfg, tmp_path, controller, theta_hat=None, bp_none=10.0, cell="nominal"):
    ident = {"fit_status": "ok", "fit_relerr_mean": 0.01, "theta_hat": theta_hat, "theta_true": {"A": 4.0, "B": 22.0}}
    return (controller, cell, 4.0, 3, theta_hat, ident if controller not in ("none", "oracle") else None,
            ccfg, 1e-4, THR, bp_none, str(tmp_path), "abc", True)


def test_reference_and_identified_trials_are_paired(ccfg, tmp_path):
    none = integ.run_one(_job(ccfg, tmp_path, "none", cell="-", bp_none=None))
    orc = integ.run_one(_job(ccfg, tmp_path, "oracle", cell="-", bp_none=none["band_power_final"]))
    ide = integ.run_one(_job(ccfg, tmp_path, "pinn", {"A": 4.0, "B": 22.0}, bp_none=none["band_power_final"]))
    assert none["status"] == orc["status"] == ide["status"] == "ok"
    # theta_hat equal to the truth gives exactly the oracle's trial
    for key in ("energy", "band_power_final", "success"):
        assert ide[key] == orc[key]
    assert ide["theta_model"] == {"A": 4.0, "B": 22.0} and ide["model_stable"]
    z = np.load(integ.trial_path(tmp_path, "pinn", "nominal", 4.0, 3).with_suffix(".npz"))
    assert z["y_clean"].dtype == np.float32 and z["u"].shape == z["y_clean"].shape
    # the uncontrolled part is the same plant noise for every controller
    zn = np.load(integ.trial_path(tmp_path, "none", "-", 4.0, 3).with_suffix(".npz"))
    np.testing.assert_array_equal(z["y_clean"][:256], zn["y_clean"][:256])


def test_no_model_and_design_failures_are_recorded(ccfg, tmp_path, monkeypatch):
    r = integ.run_one(_job(ccfg, tmp_path, "ukf", {"A": float("nan"), "B": 22.0}))
    assert r["status"] == "no_model" and r["success"] is False
    import sz.control as control

    def boom(*a, **k):
        raise RuntimeError("No fixed point found")

    monkeypatch.setattr(control, "design_lqr", boom)
    r = integ.run_one(_job(ccfg, tmp_path, "pinn", {"A": 9.0, "B": 22.0}, cell="init_50"))
    assert r["status"] == "design_failed" and "No fixed point" in r["error"] and r["success"] is False
    assert json.loads(integ.trial_path(tmp_path, "pinn", "init_50", 4.0, 3).read_text())["status"] == "design_failed"
    assert not list(tmp_path.rglob("*.tmp"))


def test_collect_flattens_models_and_estimates(ccfg, tmp_path):
    integ.run_one(_job(ccfg, tmp_path, "none", cell="-", bp_none=None))
    integ.run_one(_job(ccfg, tmp_path, "pinn", {"A": 4.1, "B": 21.5}))
    rows = integ.collect(tmp_path)
    assert len(rows) == 2
    import csv
    table = list(csv.DictReader((tmp_path / "trials.csv").open()))
    p = next(r for r in table if r["controller"] == "pinn")
    assert float(p["model_A"]) == 4.1 and float(p["hat_B"]) == 21.5
    assert "traceback" not in table[0]
