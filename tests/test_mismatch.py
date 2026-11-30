"""T6.2: mismatch sweep (13_mismatch.py) - model grid, offset models, curve summary."""

import importlib.util

import pytest

from sz.runs import REPO_ROOT

_spec = importlib.util.spec_from_file_location("mismatch13", REPO_ROOT / "experiments" / "13_mismatch.py")
mm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mm)


def test_models_run_delta0_once():
    cfg = {"parameters": ["A", "B"], "deltas": [-0.4, -0.05, 0.0, 0.05, 0.4]}
    models = mm.build_models(cfg)
    names = [m[0] for m in models]
    assert names.count("delta0") == 1 and len(models) == 1 + 2 * 4
    assert ("A-0.40", "A", -0.4) in models and ("B+0.05", "B", 0.05) in models


def test_offset_theta_changes_one_parameter():
    th = mm.offset_theta(4.0, "A", -0.2, ["A", "B"])
    assert th["A"] == pytest.approx(3.2) and th["B"] == pytest.approx(22.0)
    th = mm.offset_theta(3.75, "B", 0.1, ["A", "B"])
    assert th["A"] == pytest.approx(3.75) and th["B"] == pytest.approx(24.2)
    assert mm.offset_theta(4.5, "none", 0.0, ["A", "B"]) == {"A": 4.5, "B": 22.0}


def test_curve_counts_failures_as_unsuccessful():
    models = [("A-0.40", "A", -0.4)]
    rows = [{"controller": "mismatch", "cell": "A-0.40", "status": "ok", "success": True, "depth_pct": 100.0,
             "energy": 5000.0, "tts_s": 1.0, "tts_censored": False},
            {"controller": "mismatch", "cell": "A-0.40", "status": "design_failed", "success": False},
            {"controller": "none", "cell": "-", "status": "ok", "success": False}]
    c = mm.curve(rows, models, ["A", "B"])[0]
    assert c["n"] == 2 and c["success_rate"] == 0.5 and c["n_design_failed"] == 1
    assert c["relerr_mean"] == pytest.approx(0.2) and c["mean_depth_pct"] == 100.0
