"""T6.3: H2 analysis helpers (14_h2_analysis.py) - trial normalization, ranking, binning."""

import importlib.util

import numpy as np
import pytest

from sz.runs import REPO_ROOT

_spec = importlib.util.spec_from_file_location("h2_14", REPO_ROOT / "experiments" / "14_h2_analysis.py")
h2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h2)


def test_norm_row_reads_json_and_csv_rows_and_counts_failures():
    j = h2.norm_row({"status": "ok", "success": True, "success_ll": False, "tts_s": 1.0, "tts_censored": False,
                     "depth_pct": 99.0, "energy": 5000.0}, 7.0)
    c = h2.norm_row({"success": "True", "success_ll": "False", "tts_s": "1.0", "tts_censored": "False",
                     "depth_pct": "99.0", "energy": "5000.0"}, 7.0)
    assert j == c and j["success"] and not j["censored"]
    f = h2.norm_row({"status": "design_failed", "success": False}, 7.0)
    assert not f["success"] and f["censored"] and f["tts"] == 7.0 and np.isnan(f["energy"])


def test_ranks_by_direction_with_ties():
    rng = np.random.default_rng(0)
    rows = lambda succ, t, e: [{"success": s, "success_ll": False, "tts": t, "censored": t >= 7, "depth": 90.0,
                                "energy": e, "status": "ok"} for s in succ]
    stats = {"a": h2.ctrl_stats(rows([True] * 10, 1.0, 5000.0), 200, 0.95, rng),
             "b": h2.ctrl_stats(rows([True] * 8 + [False] * 2, 1.0, 4000.0), 200, 0.95, rng),
             "c": h2.ctrl_stats(rows([False] * 10, 7.0, 0.0), 200, 0.95, rng)}
    r = h2.rank(stats)
    assert r["success"] == {"a": 1, "b": 2, "c": 3}
    assert r["time_to_suppression"] == {"a": 1, "b": 1, "c": 3}     # ties share the better rank
    assert r["energy"] == {"c": 1, "b": 2, "a": 3}                  # lower is better
    assert stats["c"]["tts"]["n_censored"] == 10


def test_bins_sit_on_the_offsets_with_halfway_edges():
    deltas = [-0.4, -0.2, 0.0, 0.2, 0.4]
    err = np.array([-0.9, -0.31, -0.29, -0.05, 0.05, 0.11, 0.35, 0.8])
    succ = np.array([0, 0, 1, 1, 1, 1, 0, 1], dtype=bool)
    b = h2.bin_rows(err, succ, deltas, 0.95)
    assert [x["center"] for x in b] == deltas
    assert [x["n"] for x in b] == [2, 1, 2, 1, 2]       # 0.11 -> +0.2 bin; 0.35 and 0.8 -> +0.4 bin
    assert b[0]["rate"] == 0.0 and b[2]["rate"] == 1.0 and b[3]["rate"] == 1.0 and b[4]["rate"] == 0.5
    assert b[1]["lo_edge"] == pytest.approx(-0.3) and b[1]["hi_edge"] == pytest.approx(-0.1)
