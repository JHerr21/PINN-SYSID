"""T6.2: model-mismatch sweep - how fast control degrades with parameter error (G5).

For each estimated parameter p and offset delta (configs/mismatch.yaml), the
controller's model is the truth with p scaled by (1 + delta); every other
parameter is true. delta = 0 is the oracle and is run once. Each model gives
an LQR and an in-loop UKF exactly as in T6.1 (12_integration.py's trial
runner, T5 settings), tested on the TRUE plant in the paired control trials
(A, k), with the no-stimulation trials as the reference for suppression depth.

Models are named "<p><delta>" (e.g. A-0.40, B+0.05) and "delta0"; each
result records param, delta and the model's mean relative parameter error
(|delta| / number of estimated parameters), the same error measure as H1, so
the PINN and UKF integration results can be placed on this curve (F8, T6.3).

Failures are recorded as in T6.1 (design_failed when no operating point or
LQR exists for the offset model; such a trial counts as unsuccessful).
Trials are written one by one and --resume skips finished ones.

Output (results/mismatch_seed<seed>_<stamp>/):
    config.yaml, meta.json   run settings (with the control config), git commit, seeds
    thresholds.json          healthy band-power and line-length thresholds (as T5)
    trials/...               one result per trial
    trials.csv               every trial, collected
    curve.csv                per (parameter, delta): success rate (Wilson 95% CI), mean
                             suppression depth, median energy, median time to suppression,
                             number of failed designs
    invocations.jsonl        one line per invocation

Usage:
    python experiments/13_mismatch.py [--config configs/mismatch.yaml] [--workers N]
    python experiments/13_mismatch.py --resume results/mismatch_seed0_<stamp> [--workers N]
    python experiments/13_mismatch.py --resume results/mismatch_seed0_<stamp> --collect-only
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from sz.config import load_config
from sz.model import make_params
from sz.runs import REPO_ROOT, git_commit, make_run_dir, set_seed
from sz.stats import wilson_interval

_spec = importlib.util.spec_from_file_location("integ12", REPO_ROOT / "experiments" / "12_integration.py")
integ12 = importlib.util.module_from_spec(_spec)
sys.modules["integ12"] = integ12      # importable by name, so worker processes can unpickle its functions
_spec.loader.exec_module(integ12)
control10 = integ12.control10


def model_name(param: str, delta: float) -> str:
    return "delta0" if delta == 0 else f"{param}{delta:+.2f}"


def build_models(cfg):
    """[(name, param, delta)]: one per parameter and nonzero offset, plus delta0 once."""
    models = []
    if any(float(d) == 0.0 for d in cfg["deltas"]):
        models.append(("delta0", "none", 0.0))
    for p in cfg["parameters"]:
        for d in cfg["deltas"]:
            if float(d) != 0.0:
                models.append((model_name(p, float(d)), p, float(d)))
    return models


def offset_theta(A_true: float, param: str, delta: float, parameters) -> dict:
    """The estimated parameters of the offset model (truth with `param` scaled by 1 + delta)."""
    th = make_params(A=float(A_true))
    out = {p: float(th[p]) for p in parameters}
    if param != "none":
        out[param] = float(th[param]) * (1.0 + float(delta))
    return out


def curve(rows, models, parameters):
    """Per-model summary for the degradation curve."""
    out = []
    for name, p, d in models:
        rs = [r for r in rows if r["controller"] == "mismatch" and r["cell"] == name]
        if not rs:
            continue
        ok = [r for r in rs if r.get("status") == "ok"]
        k = sum(bool(r.get("success")) for r in rs)
        w = wilson_interval(k, len(rs))
        out.append({
            "model": name, "param": p, "delta": d, "relerr_mean": abs(d) / len(parameters), "n": len(rs),
            "success_rate": w["rate"], "success_lo": w["lo"], "success_hi": w["hi"],
            "mean_depth_pct": float(np.mean([r["depth_pct"] for r in ok])) if ok else float("nan"),
            "median_energy": float(np.median([r["energy"] for r in ok])) if ok else float("nan"),
            "median_tts_s": float(np.median([r["tts_s"] for r in ok])) if ok else float("nan"),
            "n_censored": int(sum(bool(r.get("tts_censored")) for r in ok)),
            "n_design_failed": int(sum(r.get("status") == "design_failed" for r in rs)),
            "n_error": int(sum(r.get("status") == "error" for r in rs)),
        })
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "mismatch.yaml"))
    parser.add_argument("--resume", default=None, help="existing mismatch run folder to continue")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()

    if args.resume:
        run_dir = Path(args.resume)
        run_dir = run_dir if run_dir.is_absolute() else REPO_ROOT / run_dir
        cfg = load_config(run_dir / "config.yaml")
        ccfg = cfg["control_config"]
    else:
        cfg = load_config(args.config)
        ccfg = load_config(REPO_ROOT / cfg["control"])
        run_dir = make_run_dir({**cfg, "control_config": ccfg})
    set_seed(cfg["seed"])
    params = list(cfg["parameters"])
    models = build_models(cfg)

    def finish():
        rows = integ12.collect(run_dir)
        cv = curve(rows, models, params)
        if cv:
            with (run_dir / "curve.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(cv[0].keys()))
                w.writeheader(); w.writerows(cv)
        print(f"{'model':<9}{'success':>14}{'depth %':>10}{'energy':>9}{'T_s (s)':>9}{'failed':>8}")
        for c in sorted(cv, key=lambda c: (c["param"], c["delta"])):
            print(f"{c['model']:<9}{int(round(c['success_rate'] * c['n'])):>9}/{c['n']:<4}"
                  f"{c['mean_depth_pct']:>10.1f}{c['median_energy']:>9.0f}{c['median_tts_s']:>9.2f}"
                  f"{c['n_design_failed']:>8}")
        print(f"Results: {run_dir / 'curve.csv'}")

    if args.collect_only:
        finish()
        return
    workers = args.workers or int(cfg["n_workers"])
    R, commit, save = float(cfg["R"]), git_commit(), bool(cfg["save_traces"])
    As, ks = [float(a) for a in cfg["A_values"]], [int(k) for k in cfg["seed_indices"]]
    print(f"Mismatch sweep -> {run_dir}  ({len(models)} models x {len(As) * len(ks)} trials)")

    tpath = run_dir / "thresholds.json"
    if tpath.exists():
        thr = json.loads(tpath.read_text(encoding="utf-8"))
    else:
        from sz import metrics as M
        A_h = float(ccfg["A_healthy"])
        tun = [int(k) for k in ccfg["seeds"]["tuning"]]
        res = control10.run_pool([(("healthy", A_h, k), ccfg, A_h, k, "none", None, None) for k in tun], workers)
        hy = [res[("healthy", A_h, k)]["y_clean"] for k in tun]
        mc = ccfg["metrics"]
        thr = {m: M.healthy_threshold(hy, m, 256.0, float(mc["window_s"]), float(mc["n_sd"]), mc["band_hz"])
               for m in ("band", "ll")}
        tpath.write_text(json.dumps(thr, indent=1), encoding="utf-8")
    print(f"  thresholds: band power {thr['band']:.4f}, LL {thr['ll']:.2f}")
    with (run_dir / "invocations.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"started_at": datetime.now().isoformat(timespec="seconds"), "git_commit": commit,
                             "workers": workers}) + "\n")

    todo = lambda c, cell, A, k: not integ12.trial_path(run_dir, c, cell, A, k).exists()
    integ12.run_jobs([("none", "-", A, k, None, None, ccfg, R, thr, None, str(run_dir), commit, save)
                      for A in As for k in ks if todo("none", "-", A, k)], workers, "no stimulation")
    bp_none = {(A, k): json.loads(integ12.trial_path(run_dir, "none", "-", A, k).read_text(encoding="utf-8"))
               ["band_power_final"] for A in As for k in ks}

    jobs = []
    for name, p, d in models:
        for A in As:
            for k in ks:
                if not todo("mismatch", name, A, k):
                    continue
                th_true = offset_theta(A, "none", 0.0, params)
                th = offset_theta(A, p, d, params)
                rel = {f"relerr_{q}": abs(th[q] - th_true[q]) / th_true[q] for q in params}
                ident = {"param": p, "delta": d, **rel, "relerr_mean": float(np.mean(list(rel.values()))),
                         "theta_hat": th, "theta_true": th_true}
                jobs.append(("mismatch", name, A, k, th, ident, ccfg, R, thr, bp_none[(A, k)], str(run_dir),
                             commit, save))
    integ12.run_jobs(jobs, workers, "mismatch controllers")
    finish()


if __name__ == "__main__":
    main()
