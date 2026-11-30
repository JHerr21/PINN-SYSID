"""T6.1: integration (H2) - LQR from PINN, UKF and oracle models on the true plant.

For every seizure-regime dataset (cell, A, seed k) of the T4.2 sweep and both
identification methods, the identified model theta_hat (the estimated
parameters from the sweep; every other parameter at its true value, as in
identification) gives
    an operating point and LQR (sz.control.design_lqr, T5 settings: R from
    configs/integration.yaml, q_state and u_max from configs/control.yaml), and
    an in-loop UKF on that model (sz.closed_loop),
and the controller runs on the TRUE plant in control trial (A, k): the same
plant input and observation noise as the oracle and no-stimulation trials for
that (A, k) (paired). The oracle (true parameters) and no-stimulation trials
are run here too, so the run is self-contained; they repeat T5's test trials.

Suppression thresholds come from the healthy trials exactly as in T5
(A_healthy, tuning seeds), and every metric is computed by 10_control.py's
trial_metrics, so T5 and T6 measure the same things.

Failures are recorded, not dropped:
    no_model       the sweep fit has no finite estimate
    design_failed  no operating point or LQR could be built from theta_hat
                   (no trial is run; such a controller counts as unsuccessful)
    error          the trial raised an exception (traceback saved)

Each trial is written at once to trials/<controller>/<cell>/A<A>_seed<k>.json
(+ .npz with the clean EEG and u when save_traces is on); --resume skips
finished trials, so a stopped run continues where it left off.

Output (results/integration_seed<seed>_<stamp>/):
    config.yaml, meta.json   run settings (with the control config), git commit, seeds
    thresholds.json          healthy band-power and line-length thresholds
    trials/...               one result per trial
    trials.csv               every trial, collected
    invocations.jsonl        one line per invocation

Usage:
    python experiments/12_integration.py [--config configs/integration.yaml] [--workers N]
    python experiments/12_integration.py --resume results/integration_seed0_<stamp> [--workers N]
    python experiments/12_integration.py --resume results/integration_seed0_<stamp> --collect-only
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

from sz.config import load_config
from sz.runs import REPO_ROOT, git_commit, make_run_dir, set_seed

_spec = importlib.util.spec_from_file_location("control10", REPO_ROOT / "experiments" / "10_control.py")
control10 = importlib.util.module_from_spec(_spec)
sys.modules["control10"] = control10   # importable by name, so worker processes can unpickle its functions
_spec.loader.exec_module(control10)


def trial_path(run_dir: Path, controller: str, cell: str, A: float, k: int) -> Path:
    return run_dir / "trials" / controller / cell / f"A{float(A):.2f}_seed{int(k)}.json"


def _atomic(path: Path, write):
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def _save_npz(path: Path, arrays):
    with open(path, "wb") as fh:
        np.savez_compressed(fh, **arrays)


def run_one(job):
    """One trial in a worker process; always writes its result file."""
    import torch
    torch.set_num_threads(1)
    from sz.closed_loop import run_trial
    from sz.control import LQRController, design_lqr
    from sz.model import make_params

    (controller, cell, A, k, theta_hat, ident, ccfg, R, thr, bp_none, run_dir, commit, save) = job
    run_dir = Path(run_dir)
    jpath = trial_path(run_dir, controller, cell, A, k)
    jpath.parent.mkdir(parents=True, exist_ok=True)
    rec = {"controller": controller, "cell": cell, "A": float(A), "seed": int(k), "R": float(R),
           "git_commit": commit, **(ident or {})}
    plant = make_params(A=float(A))
    tcfg = {**ccfg["trial"], "p_bar": ccfg["p_bar"], "sigma": ccfg["sigma"], "estimator": ccfg["estimator"]}
    s_in, s_obs = control10._seeds(ccfg, A, k)
    out = None
    try:
        if controller == "none":
            out = run_trial(plant, "none", tcfg, s_in, s_obs)
            rec["status"] = "ok"
        else:
            model = dict(plant)
            if controller != "oracle":
                if theta_hat is None or not all(np.isfinite(v) for v in theta_hat.values()):
                    rec.update({"status": "no_model", "error": "no finite estimate", "success": False})
                    out = None
                else:
                    model.update({n: float(v) for n, v in theta_hat.items()})
            if rec.get("status") != "no_model":
                try:
                    d = design_lqr(model, float(ccfg["p_bar"]), float(R), float(ccfg["lqr"]["q_state"]),
                                   float(ccfg["lqr"]["u_max"]))
                except Exception as e:
                    rec.update({"status": "design_failed", "error": f"{type(e).__name__}: {e}", "success": False})
                    d = None
                if d is not None:
                    rec.update({"model_n_fixed_points": d["n_fixed_points"], "model_rho_closed": d["rho_closed"],
                                "model_stable": d["stable"], "model_x_star": d["x_star"].tolist(),
                                "theta_model": {n: float(model[n]) for n in ("A", "B")}})
                    out = run_trial(plant, "lqr", tcfg, s_in, s_obs, model_theta=model,
                                    controller=LQRController(d))
                    rec["status"] = "ok"
        if out is not None:
            rec.update(control10.trial_metrics(out, ccfg, thr, bp_none if controller != "none" else None))
            if controller == "none":
                rec["band_power_final"] = float(rec["band_power_final"])
    except Exception as e:
        rec.update({"status": "error", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(),
                    "success": False})
        out = None
    rec["finished_at"] = datetime.now().isoformat(timespec="seconds")
    if save and out is not None:
        _atomic(jpath.with_name(jpath.name[:-5] + ".npz"),
                lambda p: _save_npz(p, {"y_clean": out["y_clean"].astype(np.float32),
                                        "u": out["u"].astype(np.float32)}))
    _atomic(jpath, lambda p: p.write_text(json.dumps(rec, indent=1), encoding="utf-8"))
    return rec


def run_jobs(jobs, workers, label):
    if not jobs:
        return
    t0 = time.time()
    print(f"  {label}: {len(jobs)} trials on {workers} worker(s)")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if i % 10 == 0 or i == len(jobs) or r["status"] != "ok":
                el = time.time() - t0
                tag = r["status"] if r["status"] != "ok" else ("success" if r["success"] else "no success")
                print(f"    [{i}/{len(jobs)}] {r['controller']} {r['cell']} A{r['A']:.2f} seed{r['seed']}: {tag} "
                      f"({el / 60:.1f} min, about {el / i * (len(jobs) - i) / 60:.0f} min left)")


def collect(run_dir: Path):
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((run_dir / "trials").glob("*/*/*.json"))]
    if not rows:
        return rows
    skip = ("traceback", "model_x_star", "theta_model", "theta_hat", "theta_true")
    flat = [{**{c: v for c, v in r.items() if c not in skip},
             **{f"model_{n}": v for n, v in (r.get("theta_model") or {}).items()},
             **{f"hat_{n}": v for n, v in (r.get("theta_hat") or {}).items()}} for r in rows]
    keys = []
    for r in flat:
        for c in r:
            if c not in keys:
                keys.append(c)
    with (run_dir / "trials.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(flat)
    return rows


def print_table(rows, cells, methods):
    def rate(rs):
        return f"{sum(bool(r.get('success')) for r in rs)}/{len(rs)}" if rs else "-"
    print(f"{'cell':<14}" + "".join(f"{m:>12}" for m in methods))
    for c in cells:
        print(f"{c:<14}" + "".join(f"{rate([r for r in rows if r['cell'] == c and r['controller'] == m]):>12}"
                                   for m in methods))
    for ref in ("oracle", "none"):
        rs = [r for r in rows if r["controller"] == ref]
        print(f"{ref:<14}{rate(rs):>12}")
    bad = [r for r in rows if r.get("status") != "ok"]
    if bad:
        print(f"Not run normally: {len(bad)} ({', '.join(sorted({r['status'] for r in bad}))})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "integration.yaml"))
    parser.add_argument("--resume", default=None, help="existing integration run folder to continue")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--cells", nargs="+", default=None, help="subset of sweep cells (default: all)")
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
    set_seed(cfg["seed"])
    sweep = REPO_ROOT / cfg["sweep_dir"]
    scfg = load_config(sweep / "config.yaml")
    all_cells = list(scfg["cells"])
    cells = args.cells or all_cells
    for c in cells:
        if c not in all_cells:
            raise SystemExit(f"Unknown cell {c!r}; sweep cells are {all_cells}")
    methods = list(cfg["methods"])
    if not args.resume:
        run_dir = make_run_dir({**cfg, "control_config": ccfg})
    if args.collect_only:
        print_table(collect(run_dir), all_cells, methods)
        return
    workers = args.workers or int(cfg["n_workers"])
    R = float(cfg["R"])
    commit = git_commit()
    save = bool(cfg["save_traces"])
    As, ks = [float(a) for a in cfg["A_values"]], [int(k) for k in cfg["seed_indices"]]
    print(f"Integration -> {run_dir}")

    # thresholds from healthy trials, as in T5
    tpath = run_dir / "thresholds.json"
    if tpath.exists():
        thr = json.loads(tpath.read_text(encoding="utf-8"))
    else:
        A_h = float(ccfg["A_healthy"])
        tun = [int(k) for k in ccfg["seeds"]["tuning"]]
        res = control10.run_pool([(("healthy", A_h, k), ccfg, A_h, k, "none", None, None) for k in tun], workers)
        hy = [res[("healthy", A_h, k)]["y_clean"] for k in tun]
        from sz import metrics as M
        mc = ccfg["metrics"]
        thr = {m: M.healthy_threshold(hy, m, 256.0, float(mc["window_s"]), float(mc["n_sd"]), mc["band_hz"])
               for m in ("band", "ll")}
        tpath.write_text(json.dumps(thr, indent=1), encoding="utf-8")
    print(f"  thresholds: band power {thr['band']:.4f}, LL {thr['ll']:.2f}")

    todo = lambda c, cell, A, k: not trial_path(run_dir, c, cell, A, k).exists()
    with (run_dir / "invocations.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"started_at": datetime.now().isoformat(timespec="seconds"), "git_commit": commit,
                             "cells": cells, "workers": workers}) + "\n")

    # references: no stimulation, then the oracle (needs the no-stimulation band power for depth)
    run_jobs([("none", "-", A, k, None, None, ccfg, R, thr, None, str(run_dir), commit, save)
              for A in As for k in ks if todo("none", "-", A, k)], workers, "no stimulation")
    bp_none = {}
    for A in As:
        for k in ks:
            r = json.loads(trial_path(run_dir, "none", "-", A, k).read_text(encoding="utf-8"))
            bp_none[(A, k)] = r["band_power_final"]
    run_jobs([("oracle", "-", A, k, None, None, ccfg, R, thr, bp_none[(A, k)], str(run_dir), commit, save)
              for A in As for k in ks if todo("oracle", "-", A, k)], workers, "oracle")

    # identified-model controllers
    jobs = []
    for cell in cells:
        for m in methods:
            for A in As:
                for k in ks:
                    if not todo(m, cell, A, k):
                        continue
                    f = sweep / "fits" / cell / m / f"A{A:.2f}_seed{k}.json"
                    fit = json.loads(f.read_text(encoding="utf-8"))
                    ident = {"fit_status": fit.get("status"), "fit_converged": fit.get("converged"),
                             "fit_relerr_mean": fit.get("relerr_mean"),
                             **{f"fit_relerr_{n}": fit.get(f"relerr_{n}") for n in (fit.get("theta_hat") or {})},
                             "theta_hat": fit.get("theta_hat"), "theta_true": fit.get("theta_true")}
                    th = fit.get("theta_hat") if fit.get("status") == "ok" else None
                    jobs.append((m, cell, A, k, th, ident, ccfg, R, thr, bp_none[(A, k)], str(run_dir), commit, save))
    run_jobs(jobs, workers, "identified-model controllers")

    rows = collect(run_dir)
    print_table(rows, all_cells, methods)
    print(f"Results: {run_dir / 'trials.csv'}")


if __name__ == "__main__":
    main()
