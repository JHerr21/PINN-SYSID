"""T4.1: H1 sweep runner, PINN vs joint UKF over conditions x seeds, resumable.

Every (cell, A value, seed index, method) is one fit through
sz.identify.identify. Each finished fit is written at once to its own files
    fits/<cell>/<method>/A<A>_seed<k>.json   result (see below)
    fits/<cell>/<method>/A<A>_seed<k>.npz    x_hat (float32), and the PINN's loss
                                             history or the UKF's parameter trace
(written to a temporary name and renamed, so a stopped run never leaves a
half-written result). A rerun with --resume <run folder> skips every fit
whose .json exists, so a stopped sweep continues where it left off.

Failures are recorded, not dropped: a fit whose method reports a breakdown
is saved with status "failed", and a fit that raises an exception is saved
with status "error" and its traceback. Both stay in runs.csv. To retry
them, delete their .json files and resume.

PINN and UKF fits can run at the same time from two processes writing to
the same run folder, e.g. the PINN on the GPU and the UKF on the CPU:
    python experiments/09_sweep.py --methods pinn
    python experiments/09_sweep.py --methods ukf --resume results/sweep_seed0_<stamp>
Each invocation is logged in invocations.jsonl (time, git commit, cells,
methods, workers). At the end of each invocation, every result in the
folder is collected into runs.csv.

Result fields: cell, method, dataset, data_cell, A_true, seed_index,
input, offset, status (ok / failed / error), error, init, signs,
theta_true and theta_hat (estimated parameters), relerr_<name>,
relerr_mean, converged, state_nrmse (6 values), runtime_s, the PINN's
lbfgs_ok and device, git_commit, finished_at.

Usage:
    python experiments/09_sweep.py [--config configs/sweep.yaml]
        [--resume RUN_DIR] [--cells nominal snr_0dB ...] [--methods pinn ukf]
        [--workers N] [--collect-only]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

from sz.config import load_config
from sz.identify import estimated_parameters
from sz.runs import REPO_ROOT, git_commit, make_run_dir, set_seed


def dataset_name(A: float, k: int) -> str:
    return f"A{float(A):.2f}_seed{int(k)}"


def fit_paths(run_dir: Path, cell: str, method: str, name: str):
    d = run_dir / "fits" / cell / method
    return d / f"{name}.json", d / f"{name}.npz"


def build_jobs(cfg, cells, methods):
    """All (cell, method, A, k) fits, in cell order then dataset then method."""
    jobs = []
    for cell in cells:
        for A in cfg["A_values"]:
            for k in cfg["seed_indices"]:
                for m in methods:
                    jobs.append((cell, m, float(A), int(k)))
    return jobs


def _atomic_write(path: Path, write):
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def _save_npz(path: Path, arrays) -> None:
    with open(path, "wb") as fh:          # closed before the rename (needed on Windows)
        np.savez_compressed(fh, **arrays)


def run_fit(job, cfg, method_cfg, estimated, run_dir_str, commit, save_states):
    """One fit; always writes a result file. Runs in a worker process."""
    import torch
    from sz.data import load_dataset
    from sz.identify import identify
    from sz.metrics import converged, relative_errors, state_nrmse

    if job[1] == "ukf":
        torch.set_num_threads(1)
    cell, method, A, k = job
    cc = cfg["cells"][cell]
    run_dir = Path(run_dir_str)
    name = dataset_name(A, k)
    jpath, npath = fit_paths(run_dir, cell, method, name)
    jpath.parent.mkdir(parents=True, exist_ok=True)
    rec = {"cell": cell, "method": method, "dataset": name, "data_cell": cc["data"],
           "A_true": A, "seed_index": k, "input": cc["input"], "offset": float(cc["offset"]),
           "git_commit": commit}
    arrays_out = {}
    try:
        arrays, meta = load_dataset(REPO_ROOT / cfg["data_dir"] / cc["data"] / name)
        res = identify((arrays, meta), {
            "method": method, method: method_cfg, "estimated": estimated,
            "init": {"offset": float(cc["offset"]), "seed": int(cfg["init_seed"])},
            "input": cc["input"], "seed": int(cfg["seed"]),
        })
        truth = {n: float(meta["theta_true"][n]) for n in estimated}
        ok = bool(res.info["ok"])
        rel = relative_errors(res.theta_hat, truth, estimated)
        nr = state_nrmse(res.x_hat, arrays["x"]) if ok else np.full(6, np.nan)
        rec.update({
            "status": "ok" if ok else "failed", "error": res.info.get("error"),
            "init": res.info["init"], "signs": res.info["signs"],
            "theta_true": truth, "theta_hat": {n: float(v) for n, v in res.theta_hat.items()},
            **{f"relerr_{n}": float(rel[n]) for n in estimated},
            "relerr_mean": float(rel["mean"]), "converged": bool(ok and converged(rel)),
            "state_nrmse": [float(v) for v in nr], "runtime_s": float(res.runtime),
        })
        if method == "pinn":
            rec.update({"lbfgs_ok": bool(res.info["lbfgs_ok"]), "device": res.info["device"]})
            h = res.info["history"]
            for key in ("iter", "total", "data", "physics", "continuity", "w_physics", *estimated):
                arrays_out[f"history_{key}"] = np.asarray(h[key])
        else:
            arrays_out["theta_trace"] = np.asarray(res.info["theta_trace"])
        if save_states:
            arrays_out["x_hat"] = np.asarray(res.x_hat, dtype=np.float32)
    except Exception as e:                      # recorded, not dropped
        rec.update({"status": "error", "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc(), "converged": False})
    rec["finished_at"] = datetime.now().isoformat(timespec="seconds")

    if arrays_out:
        _atomic_write(npath, lambda p: _save_npz(p, arrays_out))
    _atomic_write(jpath, lambda p: p.write_text(json.dumps(rec, indent=1), encoding="utf-8"))
    return rec


def collect(run_dir: Path, estimated) -> list:
    """Gather every result in the run folder into runs.csv."""
    rows = []
    for f in sorted((run_dir / "fits").glob("*/*/*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        row = {k: r.get(k) for k in ("cell", "method", "dataset", "data_cell", "A_true", "seed_index",
                                     "input", "offset", "status", "converged")}
        for n in estimated:
            row[f"init_{n}"] = (r.get("init") or {}).get(n)
            row[f"true_{n}"] = (r.get("theta_true") or {}).get(n)
            row[f"hat_{n}"] = (r.get("theta_hat") or {}).get(n)
            row[f"relerr_{n}"] = r.get(f"relerr_{n}")
        row["relerr_mean"] = r.get("relerr_mean")
        nr = r.get("state_nrmse") or [None] * 6
        for i in range(6):
            row[f"nrmse_y{i}"] = nr[i]
        row.update({"runtime_s": r.get("runtime_s"), "lbfgs_ok": r.get("lbfgs_ok"),
                    "error": r.get("error"), "git_commit": r.get("git_commit"),
                    "finished_at": r.get("finished_at")})
        rows.append(row)
    if rows:
        with (run_dir / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    return rows


def print_progress(rows, cells, methods, n_per_cell):
    print(f"{'cell':<14}" + "".join(f"{m + ' done/conv/fail':>22}" for m in methods))
    for c in cells:
        line = f"{c:<14}"
        for m in methods:
            rs = [r for r in rows if r["cell"] == c and r["method"] == m]
            done = len(rs)
            conv = sum(bool(r["converged"]) for r in rs)
            bad = sum(r["status"] != "ok" for r in rs)
            line += f"{f'{done}/{n_per_cell}  {conv}  {bad}':>22}"
        print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "sweep.yaml"))
    parser.add_argument("--resume", default=None, help="existing sweep run folder to continue")
    parser.add_argument("--cells", nargs="+", default=None, help="subset of cells (default: all)")
    parser.add_argument("--methods", nargs="+", default=None, help="subset of methods (default: all)")
    parser.add_argument("--workers", type=int, default=None, help="worker processes (default: per method, from config)")
    parser.add_argument("--collect-only", action="store_true", help="only rebuild runs.csv")
    args = parser.parse_args()

    if args.resume:
        run_dir = Path(args.resume)
        if not run_dir.is_absolute():
            run_dir = REPO_ROOT / run_dir
        cfg = load_config(run_dir / "config.yaml")   # the run's own config, so a resume can't change it
    else:
        cfg = load_config(args.config)
    set_seed(cfg["seed"])
    cells = args.cells or list(cfg["cells"])
    methods = args.methods or list(cfg["methods"])
    for c in cells:
        if c not in cfg["cells"]:
            raise SystemExit(f"Unknown cell {c!r}; cells are {list(cfg['cells'])}")
    for m in methods:
        if m not in cfg["methods"]:
            raise SystemExit(f"Unknown method {m!r}; methods are {cfg['methods']}")
    estimated = list(cfg["estimated"]) if args.resume else estimated_parameters()

    if not args.resume:
        method_cfgs = {m: load_config(REPO_ROOT / cfg[m]) for m in cfg["methods"]}
        run_dir = make_run_dir({**cfg, "method_configs": method_cfgs, "estimated": estimated})
    else:
        method_cfgs = cfg["method_configs"]
    if args.collect_only:
        rows = collect(run_dir, estimated)
        print_progress(rows, list(cfg["cells"]), list(cfg["methods"]), len(cfg["A_values"]) * len(cfg["seed_indices"]))
        return

    # Datasets present?
    missing = sorted({str(REPO_ROOT / cfg["data_dir"] / cfg["cells"][c]["data"] / dataset_name(A, k))
                      for c in cells for A in cfg["A_values"] for k in cfg["seed_indices"]
                      if not (REPO_ROOT / cfg["data_dir"] / cfg["cells"][c]["data"]
                              / f"{dataset_name(A, k)}.npz").exists()})
    if missing:
        raise SystemExit(f"{len(missing)} datasets missing (run experiments/03_datasets.py), e.g. {missing[:3]}")

    commit = git_commit()
    jobs = [j for j in build_jobs(cfg, cells, methods) if not fit_paths(run_dir, j[0], j[1], dataset_name(j[2], j[3]))[0].exists()]
    n_total = len(build_jobs(cfg, cells, methods))
    with (run_dir / "invocations.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"started_at": datetime.now().isoformat(timespec="seconds"), "git_commit": commit,
                             "cells": cells, "methods": methods, "workers": args.workers,
                             "to_run": len(jobs), "already_done": n_total - len(jobs)}) + "\n")
    print(f"Sweep -> {run_dir}\n  {n_total} fits selected, {n_total - len(jobs)} already done, {len(jobs)} to run")

    t0, done = time.time(), 0
    for m in methods:
        mj = [j for j in jobs if j[1] == m]
        if not mj:
            continue
        workers = args.workers or int(cfg["workers"][m])
        print(f"  {m}: {len(mj)} fits on {workers} worker(s)")
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_fit, j, cfg, method_cfgs[m], estimated, str(run_dir), commit,
                              bool(cfg["save_states"])) for j in mj]
            for f in as_completed(futs):
                r = f.result()
                done += 1
                el = time.time() - t0
                tag = r["status"] if r["status"] != "ok" else ("converged" if r["converged"] else "not converged")
                err = f"  mean rel. error {r['relerr_mean']:.1%}" if r.get("relerr_mean") is not None else ""
                print(f"  [{done}/{len(jobs)}] {r['cell']} {r['method']} {r['dataset']}: {tag}{err}  "
                      f"({el / 60:.1f} min, about {el / done * (len(jobs) - done) / 60:.0f} min left)")

    rows = collect(run_dir, estimated)
    print_progress(rows, list(cfg["cells"]), list(cfg["methods"]), len(cfg["A_values"]) * len(cfg["seed_indices"]))
    print(f"Results: {run_dir / 'runs.csv'}")


if __name__ == "__main__":
    main()
