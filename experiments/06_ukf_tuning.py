"""T3.3: tune the joint UKF's alpha and process noise Q on held-out seeds.

Every grid combination of (alpha, q_state, q_param) is run through
sz.identify on every held-out dataset (configs/datasets_tuning.yaml, seed
indices 10-12, never used by the H1 sweep). Each run gets the same initial
guess it would get in the sweep. The chosen setting has the highest
convergence rate (mean relative parameter error < 10%), with ties broken by
the lowest median of the mean relative error. Copy it into configs/ukf.yaml
to freeze it.

Output (results/ukf_tuning_seed<seed>_<stamp>/):
    config.yaml, meta.json   run settings, git commit, seeds
    runs.csv                 one row per (setting, dataset)
    summary.md               one row per setting, best first
    metrics.json             per-setting summary and the chosen setting

Usage:
    python experiments/03_datasets.py --config configs/datasets_tuning.yaml   # once
    python experiments/06_ukf_tuning.py --config configs/ukf_tuning.yaml
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from sz.config import load_config
from sz.identify import estimated_parameters, identify
from sz.metrics import converged, relative_errors, state_nrmse
from sz.runs import REPO_ROOT, make_run_dir, set_seed


def run_one(job):
    """One (setting, dataset) fit. Runs in a worker process."""
    torch.set_num_threads(1)
    from sz.data import load_dataset
    path, ukf_cfg, init_cfg, estimated = job
    arrays, meta = load_dataset(path)
    res = identify((arrays, meta), {"method": "ukf", "ukf": ukf_cfg, "init": init_cfg, "estimated": estimated})
    rel = relative_errors(res.theta_hat, meta["theta_true"], estimated)
    ok = bool(res.info["ok"])
    nr = state_nrmse(res.x_hat, arrays["x"]) if ok else np.full(6, np.nan)
    row = {"alpha": ukf_cfg["alpha"], "q_state": ukf_cfg["q_state"], "q_param": ukf_cfg["q_param"],
           "dataset": Path(path).name, "A_true": meta["theta_true"]["A"], "ok": ok,
           "converged": converged(rel) if ok else False, "runtime_s": res.runtime}
    for n in estimated:
        row[f"init_{n}"] = res.info["init"][n]
        row[f"hat_{n}"] = res.theta_hat[n]
        row[f"relerr_{n}"] = rel[n]
    row["relerr_mean"] = rel["mean"]
    for i in range(6):
        row[f"nrmse_y{i}"] = float(nr[i])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "ukf_tuning.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    data_dir = REPO_ROOT / cfg["data_dir"]
    paths = sorted(str(f.with_suffix("")) for f in data_dir.glob("*.npz"))
    if not paths:
        raise SystemExit(f"No datasets in {data_dir}. Run experiments/03_datasets.py "
                         "--config configs/datasets_tuning.yaml first.")
    estimated = estimated_parameters()
    settings = [
        {"alpha": float(a), "q_state": float(qs), "q_param": float(qp), "beta": float(cfg["beta"]),
         "kappa": float(cfg["kappa"]), "p0_log_sd": float(cfg["p0_log_sd"])}
        for a, qs, qp in itertools.product(cfg["alpha"], cfg["q_state"], cfg["q_param"])
    ]
    jobs = [(p, s, cfg["init"], estimated) for s in settings for p in paths]
    run_dir = make_run_dir(cfg)
    print(f"{len(settings)} settings x {len(paths)} datasets = {len(jobs)} UKF runs -> {run_dir}")

    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=int(cfg["n_workers"])) as ex:
        for i, row in enumerate(ex.map(run_one, jobs), 1):
            rows.append(row)
            if i % 25 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} runs ({time.time() - t0:.0f} s)")

    with (run_dir / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    summary = []
    for s in settings:
        rs = [r for r in rows if (r["alpha"], r["q_state"], r["q_param"]) == (s["alpha"], s["q_state"], s["q_param"])]
        err = np.array([r["relerr_mean"] if r["ok"] else np.inf for r in rs])
        summary.append({
            "alpha": s["alpha"], "q_state": s["q_state"], "q_param": s["q_param"],
            "n": len(rs), "n_ok": int(sum(r["ok"] for r in rs)),
            "convergence_rate": float(np.mean([r["converged"] for r in rs])),
            "median_relerr": float(np.median(err)),
            "mean_relerr_converged": float(np.mean([r["relerr_mean"] for r in rs if r["converged"]]))
            if any(r["converged"] for r in rs) else float("nan"),
        })
    summary.sort(key=lambda d: (-d["convergence_rate"], d["median_relerr"]))
    best = summary[0]

    with (run_dir / "summary.md").open("w", encoding="utf-8") as f:
        f.write("| alpha | q_state | q_param | converged | median rel. error | mean rel. error (converged) | ok |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for d in summary:
            f.write(f"| {d['alpha']:g} | {d['q_state']:g} | {d['q_param']:g} | "
                    f"{d['convergence_rate']:.0%} | {d['median_relerr']:.4f} | "
                    f"{d['mean_relerr_converged']:.4f} | {d['n_ok']}/{d['n']} |\n")
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump({"best": best, "settings": summary, "datasets": [Path(p).name for p in paths]}, f, indent=2)

    print(f"Best: alpha={best['alpha']:g}, q_state={best['q_state']:g}, q_param={best['q_param']:g} "
          f"(converged {best['convergence_rate']:.0%}, median rel. error {best['median_relerr']:.4f})")
    print(f"Freeze it in configs/ukf.yaml. Table: {run_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
