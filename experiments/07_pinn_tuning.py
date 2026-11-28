"""T3.2: tune the PINN on held-out seeds, with the same budget as the UKF.

Every grid combination of (w_physics, lr_theta, adam_iters) is run through
sz.identify on every held-out dataset (configs/datasets_tuning.yaml, seed
indices 10-12, never used by the H1 sweep); all other settings come from
configs/pinn.yaml. Each run gets the same initial guess it would get in the
sweep. The chosen setting has the highest convergence rate (mean relative
parameter error < 10%), with ties broken by the lowest median of the mean
relative error, the same rule as experiments/06_ukf_tuning.py. Copy it into
configs/pinn.yaml to freeze it.

Rows are appended to runs.csv as each fit finishes, so a stopped run keeps
everything finished so far.

Output (results/pinn_tuning_seed<seed>_<stamp>/):
    config.yaml, meta.json   run settings, git commit, seeds
    runs.csv                 one row per (setting, dataset)
    summary.md               one row per setting, best first
    metrics.json             per-setting summary and the chosen setting

Usage:
    python experiments/03_datasets.py --config configs/datasets_tuning.yaml   # once
    python experiments/07_pinn_tuning.py --config configs/pinn_tuning.yaml
"""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sz.config import load_config
from sz.identify import estimated_parameters, identify
from sz.metrics import converged, relative_errors, state_nrmse
from sz.runs import REPO_ROOT, make_run_dir, set_seed

KEYS = ("w_physics", "lr_theta", "adam_iters")


def run_one(job):
    """One (setting, dataset) fit. Runs in a worker process."""
    from sz.data import load_dataset
    path, pinn_cfg, init_cfg, estimated, seed = job
    arrays, meta = load_dataset(path)
    res = identify((arrays, meta), {"method": "pinn", "pinn": pinn_cfg, "init": init_cfg,
                                    "estimated": estimated, "seed": seed})
    rel = relative_errors(res.theta_hat, meta["theta_true"], estimated)
    nr = state_nrmse(res.x_hat, arrays["x"])
    h = res.info["history"]
    row = {k: pinn_cfg[k] for k in KEYS}
    row.update({"dataset": Path(path).name, "A_true": meta["theta_true"]["A"], "ok": bool(res.info["ok"]),
                "lbfgs_ok": bool(res.info["lbfgs_ok"]), "converged": converged(rel),
                "runtime_s": res.runtime, "device": res.info["device"],
                "final_data": h["data"][-1], "final_physics": h["physics"][-1],
                "final_continuity": h["continuity"][-1]})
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
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "pinn_tuning.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    data_dir = REPO_ROOT / cfg["data_dir"]
    paths = sorted(str(f.with_suffix("")) for f in data_dir.glob("*.npz"))
    if not paths:
        raise SystemExit(f"No datasets in {data_dir}. Run experiments/03_datasets.py "
                         "--config configs/datasets_tuning.yaml first.")
    base = load_config(REPO_ROOT / cfg["base"])
    estimated = estimated_parameters()
    settings = []
    for w, lr, it in itertools.product(cfg["w_physics"], cfg["lr_theta"], cfg["adam_iters"]):
        s = copy.deepcopy(base)
        s.update({"w_physics": float(w), "lr_theta": float(lr), "adam_iters": int(it)})
        settings.append(s)
    jobs = [(p, s, cfg["init"], estimated, int(cfg["seed"])) for s in settings for p in paths]
    run_dir = make_run_dir(cfg)
    print(f"{len(settings)} settings x {len(paths)} datasets = {len(jobs)} PINN fits -> {run_dir}")

    t0 = time.time()
    rows = []
    csv_path = run_dir / "runs.csv"
    with ProcessPoolExecutor(max_workers=int(cfg["n_workers"])) as ex:
        for i, row in enumerate(ex.map(run_one, jobs), 1):
            rows.append(row)
            new = not csv_path.exists()
            with csv_path.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if new:
                    w.writeheader()
                w.writerow(row)
            el = time.time() - t0
            print(f"  {i}/{len(jobs)} fits ({el:.0f} s, about {el / i * (len(jobs) - i) / 60:.0f} min left)")

    summary = []
    for s in settings:
        rs = [r for r in rows if all(r[k] == s[k] for k in KEYS)]
        err = np.array([r["relerr_mean"] if np.isfinite(r["relerr_mean"]) else np.inf for r in rs])
        summary.append({
            **{k: s[k] for k in KEYS},
            "n": len(rs),
            "convergence_rate": float(np.mean([r["converged"] for r in rs])),
            "median_relerr": float(np.median(err)),
            "mean_relerr_converged": float(np.mean([r["relerr_mean"] for r in rs if r["converged"]]))
            if any(r["converged"] for r in rs) else float("nan"),
            "mean_runtime_s": float(np.mean([r["runtime_s"] for r in rs])),
        })
    summary.sort(key=lambda d: (-d["convergence_rate"], d["median_relerr"]))
    best = summary[0]

    with (run_dir / "summary.md").open("w", encoding="utf-8") as f:
        f.write("| w_physics | lr_theta | adam_iters | converged | median rel. error | "
                "mean rel. error (converged) | mean runtime (s) |\n|---|---|---|---|---|---|---|\n")
        for d in summary:
            f.write(f"| {d['w_physics']:g} | {d['lr_theta']:g} | {d['adam_iters']} | "
                    f"{d['convergence_rate']:.0%} | {d['median_relerr']:.4f} | "
                    f"{d['mean_relerr_converged']:.4f} | {d['mean_runtime_s']:.0f} |\n")
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump({"best": best, "settings": summary, "datasets": [Path(p).name for p in paths]}, f, indent=2)

    print(f"Best: w_physics={best['w_physics']:g}, lr_theta={best['lr_theta']:g}, "
          f"adam_iters={best['adam_iters']} (converged {best['convergence_rate']:.0%}, "
          f"median rel. error {best['median_relerr']:.4f})")
    print(f"Freeze it in configs/pinn.yaml. Table: {run_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
