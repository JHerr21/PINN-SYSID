"""T3.4-T3.5: run both identification methods on the nominal cell (Gate 2).

Both methods go through the common interface sz.identify.identify on the
same datasets with the same starting points. Gate 2 passes for a method
when it recovers the estimated parameters within 10% (mean relative error)
on every nominal dataset run here.

Output (results/nominal_seed<seed>_<stamp>/):
    config.yaml, meta.json   run settings (with both method configs), git commit, seeds
    runs.csv                 one row per (method, dataset)
    metrics.json             per-run errors, hidden-state NRMSE, runtime, and the Gate 2 verdict
    estimates.npz            x_hat per run (key <method>_<dataset>), and the UKF's
                             filtered parameter trace (<method>_<dataset>_theta_trace)

Usage:
    python experiments/08_nominal.py --config configs/nominal.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sz.config import load_config
from sz.data import load_dataset
from sz.identify import estimated_parameters, identify
from sz.metrics import CONVERGED_TOL, converged, relative_errors, state_nrmse
from sz.runs import REPO_ROOT, make_run_dir, set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "nominal.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    method_cfgs = {m: load_config(REPO_ROOT / cfg[m]) for m in cfg["methods"]}
    estimated = estimated_parameters()
    data_dir = REPO_ROOT / cfg["data_dir"]
    datasets = [data_dir / f"A{float(a):.2f}_seed{int(k)}" for a in cfg["A_values"] for k in cfg["seed_indices"]]
    missing = [d for d in datasets if not d.with_name(d.name + ".npz").exists()]
    if missing:
        raise SystemExit(f"Missing datasets (run experiments/03_datasets.py): {[str(m) for m in missing]}")

    run_dir = make_run_dir({**cfg, "method_configs": method_cfgs, "estimated": estimated})
    print(f"{len(cfg['methods'])} methods x {len(datasets)} datasets -> {run_dir}")

    rows, arrays_out, runs = [], {}, []
    for ds in datasets:
        arrays, meta = load_dataset(ds)
        for m in cfg["methods"]:
            res = identify((arrays, meta), {"method": m, m: method_cfgs[m], "init": cfg["init"],
                                            "estimated": estimated, "seed": int(cfg["seed"])})
            rel = relative_errors(res.theta_hat, meta["theta_true"], estimated)
            ok = bool(res.info["ok"])
            nr = state_nrmse(res.x_hat, arrays["x"]) if ok else np.full(6, np.nan)
            conv = converged(rel) if ok else False
            row = {"method": m, "dataset": ds.name, "A_true": meta["theta_true"]["A"],
                   "seed_index": meta["seed_index"], "ok": ok, "converged": conv, "runtime_s": res.runtime}
            for n in estimated:
                row[f"init_{n}"] = res.info["init"][n]
                row[f"true_{n}"] = meta["theta_true"][n]
                row[f"hat_{n}"] = res.theta_hat[n]
                row[f"relerr_{n}"] = rel[n]
            row["relerr_mean"] = rel["mean"]
            for i in range(6):
                row[f"nrmse_y{i}"] = float(nr[i])
            rows.append(row)
            runs.append({**row, "nrmse": nr.tolist(),
                         **({"lbfgs_ok": res.info["lbfgs_ok"], "device": res.info["device"]} if m == "pinn"
                            else {"error": res.info["error"]})})
            arrays_out[f"{m}_{ds.name}"] = res.x_hat
            if m == "ukf":
                arrays_out[f"{m}_{ds.name}_theta_trace"] = res.info["theta_trace"]
            hats = ", ".join(f"{n} {res.theta_hat[n]:.3f} ({rel[n]:+.1%})" for n in estimated)
            print(f"  {m:4s} {ds.name}: {hats}  mean {rel['mean']:.1%}  "
                  f"{'converged' if conv else 'NOT converged'}  {res.runtime:.0f} s")

    with (run_dir / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    np.savez_compressed(run_dir / "estimates.npz", **arrays_out)

    gate2 = {}
    for m in cfg["methods"]:
        rs = [r for r in rows if r["method"] == m]
        gate2[m] = {"pass": all(r["converged"] for r in rs),
                    "n_converged": int(sum(r["converged"] for r in rs)), "n": len(rs),
                    "mean_runtime_s": float(np.mean([r["runtime_s"] for r in rs]))}
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump({"tolerance": CONVERGED_TOL, "gate2": gate2, "runs": runs}, f, indent=2)

    for m, g in gate2.items():
        print(f"Gate 2, {m}: {'PASS' if g['pass'] else 'FAIL'} "
              f"({g['n_converged']}/{g['n']} within {CONVERGED_TOL:.0%}; mean fit time {g['mean_runtime_s']:.0f} s)")


if __name__ == "__main__":
    main()
