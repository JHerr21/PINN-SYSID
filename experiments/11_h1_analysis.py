"""T4.3: H1 analysis - errors, CIs, paired tests and figures F3-F5.

Reads a finished sweep (experiments/09_sweep.py: runs.csv and the per-fit
results) and computes, per cell and method, pooled over A and per regime
(healthy / seizure, configs/h1_analysis.yaml):
    relative parameter error   per parameter and their mean: bootstrap 95% CI on the
                               mean (2000 resamples), plus the median
    convergence rate           mean relative error < 10%, Wilson 95% interval
    hidden-state error         per-state NRMSE: bootstrap 95% CI on the mean
    computation time           wall-clock per fit: median, IQR, and bootstrap CI on the
                               mean; labeled with the hardware each method ran on (the
                               PINN's device is read from its fit results; the UKF runs
                               on the CPU) - the sweep did not use the same hardware for
                               both methods, a deviation from the plan's metric
PINN vs UKF: a two-sided Wilcoxon signed-rank test on the paired mean
relative errors (same dataset, same start) in every cell x regime, Holm
correction over all of those tests, and the median paired difference
(PINN - UKF) as the effect size. Verdict per test: "PINN lower error" or
"UKF lower error" when the Holm-adjusted p < alpha, otherwise "no
difference" (null results are reported, not dropped).

Output (results/h1_analysis_seed<seed>_<stamp>/):
    config.yaml, meta.json   run settings, git commit, seeds
    h1_analysis.json         every number above (the figures are drawn from it)
    summary.csv              one row per (cell, regime, method)
    tests.csv                one row per (cell, regime) test
    h1_summary.md            the two tables, for the report
    F3.png, F4.png, F5.png

Usage:
    python experiments/11_h1_analysis.py --config configs/h1_analysis.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sz.config import load_config
from sz.data import load_dataset
from sz.integrate import FS_OBS
from sz.metrics import CONVERGED_TOL, state_nrmse
from sz.plots import CELL_LABELS, plot_f3, plot_f4, plot_f5
from sz.runs import REPO_ROOT, make_run_dir, set_seed
from sz.stats import bootstrap_mean_ci, holm, wilcoxon_paired, wilson_interval

METHODS = ("pinn", "ukf")


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def describe(rows, estimated, n_boot, level, rng):
    """Every per-method statistic for one group of fit rows."""
    out = {"n": len(rows)}
    for key in [f"relerr_{n}" for n in estimated] + ["relerr_mean"]:
        x = np.array([_f(r[key]) for r in rows])
        out[key] = {**bootstrap_mean_ci(x, n_boot, level, rng), "median": float(np.nanmedian(x))}
    k = sum(r["converged"] == "True" for r in rows)
    out["convergence"] = wilson_interval(k, len(rows), level)
    out["nrmse"] = [bootstrap_mean_ci([_f(r[f"nrmse_y{i}"]) for r in rows], n_boot, level, rng) for i in range(6)]
    t = np.array([_f(r["runtime_s"]) for r in rows])
    out["runtime"] = {"median": float(np.median(t)), "q25": float(np.quantile(t, 0.25)),
                      "q75": float(np.quantile(t, 0.75)), **{f"mean_{k}": v for k, v in
                      bootstrap_mean_ci(t, n_boot, level, rng).items() if k != "n"}}
    out["n_not_ok"] = sum(r["status"] != "ok" for r in rows)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "h1_analysis.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    rng = np.random.default_rng(int(cfg["seed"]))
    n_boot, level, alpha = int(cfg["n_boot"]), float(cfg["level"]), float(cfg["alpha"])

    sweep = REPO_ROOT / cfg["sweep_dir"]
    scfg = load_config(sweep / "config.yaml")
    smeta = json.loads((sweep / "meta.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((sweep / "runs.csv").open(encoding="utf-8")))
    estimated = list(scfg["estimated"])
    cells = list(scfg["cells"])
    n_expected = len(cells) * len(scfg["A_values"]) * len(scfg["seed_indices"]) * len(scfg["methods"])
    if len(rows) != n_expected:
        raise SystemExit(f"runs.csv has {len(rows)} rows, the sweep config gives {n_expected}; "
                         "run 09_sweep.py --resume ... --collect-only (or finish the sweep) first")
    regimes = {name: [float(a) for a in As] for name, As in cfg["regimes"].items()}

    devices = set()
    for f in (sweep / "fits").glob("*/pinn/*.json"):
        devices.add(json.loads(f.read_text(encoding="utf-8")).get("device", "unknown"))
    hardware = {"pinn": "GPU" if all(str(d).startswith("cuda") for d in devices) else ", ".join(sorted(devices)),
                "ukf": "CPU"}

    run_dir = make_run_dir({**cfg, "sweep_git_commit": smeta.get("git_commit")})
    print(f"H1 analysis of {sweep.name} ({len(rows)} fits) -> {run_dir}")

    def sel(cell=None, method=None, As=None):
        return [r for r in rows if (cell is None or r["cell"] == cell) and (method is None or r["method"] == method)
                and (As is None or float(r["A_true"]) in As)]

    by_cell, by_cell_regime = {}, {}
    for c in cells:
        by_cell[c] = {m: describe(sel(c, m), estimated, n_boot, level, rng) for m in METHODS}
        by_cell_regime[c] = {g: {m: describe(sel(c, m, As), estimated, n_boot, level, rng) for m in METHODS}
                             for g, As in regimes.items()}

    # paired tests per cell x regime, one Holm family
    tests = []
    for c in cells:
        for g, As in regimes.items():
            p_rows = {r["dataset"]: r for r in sel(c, "pinn", As)}
            u_rows = {r["dataset"]: r for r in sel(c, "ukf", As)}
            keys = sorted(set(p_rows) & set(u_rows))
            a = [_f(p_rows[k]["relerr_mean"]) for k in keys]
            b = [_f(u_rows[k]["relerr_mean"]) for k in keys]
            w = wilcoxon_paired(a, b)
            tests.append({"cell": c, "regime": g, **w,
                          "mean_diff": float(np.nanmean(np.array(a) - np.array(b))),
                          "pinn_median": float(np.nanmedian(a)), "ukf_median": float(np.nanmedian(b))})
    adj = holm([t["p"] for t in tests])
    for t, pa in zip(tests, adj):
        t["p_holm"] = float(pa)
        if pa < alpha:
            sign = t["median_diff"] if t["median_diff"] != 0 else t["mean_diff"]
            t["verdict"] = "PINN lower error" if sign < 0 else "UKF lower error"
        else:
            t["verdict"] = "no difference"

    # F4 example
    ex = cfg["example"]
    arrays, _ = load_dataset(REPO_ROOT / cfg["data_dir"] / scfg["cells"][ex["cell"]]["data"] / ex["dataset"])
    x_true = arrays["x"][0]
    x_hat, ex_nr, ex_info = {}, {}, {}
    for m in METHODS:
        base = sweep / "fits" / ex["cell"] / m          # dataset names contain dots: no with_suffix
        x_hat[m] = np.load(base / f"{ex['dataset']}.npz")["x_hat"][0].astype(np.float64)
        ex_nr[m] = state_nrmse(x_hat[m], x_true).tolist()
        r = json.loads((base / f"{ex['dataset']}.json").read_text(encoding="utf-8"))
        ex_info[m] = {"theta_hat": r["theta_hat"], "relerr_mean": r["relerr_mean"], "converged": r["converged"],
                      "stored_nrmse": r["state_nrmse"]}
    t = np.arange(x_true.shape[0]) / FS_OBS
    th_true = json.loads((sweep / "fits" / ex["cell"] / "pinn" / f"{ex['dataset']}.json").read_text(encoding="utf-8"))["theta_true"]
    title = (f"F4. Hidden states, {CELL_LABELS.get(ex['cell'], ex['cell'])}, {ex['dataset']}\n"
             f"(true A {th_true['A']:g}, B {th_true['B']:g}; PINN A {ex_info['pinn']['theta_hat']['A']:.3f}, "
             f"B {ex_info['pinn']['theta_hat']['B']:.2f}; UKF A {ex_info['ukf']['theta_hat']['A']:.3f}, "
             f"B {ex_info['ukf']['theta_hat']['B']:.2f})")

    result = {"sweep_dir": str(cfg["sweep_dir"]), "sweep_git_commit": smeta.get("git_commit"),
              "n_fits": len(rows), "status_counts": {s: sum(r["status"] == s for r in rows) for s in
                                                      sorted({r["status"] for r in rows})},
              "converged_tolerance": CONVERGED_TOL, "regimes": regimes, "hardware": hardware,
              "pinn_devices": sorted(devices), "by_cell": by_cell, "by_cell_regime": by_cell_regime,
              "tests": tests, "example": {**ex, "nrmse": ex_nr, "fits": ex_info}}
    (run_dir / "h1_analysis.json").write_text(json.dumps(result, indent=1), encoding="utf-8")

    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        head = ["cell", "regime", "method", "n"]
        for key in [f"relerr_{n}" for n in estimated] + ["relerr_mean"]:
            head += [f"{key}_mean", f"{key}_lo", f"{key}_hi", f"{key}_median"]
        head += ["convergence_rate", "convergence_lo", "convergence_hi"]
        head += [f"nrmse_y{i}_mean" for i in range(6)] + ["runtime_median_s", "runtime_q25_s", "runtime_q75_s"]
        w.writerow(head)
        for c in cells:
            for g, grp in [("all", by_cell[c])] + list(by_cell_regime[c].items()):
                for m in METHODS:
                    d = grp[m]
                    row = [c, g, m, d["n"]]
                    for key in [f"relerr_{n}" for n in estimated] + ["relerr_mean"]:
                        row += [d[key]["mean"], d[key]["lo"], d[key]["hi"], d[key]["median"]]
                    row += [d["convergence"]["rate"], d["convergence"]["lo"], d["convergence"]["hi"]]
                    row += [s["mean"] for s in d["nrmse"]] + [d["runtime"]["median"], d["runtime"]["q25"],
                                                               d["runtime"]["q75"]]
                    w.writerow(row)
    with (run_dir / "tests.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tests[0].keys()))
        w.writeheader(); w.writerows(tests)

    pct = lambda v: f"{100 * v:.1f}%"
    md = [f"# H1 analysis: {sweep.name}", "",
          f"{len(rows)} fits; mean relative error of {', '.join(estimated)}; converged = mean relative error "
          f"< {CONVERGED_TOL:.0%}. Intervals: bootstrap {level:.0%} CI on means ({n_boot} resamples), Wilson on rates. "
          f"Runtime: PINN on {hardware['pinn']}, UKF on {hardware['ukf']} (not the same hardware).", "",
          "## PINN vs UKF: paired Wilcoxon signed-rank, Holm-corrected over all cell x regime tests", "",
          "| Cell | Regime | n | PINN median | UKF median | Median diff (PINN - UKF) | p | p (Holm) | Verdict |",
          "|---|---|---|---|---|---|---|---|---|"]
    for t_ in tests:
        md.append(f"| {CELL_LABELS.get(t_['cell'], t_['cell'])} | {t_['regime']} | {t_['n']} | {pct(t_['pinn_median'])} | "
                  f"{pct(t_['ukf_median'])} | {100 * t_['median_diff']:+.2f} pts | {t_['p']:.2g} | {t_['p_holm']:.2g} | "
                  f"{t_['verdict']} |")
    md += ["", "## Per cell (all four A values)", "",
           "| Cell | Method | Mean rel. error (95% CI) | Median | Converged (95% CI) | Runtime median (IQR) |",
           "|---|---|---|---|---|---|"]
    for c in cells:
        for m in METHODS:
            d = by_cell[c][m]
            e, cv, rt = d["relerr_mean"], d["convergence"], d["runtime"]
            md.append(f"| {CELL_LABELS.get(c, c)} | {m.upper()} | {pct(e['mean'])} ({pct(e['lo'])}-{pct(e['hi'])}) | "
                      f"{pct(e['median'])} | {cv['k']}/{cv['n']} = {cv['rate']:.0%} ({cv['lo']:.0%}-{cv['hi']:.0%}) | "
                      f"{rt['median']:.0f} s ({rt['q25']:.0f}-{rt['q75']:.0f}) |")
    (run_dir / "h1_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    plot_f3(result, run_dir / "F3.png")
    plot_f4(t, x_true, x_hat, ex_nr, title, run_dir / "F4.png", window=ex.get("window_s"))
    plot_f5(result, cells, hardware, run_dir / "F5.png")

    for t_ in tests:
        print(f"  {t_['cell']:<13} {t_['regime']:<8} median diff {100 * t_['median_diff']:+6.2f} pts  "
              f"p_holm {t_['p_holm']:.2g}  {t_['verdict']}")
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    main()
