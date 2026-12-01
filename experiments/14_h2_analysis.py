"""T6.3: H2 analysis (G4, G5) and figures F6-F8.

G4 - does the better-identified model give better suppression? The PINN-,
UKF- and oracle-based LQRs (T6.1) and the two references, no stimulation
(T6.1) and T5's energy-matched open-loop pulses (same paired trials), are
ranked per metric on the main cell's 30 paired seizure trials (plan:
"controllers ranked per metric"):
    success rate             Wilson 95% interval            higher is better
    time to suppression      median with censored trials    lower is better
                             counted at the censoring time
    suppression depth        mean, bootstrap 95% CI         higher is better
    stimulation energy       mean, bootstrap 95% CI         lower is better
Success and time to suppression use the band-power measure (T5 deviation);
the line-length success rate is reported alongside. A controller that could
not be built (design_failed / no_model) counts as unsuccessful and censored.
The same metrics are tabulated for the PINN and UKF controllers of every
sweep cell.

G5 - how fast does control degrade with parameter error? The T6.2 mismatch
curve (success with Wilson interval, energy median and IQR per offset of each
parameter) with the PINN and UKF controllers of every sweep cell placed on it:
their success rates binned by signed relative error at the curve's offsets
(bin edges halfway between offsets) and their energies as individual trials.
Each PINN/UKF point also carries its error in the other parameter.

Output (results/h2_analysis_seed<seed>_<stamp>/):
    config.yaml, meta.json   run settings, git commit, seeds
    h2_analysis.json         every number above (the figures are drawn from it)
    controllers.csv          main-cell metrics and ranks per controller
    per_cell.csv             PINN and UKF metrics for every sweep cell
    h2_summary.md            the tables, for the report
    F6.png                   example trial (configs/h2_analysis.yaml), each controller
    F7.png                   success, time to suppression and energy per controller
    F8.png                   mismatch curve with the PINN and UKF controllers

Usage:
    python experiments/14_h2_analysis.py --config configs/h2_analysis.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sz.config import load_config
from sz.plots import CELL_LABELS, CONTROLLER_LABEL, CONTROLLER_ORDER, plot_f6, plot_f7, plot_f8
from sz.runs import REPO_ROOT, make_run_dir, set_seed
from sz.stats import bootstrap_mean_ci, wilson_interval

FS = 256.0


def _b(v):
    return v is True or str(v) == "True"


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def norm_row(r, on_s):
    """Common fields of a trial result (integration JSON or T5 CSV row)."""
    ok = str(r.get("status", "ok")) == "ok"
    return {"success": ok and _b(r.get("success")), "success_ll": ok and _b(r.get("success_ll")),
            "tts": _f(r["tts_s"]) if ok else on_s, "censored": _b(r.get("tts_censored")) if ok else True,
            "depth": _f(r.get("depth_pct")) if ok else float("nan"),
            "energy": _f(r.get("energy")) if ok else float("nan"), "status": r.get("status", "ok")}


def ctrl_stats(rows, n_boot, level, rng):
    n = len(rows)
    k = sum(r["success"] for r in rows)
    t = np.array([r["tts"] for r in rows])
    dep = np.array([r["depth"] for r in rows]); en = np.array([r["energy"] for r in rows])
    return {
        "n": n, "success": wilson_interval(k, n, level),
        "success_ll": wilson_interval(sum(r["success_ll"] for r in rows), n, level),
        "tts": {"median": float(np.median(t)), "q25": float(np.quantile(t, 0.25)), "q75": float(np.quantile(t, 0.75)),
                "n_censored": int(sum(r["censored"] for r in rows)), "values": t.tolist(),
                "censored": [bool(r["censored"]) for r in rows]},
        "depth": {**bootstrap_mean_ci(dep, n_boot, level, rng), "values": dep.tolist()},
        "energy": {**bootstrap_mean_ci(en, n_boot, level, rng), "median": float(np.nanmedian(en)) if np.isfinite(en).any()
                   else float("nan"), "values": en.tolist()},
        "n_not_ok": int(sum(r["status"] != "ok" for r in rows)),
    }


def rank(stats):
    """Rank controllers per metric (1 = best); ties share the better rank."""
    keys = {"success": (lambda s: -s["success"]["rate"]), "time_to_suppression": (lambda s: s["tts"]["median"]),
            "depth": (lambda s: -s["depth"]["mean"]), "energy": (lambda s: s["energy"]["mean"])}
    out = {}
    for metric, key in keys.items():
        vals = {c: key(s) for c, s in stats.items()}
        out[metric] = {c: 1 + sum(v < vals[c] - 1e-12 for v in vals.values()) for c in vals}
    return out


def bin_rows(err, success, deltas, level):
    d = np.array(sorted(set(float(x) for x in deltas)))
    edges = np.concatenate([[-np.inf], (d[:-1] + d[1:]) / 2, [np.inf]])
    out = []
    for i, c in enumerate(d):
        m = (err >= edges[i]) & (err < edges[i + 1])
        w = wilson_interval(int(np.sum(success[m])), int(np.sum(m)), level)
        out.append({"center": float(c), "lo_edge": float(edges[i]), "hi_edge": float(edges[i + 1]),
                    "n": int(np.sum(m)), "rate": w["rate"], "lo": w["lo"], "hi": w["hi"]})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "h2_analysis.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    rng = np.random.default_rng(int(cfg["seed"]))
    n_boot, level = int(cfg["n_boot"]), float(cfg["level"])

    I, Mm, C = (REPO_ROOT / cfg[k] for k in ("integration_dir", "mismatch_dir", "control_dir"))
    icfg, mcfg = load_config(I / "config.yaml"), load_config(Mm / "config.yaml")
    ccfg = icfg["control_config"]
    on_s = float(ccfg["trial"]["on_s"])
    As = [float(a) for a in icfg["A_values"]]; ks = [int(k) for k in icfg["seed_indices"]]
    params = list(mcfg["parameters"])
    scfg = load_config(REPO_ROOT / icfg["sweep_dir"] / "config.yaml")
    cells = list(scfg["cells"])
    main_cell = str(cfg["main_cell"])

    itr = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((I / "trials").glob("*/*/*.json"))]
    expect = 2 * len(As) * len(ks) * (1 + len(cells))
    if len(itr) != expect:
        raise SystemExit(f"Integration run has {len(itr)} trial results, expected {expect}; finish it first")
    by = {}
    for r in itr:
        by.setdefault((r["controller"], r["cell"]), []).append(r)

    # T5 open loop on the same paired trials
    t5 = [r for r in csv.DictReader((C / "trials.csv").open(encoding="utf-8"))
          if r["set"] == "test" and r["controller"] == "open_loop" and float(r["A"]) in As and int(r["seed"]) in ks]
    if len(t5) != len(As) * len(ks):
        raise SystemExit(f"Control run has {len(t5)} open-loop test trials for these (A, seed); expected {len(As) * len(ks)}")

    run_dir = make_run_dir(cfg)
    print(f"H2 analysis -> {run_dir}")

    groups = {"oracle": by[("oracle", "-")], "pinn": by[("pinn", main_cell)], "ukf": by[("ukf", main_cell)],
              "open_loop": t5, "none": by[("none", "-")]}
    main_stats = {c: ctrl_stats([norm_row(r, on_s) for r in groups[c]], n_boot, level, rng) for c in CONTROLLER_ORDER}
    ranks = rank(main_stats)

    per_cell = {c: {m: ctrl_stats([norm_row(r, on_s) for r in by[(m, c)]], n_boot, level, rng) for m in ("pinn", "ukf")}
                for c in cells}

    # G5: mismatch curve
    mtr = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((Mm / "trials" / "mismatch").glob("*/*.json"))]
    models = {}
    for r in mtr:
        models.setdefault(r["cell"], []).append(r)
    curve = []
    for name, rs in models.items():
        rr = [norm_row(r, on_s) for r in rs]
        w = wilson_interval(sum(x["success"] for x in rr), len(rr), level)
        en = np.array([x["energy"] for x in rr])
        curve.append({"model": name, "param": rs[0]["param"], "delta": float(rs[0]["delta"]), "n": len(rr),
                      "success_rate": w["rate"], "success_lo": w["lo"], "success_hi": w["hi"],
                      "energy_median": float(np.nanmedian(en)), "energy_q25": float(np.nanquantile(en, 0.25)),
                      "energy_q75": float(np.nanquantile(en, 0.75)),
                      "mean_depth_pct": float(np.nanmean([x["depth"] for x in rr])),
                      "median_tts_s": float(np.median([x["tts"] for x in rr]))})
    points, bins = {}, {}
    for m in ("pinn", "ukf"):
        rs = [r for r in itr if r["controller"] == m]
        pt = {f"err_{p}": [r["theta_hat"][p] / r["theta_true"][p] - 1.0 for r in rs] for p in params}
        rr = [norm_row(r, on_s) for r in rs]
        pt.update({"energy": [x["energy"] for x in rr], "success": [x["success"] for x in rr],
                   "cell": [r["cell"] for r in rs]})
        points[m] = pt
        bins[m] = {p: [b for b in bin_rows(np.array(pt[f"err_{p}"]), np.array(pt["success"]), mcfg["deltas"], level)
                       if b["n"] >= int(cfg["f8_min_bin"])] for p in params}

    result = {"integration_dir": cfg["integration_dir"], "mismatch_dir": cfg["mismatch_dir"],
              "control_dir": cfg["control_dir"], "main_cell": main_cell, "measure": ccfg["metrics"]["measure"],
              "controllers": main_stats, "ranks": ranks, "per_cell": per_cell, "curve": curve,
              "f8_points": points, "f8_bins": bins}
    (run_dir / "h2_analysis.json").write_text(json.dumps(result, indent=1), encoding="utf-8")

    def flat(s):
        return {"n": s["n"], "success_rate": s["success"]["rate"], "success_lo": s["success"]["lo"],
                "success_hi": s["success"]["hi"], "success_ll_rate": s["success_ll"]["rate"],
                "tts_median_s": s["tts"]["median"], "tts_q25_s": s["tts"]["q25"], "tts_q75_s": s["tts"]["q75"],
                "n_censored": s["tts"]["n_censored"], "depth_mean_pct": s["depth"]["mean"], "depth_lo": s["depth"]["lo"],
                "depth_hi": s["depth"]["hi"], "energy_mean": s["energy"]["mean"], "energy_lo": s["energy"]["lo"],
                "energy_hi": s["energy"]["hi"], "energy_median": s["energy"]["median"], "n_not_ok": s["n_not_ok"]}

    with (run_dir / "controllers.csv").open("w", newline="", encoding="utf-8") as fh:
        rows = [{"controller": c, **flat(main_stats[c]), **{f"rank_{k}": v[c] for k, v in ranks.items()}}
                for c in CONTROLLER_ORDER]
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with (run_dir / "per_cell.csv").open("w", newline="", encoding="utf-8") as fh:
        rows = [{"cell": c, "method": m, **flat(per_cell[c][m])} for c in cells for m in ("pinn", "ukf")]
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    def line(name, s, rk=None):
        sc, tt, dp, en = s["success"], s["tts"], s["depth"], s["energy"]
        r = (f" {rk['success']} / {rk['time_to_suppression']} / {rk['depth']} / {rk['energy']} |" if rk else "")
        return (f"| {name} | {sc['k']}/{sc['n']} = {sc['rate']:.0%} ({sc['lo']:.0%}-{sc['hi']:.0%}) | "
                f"{tt['median']:.2f} s ({tt['q25']:.2f}-{tt['q75']:.2f}; {tt['n_censored']} censored) | "
                f"{dp['mean']:.1f}% ({dp['lo']:.1f}-{dp['hi']:.1f}) | {en['mean']:.0f} ({en['lo']:.0f}-{en['hi']:.0f}) | "
                f"{s['success_ll']['rate']:.0%} |{r}")
    md = [f"# H2 analysis", "",
          f"Main cell: {CELL_LABELS.get(main_cell, main_cell)}; {main_stats['oracle']['n']} paired seizure trials "
          f"(A = {', '.join(f'{a:g}' for a in As)}; seeds {ks[0]}-{ks[-1]}). Success and time to suppression use "
          f"seizure-band power (documented deviation from the plan's line-length); LL success shown for reference. "
          f"Open loop from {cfg['control_dir']}.", "",
          "## Controllers ranked per metric (main cell)", "",
          "| Controller | Success (Wilson 95% CI) | Time to suppression, median (IQR) | Depth, mean (95% CI) | "
          "Energy, mean (95% CI) | LL success | Rank: success / time / depth / energy |",
          "|---|---|---|---|---|---|---|"]
    md += [line(CONTROLLER_LABEL[c], main_stats[c], {k: v[c] for k, v in ranks.items()}) for c in CONTROLLER_ORDER]
    md += ["", "## PINN- and UKF-based controllers, every sweep cell", "",
           "| Cell | Controller | Success (Wilson 95% CI) | Time to suppression, median (IQR) | Depth, mean (95% CI) | "
           "Energy, mean (95% CI) | LL success |", "|---|---|---|---|---|---|---|"]
    for c in cells:
        for m in ("pinn", "ukf"):
            md.append(line(f"{CELL_LABELS.get(c, c)} | {CONTROLLER_LABEL[m]}", per_cell[c][m]))
    md += ["", "## Mismatch curve (true model with one parameter offset)", "",
           "| Model | Success (Wilson 95% CI) | Energy, median (IQR) | Depth, mean | Time to suppression, median |",
           "|---|---|---|---|---|"]
    for r in sorted(curve, key=lambda r: (r["param"], r["delta"])):
        md.append(f"| {r['model']} | {r['success_rate']:.0%} ({r['success_lo']:.0%}-{r['success_hi']:.0%}) | "
                  f"{r['energy_median']:.0f} ({r['energy_q25']:.0f}-{r['energy_q75']:.0f}) | {r['mean_depth_pct']:.1f}% | "
                  f"{r['median_tts_s']:.2f} s |")
    md += ["", "## PINN and UKF controllers on the mismatch curve (all cells, binned by signed error)", ""]
    for p in params:
        md += [f"Error in {p}:", "", "| Bin centre | PINN success (n) | UKF success (n) |", "|---|---|---|"]
        centers = sorted({b["center"] for m in ("pinn", "ukf") for b in bins[m][p]})
        for c in centers:
            cellv = []
            for m in ("pinn", "ukf"):
                b = next((b for b in bins[m][p] if b["center"] == c), None)
                cellv.append(f"{b['rate']:.0%} ({b['n']})" if b else "-")
            md.append(f"| {100 * c:+.0f}% | {cellv[0]} | {cellv[1]} |")
        md.append("")
    (run_dir / "h2_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # F6
    ex = cfg["example"]
    A_ex, k_ex = float(ex["A"]), int(ex["seed"])
    name = f"A{A_ex:.2f}_seed{k_ex}"
    t = None
    traces = {}
    for c, cell in (("none", "-"), ("oracle", "-"), ("pinn", main_cell), ("ukf", main_cell)):
        z = np.load(I / "trials" / c / cell / f"{name}.npz")
        r = json.loads((I / "trials" / c / cell / f"{name}.json").read_text(encoding="utf-8"))
        t = np.arange(z["y_clean"].shape[0]) / FS
        note = "" if c == "none" else (f"success {'yes' if _b(r.get('success')) else 'no'}, energy {_f(r.get('energy')):.0f}"
                                       + (f", model A {r['theta_model']['A']:.3f} B {r['theta_model']['B']:.2f}"
                                          if c in ("pinn", "ukf") else ""))
        traces[c] = {"t": t, "y": z["y_clean"], "u": z["u"], "note": note}
    zt = np.load(C / "traces.npz")
    ol = next(r for r in t5 if float(r["A"]) == A_ex and int(r["seed"]) == k_ex)
    traces["open_loop"] = {"t": t, "y": zt[f"open_loop_A{A_ex}_seed{k_ex}_y"], "u": zt[f"open_loop_A{A_ex}_seed{k_ex}_u"],
                           "note": f"success {'yes' if _b(ol['success']) else 'no'}, energy {_f(ol['energy']):.0f}, "
                                   f"{_f(ol['freq_hz']):g} Hz"}
    onset = float(ccfg["trial"]["off_s"])
    plot_f6(traces, f"F6. One closed-loop trial per controller (A = {A_ex:g}, seed {k_ex}; same plant and noise)",
            onset, run_dir / "F6.png")
    plot_f7(main_stats, f"F7. Controllers on the {CELL_LABELS.get(main_cell, main_cell).split(' (')[0].lower()} cell "
                        f"({main_stats['oracle']['n']} paired seizure trials)", run_dir / "F7.png")
    plot_f8(curve, points, bins, params,
            "F8. Mismatch degradation curve with the PINN- and UKF-based controllers (all sweep cells) placed on it",
            run_dir / "F8.png")

    for c in CONTROLLER_ORDER:
        s = main_stats[c]
        print(f"  {CONTROLLER_LABEL[c]:<18} success {s['success']['k']:2d}/{s['n']}  T_s median {s['tts']['median']:.2f} s  "
              f"depth {s['depth']['mean']:6.1f}%  energy {s['energy']['mean']:7.0f}  "
              f"ranks {[ranks[k][c] for k in ranks]}")
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    main()
