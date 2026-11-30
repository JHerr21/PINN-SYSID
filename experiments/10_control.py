"""T5.1-T5.5: operating point, LQR, in-loop estimation, oracle Gate 3, open-loop baseline.

Stages (settings in configs/control.yaml):
  T5.1  fixed points of the model at p_bar for every A value; the upper
        (target) fixed point's eigenvalues and PBH test -> fixed_points.json
  T5.2  LQR for every seizure A and R in the grid; closed-loop eigenvalues
        inside the unit circle -> lqr.json
  thresholds  healthy trials (A_healthy, tuning seeds, no stimulation) set the
        band-power and line-length thresholds (healthy mean + n_sd SD)
  T5.3-T5.4  oracle LQR (true parameters for the plant, the estimator and the
        design) on the seizure A values: R is the largest grid value whose
        tuning-seed success rate reaches gate3_success; Gate 3 then checks the
        success rate on the test seeds. The in-loop estimator's hidden-state
        NRMSE against the true states is reported for every oracle trial.
  T5.5  open-loop pulses with energy matched to the oracle's median energy
        per A (tuning seeds, chosen R); with pulse_samples "auto", each
        (A, frequency) uses the narrowest pulse whose amplitude fits under
        u_max (sz.closed_loop.matched_pulse_schedule); the frequency with the highest
        tuning-seed success rate (ties: deepest suppression) is evaluated on
        the test seeds.
Every controller sees the same trial seeds, and suppression depth is
measured against the no-stimulation trial with the same seeds (paired).

Output (results/control_seed<seed>_<stamp>/):
    config.yaml, meta.json   run settings, git commit, seeds
    fixed_points.json        T5.1
    lqr.json                 T5.2
    trials.csv               one row per trial with every metric
    metrics.json             thresholds, R choice, Gate 3, open-loop choice, summaries
    traces.npz               per trial: clean EEG and u (float32); oracle test
                             trials also the true and estimated states

Usage:
    python experiments/10_control.py --config configs/control.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from sz.config import load_config
from sz.runs import REPO_ROOT, make_run_dir, set_seed


def _seeds(cfg, A, k):
    ai = [float(a) for a in cfg["A_values"]].index(float(A))
    return (int(cfg["seeds"]["input_base"]) + 1000 * ai + int(k),
            int(cfg["seeds"]["obs_base"]) + 1000 * ai + int(k))


def trial_job(job):
    """One trial in a worker process. job = (key, cfg, A, k, kind, design, schedule)."""
    import torch
    torch.set_num_threads(1)
    from sz.closed_loop import run_trial
    from sz.control import LQRController
    from sz.model import make_params
    key, cfg, A, k, kind, design, schedule = job
    th = make_params(A=float(A))
    tcfg = {**cfg["trial"], "p_bar": cfg["p_bar"], "sigma": cfg["sigma"], "estimator": cfg["estimator"]}
    s_in, s_obs = _seeds(cfg, A, k)
    out = run_trial(th, kind, tcfg, s_in, s_obs,
                    model_theta=th if kind == "lqr" else None,
                    controller=LQRController(design) if kind == "lqr" else None,
                    schedule=schedule)
    return key, out


def run_pool(jobs, n_workers):
    res = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for key, out in ex.map(trial_job, jobs):
            res[key] = out
    return res


def trial_metrics(out, cfg, thr, bp_none):
    from sz import metrics as M
    mc = cfg["metrics"]
    y, u, on = out["y_clean"], out["u"], out["onset"]
    fs, w, band = 256.0, float(mc["window_s"]), mc["band_hz"]
    row = {}
    for meas in ("band", "ll"):
        ser = M.window_series(y, meas, fs, w, band)
        row[f"success_{meas}"] = M.success_from_series(ser, len(y), thr[meas], fs, float(mc["final_s"]))
        t, c = M.time_from_series(ser, len(y), on, thr[meas], fs, w, float(mc["hold_s"]))
        row[f"tts_{meas}_s"], row[f"tts_{meas}_censored"] = t, c
        row[f"final_max_{meas}"] = float(np.max(ser[len(y) - int(round(float(mc['final_s']) * fs)):]))
    m = mc["measure"]
    row["success"], row["tts_s"], row["tts_censored"] = row[f"success_{m}"], row[f"tts_{m}_s"], row[f"tts_{m}_censored"]
    f = int(round(float(mc["final_s"]) * fs))
    row["band_power_final"] = M.band_power(y[-f:], fs, band)
    row["depth_pct"] = M.suppression_depth(row["band_power_final"], bp_none) if bp_none is not None else 0.0
    row["energy"] = M.stimulation_energy(u[on:], fs)
    row["u_abs_max"] = float(np.abs(u[on:]).max())
    row["saturated_frac"] = float(np.mean(np.abs(u[on:]) >= float(cfg["lqr"]["u_max"]) - 1e-9))
    if out["x_hat"] is not None:
        nr_on = M.state_nrmse(out["x_hat"][on:], out["x"][on:])
        nr_all = M.state_nrmse(out["x_hat"], out["x"])
        for i in range(6):
            row[f"est_nrmse_on_y{i}"] = float(nr_on[i])
            row[f"est_nrmse_all_y{i}"] = float(nr_all[i])
    row["noise_sd"] = out["noise_sd"]
    row["runtime_s"] = out["runtime_s"]
    return row


def summarize(rows):
    if not rows:
        return {}
    t = np.array([r["tts_s"] for r in rows])
    return {"n": len(rows), "success_rate": float(np.mean([r["success"] for r in rows])),
            "median_tts_s": float(np.median(t)), "n_censored": int(sum(r["tts_censored"] for r in rows)),
            "mean_depth_pct": float(np.mean([r["depth_pct"] for r in rows])),
            "median_energy": float(np.median([r["energy"] for r in rows])),
            "success_rate_ll": float(np.mean([r["success_ll"] for r in rows]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "control.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    from sz import metrics as M
    from sz.closed_loop import matched_pulse_schedule, pulse_amplitude_for_energy, pulse_schedule
    from sz.control import design_lqr, fixed_points, linearize, pbh
    from sz.model import make_params

    run_dir = make_run_dir(cfg)
    print(f"Control experiments -> {run_dir}")
    t0 = time.time()
    p_bar, u_max = float(cfg["p_bar"]), float(cfg["lqr"]["u_max"])
    A_sz = [float(a) for a in cfg["A_seizure"]]
    tun, tst = [int(k) for k in cfg["seeds"]["tuning"]], [int(k) for k in cfg["seeds"]["test"]]
    n_on = int(round(float(cfg["trial"]["on_s"]) * 256))
    nw = int(cfg["n_workers"])

    # T5.1 fixed points
    fp_out = []
    for A in cfg["A_values"]:
        th = make_params(A=float(A))
        fps = fixed_points(th, p_bar)
        entries = []
        for x in fps:
            Ac, Bc = linearize(th, x, p_bar)
            ev = np.linalg.eigvals(Ac)
            entries.append({"x": x.tolist(), "v": float(x[1] - x[2]),
                            "eig_max_real": float(ev.real.max()),
                            "eig": [[float(e.real), float(e.imag)] for e in sorted(ev, key=lambda e: -e.real)],
                            "unstable": bool(ev.real.max() > 0), "pbh": pbh(Ac, Bc)})
        fp_out.append({"A": float(A), "n_fixed_points": len(fps), "fixed_points": entries,
                       "target": "upper (largest v)"})
        up = entries[-1]
        print(f"T5.1 A={A}: {len(fps)} fixed point(s); upper v* = {up['v']:.3f} mV, "
              f"max Re(eig) = {up['eig_max_real']:+.2f}/s ({'unstable' if up['unstable'] else 'stable'})")
    (run_dir / "fixed_points.json").write_text(json.dumps(fp_out, indent=1), encoding="utf-8")

    # T5.2 LQR designs
    designs, lqr_out = {}, []
    for A in A_sz:
        for R in cfg["lqr"]["R_grid"]:
            d = design_lqr(make_params(A=A), p_bar, float(R), float(cfg["lqr"]["q_state"]), u_max)
            designs[(A, float(R))] = d
            lqr_out.append({"A": A, "R": float(R), "rho_closed": d["rho_closed"], "stable": d["stable"],
                            "K": d["K"].ravel().tolist(), "x_star": d["x_star"].tolist()})
    all_stable = all(e["stable"] for e in lqr_out)
    (run_dir / "lqr.json").write_text(json.dumps({"all_stable": all_stable, "designs": lqr_out}, indent=1),
                                      encoding="utf-8")
    print(f"T5.2 LQR: {len(lqr_out)} designs, closed-loop spectral radius "
          f"{min(e['rho_closed'] for e in lqr_out):.4f}-{max(e['rho_closed'] for e in lqr_out):.4f} "
          f"({'all inside the unit circle' if all_stable else 'NOT all stable'})")

    # Thresholds from healthy trials
    A_h = float(cfg["A_healthy"])
    healthy = run_pool([(("healthy", A_h, k), cfg, A_h, k, "none", None, None) for k in tun], nw)
    hy = [healthy[("healthy", A_h, k)]["y_clean"] for k in tun]
    mc = cfg["metrics"]
    thr = {meas: M.healthy_threshold(hy, meas, 256.0, float(mc["window_s"]), float(mc["n_sd"]), mc["band_hz"])
           for meas in ("band", "ll")}
    print(f"Thresholds (healthy A={A_h}, {len(tun)} trials): band power {thr['band']:.4f} mV^2, LL {thr['ll']:.2f}")

    # Phase 1: no stimulation (all seeds), oracle for every R (tuning seeds)
    jobs = [(("none", A, k), cfg, A, k, "none", None, None) for A in A_sz for k in tun + tst]
    jobs += [(("oracle", A, k, float(R)), cfg, A, k, "lqr", designs[(A, float(R))], None)
             for R in cfg["lqr"]["R_grid"] for A in A_sz for k in tun]
    print(f"Phase 1: {len(jobs)} trials")
    res = run_pool(jobs, nw)
    bp_none = {(A, k): M.band_power(res[("none", A, k)]["y_clean"][-int(round(float(mc["final_s"]) * 256)):],
                                    256.0, mc["band_hz"]) for A in A_sz for k in tun + tst}
    rows = []

    def add(set_name, ctrl, A, k, out, extra=None):
        r = {"set": set_name, "controller": ctrl, "A": A, "seed": k, **(extra or {}),
             **trial_metrics(out, cfg, thr, bp_none.get((A, k)) if ctrl != "none" else None)}
        rows.append(r)
        return r

    traces = {}

    def keep(name, out, states=False):
        traces[f"{name}_y"] = out["y_clean"].astype(np.float32)
        traces[f"{name}_u"] = out["u"].astype(np.float32)
        if states and out["x_hat"] is not None:
            traces[f"{name}_x"] = out["x"].astype(np.float32)
            traces[f"{name}_xhat"] = out["x_hat"].astype(np.float32)

    for k in tun:
        keep(f"healthy_A{A_h}_seed{k}", healthy[("healthy", A_h, k)])
    for A in A_sz:
        for k in tun + tst:
            o = res[("none", A, k)]
            add("tuning" if k in tun else "test", "none", A, k, o)
            keep(f"none_A{A}_seed{k}", o)
    R_table = []
    for R in cfg["lqr"]["R_grid"]:
        rr = [add("tuning", "oracle", A, k, res[("oracle", A, k, float(R))], {"R": float(R)}) for A in A_sz for k in tun]
        s = summarize(rr)
        R_table.append({"R": float(R), **s})
        print(f"  oracle R={R:g} (tuning): success {s['success_rate']:.0%} (LL: {s['success_rate_ll']:.0%}), "
              f"median energy {s['median_energy']:.0f}, mean depth {s['mean_depth_pct']:.1f}%")
    ok = [e for e in R_table if e["success_rate"] >= float(cfg["gate3_success"])]
    if ok:
        R_sel, R_rule = max(e["R"] for e in ok), "largest R with tuning success >= gate3_success"
    else:
        best = max(R_table, key=lambda e: (e["success_rate"], -e["R"]))
        R_sel, R_rule = best["R"], "no R reached gate3_success on tuning seeds; highest tuning success used"
    print(f"R chosen: {R_sel:g} ({R_rule})")

    # Energy target for the open-loop baseline: oracle median energy per A (tuning, chosen R)
    E_target = {A: float(np.median([r["energy"] for r in rows if r["controller"] == "oracle" and r["set"] == "tuning"
                                    and r["R"] == R_sel and r["A"] == A])) for A in A_sz}

    def schedule(A, f):
        ps = cfg["open_loop"]["pulse_samples"]
        if ps == "auto":
            u, amp, k, matched = matched_pulse_schedule(f, E_target[A], n_on, u_max)
        else:
            k = int(ps)
            amp = pulse_amplitude_for_energy(f, E_target[A], n_on, k)
            u = pulse_schedule(f, amp, n_on, k, u_max)
            matched = amp <= u_max
        return u, min(amp, u_max), k, bool(matched)

    # Phase 2: oracle (chosen R) on test seeds; open loop, every frequency, tuning seeds
    jobs = [(("oracle", A, k, R_sel), cfg, A, k, "lqr", designs[(A, R_sel)], None) for A in A_sz for k in tst]
    sched = {(A, float(f)): schedule(A, float(f)) for A in A_sz for f in cfg["open_loop"]["freqs_hz"]}
    jobs += [(("open_loop", A, k, float(f)), cfg, A, k, "open_loop", None, sched[(A, float(f))][0])
             for f in cfg["open_loop"]["freqs_hz"] for A in A_sz for k in tun]
    print(f"Phase 2: {len(jobs)} trials")
    res2 = run_pool(jobs, nw)
    oracle_test = [add("test", "oracle", A, k, res2[("oracle", A, k, R_sel)], {"R": R_sel}) for A in A_sz for k in tst]
    for A in A_sz:
        for k in tst:
            keep(f"oracle_A{A}_seed{k}", res2[("oracle", A, k, R_sel)], states=True)
    gate3 = summarize(oracle_test)
    gate3["pass"] = gate3["success_rate"] >= float(cfg["gate3_success"])
    nr_cols = [f"est_nrmse_on_y{i}" for i in range(6)]
    gate3["estimator_nrmse_on_mean"] = [float(np.mean([r[c] for r in oracle_test])) for c in nr_cols]
    print(f"Gate 3 (oracle, test, R={R_sel:g}): success {gate3['success_rate']:.0%} "
          f"({'PASS' if gate3['pass'] else 'FAIL'}); median time to suppression {gate3['median_tts_s']:.2f} s "
          f"({gate3['n_censored']} censored); mean depth {gate3['mean_depth_pct']:.1f}%; "
          f"in-loop state NRMSE {np.round(gate3['estimator_nrmse_on_mean'], 2).tolist()}")

    OL_table = []
    for f in cfg["open_loop"]["freqs_hz"]:
        rr = [add("tuning", "open_loop", A, k, res2[("open_loop", A, k, float(f))],
                  {"freq_hz": float(f), "amplitude": sched[(A, float(f))][1],
                   "pulse_samples": sched[(A, float(f))][2], "energy_matched": sched[(A, float(f))][3]})
              for A in A_sz for k in tun]
        s = summarize(rr)
        OL_table.append({"freq_hz": float(f), **s,
                         "amplitude_by_A": {str(A): sched[(A, float(f))][1] for A in A_sz},
                         "pulse_samples_by_A": {str(A): sched[(A, float(f))][2] for A in A_sz},
                         "energy_matched_by_A": {str(A): sched[(A, float(f))][3] for A in A_sz}})
        print(f"  open loop {f:g} Hz (tuning): success {s['success_rate']:.0%}, mean depth {s['mean_depth_pct']:.1f}%, "
              f"median energy {s['median_energy']:.0f}, pulse width by A "
              f"{[sched[(A, float(f))][2] for A in A_sz]} samples, energy matched {all(sched[(A, float(f))][3] for A in A_sz)}")
    f_sel = max(OL_table, key=lambda e: (e["success_rate"], e["mean_depth_pct"]))["freq_hz"]
    print(f"Open-loop frequency chosen: {f_sel:g} Hz")

    # Phase 3: open loop (chosen frequency) on test seeds
    res3 = run_pool([(("open_loop", A, k, f_sel), cfg, A, k, "open_loop", None, sched[(A, f_sel)][0])
                     for A in A_sz for k in tst], nw)
    ol_test = [add("test", "open_loop", A, k, res3[("open_loop", A, k, f_sel)],
                   {"freq_hz": f_sel, "amplitude": sched[(A, f_sel)][1], "pulse_samples": sched[(A, f_sel)][2],
                    "energy_matched": sched[(A, f_sel)][3]}) for A in A_sz for k in tst]
    for A in A_sz:
        for k in tst:
            keep(f"open_loop_A{A}_seed{k}", res3[("open_loop", A, k, f_sel)])
    none_test = [r for r in rows if r["controller"] == "none" and r["set"] == "test"]

    summary = {"none": summarize(none_test), "oracle": gate3, "open_loop": summarize(ol_test)}
    for name, s in summary.items():
        print(f"  test {name:9s}: success {s['success_rate']:.0%}, median time to suppression {s['median_tts_s']:.2f} s "
              f"({s['n_censored']}/{s['n']} censored), mean depth {s['mean_depth_pct']:.1f}%, median energy {s['median_energy']:.0f}")

    keys = []
    for r in rows:
        for c in r:
            if c not in keys:
                keys.append(c)
    with (run_dir / "trials.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    np.savez_compressed(run_dir / "traces.npz", **traces)
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump({"thresholds": thr, "measure": mc["measure"], "lqr_all_stable": all_stable,
                   "R_table": R_table, "R_selected": R_sel, "R_rule": R_rule, "gate3": gate3,
                   "energy_target_by_A": {str(A): E for A, E in E_target.items()},
                   "open_loop_table": OL_table, "open_loop_freq_hz": f_sel, "test_summary": summary},
                  fh, indent=2)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Results: {run_dir}")


if __name__ == "__main__":
    main()
