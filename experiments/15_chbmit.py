"""T7.1-T7.2: CHB-MIT feasibility check - can the PINN fit 256 Hz scalp EEG? (G6, H3)

T7.1 (load, segments, spectra). For each subject in configs/chbmit.yaml:
  - the summary file is parsed; the run stops if a listed seizure recording has
    no annotated seizure or the seizure-free recording has one
  - every recording is band-pass filtered (filter_hz) and cut into 10 s segments:
    one per seizure, centred in the annotated seizure (ictal), and segments at
    interictal_starts_s in the seizure-free recording (interictal)
  - one bipolar channel per subject: the largest ratio of mean seizure-band
    power (band_hz) in the ictal segments to that in the interictal segments
  - Welch spectra of every segment on that channel

T7.2 (PINN fit, excitability shift). Each segment is one record for the PINN
(sz.identify, configs/pinn.yaml frozen), in the mean-input mode (no input is
known for real EEG), with each window's mean removed in the data loss (no DC
level at the scalp), starting from the healthy defaults (A = 3.25 mV,
B = 22 mV). Amplitude: one factor per subject maps uV to model mV, set so the
subject's pooled interictal SD equals the SD of the healthy model's output
(defaults, p_bar plus input noise from a fixed seed); ictal segments use the
same factor, so their larger amplitude is kept.
Reported per segment: A and B estimates, final data / physics / continuity
losses, R^2 = 1 - data loss (on the mean-removed EEG). Per subject: the shift
of A, B and A/B from interictal to ictal (mean of ictal minus mean of
interictal estimates) and its direction.

Output (results/chbmit_seed<seed>_<stamp>/):
    config.yaml, meta.json   run settings, git commit, seeds
    segments.csv             every segment: subject, state, file, start, channel, fit results
    shifts.csv               per subject: interictal and ictal means, shifts, directions
    chbmit.json              everything above plus the spectra and loss histories
    F9.png                   spectra and fitted parameters per subject

Usage:
    python experiments/15_chbmit.py --config configs/chbmit.yaml
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import re
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sz.config import load_config
from sz.runs import REPO_ROOT, make_run_dir, set_seed

FS = 256.0


def parse_summary(path: Path):
    """{file name: [(start_s, end_s), ...]} from a CHB-MIT <subject>-summary.txt."""
    out, cur = {}, None
    starts = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\s*File Name:\s*(\S+)", line)
        if m:
            cur = m.group(1)
            out[cur] = []
            continue
        m = re.match(r"\s*Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)", line)
        if m and cur:
            starts.append(int(m.group(1)))
            continue
        m = re.match(r"\s*Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)", line)
        if m and cur and starts:
            out[cur].append((float(starts.pop(0)), float(m.group(1))))
    return out


def load_filtered(path: Path, band):
    import mne
    raw = mne.io.read_raw_edf(path, preload=True, verbose="error")
    if abs(raw.info["sfreq"] - FS) > 1e-9:
        raise SystemExit(f"{path.name}: sampling rate {raw.info['sfreq']} Hz, expected {FS:g}")
    raw.filter(float(band[0]), float(band[1]), verbose="error")
    return raw.get_data() * 1e6, list(raw.ch_names)          # uV


def healthy_output_sd(cfg) -> float:
    """SD of y = y1 - y2 of the model at its defaults, driven by p_bar plus input noise."""
    import torch
    from sz.identify import MEAN_INPUT_SCALE_SEED
    from sz.integrate import DECIM, FS_SIM, euler
    from sz.model import N_STATES, make_params
    n_tr = int(2.0 * FS_SIM); n = int(float(cfg["reference_s"]) * FS_SIM)
    z = torch.randn(n_tr + n, dtype=torch.float64, generator=torch.Generator().manual_seed(MEAN_INPUT_SCALE_SEED))
    p = float(cfg["p_bar"]) + float(cfg["sigma"]) * z * math.sqrt(FS_SIM)
    X = euler(torch.zeros(N_STATES, dtype=torch.float64), make_params(), p).numpy()[1:]
    y = (X[n_tr:, 1] - X[n_tr:, 2])[::DECIM]
    return float(y.std())


def fit_job(job):
    """PINN fit of one segment, in a worker process."""
    import torch
    from sz.identify import identify
    from sz.model import make_params
    key, y, cfg, pinn_cfg = job
    n = y.size
    arrays = {"y": y[None, :], "p": np.zeros((1, 8 * n))}       # p is replaced by p_bar (mean-input mode)
    meta = {"theta_true": make_params(), "seed_index": 0, "p_mean_Hz": float(cfg["p_bar"]),
            "sigma_Hz_sqrt_s": float(cfg["sigma"])}
    res = identify((arrays, meta), {"method": "pinn", "pinn": pinn_cfg, "estimated": ["A", "B"],
                                    "init": {"offset": 0.0, "seed": 0}, "input": "mean", "seed": int(cfg["seed"])})
    h = res.info["history"]
    xh = res.x_hat[0]
    yh = xh[:, 1] - xh[:, 2]
    return key, {"A": res.theta_hat["A"], "B": res.theta_hat["B"], "data_loss": h["data"][-1],
                 "physics_loss": h["physics"][-1], "continuity_loss": h["continuity"][-1],
                 "r2": 1.0 - h["data"][-1], "runtime_s": res.runtime, "lbfgs_ok": res.info["lbfgs_ok"],
                 "device": res.info["device"], "y_fit": (yh - yh.mean()).tolist(),
                 "history": {k: list(map(float, h[k])) for k in ("iter", "data", "physics", "A", "B")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "chbmit.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    from scipy.signal import welch
    from sz.metrics import band_power
    from sz.plots import plot_f9

    data_dir = REPO_ROOT / cfg["data_dir"]
    seg_n = int(round(float(cfg["segment_s"]) * FS))
    segments, chosen = [], {}
    for subj, sc in cfg["subjects"].items():
        summ = data_dir / f"{subj}-summary.txt"
        if not summ.exists():
            raise SystemExit(f"Missing {summ} (download it from PhysioNet chbmit 1.0.0/{subj}/)")
        seizures = parse_summary(summ)
        for f in sc["ictal_files"]:
            if not seizures.get(f):
                raise SystemExit(f"{summ.name}: {f} has no annotated seizure; pick another seizure recording")
        if seizures.get(sc["interictal_file"], None) is None:
            raise SystemExit(f"{summ.name}: {sc['interictal_file']} is not listed")
        if seizures[sc["interictal_file"]]:
            raise SystemExit(f"{summ.name}: {sc['interictal_file']} has a seizure; pick a seizure-free recording")
        segs = []
        for f in sc["ictal_files"]:
            x, chs = load_filtered(data_dir / f, cfg["filter_hz"])
            for (s0, s1) in seizures[f]:
                mid = 0.5 * (s0 + s1)
                a = int(round((mid - 0.5 * float(cfg["segment_s"])) * FS))
                segs.append({"subject": subj, "state": "ictal", "file": f, "start_s": a / FS,
                             "seizure_s": [s0, s1], "x": x[:, a:a + seg_n], "channels": chs})
        x, chs = load_filtered(data_dir / sc["interictal_file"], cfg["filter_hz"])
        for st in cfg["interictal_starts_s"]:
            a = int(round(float(st) * FS))
            segs.append({"subject": subj, "state": "interictal", "file": sc["interictal_file"], "start_s": a / FS,
                         "seizure_s": None, "x": x[:, a:a + seg_n], "channels": chs})
        # channel: largest ictal / interictal seizure-band power ratio
        chs = segs[0]["channels"]
        if any(s["channels"] != chs for s in segs):
            raise SystemExit(f"{subj}: recordings have different channel lists")
        ratios = []
        for c in range(len(chs)):
            bi = np.mean([band_power(s["x"][c], FS, cfg["band_hz"]) for s in segs if s["state"] == "ictal"])
            bn = np.mean([band_power(s["x"][c], FS, cfg["band_hz"]) for s in segs if s["state"] == "interictal"])
            ratios.append(bi / bn)
        c_sel = int(np.argmax(ratios))
        chosen[subj] = {"channel": chs[c_sel], "band_power_ratio": float(ratios[c_sel])}
        for s in segs:
            s["eeg"] = s.pop("x")[c_sel]
            s["channel"] = chs[c_sel]
            s.pop("channels")
        segments.extend(segs)

    sd_model = healthy_output_sd(cfg)
    for subj in cfg["subjects"]:
        inter = np.concatenate([s["eeg"] for s in segments if s["subject"] == subj and s["state"] == "interictal"])
        chosen[subj]["uv_to_mv"] = sd_model / float(inter.std())
    run_dir = make_run_dir(cfg)
    print(f"CHB-MIT -> {run_dir}\n  healthy model output SD {sd_model:.4f} mV")
    for subj, c in chosen.items():
        print(f"  {subj}: channel {c['channel']} (ictal/interictal 2-7 Hz power x{c['band_power_ratio']:.1f}), "
              f"scale {c['uv_to_mv']:.3e} mV/uV")

    pinn_cfg = copy.deepcopy(load_config(REPO_ROOT / cfg["pinn"]))
    pinn_cfg["center_data"] = bool(cfg["center_data"])
    jobs = []
    for i, s in enumerate(segments):
        y = (s["eeg"] - s["eeg"].mean()) * chosen[s["subject"]]["uv_to_mv"]
        s["y"] = y
        f, P = welch(s["eeg"], fs=FS, nperseg=512)
        s["psd_f"], s["psd"] = f, P
        jobs.append((i, y, cfg, pinn_cfg))
    print(f"  {len(jobs)} PINN fits on {cfg['n_workers']} worker(s)")
    # spawn, not fork: the parent has already run torch (healthy_output_sd), and forked
    # workers can deadlock on its thread pools on Linux (Windows always spawns)
    with ProcessPoolExecutor(max_workers=int(cfg["n_workers"]),
                             mp_context=multiprocessing.get_context("spawn")) as ex:
        for i, r in ex.map(fit_job, jobs):
            segments[i]["fit"] = r
            s = segments[i]
            print(f"    {s['subject']} {s['state']:<10} {s['file']} @{s['start_s']:.0f} s: A {r['A']:.3f}  B {r['B']:.2f}  "
                  f"R2 {r['r2']:.3f}  physics {r['physics_loss']:.2e}  ({r['runtime_s']:.0f} s)")

    rows, shifts = [], []
    for s in segments:
        r = s["fit"]
        rows.append({"subject": s["subject"], "state": s["state"], "file": s["file"], "start_s": s["start_s"],
                     "seizure_start_s": s["seizure_s"][0] if s["seizure_s"] else "",
                     "seizure_end_s": s["seizure_s"][1] if s["seizure_s"] else "", "channel": s["channel"],
                     "eeg_sd_uv": float(s["eeg"].std()),
                     "band_power_uv2": band_power(s["eeg"], FS, cfg["band_hz"]),
                     "A_hat": r["A"], "B_hat": r["B"], "A_over_B": r["A"] / r["B"], "r2": r["r2"],
                     "data_loss": r["data_loss"], "physics_loss": r["physics_loss"],
                     "continuity_loss": r["continuity_loss"], "lbfgs_ok": r["lbfgs_ok"], "runtime_s": r["runtime_s"],
                     "device": r["device"]})
    for subj in cfg["subjects"]:
        sh = {"subject": subj, "channel": chosen[subj]["channel"]}
        for q in ("A_hat", "B_hat", "A_over_B"):
            i_ = [r[q] for r in rows if r["subject"] == subj and r["state"] == "interictal"]
            c_ = [r[q] for r in rows if r["subject"] == subj and r["state"] == "ictal"]
            d = float(np.mean(c_) - np.mean(i_))
            sh.update({f"{q}_interictal": float(np.mean(i_)), f"{q}_ictal": float(np.mean(c_)), f"{q}_shift": d,
                       f"{q}_direction": "up" if d > 0 else ("down" if d < 0 else "none"),
                       f"{q}_consistent": bool(min(c_) > max(i_) or max(c_) < min(i_))})
        sh["mean_r2_interictal"] = float(np.mean([r["r2"] for r in rows if r["subject"] == subj and r["state"] == "interictal"]))
        sh["mean_r2_ictal"] = float(np.mean([r["r2"] for r in rows if r["subject"] == subj and r["state"] == "ictal"]))
        shifts.append(sh)
        print(f"  {subj}: A {sh['A_hat_interictal']:.3f} -> {sh['A_hat_ictal']:.3f} ({sh['A_hat_direction']}), "
              f"B {sh['B_hat_interictal']:.2f} -> {sh['B_hat_ictal']:.2f} ({sh['B_hat_direction']}), "
              f"A/B {sh['A_over_B_direction']}; R2 interictal {sh['mean_r2_interictal']:.2f}, ictal {sh['mean_r2_ictal']:.2f}")

    for name, data in (("segments.csv", rows), ("shifts.csv", shifts)):
        with (run_dir / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys())); w.writeheader(); w.writerows(data)
    out = {"chosen": chosen, "healthy_model_sd_mV": sd_model, "segments": [
        {**rows[i], "psd_f": s["psd_f"].tolist(), "psd": s["psd"].tolist(), "y": s["y"].tolist(),
         "y_fit": s["fit"]["y_fit"], "history": s["fit"]["history"]} for i, s in enumerate(segments)],
        "shifts": shifts}
    (run_dir / "chbmit.json").write_text(json.dumps(out), encoding="utf-8")
    plot_f9(out, cfg["band_hz"], run_dir / "F9.png")
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    main()
