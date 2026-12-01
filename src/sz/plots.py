"""Figures for the project (F1-F9).

Colors follow one fixed palette: a single-hue blue ramp for magnitudes,
a neutral gray for "no value", and ink colors for text and axes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# Palette
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
NEUTRAL = "#f0efec"
SERIES_1 = "#2a78d6"
SERIES_2 = "#eb6834"
SERIES = [SERIES_1, SERIES_2]
BLUE_RAMP = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
    "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
]
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 8,
    })


def plot_regime_map(
    npz_path: Union[str, Path],
    cfg: Mapping[str, Any],
    out_path: Union[str, Path],
) -> Path:
    """T1.4 regime map: dominant frequency over (A, p), plus bifurcation diagrams.

    Left: spectral peak frequency of y for each (A, p); steady points
    (no oscillation) in neutral gray. Dashed line at the nominal A = 3.25.
    Right: one bifurcation diagram per p in cfg["bifurcation_p"]: maxima
    and minima of y against A (the steady value where y does not oscillate).
    """
    _style()
    d = np.load(npz_path)
    A, P = d["A"], d["p"]
    f_peak, steady = d["f_peak"], d["steady"]
    ext_A, ext_p, ext_y = d["ext_A"], d["ext_p"], d["ext_y"]
    bif_p = list(cfg["bifurcation_p"])

    fig = plt.figure(figsize=(12, 6.2))
    gs = fig.add_gridspec(
        len(bif_p), 2, width_ratios=[1.15, 1], wspace=0.28, hspace=0.35,
        left=0.07, right=0.98, top=0.86, bottom=0.09,
    )

    # Left: frequency map
    ax = fig.add_subplot(gs[:, 0])
    dA = A[1] - A[0] if len(A) > 1 else 0.05
    dp = P[1] - P[0] if len(P) > 1 else 10.0
    extent = [A[0] - dA / 2, A[-1] + dA / 2, P[0] - dp / 2, P[-1] + dp / 2]
    ax.imshow(
        np.where(steady, 1.0, np.nan), origin="lower", aspect="auto",
        extent=extent, cmap=LinearSegmentedColormap.from_list("n", [NEUTRAL, NEUTRAL]),
        vmin=0, vmax=1, interpolation="nearest",
    )
    vmax = float(np.nanmax(np.where(steady, np.nan, f_peak))) if (~steady).any() else 1.0
    im = ax.imshow(
        np.where(steady, np.nan, f_peak), origin="lower", aspect="auto",
        extent=extent, cmap=SEQ_BLUE, vmin=0.0, vmax=np.ceil(vmax),
        interpolation="nearest",
    )
    ax.axvline(3.25, color=INK_2, lw=1, ls=(0, (4, 3)))
    ax.text(3.22, P[0], "nominal A = 3.25", color=INK_2, fontsize=8,
            va="bottom", ha="right")
    for pv in bif_p:
        ax.axhline(pv, color=MUTED, lw=0.6, ls=(0, (1, 2)))
    ax.set_xlabel("Excitatory gain A (mV)")
    ax.set_ylabel("Constant input p (Hz)")
    ax.set_title("Dominant frequency of y", loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("Peak frequency (Hz)", color=INK_2)
    cb.outline.set_edgecolor(AXIS)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(
        handles=[Patch(facecolor=NEUTRAL, edgecolor=AXIS, lw=0.5, label="Steady (no oscillation)")],
        loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2,
    )

    # Right: bifurcation diagrams, shared A and y axes
    y_lo, y_hi = float(ext_y.min()), float(ext_y.max())
    pad = 0.05 * (y_hi - y_lo)
    axes = []
    for k, pv in enumerate(bif_p):
        axb = fig.add_subplot(gs[k, 1], sharex=axes[0] if axes else None)
        m = np.isclose(ext_p, pv)
        axb.scatter(ext_A[m], ext_y[m], s=2, color=SERIES_1, linewidths=0)
        axb.axvline(3.25, color=INK_2, lw=1, ls=(0, (4, 3)))
        axb.set_ylim(y_lo - pad, y_hi + pad)
        axb.set_xlim(extent[0], extent[1])
        axb.grid(axis="y", color=GRID, lw=0.6)
        axb.set_axisbelow(True)
        axb.text(0.01, 0.95, f"p = {pv:g} Hz", transform=axb.transAxes,
                 color=INK, fontsize=8, fontweight="bold", va="top")
        axb.set_ylabel("y (mV)")
        if k < len(bif_p) - 1:
            axb.tick_params(labelbottom=False)
        axes.append(axb)
    axes[0].set_title("Maxima and minima of y", loc="left")
    axes[-1].set_xlabel("Excitatory gain A (mV)")

    fig.suptitle(
        "Jansen-Rit regimes over gain and input (constant p, 10 s from rest, 2 s transient dropped)",
        x=0.07, ha="left", color=INK, fontsize=12, fontweight="bold",
    )
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_f1(
    npz_path: Union[str, Path],
    cfg: Mapping[str, Any],
    out_path: Union[str, Path],
) -> Path:
    """Figure F1: gain sweep at the chosen input level, both regimes.

    Left: bifurcation diagram (maxima and minima of y against A) at p = f1_p,
    with the example A values marked. Middle: example traces of y at 256 Hz.
    Right: Welch spectra of the example traces, with the seizure band
    (cfg["seizure_band_Hz"]) shaded.
    """
    _style()
    d = np.load(npz_path)
    p = float(d["p"])
    A_ex = d["example_A"]
    fs = float(d["fs_obs"])
    y_obs, f, psd = d["y_obs"], d["f"], d["psd"]
    A, ext_A, ext_y = d["A"], d["ext_A"], d["ext_y"]
    n_show = int(round(cfg["f1_trace_s"] * fs))
    t = np.arange(n_show) / fs
    labels = [f"A = {a:g} mV" for a in A_ex]

    fig = plt.figure(figsize=(13, 4.8))
    gs = fig.add_gridspec(
        len(A_ex), 3, width_ratios=[1, 1.15, 1], wspace=0.3, hspace=0.25,
        left=0.06, right=0.98, top=0.8, bottom=0.12,
    )
    y_lo = min(float(ext_y.min()), float(y_obs.min()))
    y_hi = max(float(ext_y.max()), float(y_obs.max()))
    pad = 0.05 * (y_hi - y_lo)

    # Left: bifurcation diagram
    ax = fig.add_subplot(gs[:, 0])
    ax.scatter(ext_A, ext_y, s=3, color=INK_2, linewidths=0)
    for a, c, lab in zip(A_ex, SERIES, labels):
        ax.axvline(a, color=c, lw=2)
        ax.text(a + 0.04, y_hi + pad, lab, color=INK_2, fontsize=8, ha="left", va="bottom")
    ax.set_ylim(y_lo - pad, y_hi + 2.5 * pad)
    ax.set_xlim(A[0], A[-1])
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Excitatory gain A (mV)")
    ax.set_ylabel("y (mV)")
    ax.set_title("Maxima and minima of y", loc="left")

    # Middle: example traces, shared y-axis
    tr_axes = []
    for k, (c, lab) in enumerate(zip(SERIES, labels)):
        axt = fig.add_subplot(gs[k, 1], sharex=tr_axes[0] if tr_axes else None)
        axt.plot(t, y_obs[:n_show, k], color=c, lw=1.5)
        axt.set_ylim(y_lo - pad, y_hi + pad)
        axt.grid(axis="y", color=GRID, lw=0.6)
        axt.set_axisbelow(True)
        axt.text(0.01, 0.95, lab, transform=axt.transAxes, color=INK,
                 fontsize=8, fontweight="bold", va="top")
        axt.set_ylabel("y (mV)")
        if k < len(A_ex) - 1:
            axt.tick_params(labelbottom=False)
        tr_axes.append(axt)
    tr_axes[0].set_title(f"Example traces ({cfg['f1_trace_s']:g} s at 256 Hz)", loc="left")
    tr_axes[-1].set_xlabel("Time after transient (s)")

    # Right: spectra
    axs = fig.add_subplot(gs[:, 2])
    b_lo, b_hi = (float(v) for v in cfg["seizure_band_Hz"])
    axs.axvspan(b_lo, b_hi, color=NEUTRAL, zorder=0)
    axs.text(b_hi + 0.3, 0.98, f"seizure band ({b_lo:g}-{b_hi:g} Hz)",
             transform=axs.get_xaxis_transform(),
             color=INK_2, fontsize=8, ha="left", va="top")
    f_max = 20.0
    m = f <= f_max
    for k, (c, lab) in enumerate(zip(SERIES, labels)):
        axs.plot(f[m], psd[k, m], color=c, lw=2, label=lab)
    axs.set_xlim(0, f_max)
    axs.set_ylim(bottom=0)
    axs.grid(axis="y", color=GRID, lw=0.6)
    axs.set_axisbelow(True)
    axs.set_xlabel("Frequency (Hz)")
    axs.set_ylabel("Power (mV²/Hz)")
    axs.set_title("Welch spectrum of y", loc="left")
    axs.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9))

    fig.suptitle(
        f"F1. Gain sweep at p = {p:g} Hz: healthy (A = {A_ex[0]:g}) and seizure "
        f"(A = {A_ex[-1]:g}) regimes",
        x=0.06, ha="left", color=INK, fontsize=12, fontweight="bold",
    )
    fig.text(
        0.06, 0.885,
        "Constant input, 10 s from rest, first 2 s dropped. Without input noise the "
        "healthy model sits at a steady state, so its trace is flat and its spectrum is zero.",
        color=INK_2, fontsize=9, ha="left",
    )
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# Ordinal blue steps (light -> dark) for ordered series such as noise levels
ORDINAL_BLUE = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
 
 
def plot_noise_sweep(
    npz_path: Union[str, Path],
    cfg: Mapping[str, Any],
    out_path: Union[str, Path],
) -> Path:
    """T1.5 noise sweep: seizure-window fraction and seizure-band power vs A per sigma,
    plus example traces at the dataset A values.
 
    Lines are means over seeds; the shaded band on the left panel spans the
    min and max over seeds. Darker blue = larger sigma; sigma = 0 is gray dashed.
    """
    _style()
    d = np.load(npz_path)
    A, S = d["A"], d["sigma"]
    frac, band = d["frac"], d["band"]
    ex_A, ex_y = d["example_A"], d["example_y"]
    fs = float(d["fs_obs"])
    ex_s = float(d["example_sigma"])
 
    order = np.argsort(S)                         # small -> large sigma
    nonzero = [i for i in order if S[i] > 0]
    colors = {i: ORDINAL_BLUE[k] for k, i in enumerate(nonzero)}
 
    fig = plt.figure(figsize=(13, 7.4))
    gs = fig.add_gridspec(
        len(ex_A), 3, width_ratios=[1, 1, 1.05], wspace=0.32, hspace=0.3,
        left=0.06, right=0.98, top=0.82, bottom=0.09,
    )
 
    def style_for(i):
        if S[i] == 0:
            return dict(color=MUTED, lw=1.5, ls=(0, (4, 3)))
        return dict(color=colors[i], lw=2)
 
    ax1 = fig.add_subplot(gs[:, 0])
    for i in order:
        ax1.plot(A, frac[i].mean(axis=1), label=f"σ = {S[i]:g}", **style_for(i))
        if S[i] > 0:
            ax1.fill_between(A, frac[i].min(axis=1), frac[i].max(axis=1),
                             color=colors[i], alpha=0.15, lw=0)
    ax1.set_ylim(-0.02, 1.02)
    ax1.set_xlim(A[0], A[-1])
    ax1.set_xlabel("Excitatory gain A (mV)")
    ax1.set_ylabel(f"Share of {cfg['window_s']:g} s windows with a spike")
    ax1.set_title("Seizure-window fraction", loc="left")
 
    ax2 = fig.add_subplot(gs[:, 1], sharex=ax1)
    for i in nonzero:  # sigma = 0 has ~zero power below onset, off a log axis
        ax2.plot(A, band[i].mean(axis=1), **style_for(i))
    ax2.set_yscale("log")
    ax2.set_xlabel("Excitatory gain A (mV)")
    b_lo, b_hi = cfg["seizure_band_Hz"]
    ax2.set_ylabel(f"Power in {b_lo:g}-{b_hi:g} Hz (mV², log)")
    ax2.set_title("Seizure-band power", loc="left")
 
    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    ax1.legend(loc="upper left", title="Input noise (Hz·√s)", title_fontsize=8)
 
    n = ex_y.shape[1]
    t = np.arange(n) / fs
    y_lo, y_hi = float(ex_y.min()), float(ex_y.max())
    pad = 0.06 * (y_hi - y_lo)
    axes = []
    for k, a in enumerate(ex_A):
        axt = fig.add_subplot(gs[k, 2], sharex=axes[0] if axes else None)
        axt.plot(t, ex_y[k], color=SERIES_1, lw=1)
        axt.axhline(float(cfg["spike_threshold_mV"]), color=MUTED, lw=0.8, ls=(0, (2, 2)))
        axt.set_ylim(y_lo - pad, y_hi + pad)
        axt.grid(axis="y", color=GRID, lw=0.6)
        axt.set_axisbelow(True)
        axt.text(0.01, 0.95, f"A = {a:g} mV", transform=axt.transAxes, color=INK,
                 fontsize=8, fontweight="bold", va="top",
                 bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
        axt.set_ylabel("y (mV)")
        if k < len(ex_A) - 1:
            axt.tick_params(labelbottom=False)
        axes.append(axt)
    axes[0].set_title(f"Dataset A values at σ = {ex_s:g}", loc="left")
    axes[-1].set_xlabel("Time after transient (s)")
 
    fig.suptitle(
        f"Input-noise sweep at p̄ = {cfg['p_mean']:g} Hz: where the seizure regime starts "
        f"for each σ",
        x=0.06, ha="left", color=INK, fontsize=12, fontweight="bold",
    )
    fig.text(
        0.06, 0.88,
        f"Euler–Maruyama at 2048 Hz, {cfg['duration_s']:g} s per run after a "
        f"{cfg['transient_s']:g} s transient, {frac.shape[2]} seeds per point; "
        "lines are seed means, shading on the left spans the seeds.\n"
        f"Right: dotted line = {cfg['spike_threshold_mV']:g} mV spike threshold. "
        "σ = 0 is left off the power panel (no power below onset).",
        color=INK_2, fontsize=9, ha="left",
    )
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


 # Diverging blue <-> red with a neutral gray midpoint (correlations, -1 ... +1)
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#104281", "#5598e7", "#b7d3f6", NEUTRAL, "#f2b3b2", "#e66767", "#a8302f"]
)

PARAM_UNITS = {"A": "mV", "B": "mV", "a": "1/s", "b": "1/s", "C": "",
               "e0": "1/s", "v0": "mV", "r": "1/mV"}


def _param_label(name: str) -> str:
    unit = PARAM_UNITS.get(name, "")
    return f"{name} ({unit})" if unit else name


def plot_f2(
    npz_path: Union[str, Path],
    cfg: Mapping[str, Any],
    out_path: Union[str, Path],
) -> Path:
    """Figure F2: fit-error landscapes (T2.1) and sensitivity ranking (T2.2).

    Top row: NMSE of the clean output over each parameter pair (log color
    scale, shared by all pairs; light = low error), true values ringed.
    Bottom left: Fisher-information eigenvalues (log scale), each labeled
    with the parameters that dominate its eigenvector. Bottom right:
    parameter correlation matrix from the inverse Fisher information.
    """
    _style()
    d = np.load(npz_path)
    pair_names = d["pair_names"]
    n_pairs = len(pair_names)
    names = [str(n) for n in d["sens_names"]]
    eig, vec, corr = d["eigvals"], d["eigvecs"], d["corr"]

    fig = plt.figure(figsize=(4.4 * max(n_pairs, 3), 9.6))
    gs = fig.add_gridspec(
        2, n_pairs, height_ratios=[1, 1.05], wspace=0.32, hspace=0.42,
        left=0.06, right=0.95, top=0.86, bottom=0.07,
    )

    # Top: landscapes on one shared log color scale
    all_nmse = np.concatenate([d[f"nmse_{k}"].ravel() for k in range(n_pairs)])
    pos = all_nmse[all_nmse > 0]
    vmin = max(float(pos.min()), 1e-4) if pos.size else 1e-4
    vmax = float(all_nmse.max())
    norm = LogNorm(vmin=vmin, vmax=vmax)
    im = None
    for k in range(n_pairs):
        ax = fig.add_subplot(gs[0, k])
        n1, n2 = (str(s) for s in pair_names[k])
        v1, v2, E = d[f"v1_{k}"], d[f"v2_{k}"], d[f"nmse_{k}"]
        d1, d2 = v1[1] - v1[0], v2[1] - v2[0]
        im = ax.imshow(
            np.clip(E.T, vmin, None), origin="lower", aspect="auto",
            extent=[v1[0] - d1 / 2, v1[-1] + d1 / 2, v2[0] - d2 / 2, v2[-1] + d2 / 2],
            cmap=SEQ_BLUE, norm=norm, interpolation="nearest",
        )
        t1, t2 = float(d[f"true_{k}"][0]), float(d[f"true_{k}"][1])
        ax.scatter([t1], [t2], s=60, facecolors="none", edgecolors=INK, linewidths=1.5, zorder=3)
        ax.set_xlabel(_param_label(n1))
        ax.set_ylabel(_param_label(n2))
        ax.set_title(f"({n1}, {n2})", loc="left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(True)
    cb = fig.colorbar(im, ax=fig.axes[:n_pairs], fraction=0.02, pad=0.015)
    cb.set_label("NMSE of y (log)", color=INK_2)
    cb.outline.set_edgecolor(AXIS)
    cb.ax.tick_params(colors=MUTED, labelsize=8)

    # Bottom row: its own split so both panels get the width they need
    gs_b = gs[1, :].subgridspec(1, 2, width_ratios=[1.5, 1], wspace=0.18)

    # Bottom left: Fisher eigenvalues
    axe = fig.add_subplot(gs_b[0, 0])
    idx = np.arange(1, len(eig) + 1)
    axe.scatter(idx, eig, s=40, color=SERIES_1, zorder=3)
    axe.set_yscale("log")
    axe.set_xticks(idx)
    axe.set_xlim(0.5, len(eig) + 0.9)
    lo, hi = float(eig.min()), float(eig.max())
    axe.set_ylim(lo / 3.0, hi * 3.0)
    for i in range(len(eig)):
        v = vec[:, i]
        top = np.argsort(-np.abs(v))[:2]
        lab = "\n".join(f"{names[j]} {v[j]:+.2f}" for j in top)
        axe.text(idx[i] + 0.12, eig[i], lab, color=INK_2, fontsize=7, ha="left", va="center")
    axe.grid(axis="y", color=GRID, lw=0.6)
    axe.set_axisbelow(True)
    axe.set_xlabel("Eigenvalue rank (1 = best-determined direction)")
    axe.set_ylabel("Fisher information eigenvalue (log)")
    axe.set_title("Fisher information eigenvalues, top two eigenvector loadings", loc="left")

    # Bottom right: correlation matrix (diagonal = 1 by definition, shown neutral)
    axc = fig.add_subplot(gs_b[0, 1])
    n = len(names)
    off_diag = np.where(np.eye(n, dtype=bool), np.nan, corr)
    cmap_c = DIVERGING.copy()
    cmap_c.set_bad(NEUTRAL)
    imc = axc.imshow(off_diag, cmap=cmap_c, vmin=-1.0, vmax=1.0, interpolation="nearest")
    axc.set_xticks(range(n))
    axc.set_yticks(range(n))
    axc.set_xticklabels(names)
    axc.set_yticklabels(names)
    axc.tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        axc.spines[side].set_visible(False)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            c = corr[i, j]
            axc.text(j, i, f"{c:+.2f}", ha="center", va="center", fontsize=7,
                     color=SURFACE if abs(c) > 0.6 else INK)
    axc.set_title("Parameter correlations (from F⁻¹)", loc="left")
    cbc = fig.colorbar(imc, ax=axc, fraction=0.04, pad=0.02)
    cbc.set_label("Correlation", color=INK_2)
    cbc.outline.set_edgecolor(AXIS)
    cbc.ax.tick_params(colors=MUTED, labelsize=8)

    A_true = float(d["theta_true_A"])
    fig.suptitle(
        f"F2. Identifiability at A = {A_true:g} mV: fit-error landscapes and sensitivity ranking",
        x=0.06, ha="left", color=INK, fontsize=12, fontweight="bold",
    )
    fig.text(
        0.06, 0.905,
        f"Reference: {cfg['dataset']} (record {cfg['record']}). Model runs restart from the true "
        f"state every {cfg['window_s']:g} s and use the record's realized input. "
        f"Grids span ±{100 * float(cfg['rel_range']):g}% of each true value; ring = true value.\n"
        f"Sensitivities are with respect to log parameters; Fisher information uses the "
        f"record's noise SD ({float(d['noise_sd']):.3g} mV).",
        color=INK_2, fontsize=9, ha="left",
    )
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# T4.3: H1 figures F3-F5 (data from experiments/11_h1_analysis.py, h1_analysis.json)
# ---------------------------------------------------------------------------

METHOD_LABEL = {"pinn": "PINN", "ukf": "Joint UKF"}
METHOD_COLOR = {"pinn": SERIES_1, "ukf": SERIES_2}


def _end_label(ax, x, y, text, color_ink=INK_2, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center",
                fontsize=8, color=color_ink)


def plot_f3(summary: Mapping[str, Any], out_path: Union[str, Path]) -> Path:
    """Figure F3: mean relative parameter error vs. SNR and recording duration.

    summary["by_cell"][cell][method]["relerr_mean"] = {mean, lo, hi} (bootstrap
    95% CI), pooled over the four A values (40 datasets per point). The
    nominal cell (10 dB, 10 s) is the shared middle point of both panels.
    """
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=True)
    panels = [
        (axes[0], [("snr_0dB", 0.0), ("snr_5dB", 5.0), ("nominal", 10.0), ("snr_20dB", 20.0)],
         "Observation SNR (dB)", "Error vs. noise (10 s records)", False),
        (axes[1], [("duration_2s", 2.0), ("duration_5s", 5.0), ("nominal", 10.0), ("duration_20s", 20.0)],
         "Recording duration (s)", "Error vs. duration (10 dB)", True),
    ]
    bc = summary["by_cell"]
    for ax, pts, xlabel, title, logx in panels:
        for j, m in enumerate(("pinn", "ukf")):
            x0 = np.array([x for _, x in pts])
            d = (-1 if j == 0 else 1) * 0.04          # small dodge so the two methods' intervals don't overlap
            xs = x0 * (1 + d) if logx else x0 + d * 10.0
            st = [bc[c][m]["relerr_mean"] for c, _ in pts]
            mean = np.array([s["mean"] for s in st])
            lo = np.array([s["lo"] for s in st]); hi = np.array([s["hi"] for s in st])
            ax.vlines(xs, lo, hi, color=METHOD_COLOR[m], lw=1.2, alpha=0.9)
            ax.plot(xs, mean, color=METHOD_COLOR[m], lw=2, marker="o", ms=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=METHOD_LABEL[m], zorder=3)
            _end_label(ax, xs[-1], mean[-1], METHOD_LABEL[m])
        if logx:
            ax.set_xscale("log")
        ax.set_xticks([x for _, x in pts])
        ax.set_xticklabels([f"{x:g}" for _, x in pts])
        ax.minorticks_off()
        ax.set_xlim(min(x for _, x in pts) * (0.8 if logx else 1) - (0 if logx else 1.5),
                    max(x for _, x in pts) * (1.6 if logx else 1) + (0 if logx else 4))
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_yscale("log")
    axes[0].set_ylabel("Mean relative error of A and B")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncol=2, bbox_to_anchor=(0.01, 0.92))
    fig.suptitle("F3. Parameter error vs. SNR and duration (mean, 95% bootstrap CI, 40 datasets per point)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


STATE_LABELS = ["y0 (mV)", "y1 (mV)", "y2 (mV)", "y3 (mV/s)", "y4 (mV/s)", "y5 (mV/s)"]


def plot_f4(t: np.ndarray, x_true: np.ndarray, x_hat: Mapping[str, np.ndarray],
            nrmse: Mapping[str, Any], title: str, out_path: Union[str, Path],
            window: Any = None) -> Path:
    """Figure F4: hidden-state reconstructions on one example dataset.

    t (n,), x_true (n, 6), x_hat[method] (n, 6); nrmse[method] (6,) over the
    whole record. window = (t0, t1) restricts the plotted span.
    """
    _style()
    m = np.ones_like(t, dtype=bool) if window is None else (t >= window[0]) & (t <= window[1])
    fig, axes = plt.subplots(6, 1, figsize=(8.0, 9.0), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(t[m], x_true[m, i], color=AXIS, lw=4.0, solid_capstyle="round", label="True", zorder=1)
        ax.plot(t[m], x_hat["pinn"][m, i], color=METHOD_COLOR["pinn"], lw=1.4, label=METHOD_LABEL["pinn"], zorder=3)
        ax.plot(t[m], x_hat["ukf"][m, i], color=METHOD_COLOR["ukf"], lw=1.4, ls=(0, (4, 2)),
                label=METHOD_LABEL["ukf"], zorder=2)
        ax.set_ylabel(STATE_LABELS[i])
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.text(1.0, 1.02, f"NRMSE  PINN {nrmse['pinn'][i]:.3f}   UKF {nrmse['ukf'][i]:.3f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=INK_2)
    axes[-1].set_xlabel("Time (s)")
    axes[0].legend(loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.55))
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


CELL_LABELS = {
    "nominal": "Nominal (10 s, 10 dB, 1 rec, ±25%)", "duration_2s": "Duration 2 s",
    "duration_5s": "Duration 5 s", "duration_20s": "Duration 20 s", "snr_20dB": "SNR 20 dB",
    "snr_5dB": "SNR 5 dB", "snr_0dB": "SNR 0 dB", "init_10": "Start ±10%", "init_50": "Start ±50%",
    "records_3": "3 records", "records_5": "5 records", "mean_input": "Mean input p̄ only",
}


def plot_f5(summary: Mapping[str, Any], cells: Any, hardware: Mapping[str, str],
            out_path: Union[str, Path]) -> Path:
    """Figure F5: convergence rate (Wilson 95% CI) and runtime per fit, per cell.

    summary["by_cell"][cell][method]["convergence"] = {rate, lo, hi} and
    ["runtime"] = {median, q25, q75} (seconds). hardware[method] labels where
    each method ran.
    """
    _style()
    cells = list(cells)
    ys = np.arange(len(cells))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.0), sharey=True,
                             gridspec_kw={"width_ratios": [1.15, 1.0]})
    bc = summary["by_cell"]
    off = {"pinn": 0.17, "ukf": -0.17}
    for m in ("pinn", "ukf"):
        cv = [bc[c][m]["convergence"] for c in cells]
        rt = [bc[c][m]["runtime"] for c in cells]
        y = ys + off[m]
        axes[0].hlines(y, [s["lo"] for s in cv], [s["hi"] for s in cv], color=METHOD_COLOR[m], lw=1.6)
        axes[0].plot([s["rate"] for s in cv], y, "o", color=METHOD_COLOR[m], ms=6,
                     markeredgecolor=SURFACE, markeredgewidth=1.5, label=METHOD_LABEL[m], zorder=3)
        axes[1].hlines(y, [s["q25"] for s in rt], [s["q75"] for s in rt], color=METHOD_COLOR[m], lw=1.6)
        axes[1].plot([s["median"] for s in rt], y, "o", color=METHOD_COLOR[m], ms=6,
                     markeredgecolor=SURFACE, markeredgewidth=1.5,
                     label=f"{METHOD_LABEL[m]} ({hardware[m]})", zorder=3)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([CELL_LABELS.get(c, c) for c in cells])
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_xlabel("Convergence rate (mean relative error < 10%)")
    axes[0].set_title("Convergence rate, Wilson 95% CI", loc="left")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Wall-clock time per fit (s)")
    axes[1].set_title("Runtime, median and IQR", loc="left")
    for ax in axes:
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.tick_params(axis="y", length=0)
    axes[0].legend(loc="lower left", ncol=2, bbox_to_anchor=(0.0, 1.07), borderaxespad=0)
    axes[1].legend(loc="lower left", ncol=2, bbox_to_anchor=(0.0, 1.07), borderaxespad=0)
    fig.suptitle("F5. Convergence rate and runtime (40 datasets per cell)", x=0.01, ha="left",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# T6.3: H2 figures F6-F8 (data from experiments/14_h2_analysis.py, h2_analysis.json)
# ---------------------------------------------------------------------------

CONTROLLER_ORDER = ["oracle", "pinn", "ukf", "open_loop", "none"]
CONTROLLER_LABEL = {"oracle": "Oracle LQR", "pinn": "PINN-based LQR", "ukf": "UKF-based LQR",
                    "open_loop": "Open-loop pulses", "none": "No stimulation"}
CONTROLLER_COLOR = {"oracle": INK, "pinn": SERIES_1, "ukf": SERIES_2, "open_loop": MUTED, "none": MUTED}


def plot_f6(traces: Mapping[str, Mapping[str, Any]], title: str, onset_s: float,
            out_path: Union[str, Path]) -> Path:
    """Figure F6: one closed-loop trial for each controller (same plant noise).

    traces[controller] = {t (n,), y (n,) clean EEG, u (n,) stimulation, note (str)}.
    Left column EEG, right column stimulation; common y-limits per column.
    """
    _style()
    names = [c for c in CONTROLLER_ORDER if c in traces]
    fig, axes = plt.subplots(len(names), 2, figsize=(10.0, 1.7 * len(names) + 0.8), sharex=True,
                             gridspec_kw={"width_ratios": [1.6, 1.0]})
    ys = np.concatenate([np.asarray(traces[c]["y"]) for c in names])
    us = np.concatenate([np.asarray(traces[c]["u"]) for c in names])
    ylo, yhi = float(ys.min()), float(ys.max()); pad = 0.05 * (yhi - ylo)
    umax = max(1.0, float(np.abs(us).max())) * 1.08
    for i, c in enumerate(names):
        tr = traces[c]
        col = CONTROLLER_COLOR[c]
        ay, au = axes[i, 0], axes[i, 1]
        ay.plot(tr["t"], tr["y"], color=col, lw=1.0)
        au.plot(tr["t"], tr["u"], color=col, lw=0.9, drawstyle="steps-post")
        ay.set_ylim(ylo - pad, yhi + pad)
        au.set_ylim(-umax, umax)
        for ax in (ay, au):
            ax.axvline(onset_s, color=AXIS, lw=1.0, ls=(0, (3, 2)))
            ax.grid(axis="y", color=GRID, lw=0.6)
        ay.set_ylabel("EEG (mV)")
        au.set_ylabel("u (Hz)")
        ay.set_title(f"{CONTROLLER_LABEL[c]}   {tr.get('note', '')}", loc="left", fontsize=9)
    axes[0, 1].set_title("Stimulation", loc="left", fontsize=9)
    axes[-1, 0].set_xlabel("Time (s); controller on at the dashed line")
    axes[-1, 1].set_xlabel("Time (s)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_f7(summary: Mapping[str, Any], title: str, out_path: Union[str, Path]) -> Path:
    """Figure F7: success rate, time to suppression and stimulation energy per controller.

    summary[controller] = {success {rate, lo, hi, k, n}, tts {median, q25, q75, n_censored,
    values}, energy {mean, lo, hi, values}} for the main cell's paired trials.
    """
    _style()
    names = [c for c in CONTROLLER_ORDER if c in summary]
    ys = np.arange(len(names))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 0.55 * len(names) + 2.0), sharey=True)
    rng = np.random.default_rng(0)
    for y, c in zip(ys, names):
        s = summary[c]
        col = CONTROLLER_COLOR[c]
        sc = s["success"]
        axes[0].hlines(y, sc["lo"], sc["hi"], color=col, lw=1.6)
        axes[0].plot(sc["rate"], y, "o", color=col, ms=7, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
        axes[0].annotate(f"{sc['k']}/{sc['n']}", (sc["hi"], y), xytext=(6, 0), textcoords="offset points",
                         va="center", fontsize=8, color=INK_2)
        tt = s["tts"]
        v = np.asarray(tt["values"]); cen = np.asarray(tt["censored"], dtype=bool)
        jit = (rng.random(v.size) - 0.5) * 0.36
        axes[1].plot(v[~cen], y + jit[~cen], "o", color=col, ms=3.5, alpha=0.45, mec="none")
        axes[1].plot(v[cen], y + jit[cen], "o", ms=3.5, mfc="none", mec=col, alpha=0.7)
        axes[1].hlines(y, tt["q25"], tt["q75"], color=col, lw=2.2, zorder=3)
        axes[1].plot(tt["median"], y, "D", color=col, ms=6.5, markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=4)
        en = s["energy"]
        ev = np.asarray(en["values"])
        jit = (rng.random(ev.size) - 0.5) * 0.36
        axes[2].plot(ev, y + jit, "o", color=col, ms=3.5, alpha=0.45, mec="none")
        axes[2].hlines(y, en["lo"], en["hi"], color=col, lw=2.2, zorder=3)
        axes[2].plot(en["mean"], y, "D", color=col, ms=6.5, markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=4)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([CONTROLLER_LABEL[c] for c in names])
    axes[0].set_xlim(-0.03, 1.18)
    axes[0].set_xlabel("Success rate (Wilson 95% CI)")
    axes[0].set_title("Success", loc="left")
    axes[1].set_xlabel("Time to suppression (s); hollow = censored at 7 s")
    axes[1].set_title("Time to suppression: median (◆), IQR", loc="left")
    axes[2].set_xlabel("Stimulation energy (Hz² s)")
    axes[2].set_title("Energy: mean (◆), 95% bootstrap CI", loc="left")
    for ax in axes:
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.tick_params(axis="y", length=0)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_f8(curve: Any, points: Mapping[str, Any], bins: Mapping[str, Any], params: Any,
            title: str, out_path: Union[str, Path]) -> Path:
    """Figure F8: mismatch degradation curve with the PINN and UKF controllers placed on it.

    curve: rows {param, delta, success_rate, success_lo, success_hi, energy_median,
    energy_q25, energy_q75} (delta = 0 belongs to every parameter's curve).
    points[method] = {err_<p> (n,) signed relative errors, energy (n,)}.
    bins[method][p] = rows {center, rate, lo, hi, n} at the curve's offsets.
    """
    _style()
    fig, axes = plt.subplots(2, len(params), figsize=(5.2 * len(params), 7.0), sharex="col")
    axes = np.atleast_2d(axes)
    for j, p in enumerate(params):
        cv = sorted([r for r in curve if r["param"] in (p, "none")], key=lambda r: r["delta"])
        x = np.array([100 * r["delta"] for r in cv])
        a_s, a_e = axes[0, j], axes[1, j]
        a_s.vlines(x, [r["success_lo"] for r in cv], [r["success_hi"] for r in cv], color=INK, lw=1.2)
        a_s.plot(x, [r["success_rate"] for r in cv], color=INK, lw=2, marker="o", ms=6,
                 markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"True model, {p} offset", zorder=3)
        a_e.fill_between(x, [r["energy_q25"] for r in cv], [r["energy_q75"] for r in cv], color=AXIS, alpha=0.45,
                         lw=0, label="True model, IQR")
        a_e.plot(x, [r["energy_median"] for r in cv], color=INK, lw=2, marker="o", ms=6,
                 markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"True model, {p} offset (median)", zorder=3)
        for k, m in enumerate(("pinn", "ukf")):
            b = [r for r in bins[m][p] if r["n"] > 0]
            dx = (-1.2 if k == 0 else 1.2)
            bx = np.array([100 * r["center"] for r in b]) + dx
            a_s.vlines(bx, [r["lo"] for r in b], [r["hi"] for r in b], color=METHOD_COLOR[m], lw=1.2)
            a_s.plot(bx, [r["rate"] for r in b], "s", color=METHOD_COLOR[m], ms=6, markeredgecolor=SURFACE,
                     markeredgewidth=1.2, label=f"{METHOD_LABEL[m]}-based (binned)", zorder=4)
            pt = points[m]
            e = np.asarray(pt[f"err_{p}"]) * 100; en = np.asarray(pt["energy"])
            ok = np.isfinite(en) & (en > 0)
            a_e.plot(e[ok], en[ok], "o", color=METHOD_COLOR[m], ms=3.5, alpha=0.35, mec="none",
                     label=f"{METHOD_LABEL[m]}-based (trials)")
        a_s.set_ylim(-0.03, 1.05)
        a_s.set_ylabel("Success rate (Wilson 95% CI)")
        a_s.set_title(f"Error in {p}: success", loc="left")
        a_e.set_yscale("log")
        a_e.set_ylabel("Stimulation energy (Hz² s)")
        a_e.set_xlabel(f"Signed relative error in {p} (%)")
        a_e.set_title(f"Error in {p}: energy", loc="left")
        for ax in (a_s, a_e):
            ax.axvline(0, color=AXIS, lw=0.8)
            ax.grid(color=GRID, lw=0.6)
            ax.set_xlim(-100, 100)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [
        Line2D([], [], color=INK, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5,
               label="True model with one parameter offset (success; energy median)"),
        Patch(facecolor=AXIS, alpha=0.45, label="True model: energy IQR"),
        Line2D([], [], ls="none", marker="s", ms=6, color=METHOD_COLOR["pinn"], mec=SURFACE,
               label=f"{METHOD_LABEL['pinn']}-based controllers: success, binned"),
        Line2D([], [], ls="none", marker="s", ms=6, color=METHOD_COLOR["ukf"], mec=SURFACE,
               label=f"{METHOD_LABEL['ukf']}-based controllers: success, binned"),
        Line2D([], [], ls="none", marker="o", ms=4, color=METHOD_COLOR["pinn"], alpha=0.5, mec="none",
               label=f"{METHOD_LABEL['pinn']}-based: energy per trial"),
        Line2D([], [], ls="none", marker="o", ms=4, color=METHOD_COLOR["ukf"], alpha=0.5, mec="none",
               label=f"{METHOD_LABEL['ukf']}-based: energy per trial"),
    ]
    fig.legend(handles=handles, loc="upper left", ncol=3, bbox_to_anchor=(0.01, 0.955), fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# T7: CHB-MIT figure F9 (data from experiments/15_chbmit.py, chbmit.json)
# ---------------------------------------------------------------------------

STATE_STYLE = {"ictal": dict(color=INK, ls="-", marker="D"), "interictal": dict(color=MUTED, ls=(0, (4, 2)), marker="o")}


def plot_f9(result: Mapping[str, Any], band: Any, out_path: Union[str, Path], fit_window_s: float = 4.0) -> Path:
    """Figure F9: CHB-MIT spectra, an example PINN fit, and the fitted A and B per segment.

    One row per subject: (a) Welch spectra of every segment on the chosen channel,
    seizure band shaded; (b) the first ictal segment (scaled, mean removed) and the
    PINN's output over the first fit_window_s; (c) fitted (A, B) of every segment.
    """
    _style()
    segs = result["segments"]
    subjects = list(dict.fromkeys(s["subject"] for s in segs))
    fig, axes = plt.subplots(len(subjects), 3, figsize=(12.0, 3.3 * len(subjects) + 0.9),
                             gridspec_kw={"width_ratios": [1.0, 1.35, 0.85]})
    axes = np.atleast_2d(axes)
    for i, subj in enumerate(subjects):
        ss = [s for s in segs if s["subject"] == subj]
        ap, af, ab = axes[i]
        seen = set()
        for s in ss:
            st = STATE_STYLE[s["state"]]
            f = np.asarray(s["psd_f"]); P = np.asarray(s["psd"])
            m = (f >= 0.5) & (f <= 40)
            ap.plot(f[m], P[m], color=st["color"], ls=st["ls"], lw=1.3,
                    label=s["state"].capitalize() if s["state"] not in seen else None)
            seen.add(s["state"])
        ap.axvspan(band[0], band[1], color=GRID, alpha=0.6, lw=0)
        ap.set_yscale("log")
        ap.set_xlabel("Frequency (Hz)")
        ap.set_ylabel("PSD (µV²/Hz)")
        ap.set_title(f"{subj}, {ss[0]['channel']}: spectra (2–7 Hz shaded)", loc="left", fontsize=9)
        ap.legend(loc="upper right", fontsize=8)
        ap.grid(color=GRID, lw=0.6)

        ex = next(s for s in ss if s["state"] == "ictal")
        y, yf = np.asarray(ex["y"]), np.asarray(ex["y_fit"])
        n = int(fit_window_s * 256)
        t = np.arange(n) / 256
        af.plot(t, y[:n], color=AXIS, lw=3.0, label="EEG (scaled, mean removed)")
        af.plot(t, yf[:n], color=SERIES_1, lw=1.3, label="PINN output y1 - y2")
        af.set_xlabel(f"Time from segment start (s), {ex['file']} @ {ex['start_s']:.0f} s")
        af.set_ylabel("mV (model units)")
        af.set_title(f"Ictal fit: R² = {ex['r2']:.2f}", loc="left", fontsize=9)
        af.legend(loc="upper right", fontsize=8)
        af.grid(axis="y", color=GRID, lw=0.6)

        seen = set()
        for s in ss:
            st = STATE_STYLE[s["state"]]
            ab.plot(s["A_hat"], s["B_hat"], st["marker"], color=st["color"], ms=8, mec=SURFACE, mew=1.5,
                    label=s["state"].capitalize() if s["state"] not in seen else None, zorder=3)
            seen.add(s["state"])
        ab.plot(3.25, 22.0, "+", color=INK_2, ms=10, mew=1.5, label="Start (healthy defaults)")
        ab.set_xlabel("Fitted A (mV)")
        ab.set_ylabel("Fitted B (mV)")
        ab.set_title("Fitted parameters per segment", loc="left", fontsize=9)
        ab.legend(loc="best", fontsize=7.5)
        ab.grid(color=GRID, lw=0.6)
    fig.suptitle("F9. CHB-MIT feasibility check: spectra, PINN fit, and fitted parameters (interictal vs ictal)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path
