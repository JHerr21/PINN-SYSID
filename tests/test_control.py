"""T5.1-T5.5: fixed points, linearization, LQR, closed-loop runner and control metrics."""

import numpy as np
import pytest
import scipy.linalg as sl
import torch

from sz import metrics as M
from sz.closed_loop import pulse_amplitude_for_energy, pulse_schedule, run_trial
from sz.control import (C_OUT, LQRController, design_lqr, discretize, fixed_points, linearize,
                        operating_point, saturate)
from sz.model import make_params, vector_field

P_BAR = 90.0
TRIAL = {"p_bar": P_BAR, "sigma": 1.326, "transient_s": 0.5, "off_s": 1.0, "on_s": 1.0, "snr_db": 10.0,
         "estimator": {"alpha": 0.1, "q_state": 1e-4}}


@pytest.mark.parametrize("A,n_expected", [(3.25, 3), (3.75, 1), (4.0, 1), (4.5, 1)])
def test_fixed_points_solve_the_vector_field(A, n_expected):
    th = make_params(A=A)
    fps = fixed_points(th, P_BAR)
    assert len(fps) == n_expected
    for x in fps:
        f = vector_field(torch.tensor(x), th, P_BAR).abs().max()
        assert float(f) < 1e-8


@pytest.mark.parametrize("A", [3.75, 4.0, 4.5])
def test_seizure_fixed_point_is_an_unstable_focus(A):
    th = make_params(A=A)
    Ac, _ = linearize(th, operating_point(th, P_BAR), P_BAR)
    ev = np.linalg.eigvals(Ac)
    top = ev[np.argmax(ev.real)]
    assert top.real > 0 and abs(top.imag) > 0


def test_linearization_matches_finite_differences():
    th = make_params(A=4.0)
    x = operating_point(th, P_BAR)
    Ac, Bc = linearize(th, x, P_BAR)
    f = lambda z, u=0.0: vector_field(torch.tensor(z), th, P_BAR, u).numpy()
    h = 1e-6
    Afd = np.stack([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(6)], axis=1)
    np.testing.assert_allclose(Ac, Afd, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(Bc[:, 0], (f(x, h) - f(x, -h)) / (2 * h), rtol=1e-6, atol=1e-8)
    assert np.count_nonzero(Bc) == 1 and Bc[4, 0] == pytest.approx(th["A"] * th["a"])


def test_zoh_discretization():
    Ac = np.array([[0.0, 1.0], [-4.0, -0.5]]); Bc = np.array([[0.0], [1.0]])
    Ad, Bd = discretize(Ac, Bc, fs=256.0)
    np.testing.assert_allclose(Ad, sl.expm(Ac / 256.0), rtol=1e-12)
    # B_d = int_0^T exp(A s) ds B
    s = np.linspace(0, 1 / 256.0, 2001)
    integ = np.trapezoid(np.stack([sl.expm(Ac * si) @ Bc for si in s]), s, axis=0)
    np.testing.assert_allclose(Bd, integ, rtol=1e-6)


@pytest.mark.parametrize("A", [3.75, 4.0, 4.5])
@pytest.mark.parametrize("R", [1e-4, 1e-1])
def test_lqr_closed_loop_is_stable(A, R):
    d = design_lqr(make_params(A=A), P_BAR, R, u_max=90.0)
    assert d["stable"] and d["rho_closed"] < 1.0
    assert np.abs(np.linalg.eigvals(d["Ad"])).max() > 1.0          # open loop unstable


def test_controller_saturates():
    d = design_lqr(make_params(A=4.0), P_BAR, 1e-3, u_max=90.0)
    c = LQRController(d)
    assert c(d["x_star"]) == 0.0
    big = d["x_star"] + 1e3 * np.sign(-d["K"].ravel())
    assert c(big) == 90.0 and saturate(-500.0, 90.0) == -90.0


def test_pulse_schedule_and_energy():
    u = pulse_schedule(10.0, 50.0, 256 * 7)
    assert np.count_nonzero(u) == 70 and set(np.unique(u)) == {0.0, 50.0}
    amp = pulse_amplitude_for_energy(20.0, 1000.0, 256 * 7)
    assert M.stimulation_energy(pulse_schedule(20.0, amp, 256 * 7)) == pytest.approx(1000.0)
    assert pulse_schedule(5.0, 500.0, 256, u_max=90.0).max() == 90.0
    assert np.count_nonzero(pulse_schedule(100.0, 1.0, 256)) == 100


def test_window_measures_are_aligned():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(600)
    ll = M.line_length(y)
    assert ll.shape == (600 - 256,)
    assert ll[10] == pytest.approx(np.abs(np.diff(y[10:267])).sum())
    bp = M.band_power_series(y)
    assert bp.shape == (600 - 256,) and bp[10] == pytest.approx(M.band_power(y[10:266], nperseg=256))


def test_success_and_time_to_suppression():
    fs = 256
    t = np.arange(10 * fs) / fs
    y = np.where(t < 5.0, 5 * np.sin(2 * np.pi * 4 * t), 0.0)      # rhythm stops at 5 s
    onset = 3 * fs
    for meas in ("band", "ll"):
        assert M.suppression_success(y, 1e-3, measure=meas)
        ts, cens = M.time_to_suppression(y, onset, 1e-3, measure=meas)
        # 5 s stop + 1 s window - 3 s onset; the band measure's Hann taper lets it cross a little earlier
        assert not cens and ts == pytest.approx(3.0, abs=2 / fs if meas == "ll" else 0.15)
    ts, cens = M.time_to_suppression(5 * np.sin(2 * np.pi * 4 * t), onset, 1e-3, measure="band")
    assert cens and ts == pytest.approx((len(t) - 1 - onset) / fs)
    assert not M.suppression_success(5 * np.sin(2 * np.pi * 4 * t), 1e-3, measure="band")
    assert M.suppression_depth(1.0, 4.0) == pytest.approx(75.0)
    healthy = [0.1 * np.random.default_rng(i).standard_normal(2560) for i in range(2)]
    vals = [np.abs(np.diff(h[s:s + 257])).sum() for h in healthy for s in range(0, 2560 - 256, 256)]
    assert M.ll_threshold(healthy) == pytest.approx(np.mean(vals) + 3 * np.std(vals))


def test_trials_are_paired_and_the_uncontrolled_part_is_shared():
    th = make_params(A=4.0)
    n_on = 256
    a = run_trial(th, "none", TRIAL, 5, 6)
    b = run_trial(th, "open_loop", TRIAL, 5, 6, schedule=pulse_schedule(10.0, 50.0, n_on))
    on = a["onset"]
    assert on == 256 and a["y_clean"].shape == (512,)
    np.testing.assert_array_equal(a["y_clean"][:on + 1], b["y_clean"][:on + 1])
    np.testing.assert_allclose(a["y_obs"] - a["y_clean"], b["y_obs"] - b["y_clean"], rtol=0, atol=1e-12)
    assert not np.array_equal(a["y_clean"][on + 2:], b["y_clean"][on + 2:])
    assert np.all(a["u"] == 0) and np.count_nonzero(b["u"][:on]) == 0


def test_oracle_trial_runs_the_estimator_and_reduces_the_seizure():
    th = make_params(A=4.0)
    d = design_lqr(th, P_BAR, 1e-3, u_max=90.0)
    cfg = {**TRIAL, "on_s": 2.0}
    o = run_trial(th, "lqr", cfg, 5, 6, model_theta=th, controller=LQRController(d))
    n = run_trial(th, "none", cfg, 5, 6)
    assert o["x_hat"].shape == o["x"].shape and np.isfinite(o["x_hat"]).all()
    assert np.abs(o["u"]).max() <= 90.0 and np.count_nonzero(o["u"][:o["onset"]]) == 0
    nr = M.state_nrmse(o["x_hat"], o["x"])
    assert np.all(nr < 1.0)
    assert M.band_power(o["y_clean"][-256:]) < 0.1 * M.band_power(n["y_clean"][-256:])
    with pytest.raises(ValueError):
        run_trial(th, "lqr", cfg, 5, 6)


@pytest.mark.parametrize("freq,energy", [(5.0, 14237.0), (10.0, 5570.0), (100.0, 3192.0)])
def test_matched_pulses_hit_the_energy_under_the_limit(freq, energy):
    from sz.closed_loop import matched_pulse_schedule
    u, amp, k, matched = matched_pulse_schedule(freq, energy, 256 * 7, 90.0)
    assert matched and amp <= 90.0 and u.max() <= 90.0
    assert M.stimulation_energy(u) == pytest.approx(energy)
    if k > 1:   # narrowest width that fits: one sample narrower would need more than u_max
        assert pulse_amplitude_for_energy(freq, energy, 256 * 7, k - 1) > 90.0
