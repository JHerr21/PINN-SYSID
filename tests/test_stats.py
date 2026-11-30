"""T4.3: bootstrap, Wilson, Wilcoxon and Holm (sz.stats)."""

import numpy as np
import pytest
from scipy import stats as st

from sz.stats import bootstrap_mean_ci, holm, wilcoxon_paired, wilson_interval


def test_bootstrap_ci_brackets_the_mean_and_shrinks_with_n():
    rng = np.random.default_rng(0)
    small = bootstrap_mean_ci(rng.normal(1.0, 1.0, 20), rng=np.random.default_rng(1))
    big = bootstrap_mean_ci(rng.normal(1.0, 1.0, 2000), rng=np.random.default_rng(1))
    for r in (small, big):
        assert r["lo"] < r["mean"] < r["hi"]
    assert (big["hi"] - big["lo"]) < (small["hi"] - small["lo"])
    # roughly the normal-theory interval for a large sample
    assert big["hi"] - big["lo"] == pytest.approx(2 * 1.96 / np.sqrt(2000), rel=0.15)
    assert bootstrap_mean_ci([np.nan, 2.0, 2.0])["mean"] == 2.0
    assert np.isnan(bootstrap_mean_ci([])["mean"])


def test_wilson_matches_known_values():
    r = wilson_interval(0, 10)
    assert r["rate"] == 0.0 and r["lo"] == 0.0 and r["hi"] == pytest.approx(0.2775, abs=1e-4)
    r = wilson_interval(38, 40)
    assert r["rate"] == pytest.approx(0.95)
    assert r["lo"] == pytest.approx(0.8350, abs=1e-3) and r["hi"] == pytest.approx(0.9862, abs=1e-3)


def test_wilcoxon_matches_scipy_and_reports_the_median_difference():
    rng = np.random.default_rng(2)
    a = rng.normal(0.10, 0.02, 30); b = a - rng.normal(0.01, 0.01, 30)
    w = wilcoxon_paired(a, b)
    ref = st.wilcoxon(a - b)
    assert w["p"] == pytest.approx(ref.pvalue) and w["statistic"] == pytest.approx(ref.statistic)
    assert w["median_diff"] == pytest.approx(np.median(a - b)) and w["n"] == 30
    same = wilcoxon_paired([1.0, 2.0], [1.0, 2.0])
    assert same["p"] == 1.0 and same["n_nonzero"] == 0
    with pytest.raises(ValueError):
        wilcoxon_paired([1.0], [1.0, 2.0])


def test_holm_step_down():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    assert holm([0.5, 0.9]).max() <= 1.0
    adj = holm(np.random.default_rng(3).uniform(size=24))
    assert np.all(adj >= 0) and np.all(adj <= 1)
