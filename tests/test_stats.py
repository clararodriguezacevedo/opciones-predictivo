# Los tests verifican sensibilidad (detectar cambios chicos) y especificidad (no inventar diferencias)

import numpy as np
import pytest

from opciones import stats as st


def per_basin_scores(n=600, shift=0.0, noise=0.01, seed=0):
    # simula NSE por cuenca de dos modelos, con mucha variacion entre cuencas y poca dentro de cada par
    rng = np.random.default_rng(seed)
    base = rng.beta(5, 2, n)
    a = base + rng.normal(0, noise, n)
    b = base + shift + rng.normal(0, noise, n)
    return a, b


def test_paired_detects_small_shift_that_unpaired_misses():
    a, b = per_basin_scores(shift=0.003, noise=0.01)
    paired = st.paired_compare(a, b, n_boot=2_000, n_perm=20_000)
    unpaired = st.two_sample_compare(a, b, n_boot=2_000)
    assert paired.wilcoxon.p_value < 0.01
    assert paired.sign_flip.p_value < 0.01
    assert paired.mean_diff.low > 0
    assert unpaired.mann_whitney.p_value > 0.05


def test_paired_no_false_positive_under_null():
    rejections = 0
    for seed in range(40):
        a, b = per_basin_scores(shift=0.0, seed=seed)
        res = st.paired_compare(a, b, n_boot=500, n_perm=2_000, seed=seed)
        rejections += res.wilcoxon.p_value < 0.05
    assert rejections <= 6


def test_paired_direction_and_counts():
    a = np.array([0.5, 0.6, 0.7, 0.8, np.nan])
    b = np.array([0.6, 0.6, 0.8, 0.9, 0.1])
    res = st.paired_compare(a, b, n_boot=500, n_perm=1_000)
    assert res.n == 4
    assert (res.wins_b, res.losses_b, res.ties) == (3, 0, 1)
    assert res.mean_diff.point == pytest.approx(0.075)


def test_sign_flip_exact_small_n():
    d = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    res = st.sign_flip_test(d)
    assert res.test == "sign_flip_exact"
    assert res.p_value == pytest.approx(2 / 32)


def test_mde_shrinks_with_n():
    assert st.mde_paired(0.02, 600) < st.mde_paired(0.02, 60)
    assert st.mde_paired(0.02, 600) == pytest.approx(0.002287, rel=1e-3)


def test_tost_equivalence():
    a, b = per_basin_scores(shift=0.0, noise=0.01)
    assert st.tost_paired(a, b, margin=0.005).extra["equivalent"]
    a, b = per_basin_scores(shift=0.01, noise=0.01)
    assert not st.tost_paired(a, b, margin=0.005).extra["equivalent"]


def test_bootstrap_ci_contains_true_value():
    x = np.random.default_rng(1).normal(3.0, 1.0, 2_000)
    est = st.bootstrap_ci(x, np.mean, n_boot=2_000)
    assert est.low < 3.0 < est.high
    assert est.high - est.low < 0.15


def test_two_sample_detects_distribution_shift():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, 3_000)
    y = rng.normal(0.1, 1, 3_000)
    res = st.two_sample_compare(x, y, n_boot=1_000)
    assert res.mann_whitney.p_value < 0.01
    assert res.ks.p_value < 0.05
    assert res.median_diff.excludes_zero() and res.median_diff.low > 0


def test_spearman_ci():
    rng = np.random.default_rng(3)
    x = rng.normal(size=300)
    y = x + rng.normal(scale=2, size=300)
    res = st.spearman_ci(x, y, n_boot=1_000)
    assert res.ci_low < res.statistic < res.ci_high
    assert res.p_value < 0.001


def test_kruskal_and_chi2_effects():
    rng = np.random.default_rng(4)
    res = st.kruskal_eps2(rng.normal(0, 1, 200), rng.normal(0.5, 1, 200), rng.normal(1, 1, 200))
    assert res.p_value < 1e-6 and 0 < res.effect < 1
    v = st.chi2_cramers_v([[50, 0], [0, 50]])
    assert v.effect == pytest.approx(1.0, abs=0.03)


def test_holm():
    adj = st.holm([0.01, 0.04, 0.03])
    assert adj.tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_comparisons_serialize_for_logging():
    a, b = per_basin_scores(n=50)
    d = st.paired_compare(a, b, n_boot=200, n_perm=500).to_dict()
    assert d["wilcoxon"]["test"] == "wilcoxon_signed_rank" and "low" in d["mean_diff"]
