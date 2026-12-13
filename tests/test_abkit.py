import numpy as np
import pytest
from scipy import stats

import abkit as ab
from abkit.simulate import assign, simulate_experiment


def test_proportion_test_matches_scipy_z():
    rng = np.random.default_rng(0)
    c, t = rng.random(20000) < 0.10, rng.random(20000) < 0.11
    e = ab.proportion_test(c, t)
    p1, p2 = c.mean(), t.mean()
    se = np.sqrt(p1 * (1 - p1) / len(c) + p2 * (1 - p2) / len(t))
    assert e.p_value == pytest.approx(2 * stats.norm.sf(abs(p2 - p1) / se), rel=1e-3)


def test_srm_flags_broken_split():
    assert ab.srm_check(50_000, 50_100) > 0.5
    assert ab.srm_check(50_000, 52_000) < 1e-6


def test_benjamini_hochberg_known_values():
    adj = ab.benjamini_hochberg([0.01, 0.04, 0.03, 0.20])
    np.testing.assert_allclose(adj, [0.04, 0.0533333, 0.0533333, 0.20], rtol=1e-4)


def test_sample_size_proportion_textbook_case():
    # 10% baseline, 10% relative lift, alpha 5%, power 80%: about 14.7k per arm.
    assert 14_500 < ab.sample_size_proportion(0.10, 0.10) < 15_000


def test_power_matches_sample_size():
    n = ab.sample_size_means(sd=10, mde_abs=1)
    assert ab.power_means(10, 1, n) == pytest.approx(0.80, abs=0.01)


def test_cuped_is_unbiased_and_reduces_variance():
    rng = np.random.default_rng(1)
    ests_raw, ests_cuped = [], []
    for _ in range(300):
        x = rng.normal(10, 3, 4000)
        y = 2 + 0.9 * x + rng.normal(0, 2, 4000)
        g = rng.random(4000) < 0.5
        y = y + 0.5 * g
        ests_raw.append(ab.mean_test(y[~g], y[g]).diff)
        e, _ = ab.cuped_test(y[~g], x[~g], y[g], x[g])
        ests_cuped.append(e.diff)
    assert np.mean(ests_cuped) == pytest.approx(0.5, abs=0.02)
    assert np.var(ests_cuped) < 0.5 * np.var(ests_raw)


def test_delta_method_covers_while_naive_does_not():
    rng = np.random.default_rng(2)
    cov_d = cov_n = 0
    for _ in range(300):
        arms = []
        for _ in range(2):
            impr = rng.poisson(30, 2000) + 1
            arms.append((rng.binomial(impr, rng.beta(2, 18, 2000)), impr))
        (cc, ci), (tc, ti) = arms
        d, n = ab.ratio_test(cc, ci, tc, ti), ab.naive_ratio_test(cc, ci, tc, ti)
        cov_d += d.ci_low <= 0 <= d.ci_high
        cov_n += n.ci_low <= 0 <= n.ci_high
    assert cov_d / 300 > 0.92
    assert cov_n / 300 < 0.85


def test_msprt_controls_false_positives_under_peeking():
    rng = np.random.default_rng(3)
    rejections = 0
    for _ in range(400):
        x = rng.normal(0, 1, (2, 20, 200))
        n = np.full(20, 200)
        diff, var, _ = ab.sequential.cumulative_diff(
            x[0].sum(1), (x[0] ** 2).sum(1), n, x[1].sum(1), (x[1] ** 2).sum(1), n)
        rejections += (ab.always_valid_pvalues(diff, var, tau2=0.01) < 0.05).any()
    assert rejections / 400 <= 0.05


def test_always_valid_ci_only_narrows():
    diff = np.array([0.5, 0.2, 0.3, 0.25])
    var = np.array([0.04, 0.02, 0.01, 0.005])
    lo, hi = ab.always_valid_ci(diff, var, tau2=0.01)
    assert np.all(np.diff(lo) >= 0) and np.all(np.diff(hi) <= 0)


def test_assignment_is_deterministic_and_balanced():
    ids = np.arange(20_000)
    a, b = assign(ids), assign(ids)
    assert np.array_equal(a, b)
    assert ab.srm_check((a == 0).sum(), (a == 1).sum()) > 0.001


def test_simulation_shape():
    df = simulate_experiment(n_users=5000, seed=0)
    assert len(df) == 5000
    assert set(df.group) == {"control", "treatment"}
    assert (df.clicks <= df.impressions).all()
