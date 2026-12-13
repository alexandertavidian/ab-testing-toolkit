"""Fixed-horizon tests, variance reduction and planning for A/B experiments.

Every function works on plain NumPy arrays of per-user values, so the same code
runs on a warehouse extract, a simulation or a unit test.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import stats


@dataclass
class Effect:
    """Treatment minus control, with a two-sided confidence interval."""
    metric: str
    control: float
    treatment: float
    diff: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    rel_diff: float
    rel_ci_low: float
    rel_ci_high: float

    def to_dict(self) -> dict:
        return asdict(self)


def _effect(metric, c_mean, t_mean, se, alpha):
    diff = t_mean - c_mean
    z = stats.norm.ppf(1 - alpha / 2)
    p = 2 * stats.norm.sf(abs(diff) / se) if se > 0 else float("nan")
    rel = diff / c_mean
    return Effect(metric, c_mean, t_mean, diff, se, diff - z * se, diff + z * se, p,
                  rel, (diff - z * se) / c_mean, (diff + z * se) / c_mean)


def mean_test(control, treatment, metric="metric", alpha=0.05) -> Effect:
    """Welch-style z-test for a difference in means (large-sample experiments)."""
    c, t = np.asarray(control, float), np.asarray(treatment, float)
    se = np.sqrt(c.var(ddof=1) / len(c) + t.var(ddof=1) / len(t))
    return _effect(metric, c.mean(), t.mean(), se, alpha)


def proportion_test(control, treatment, metric="conversion", alpha=0.05) -> Effect:
    """Two-proportion test; inputs are 0/1 arrays. Uses the unpooled SE for the CI."""
    return mean_test(control, treatment, metric, alpha)


def ratio_test(num_c, den_c, num_t, den_t, metric="ratio", alpha=0.05) -> Effect:
    """Ratio metric (e.g. clicks / impressions) when users, not impressions, are randomized.

    Impressions from the same user are correlated, so treating them as independent
    understates the variance. The delta method linearizes sum(num)/sum(den) around
    the per-user means and gives the correct user-level standard error.
    """
    def ratio_and_var(num, den):
        num, den = np.asarray(num, float), np.asarray(den, float)
        n = len(num)
        mx, my = den.mean(), num.mean()
        r = my / mx
        vx, vy = den.var(ddof=1), num.var(ddof=1)
        cxy = np.cov(num, den, ddof=1)[0, 1]
        var = (vy / mx**2 - 2 * my * cxy / mx**3 + my**2 * vx / mx**4) / n
        return r, var

    rc, vc = ratio_and_var(num_c, den_c)
    rt, vt = ratio_and_var(num_t, den_t)
    return _effect(metric, rc, rt, np.sqrt(vc + vt), alpha)


def naive_ratio_test(num_c, den_c, num_t, den_t, metric="ratio", alpha=0.05) -> Effect:
    """The common mistake: a binomial test that treats every impression as independent."""
    def rv(num, den):
        k, n = np.sum(num), np.sum(den)
        p = k / n
        return p, p * (1 - p) / n

    rc, vc = rv(num_c, den_c)
    rt, vt = rv(num_t, den_t)
    return _effect(metric, rc, rt, np.sqrt(vc + vt), alpha)


def cuped_theta(y, x) -> float:
    """Regression coefficient of the in-experiment metric on its pre-period value."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    vx = x.var(ddof=1)
    if vx == 0:  # e.g. brand-new users with no pre-period: nothing to adjust with
        return 0.0
    return float(np.cov(y, x, ddof=1)[0, 1] / vx)


def cuped_adjust(y_c, x_c, y_t, x_t):
    """CUPED (Deng et al., 2013): subtract the part of Y that pre-period X predicts.

    theta and the centering mean are estimated on both arms pooled, so the
    adjustment is identical for both groups and the estimate stays unbiased.
    Returns the adjusted arrays and the share of variance removed.
    """
    y = np.concatenate([y_c, y_t])
    x = np.concatenate([x_c, x_t])
    theta = cuped_theta(y, x)
    mx = x.mean()
    adj_c = np.asarray(y_c, float) - theta * (np.asarray(x_c, float) - mx)
    adj_t = np.asarray(y_t, float) - theta * (np.asarray(x_t, float) - mx)
    reduction = 1 - np.concatenate([adj_c, adj_t]).var(ddof=1) / y.var(ddof=1)
    return adj_c, adj_t, float(reduction)


def cuped_test(y_c, x_c, y_t, x_t, metric="metric", alpha=0.05) -> tuple[Effect, float]:
    adj_c, adj_t, reduction = cuped_adjust(y_c, x_c, y_t, x_t)
    eff = mean_test(adj_c, adj_t, metric, alpha)
    # Report the control mean on the original scale so lifts read naturally.
    c_mean = float(np.mean(y_c))
    eff.rel_diff, eff.rel_ci_low, eff.rel_ci_high = (
        eff.diff / c_mean, eff.ci_low / c_mean, eff.ci_high / c_mean)
    eff.control, eff.treatment = c_mean, c_mean + eff.diff
    return eff, reduction


def srm_check(n_control: int, n_treatment: int, expected_share: float = 0.5) -> float:
    """Sample ratio mismatch: chi-square p-value that the split matches the design.

    A tiny p-value (the usual alarm is p < 0.001) means assignment or logging is
    broken, and no metric result from the experiment should be trusted.
    """
    n = n_control + n_treatment
    exp = np.array([n * (1 - expected_share), n * expected_share])
    return float(stats.chisquare([n_control, n_treatment], exp).pvalue)


def benjamini_hochberg(p_values) -> np.ndarray:
    """False discovery rate adjusted p-values (step-up procedure)."""
    p = np.asarray(p_values, float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(adj, 0, 1)
    return out


def sample_size_means(sd: float, mde_abs: float, alpha=0.05, power=0.8) -> int:
    """Users needed per arm to detect an absolute difference in means."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil(2 * (z * sd / mde_abs) ** 2))


def sample_size_proportion(p: float, mde_rel: float, alpha=0.05, power=0.8) -> int:
    """Users needed per arm to detect a relative lift in a conversion rate."""
    p2 = p * (1 + mde_rel)
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (p + p2) / 2
    num = (z_a * np.sqrt(2 * pbar * (1 - pbar)) + z_b * np.sqrt(p * (1 - p) + p2 * (1 - p2))) ** 2
    return int(np.ceil(num / (p2 - p) ** 2))


def power_means(sd: float, mde_abs: float, n_per_arm: int, alpha=0.05) -> float:
    """Power of a two-sided test for a true absolute difference."""
    se = sd * np.sqrt(2 / n_per_arm)
    z = stats.norm.ppf(1 - alpha / 2)
    return float(stats.norm.sf(z - mde_abs / se) + stats.norm.cdf(-z - mde_abs / se))


def bootstrap_ci(control, treatment, stat=np.mean, n_boot=2000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for stat(treatment) - stat(control); a check on the z-test."""
    rng = np.random.default_rng(seed)
    c, t = np.asarray(control, float), np.asarray(treatment, float)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        diffs[b] = stat(t[rng.integers(0, len(t), len(t))]) - stat(c[rng.integers(0, len(c), len(c))])
    return tuple(np.quantile(diffs, [alpha / 2, 1 - alpha / 2]))
