"""Always-valid inference so a team can look at results every day without inflating errors.

Implements the mixture sequential probability ratio test (mSPRT) of Johari,
Pekelis and Walsh (2017), the method behind several commercial experimentation
platforms. With a normal mixing distribution N(0, tau^2) over the true effect,
the likelihood ratio for a difference estimate d with variance V is

    Lambda = sqrt(V / (V + tau^2)) * exp(tau^2 * d^2 / (2 * V * (V + tau^2)))

Rejecting the first time Lambda >= 1 / alpha keeps the false positive rate at or
below alpha no matter how often, or when, the results are checked.
"""
from __future__ import annotations

import numpy as np


def msprt_lambda(diff, var, tau2):
    diff, var = np.asarray(diff, float), np.asarray(var, float)
    return np.sqrt(var / (var + tau2)) * np.exp(tau2 * diff**2 / (2 * var * (var + tau2)))


def always_valid_pvalues(diff, var, tau2):
    """Running p-values: 1 / max Lambda so far, capped at 1. Never increase over time."""
    lam = msprt_lambda(diff, var, tau2)
    return np.minimum.accumulate(np.minimum(1.0, 1.0 / lam))


def always_valid_ci(diff, var, tau2, alpha=0.05):
    """Confidence sequence: intervals that cover the true effect at every look at once.

    Each interval is the set of effects the mSPRT would not reject; the running
    intersection keeps the bounds monotone, so the interval only ever narrows.
    """
    diff, var = np.asarray(diff, float), np.asarray(var, float)
    half = np.sqrt(var * (var + tau2) / tau2 * (2 * np.log(1 / alpha) + np.log((var + tau2) / var)))
    lo = np.maximum.accumulate(diff - half)
    hi = np.minimum.accumulate(diff + half)
    return lo, hi


def default_tau2(sd: float, n_expected: int, mde_rel: float, mean: float) -> float:
    """A mixing variance near the smallest effect worth detecting works well in practice."""
    return float((mde_rel * mean) ** 2)


def cumulative_diff(c_sum, c_sumsq, c_n, t_sum, t_sumsq, t_n):
    """Running difference in means and its variance from per-look sufficient statistics."""
    def mv(s, ss, n):
        s, ss, n = np.cumsum(s), np.cumsum(ss), np.cumsum(n)
        m = s / n
        v = (ss - n * m**2) / (n - 1)
        return m, v, n

    mc, vc, nc = mv(c_sum, c_sumsq, c_n)
    mt, vt, nt = mv(t_sum, t_sumsq, t_n)
    return mt - mc, vc / nc + vt / nt, mc
