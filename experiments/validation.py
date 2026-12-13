"""Monte Carlo checks that the methods do what they claim.

1. Peeking: in A/A tests (no real effect), how often does "stop the first day
   p < 0.05" declare a winner, versus the always-valid mSPRT?
2. Ratio metrics: how often does a 95% CI for click-through rate cover the
   truth when impressions are treated as independent, versus the delta method?
3. CUPED: how much sample size does variance reduction save?
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import abkit as ab

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def peeking_sim(n_sims=2000, days=14, users_per_day=500, alpha=0.05, seed=1) -> pd.DataFrame:
    """A/A tests with heavy-tailed (lognormal) data and one look per day."""
    rng = np.random.default_rng(seed)
    z = stats.norm.ppf(1 - alpha / 2)
    naive_first = np.full(n_sims, np.inf)
    av_first = np.full(n_sims, np.inf)
    mean_true = np.exp(0.5)  # mean of lognormal(0, 1)
    tau2 = (0.05 * mean_true) ** 2
    for s in range(n_sims):
        sums = rng.lognormal(0, 1, (2, days, users_per_day))
        s1, s2 = sums.sum(axis=2), (sums**2).sum(axis=2)
        n = np.full(days, users_per_day)
        diff, var, _ = ab.sequential.cumulative_diff(s1[0], s2[0], n, s1[1], s2[1], n)
        hit = np.abs(diff) / np.sqrt(var) > z
        if hit.any():
            naive_first[s] = np.argmax(hit) + 1
        avp = ab.always_valid_pvalues(diff, var, tau2)
        if (avp < alpha).any():
            av_first[s] = np.argmax(avp < alpha) + 1
    looks = np.arange(1, days + 1)
    return pd.DataFrame({
        "looks": looks,
        "naive_fpr": [(naive_first <= k).mean() for k in looks],
        "msprt_fpr": [(av_first <= k).mean() for k in looks],
    })


def ratio_coverage_sim(n_sims=1000, users=4000, seed=2) -> dict:
    """A/A tests on click-through rate where users differ in their own CTR."""
    rng = np.random.default_rng(seed)
    cover_naive = cover_delta = 0
    for _ in range(n_sims):
        arms = []
        for _ in range(2):
            impr = rng.poisson(25, users) + 1
            ctr = rng.beta(2, 18, users)
            arms.append((rng.binomial(impr, ctr), impr))
        (cc, ci), (tc, ti) = arms
        n = ab.naive_ratio_test(cc, ci, tc, ti)
        d = ab.ratio_test(cc, ci, tc, ti)
        cover_naive += n.ci_low <= 0 <= n.ci_high
        cover_delta += d.ci_low <= 0 <= d.ci_high
    return {"naive_coverage": cover_naive / n_sims, "delta_coverage": cover_delta / n_sims,
            "n_sims": n_sims}


def cuped_power(readout: dict) -> pd.DataFrame:
    """Power by true lift at the experiment's actual size, with and without CUPED."""
    raw = readout["minutes_raw"]
    n = (readout["n_control"] + readout["n_treatment"]) // 2
    sd_raw = raw["se"] / np.sqrt(2 / n)
    sd_cuped = sd_raw * np.sqrt(1 - readout["cuped_variance_reduction"])
    mean = raw["control"]
    lifts = np.linspace(0, 0.04, 41)
    return pd.DataFrame({
        "lift": lifts,
        "power_raw": [ab.power_means(sd_raw, l * mean, n) for l in lifts],
        "power_cuped": [ab.power_means(sd_cuped, l * mean, n) for l in lifts],
    }), {"sd_raw": sd_raw, "sd_cuped": sd_cuped, "mean": mean, "n_per_arm": n,
         "n_needed_raw_1pct": ab.sample_size_means(sd_raw, 0.01 * mean),
         "n_needed_cuped_1pct": ab.sample_size_means(sd_cuped, 0.01 * mean)}


def run() -> dict:
    readout = json.loads((REPORTS / "readout.json").read_text())
    peek = peeking_sim()
    cov = ratio_coverage_sim()
    power, plan = cuped_power(readout)
    peek.to_csv(REPORTS / "peeking_sim.csv", index=False)
    power.to_csv(REPORTS / "cuped_power.csv", index=False)
    out = {"peeking": {"naive_fpr_14_looks": float(peek.naive_fpr.iloc[-1]),
                       "msprt_fpr_14_looks": float(peek.msprt_fpr.iloc[-1]),
                       "naive_fpr_1_look": float(peek.naive_fpr.iloc[0])},
           "ratio_coverage": cov, "planning": plan}
    (REPORTS / "validation.json").write_text(json.dumps(out, indent=2, default=float))
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=float))
