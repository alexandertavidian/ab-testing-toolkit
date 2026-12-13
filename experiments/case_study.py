"""Case study: should the streaming app turn on autoplay trailers on the home screen?

Runs the full readout an experimentation platform would produce: a health check,
the primary metric with and without CUPED, a ratio metric with the delta method,
secondary and guardrail metrics, segment effects with FDR control, and daily
always-valid monitoring.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import abkit as ab
from abkit.simulate import simulate_experiment, true_minutes_lift

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
SEED = 9


def load() -> pd.DataFrame:
    DATA.mkdir(exist_ok=True)
    path = DATA / "experiment_users.parquet"
    if not path.exists():
        simulate_experiment(seed=SEED).to_parquet(path, index=False)
    return pd.read_parquet(path)


def split(df, col):
    c, t = df[df.group == "control"], df[df.group == "treatment"]
    return c[col].to_numpy(float), t[col].to_numpy(float)


def readout(df: pd.DataFrame) -> dict:
    c, t = df[df.group == "control"], df[df.group == "treatment"]
    out = {"n_control": len(c), "n_treatment": len(t),
           "srm_p": ab.srm_check(len(c), len(t)),
           "true_minutes_lift": true_minutes_lift(df)}

    raw = ab.mean_test(*split(df, "minutes"), metric="Watch minutes per user")
    cup, reduction = ab.cuped_test(c.minutes.to_numpy(float), c.pre_minutes.to_numpy(float),
                                   t.minutes.to_numpy(float), t.pre_minutes.to_numpy(float),
                                   metric="Watch minutes per user (CUPED)")
    out["minutes_raw"], out["minutes_cuped"] = raw.to_dict(), cup.to_dict()
    out["cuped_variance_reduction"] = reduction

    ctr = ab.ratio_test(c.clicks, c.impressions, t.clicks, t.impressions, metric="Click-through rate")
    ctr_naive = ab.naive_ratio_test(c.clicks, c.impressions, t.clicks, t.impressions, metric="CTR (naive)")
    out["ctr_delta"], out["ctr_naive"] = ctr.to_dict(), ctr_naive.to_dict()
    out["ctr_se_ratio"] = ctr.se / ctr_naive.se

    out["upgrades"] = ab.proportion_test(*split(df, "upgraded"), metric="Plan upgrade rate").to_dict()
    out["cancels"] = ab.proportion_test(*split(df, "cancelled"), metric="Cancellation rate").to_dict()

    # Segment effects on minutes, each CUPED-adjusted, with Benjamini-Hochberg.
    rows = []
    for col in ["platform", "tenure"]:
        for level, seg in df.groupby(col):
            sc, st = seg[seg.group == "control"], seg[seg.group == "treatment"]
            e, _ = ab.cuped_test(sc.minutes.to_numpy(float), sc.pre_minutes.to_numpy(float),
                                 st.minutes.to_numpy(float), st.pre_minutes.to_numpy(float))
            rows.append({"dimension": col, "segment": level, "n": len(seg),
                         "lift": e.rel_diff, "lift_low": e.rel_ci_low, "lift_high": e.rel_ci_high,
                         "p_value": e.p_value})
    seg = pd.DataFrame(rows)
    seg["p_adjusted"] = ab.benjamini_hochberg(seg.p_value)
    out["segments"] = seg.to_dict("records")
    return out


def daily_monitoring(df: pd.DataFrame, alpha=0.05) -> pd.DataFrame:
    """What the team would have seen checking the dashboard at the end of each day."""
    rows = []
    for day in range(1, int(df.enroll_day.max()) + 1):
        sub = df[df.enroll_day <= day]
        c, t = sub[sub.group == "control"], sub[sub.group == "treatment"]
        e, _ = ab.cuped_test(c.minutes.to_numpy(float), c.pre_minutes.to_numpy(float),
                             t.minutes.to_numpy(float), t.pre_minutes.to_numpy(float))
        rows.append({"day": day, "users": len(sub), "diff": e.diff, "se": e.se,
                     "control_mean": e.control, "fixed_low": e.ci_low, "fixed_high": e.ci_high,
                     "fixed_p": e.p_value})
    mon = pd.DataFrame(rows)
    # Mixing variance set at the smallest lift worth shipping (1% of control minutes).
    tau2 = (0.01 * mon.control_mean.iloc[-1]) ** 2
    var = mon.se.to_numpy() ** 2
    mon["av_p"] = ab.always_valid_pvalues(mon["diff"].to_numpy(), var, tau2)
    lo, hi = ab.always_valid_ci(mon["diff"].to_numpy(), var, tau2, alpha)
    mon["av_low"], mon["av_high"] = lo, hi
    for col in ["diff", "fixed_low", "fixed_high", "av_low", "av_high"]:
        mon[col + "_rel"] = mon[col] / mon.control_mean
    return mon


def run() -> dict:
    df = load()
    out = readout(df)
    mon = daily_monitoring(df)
    out["monitoring"] = mon.to_dict("records")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "readout.json").write_text(json.dumps(out, indent=2, default=float))
    pd.DataFrame(out["segments"]).to_csv(REPORTS / "segment_effects.csv", index=False)
    mon.to_csv(REPORTS / "daily_monitoring.csv", index=False)
    return out


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: v for k, v in r.items() if k not in ("monitoring", "segments")},
                     indent=2, default=float)[:3000])
