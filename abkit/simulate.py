"""A realistic simulated experiment on a streaming app's home screen.

The test: autoplay trailers on the home screen ("treatment") versus static
artwork ("control"). Users are enrolled over 14 days and split 50/50 by a salted
hash of their user id, the way production assignment services do it.

The simulation builds in the things that make real experiment data hard:
heavy-tailed engagement, many users who watch nothing, correlated impressions
within a user, a pre-period that predicts behaviour, and an effect that differs
by platform. Because the true effects are known, every method can be checked.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

PLATFORM_SHARE = {"TV": 0.35, "Mobile": 0.45, "Web": 0.20}
PLATFORM_LEVEL = {"TV": 1.35, "Mobile": 0.85, "Web": 0.70}
# True relative lift in watch minutes from autoplay, by platform.
TRUE_LIFT = {"TV": 0.030, "Mobile": 0.010, "Web": 0.000}
TRUE_CTR_LIFT = 0.015         # relative lift in clicks per impression
BASE_UPGRADE = 0.060          # share of users upgrading plan in the window
TRUE_UPGRADE_LIFT = 0.0       # no real effect on upgrades
BASE_CANCEL = 0.021           # guardrail: cancellations, no real effect


def assign(user_ids, salt="autoplay-trailers-v1", share=0.5) -> np.ndarray:
    """Deterministic 0/1 assignment from a salted MD5 hash of each user id."""
    out = np.empty(len(user_ids), dtype=np.int8)
    for i, uid in enumerate(user_ids):
        h = hashlib.md5(f"{salt}:{uid}".encode()).hexdigest()
        out[i] = int(h[:8], 16) / 16**8 < share
    return out


def simulate_experiment(n_users=240_000, days=14, seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    user_id = np.arange(1, n_users + 1)
    group = assign(user_id)
    enroll_day = rng.integers(1, days + 1, n_users)
    platform = rng.choice(list(PLATFORM_SHARE), n_users, p=list(PLATFORM_SHARE.values()))
    returning = rng.random(n_users) < 0.75

    # Latent appetite for watching, heavy tailed across users.
    propensity = rng.lognormal(mean=0.0, sigma=1.0, size=n_users)
    level = np.vectorize(PLATFORM_LEVEL.get)(platform) * propensity

    # Pre-period minutes (the 14 days before enrollment); new users have none.
    pre = np.where(returning, 60 * level * rng.gamma(8, 1 / 8, n_users), 0.0)

    lift = np.vectorize(TRUE_LIFT.get)(platform)
    active = rng.random(n_users) > np.where(returning, 0.08, 0.30)
    minutes = active * 30 * level * rng.gamma(3, 1 / 3, n_users) * (1 + lift * group)

    # Home-screen impressions and clicks: impressions from one user are correlated
    # through that user's own click-through rate.
    impressions = rng.poisson(25 * np.sqrt(level)) + 1
    user_ctr = rng.beta(2, 18, n_users) * (1 + TRUE_CTR_LIFT * group)
    clicks = rng.binomial(impressions, np.clip(user_ctr, 0, 1))

    upgraded = rng.random(n_users) < BASE_UPGRADE * (1 + TRUE_UPGRADE_LIFT * group)
    cancelled = rng.random(n_users) < BASE_CANCEL

    return pd.DataFrame({
        "user_id": user_id, "group": np.where(group == 1, "treatment", "control"),
        "enroll_day": enroll_day, "platform": platform,
        "tenure": np.where(returning, "Returning", "New"),
        "pre_minutes": pre.round(2), "minutes": minutes.round(2),
        "impressions": impressions, "clicks": clicks,
        "upgraded": upgraded.astype(int), "cancelled": cancelled.astype(int),
    })


def true_minutes_lift(df: pd.DataFrame) -> float:
    """The population lift implied by the simulation's settings (for checking estimates)."""
    ctrl = df[df.group == "control"]
    w = ctrl.groupby("platform").minutes.sum()
    lifts = pd.Series(TRUE_LIFT)
    return float((w * lifts[w.index]).sum() / w.sum())
