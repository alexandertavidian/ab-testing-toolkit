"""Static figures for the README."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator, PercentFormatter

from abkit import style

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"


def peeking(peek: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.plot(peek.looks, peek.naive_fpr, color=style.ORANGE, marker="o", ms=4,
            label="Stop the first day p < 0.05")
    ax.plot(peek.looks, peek.msprt_fpr, color=style.BLUE, marker="o", ms=4,
            label="Always-valid test (mSPRT)")
    ax.axhline(0.05, color=style.INK_2, lw=1, ls="--")
    ax.text(14.3, 0.058, "5% promised", va="bottom", color=style.INK_2, fontsize=9)
    last = peek.iloc[-1]
    ax.annotate(f"{last.naive_fpr:.0%} false winners", (14, last.naive_fpr),
                xytext=(9.6, 0.235), color=style.ORANGE, fontsize=10, fontweight="bold")
    ax.set_xlim(0.5, 16.2)
    ax.set_ylim(0, 0.27)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Number of daily looks at the results")
    ax.set_ylabel("A/A tests that declare a winner")
    ax.set_title("Checking results every day quietly breaks the 5% error rate", pad=22)
    style.subtitle(ax, "2,000 simulated A/A tests with no real effect, heavy-tailed metric")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.55))
    fig.savefig(FIG / "01_peeking.png")
    plt.close(fig)


def monitoring(mon: pd.DataFrame, truth: float):
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.fill_between(mon.day, mon.av_low_rel, mon.av_high_rel, color=style.BLUE_LIGHT, alpha=0.45,
                    lw=0, label="Always-valid interval")
    ax.errorbar(mon.day, mon.diff_rel, yerr=[mon.diff_rel - mon.fixed_low_rel,
                mon.fixed_high_rel - mon.diff_rel], fmt="o", color=style.INK, ms=4,
                elinewidth=1, capsize=0, label="Daily estimate, fixed 95% CI")
    ax.axhline(0, color=style.INK_2, lw=1)
    ax.axhline(truth, color=style.AQUA, lw=1.5, ls="--")
    ax.text(14.6, truth, f"true lift\n{truth:+.1%}", va="center", color=style.AQUA, fontsize=9)
    d2 = mon.iloc[1]
    ax.annotate(f"Day 2: p = {d2.fixed_p:.3f}, \"+{d2.diff_rel:.1%}\"\npeeking would ship here",
                (2, d2.diff_rel), xytext=(3.2, 0.105), fontsize=9, color=style.ORANGE,
                arrowprops=dict(arrowstyle="-", color=style.ORANGE, lw=1))
    ax.set_xlim(0.5, 16.3)
    ax.set_ylim(-0.1, 0.18)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Day of experiment")
    ax.set_ylabel("Lift in watch minutes (CUPED)")
    ax.set_title("Early results overstated the lift two to one", pad=22)
    style.subtitle(ax, "Autoplay trailers case study, cumulative users enrolled through each day")
    ax.legend(loc="upper right", fontsize=9)
    fig.savefig(FIG / "02_daily_monitoring.png")
    plt.close(fig)


def cuped(power: pd.DataFrame, readout: dict):
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.plot(power.lift, power.power_raw, color=style.INK_2, label="Raw difference in means")
    ax.plot(power.lift, power.power_cuped, color=style.BLUE,
            label=f"CUPED ({readout['cuped_variance_reduction']:.0%} less variance)")
    ax.axhline(0.8, color=style.GRID, lw=1.2, ls="--")
    est = readout["minutes_cuped"]["rel_diff"]
    p_raw = np.interp(est, power.lift, power.power_raw)
    p_cup = np.interp(est, power.lift, power.power_cuped)
    ax.vlines(est, p_raw, p_cup, color=style.BLUE, lw=1, ls=":")
    ax.annotate(f"At a {est:.1%} lift: power {p_raw:.0%} → {p_cup:.0%}", (est, p_cup),
                xytext=(est + 0.003, p_cup - 0.12), fontsize=9.5, color=style.INK)
    ax.xaxis.set_major_locator(MultipleLocator(0.01))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("True lift in watch minutes")
    ax.set_ylabel("Chance the test detects it")
    ax.set_title("Using each user's past viewing makes the same test far more sensitive", pad=22)
    style.subtitle(ax, "Power at 120,000 users per arm, two-sided alpha 5%")
    ax.legend(loc="lower right")
    fig.savefig(FIG / "03_cuped_power.png")
    plt.close(fig)


def segments(seg: pd.DataFrame):
    seg = seg.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for i, r in seg.iterrows():
        sig = r.p_adjusted < 0.05
        col = style.BLUE if sig else style.INK_2
        ax.plot([r.lift_low, r.lift_high], [i, i], color=col, lw=2.5, solid_capstyle="round")
        ax.plot(r.lift, i, "o", color=col, ms=6)
        ax.text(0.075, i, f"adj. p = {r.p_adjusted:.3f}", va="center", fontsize=9,
                color=col, fontweight="bold" if sig else "normal")
    ax.set_ylim(-0.6, len(seg) - 0.4)
    ax.set_yticks(range(len(seg)))
    ax.set_yticklabels([f"{r.segment} ({r.n/1000:.0f}k)" for _, r in seg.iterrows()])
    ax.axvline(0, color=style.INK_2, lw=1)
    ax.set_xlim(-0.04, 0.1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Lift in watch minutes, 95% CI (CUPED)")
    ax.set_title("The lift comes from TV and returning viewers", pad=22)
    style.subtitle(ax, "p-values adjusted for 5 comparisons (Benjamini-Hochberg)")
    fig.savefig(FIG / "04_segments.png")
    plt.close(fig)


def coverage(val: dict, readout: dict):
    cov = val["ratio_coverage"]
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    names = ["Every impression treated\nas independent", "Delta method\n(user-level)"]
    vals = [cov["naive_coverage"], cov["delta_coverage"]]
    ax.barh(names, vals, color=[style.ORANGE, style.BLUE], height=0.55)
    for i, v in enumerate(vals):
        ax.text(v - 0.01, i, f"{v:.1%}", va="center", ha="right", color="white", fontweight="bold")
    ax.axvline(0.95, color=style.INK, lw=1.2, ls="--")
    ax.text(0.947, 0.5, "95% target", fontsize=9, color=style.INK, ha="right", va="center")
    ax.set_xlim(0.5, 1.0)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    ax.set_xlabel("How often the 95% interval contains the truth")
    ax.set_title("Click-through rate needs user-level standard errors", pad=22)
    style.subtitle(ax, f"1,000 simulated A/A tests; naive errors are {readout['ctr_se_ratio']:.2f}x too small "
                       "in the case study")
    fig.savefig(FIG / "05_ratio_coverage.png")
    plt.close(fig)


def run():
    style.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    readout = json.loads((REPORTS / "readout.json").read_text())
    val = json.loads((REPORTS / "validation.json").read_text())
    peeking(pd.read_csv(REPORTS / "peeking_sim.csv"))
    monitoring(pd.read_csv(REPORTS / "daily_monitoring.csv"), readout["true_minutes_lift"])
    cuped(pd.read_csv(REPORTS / "cuped_power.csv"), readout)
    segments(pd.read_csv(REPORTS / "segment_effects.csv"))
    coverage(val, readout)


if __name__ == "__main__":
    run()
