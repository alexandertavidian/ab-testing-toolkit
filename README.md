# A/B Testing Toolkit

**Run online experiments the way large product companies do: faster, safer to monitor, and
harder to fool.** `abkit` is a small, tested Python library for analyzing A/B tests, plus a
full case study and a set of simulations that prove each method does what it claims.

**[Open the experiment readout and planning calculator →](https://alexandertavidian.github.io/ab-testing-toolkit/)**

![Daily monitoring](reports/figures/02_daily_monitoring.png)

## What's inside

| Problem in real experiments | What the toolkit does | Shown here |
|---|---|---|
| Tests take too long to reach significance | **CUPED** variance reduction with each user's pre-experiment behaviour | 38% less variance, so 38% fewer users for the same power |
| Teams check results every day | **mSPRT always-valid p-values and confidence sequences** | Daily peeking: 22% false winners. mSPRT: 1.3% |
| Click-through rate, revenue per session and other ratios | **Delta-method** standard errors at the user level | Naive interval covers the truth 79.5% of the time; delta method 94.1% |
| Broken assignment or logging | **Sample ratio mismatch** check | Chi-square test before any metric is read |
| Slicing by platform, country, tenure... | **Benjamini-Hochberg** false discovery rate control | 5 segments, adjusted p-values |
| "How long do we need to run this?" | **Power and sample size** for means and proportions | Interactive calculator on the dashboard |
| Assigning users | **Deterministic salted hashing** | Same user, same group, every time |

## Case study: autoplay trailers on the home screen

A streaming app tests autoplay trailers (treatment) against static artwork (control) on
240,000 users over 14 days, split 50/50. The data is simulated, which is what makes it useful
here: the true effect is known (**+1.8% watch minutes**, coming from TV and partly mobile), so
every method can be checked against the right answer. The simulation builds in what makes real
data hard: heavy-tailed engagement, 13% of users who watch nothing, correlated impressions
within a user and effects that differ by platform.

| Metric | Role | Control | Treatment | Lift (95% CI) | p |
|---|---|---|---|---|---|
| Watch minutes per user (CUPED) | Primary | 42.8 | 43.4 | **+1.4%** (+0.2% to +2.6%) | **0.022** |
| Watch minutes per user (no CUPED) | Same data | 42.8 | 43.1 | +0.8% (−0.7% to +2.3%) | 0.30 |
| Click-through rate (delta method) | Secondary | 10.02% | 10.19% | **+1.7%** (+0.9% to +2.4%) | <0.001 |
| Plan upgrade rate | Secondary | 6.02% | 6.10% | +1.2% (−2.0% to +4.4%) | 0.45 |
| Cancellation rate | Guardrail | 2.07% | 2.14% | +3.3% (−2.2% to +8.8%) | 0.24 |

Health check: 119,575 vs 120,425 users, SRM p = 0.083 (passes; the alarm is p < 0.001).

**Decision: ship.** Watch minutes and click-through are up, with no significant change in
upgrades or cancellations. Without CUPED, the same data gives p = 0.30 and the win is missed.

## What the simulations show

**1. Peeking breaks the 5% error rate.** In 2,000 A/A tests with no real effect, stopping the
first day a t-test shows p < 0.05 declares a winner 22% of the time after 14 daily looks.
The always-valid mSPRT holds it at 1.3%, so the team can watch the dashboard every day.

![Peeking](reports/figures/01_peeking.png)

**2. Early results overstate the effect.** In the case study, a fixed-horizon test looked
significant on day 2 at +3.9%, more than twice the true lift. The always-valid interval
(blue band) only narrows as data comes in, and never excluded the truth.

**3. CUPED buys power for free.** Regressing each user's in-test minutes on their pre-test
minutes removes 38% of the variance. At the observed lift, power rises from 44% to 63%; to
detect a 1% lift, the test needs 347k users per arm instead of 561k.

![CUPED](reports/figures/03_cuped_power.png)

**4. The lift comes from TV and returning viewers**, both significant after correcting for
five comparisons. Web shows nothing, which matches the simulation's true effects.

![Segments](reports/figures/04_segments.png)

**5. Ratio metrics need user-level errors.** Treating every impression as independent makes the
standard error 1.68× too small. Its 95% interval covers the truth only 79.5% of the time.

![Coverage](reports/figures/05_ratio_coverage.png)

## Using the library

```python
import abkit as ab

# Primary metric with CUPED, using each user's pre-period value as the covariate
effect, variance_removed = ab.cuped_test(y_control, x_control, y_treatment, x_treatment)
print(f"{effect.rel_diff:+.1%} (95% CI {effect.rel_ci_low:+.1%} to {effect.rel_ci_high:+.1%}), p = {effect.p_value:.3f}")

# Ratio metric randomized by user
ctr = ab.ratio_test(clicks_c, impressions_c, clicks_t, impressions_t)

# Health check and planning
ab.srm_check(n_control, n_treatment)                 # p < 0.001 means stop and debug
ab.sample_size_proportion(p=0.06, mde_rel=0.05)      # users per arm

# Daily monitoring that is safe to act on
p_values = ab.always_valid_pvalues(diffs, variances, tau2)
low, high = ab.always_valid_ci(diffs, variances, tau2)
```

## Reproduce

```bash
pip install -r requirements.txt
python run_all.py          # simulate, read out, validate, draw figures, build docs/index.html
python -m pytest tests     # 11 tests, about 2 seconds
```

Everything is seeded, so the numbers above reproduce exactly.

## Project structure

```
abkit/
  stats.py         z-tests, delta method, CUPED, SRM, Benjamini-Hochberg, power and sample size, bootstrap
  sequential.py    mSPRT always-valid p-values and confidence sequences
  simulate.py      streaming-app experiment simulator with known true effects, hash assignment
experiments/
  case_study.py    full readout of the autoplay experiment, daily monitoring
  validation.py    Monte Carlo checks: peeking, ratio-metric coverage, CUPED power
  figures.py       README figures
  dashboard.py     interactive readout and planning calculator -> docs/index.html
tests/             unit and statistical tests (pytest)
reports/           readout.json, validation.json, CSV tables, figures
```

## References

- Deng, Xu, Kohavi, Walker (2013). *Improving the sensitivity of online controlled experiments by utilizing pre-experiment data* (CUPED).
- Johari, Koomen, Pekelis, Walsh (2017). *Peeking at A/B tests: why it matters, and what to do about it* (mSPRT).
- Deng, Knoblich, Lu (2018). *Applying the delta method in metric analytics*.
- Kohavi, Tang, Xu (2020). *Trustworthy Online Controlled Experiments*.

---

Alexander Tavidian · [Website](https://alexandertavidian.github.io) · [LinkedIn](https://www.linkedin.com/in/alexander-tavidian-9415a0211/)
