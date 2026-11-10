# BSE Quant Track: strategy iteration log

All numbers use the 6 distinct assets (Asset_G is an exact duplicate of Asset_B and is never traded),
5 bps per side costs, and "train" = first ~5/7 of the data, "validation" = the last ~2/7
(Oct 2021 - Oct 2023). Train rows for v5/v6 start in early 2018 (first 300 days are warm-up).

| Ver | File | What changed | Train Sharpe / CAGR / MaxDD | Validation Sharpe / CAGR / MaxDD |
|---|---|---|---|---|
| v1 | `v1_intraday_reversal_momentum_blend.py` | Intraday (open-to-close). Equal blend of 5-day reversal and 120-day momentum z-scores, inverse-vol sizing, vol target, drawdown throttle. 7 assets. | -1.28 / -5.7% / -23.8% | -1.81 / -12.2% / -23.9% |
| v2 | (config of v1 file) | Added `rev_w`, `top_k`, B/G merge as parameters; 8-config grid, **train only**. Best config Sharpe -0.61. Not archived separately; never run on validation. | best -0.61 | not run |
| v3 | (edit of v1/v4 file) | Asset_G excluded instead of merged. Grid numbers identical to v2. | same as v2 | not run |
| v4 | `v4_intraday_walkforward_gap_momentum.py` | Intraday walk-forward linear model: momentum + overnight-gap fade, trade only if predicted edge > 10 bps. Throttle on. | -0.23 / -3.0% / -20.1% | +0.39 / +4.8% / -14.1% |
| v5 | `v5_multiday_trend_baseline.py` | Organizer allowed holds up to a month. Long-only trend ensemble (63/126/252d), inverse-vol sizing on 60d vol, 20% vol target, 5% no-trade band, 20-day hold cap. | 1.11 / 22.3% / -19.2% | 0.13 / 0.6% / -34.1% |
| v6 | `v6_multiday_trend_fast_vol_sizing.py` | Sizing and covariance use a **20-day** volatility window (signal still standardised by 60d vol). Faster risk cut when volatility jumps. | 1.16 / 23.0% / -16.9% | 0.30 / 4.0% / -32.8% |
| v7 | `v7_multiday_trend_risk_10pct.py` | Only change: volatility target 20% -> 10% (the risk dial), chosen with the scoring analysis below. | 1.15 / 13.7% / -11.9% | 0.48 / 4.7% / -17.4% |
| v8 | `v8_multiday_trend_tracking_and_gap.py` (= `strategy.py`) | **No change in trading behaviour** (weights identical to v7, max diff 0.0). After the organizer confirmed positions must close within a month: adds a `cooldown` parameter (flat days after the forced close, default 1), internal position tracking via `holdings()` (weights, days held, days until forced close), and docs stating weights are total target holdings so capital is never exceeded. | 1.15 / 13.7% / -11.9% | 0.48 / 4.7% / -17.4% |

Reference, equal-weight buy-and-hold (no costs): train 1.02 / 30.5% / -46.8%; validation 0.17 / 0.2% / -42.6%.

## v6 -> v7: how the risk level was chosen (scoring analysis)
Organizer scoring: 50% Sharpe, 30% return, 20% max drawdown, each measured relative to the top performer in that
category. Sharpe does not change with leverage; return and drawdown both scale with exposure, so the right risk level
depends on the (unknown) field. Proxy used: points = 50*Sharpe/Sharpe_best + 30*CAGR/CAGR_best + 20*DD_best/DD (each capped
at full weight, floored at 0), under four ASSUMED peer-best scenarios (Sharpe/CAGR/MaxDD: 0.8/10%/5%, 1.2/20%/10%,
1.6/35%/15%, 2.0/50%/20%), evaluated on the train and validation windows. Rule fixed before running: change the target only
if the mean proxy score is higher and the worst case is no more than 2 points lower.

| Vol target | Avg gross | Train Sharpe / CAGR / DD | Val Sharpe / CAGR / DD | Mean proxy pts | Worst-case pts |
|---|---|---|---|---|---|
| 0.10 (v7) | 0.46 | 1.15 / 13.7% / -11.9% | 0.48 / 4.7% / -17.4% | 57.2 | 34.8 |
| 0.15 | 0.63 | 1.06 / 17.1% / -15.8% | 0.32 / 4.0% / -25.6% | 50.9 | 25.3 |
| 0.20 (v6) | 0.75 | 1.16 / 23.0% / -16.9% | 0.30 / 4.0% / -32.8% | 51.8 | 21.8 |
| 0.25 | 0.82 | 1.22 / 27.3% / -19.5% | 0.16 / 0.9% / -39.8% | 46.8 | 12.9 |
| 0.30 | 0.86 | 1.24 / 30.3% / -21.7% | -0.02 / -3.7% / -46.5% | 42.7 | 2.2 |
| 0.40 | 0.89 | 1.23 / 32.4% / -26.6% | -0.09 / -6.0% / -49.7% | 41.7 | 2.0 |

Caveats: the peer scenarios are assumptions, not data. In the train window the proxy score is nearly flat across risk levels
(higher risk gains at most ~10 points, and only against a very strong field); the case for lower risk comes mostly from the
2022 down-market in the validation window. Higher risk pays off only in a strong bull market against strong peers.

## Honest notes on how v5 -> v6 was chosen
* Rule fixed **before** running: adopt a variant only if Sharpe is higher in BOTH train and validation,
  max drawdown is no worse in both, and CAGR gives up no more than 2 points in both.
* 10 variants were tried in total (so a pass is partly selection luck):
  V1 add 21d lookback (fail), V2 exit below 50d SMA (fail), **V3a 20d vol sizing + covariance (pass, adopted)**,
  V3b vol = max(20d, 60d) (pass, lower avg Sharpe), V4 half gross when equal-weight index < 100d SMA (fail),
  V5 own-drawdown throttle (fail), C1 V2+V3a (fail), C2 V2+V4 (fail),
  R1 long/short trend (fail vs V3a), R2 shorts gated by market regime (fail vs V3a).
* **The validation split is no longer a clean out-of-sample test.** It was first viewed for v1, again for v4,
  and v5/v6 were compared on it. Treat v6's validation figures as a development result, not a forecast.
* Optional switch, pending the organizer: with no 20-day hold cap, v6 measured train 1.24 / 25.6% / -17.6% and
  validation 0.44 / 7.1% / -30.5% (cost drag halves, 154 -> 71 bps/yr). Not adopted because the cap is the safe reading of
  the addendum.
* v1 reconstruction: v1's file is a config of the v4 file (`model=False`, `dup_of={}`); it reproduces the original
  first run exactly (train Sharpe -1.2785, validation -1.8120). v2 and v3 were in-place edits and were not
  snapshotted separately.

## v7 stress tests (no code change)
**Benchmark vs another club member's naive strategy** (reported: 26.63% total return after 10 bp round-trip costs, Sharpe 0.35; its exact
window is not stated, the supplied chart appears to span ~5.6 years, with gross ~+140% falling to ~+27% net after costs).
v7 on the same development data: from row 253 (5.9 yrs) total +95.9%, Sharpe 1.06, CAGR 12.0%, max DD -17.4%;
from row 300 (5.7 yrs) total +77.2%, Sharpe 0.93, CAGR 10.5%, max DD -17.4%. These are development-sample numbers
(v7's risk level and 20-day volatility window were chosen using this data).

**Cost stress (full run from row 300):** 1x costs total +77.2% / Sharpe 0.93; 2x +68.5% / 0.85; 3x +60.3% / 0.78.
Without the 20-day hold cap (1x costs): +96.6% / 1.05 / max DD -16.9%.

**Rolling 3-year windows (756 days, step 21, 33 overlapping windows from a ~5.7-year run), by volatility target:**

| Vol target | Sharpe min / median | CAGR min / median | Max DD median / worst | Mean proxy pts | 10th-pct pts |
|---|---|---|---|---|---|
| 0.08 | 0.59 / 1.42 | 4.8% / 13.9% | -10.2% / -15.3% | 83.7 | 62.2 |
| **0.10 (v7)** | **0.71 / 1.46** | **7.3% / 17.7%** | **-10.2% / -17.4%** | **86.1** | **68.0** |
| 0.12 | 0.67 / 1.45 | 8.0% / 20.6% | -11.4% / -20.6% | 85.6 | 66.6 |
| 0.15 | 0.61 / 1.34 | 8.7% / 22.7% | -14.5% / -25.6% | 83.6 | 64.0 |
| 0.20 | 0.63 / 1.39 | 10.8% / 29.6% | -16.9% / -32.8% | 83.4 | 65.9 |

Proxy points use assumed peer-best scenarios (Sharpe/CAGR/MaxDD: 0.6/6%/6%, 0.8/10%/5%, 1.2/20%/10%, 1.6/35%/15%).
Result: 0.10 has the highest mean and 10th-percentile points, so the risk level is unchanged. Windows overlap heavily, so
treat this as a consistency check, not 33 independent trials.

## Round 4: more variants against v7 (no change adopted)
Rule fixed before running: adopt only if rolling 3-year Sharpe rises in BOTH median and minimum, train and validation Sharpe are
no lower than v7's, worst rolling drawdown is no worse by more than 1 point, and median rolling CAGR drops by at most 1 point.

| Variant | Train Sh | Val Sh | Rolling Sh min / median | Median CAGR | Worst DD | Result |
|---|---|---|---|---|---|---|
| v7 baseline | 1.151 | 0.479 | 0.71 / 1.46 | 17.7% | -17.4% | (reference) |
| T1 blend with SMA-distance trend signal | 1.093 | 0.375 | 0.56 / 1.42 | 16.9% | -16.3% | fail |
| T2 blend with Donchian-position trend signal | 1.138 | 0.495 | 0.69 / 1.46 | 17.6% | -17.2% | fail |
| T3 all three signals, 1/3 each | 1.055 | 0.502 | 0.69 / 1.36 | 16.2% | -16.7% | fail |
| T4 covariance = average of 20d and 60d | 1.140 | 0.223 | 0.51 / 1.42 | 15.9% | -17.8% | fail |

**Plateau check on the sizing/covariance window** (everything else fixed): window 10: train 1.10 / val 0.43 / rolling-min 0.57;
15: 1.17 / 0.42 / 0.70; **20 (v7): 1.15 / 0.48 / 0.71**; 30: 1.14 / 0.23 / 0.50; 40: 1.12 / 0.17 / 0.44; 60: 1.06 / 0.12 / 0.41.
v7's 20-day window is not an isolated spike (15 and 20 agree), but slower windows are clearly worse, so the choice is
"fast enough", not a fitted optimum.

Total tried so far: 14 signal/sizing variants (V1-V5, C1, C2, V3a, V3b, R1, R2, T1-T4) plus risk-level sweeps. Only the faster
volatility window (v6) and the lower risk target (v7) were adopted; everything since has failed the rule. Further search at this
point would mostly fit noise.

## Round 5: ideas from the external strategy list (no change adopted)
The list was explicitly untested hypotheses. All code is in `research/` (`round5_*.py`). Rule unchanged from round 4; only
a candidate beating v7 on rolling-3y Sharpe median AND minimum, train and validation Sharpe, worst drawdown (within 1 pt) and
median CAGR (within 1 pt) would be adopted.

**Descriptive screen (train only, 40 feature-horizon tests):** no feature reaches |t| > 3; about 4 reach |t| >= 2 (chance alone
gives ~2). Pattern: 1-day reversal features (yesterday's return, intraday move, overnight gap) are positive at 1-10 days and flip to
momentum by 20 days; effects are weak. Claims checked: lag-1 autocorrelation of open-to-close returns is negative for every asset
(-0.07 to -0.13); Monday open-to-close averages +19 bp vs +2 bp (train), but it is not tradable under open-to-open holding.

| Candidate | Train Sh | Val Sh | Full Sh | Roll Sh min / med | Roll CAGR med | Worst roll DD | 2020 / 2022 | Sh at 2x costs | Costs bps/yr | Result |
|---|---|---|---|---|---|---|---|---|---|---|
| v7 (reference) | 1.15 | 0.48 | 0.93 | 0.71 / 1.46 | 17.7% | -17.4% | +35.5% / -13.0% | 0.86 | 87 | (reference) |
| N1 market-neutral 1-day reversal, weekly | -0.70 | 0.30 | -0.35 | -1.21 / -0.78 | -9.7% | -41.7% | -25.9% / +14.2% | -0.55 | 236 | fail |
| N2 reversal composite, weekly | -0.38 | -0.22 | -0.32 | -1.05 / -0.59 | -7.9% | -37.8% | -23.0% / +12.2% | -0.52 | 243 | fail |
| N3 pooled ridge, long/short | 0.97 | 0.67 | 0.87 | 0.78 / 1.30 | 16.2% | -14.0% | +49.4% / +0.1% | 0.58 | 346 | fail |
| N3m pooled ridge, market-neutral | 0.55 | 0.70 | 0.60 | 0.23 / 0.78 | 9.6% | -14.8% | +45.1% / +4.6% | 0.25 | 423 | fail |
| N4 pooled ridge, long-only | 1.23 | 0.62 | 1.01 | 0.94 / 1.45 | 16.8% | -14.3% | +45.5% / -10.4% | 0.81 | 228 | fail (median Sharpe 1.445 < 1.460) |
| v7 + 0.5x N3m sleeve | 0.97 | 0.33 | 0.74 | 0.46 / 1.26 | 19.0% | -21.4% | +55.3% / -13.8% | 0.56 | 255 | fail |
| N4w pooled ridge, long-only, weekly rebalance | 1.32 | 0.55 | 1.05 | 1.01 / 1.42 | 16.9% | -15.7% | +40.2% / -13.0% | 0.98 | 88 | fail (median Sharpe 1.424 < 1.460) |
| N5 50/50 v7 + N4 | 1.15 | 0.53 | 0.93 | 0.82 / 1.44 | 16.5% | -14.7% | +39.1% / -9.4% | 0.81 | 136 | fail |

Pooled ridge: 10 lagged features (trend, 1-day reversal, gap fade, intraday reversal, 5-day reversal, close position in range, range
expansion, signed volume spike, residual 5-day reversal, residual momentum), vol-normalised 10-day target, alpha 1000, refit every 21 days,
trade only if expected 10-day return >= 15 bp. Its fitted trend coefficient is ~8x larger than any other, so it mostly re-weights v7's trend
signal; N4's daily returns are 0.84-correlated with v7's.

**Reading the results.** The reversal ideas do not survive 10 bp costs. N4w is the strongest alternative and a real near-miss: higher
Sharpe floor (1.01 vs 0.71), better 2x-cost behaviour, similar costs after weekly rebalancing, but a slightly lower median rolling Sharpe, a
more complex model (10 features, retraining), and a Sharpe gain (1.05 vs 0.93 full run) well within noise (standard error of a ~5.7-year Sharpe
is ~0.5). Not adopted; kept as the documented fallback.

**Deflated Sharpe** (probability the true Sharpe of v7 exceeds 0 after selection among tried strategies; dispersion of Sharpe across this
round's candidates, trial count assumed): 0.41 at N=20, 0.24 at N=50, 0.15 at N=100. Treat as a rough, conservative caution: the evidence
that v7 has skill beyond equity exposure plus risk-timing is not strong. About 22 signal/sizing variants have been tried in total.

## Round 6: parameter-neighbourhood ensemble and v7 + N4w blend (no change adopted)
Two pre-registered trials (`research/round6.py`). E1 averages v7's target weights over lookback sets {(42,84,168),(63,126,252),
(84,168,336)} x sizing/covariance window {15,20}; because its benefit is lower sensitivity to parameter choice (not visible in-sample), the
bar was non-inferiority (every Sharpe measure within 0.03 of v7, worst rolling DD within 1 pt, median rolling CAGR within 1 pt). E2 is a
50/50 blend of v7 and N4w under the strict rule.

| Candidate | Train Sh | Val Sh | Full Sh | Roll Sh min / med | Roll CAGR med | Worst roll DD | 2020 / 2022 | Sh at 2x costs | Result |
|---|---|---|---|---|---|---|---|---|---|
| v7 (reference) | 1.15 | 0.48 | 0.93 | 0.71 / 1.46 | 17.7% | -17.4% | +35.5% / -13.0% | 0.86 | (reference) |
| E1 neighbourhood ensemble | 1.14 | 0.44 | 0.91 | 0.66 / 1.44 | 17.6% | -15.9% | +38.4% / -11.8% | 0.83 | fail (val Sh -0.04, rolling min -0.06) |
| E2 50/50 v7 + N4w | 1.21 | 0.40 | 0.94 | 0.77 / 1.38 | 15.7% | -17.2% | +39.3% / -13.4% | 0.87 | fail (val Sh, median Sh) |

**Neighbourhood sensitivity (full-run Sharpe of each member):** (42,84,168): 0.86 / 0.83 for window 15 / 20; (63,126,252): 0.91 / 0.93;
(84,168,336): 0.82 / 0.79. v7 (63,126,252 with window 20) is the best of its own neighbourhood; the members' median is 0.84 and the
ensemble is 0.91. Implication: v7's 0.93 is at the top of a plateau, so a typical nearby parameterisation would have produced ~0.8-0.85;
expect real out-of-sample Sharpe below the development figure. E1 remains available as the robustness-first alternative (about 0.03 lower
full-run Sharpe, lower worst drawdown -15.9% vs -17.4%).

Search status: about 24 signal/sizing variants tried in total. Stopping here; further search would mostly fit noise.


## Round 7: organizer's answer on holding period, and the re-entry gap (information only)
Organizer: positions must be closed within a month (longer leans toward investing); keep enough capital if opening new positions each day;
the program should either state how long it holds or track positions internally; evaluators are written per strategy. Consequences: the
20-trading-day cap stays (strict reading confirmed); returned weights are total target holdings (sum |w| <= 1, never stacked); v8 tracks
positions internally. `research/test_v8.py` checks: default behaviour identical to v7, cap and gap enforced (220 and 187 capped runs), research
and submission agree to 1e-16.

**Open question:** is closing and re-opening the same stock one day later acceptable, or must a closed position stay closed longer?
Re-entry gap, full run and 40 different start dates (phase-averaged Sharpe mean / sd / min-max):

| Gap after forced close | Train Sh | Val Sh | Full Sh | Phase-avg Sharpe (sd) | Range | Worst roll DD | Sh at 2x costs |
|---|---|---|---|---|---|---|---|
| 1 day (v7/v8 default) | 1.15 | 0.48 | 0.93 | 1.00 (0.05) | 0.91-1.10 | -17.4% | 0.86 |
| 3 days | 0.99 | 0.62 | 0.87 | 0.93 (0.06) | 0.86-1.06 | -12.7% | 0.79 |
| 5 days | 1.18 | 1.32 | 1.22 | 1.24 (0.08) | 1.10-1.38 | -11.8% | 1.15 |
| 10 days | 0.80 | 0.32 | 0.64 | 0.73 (0.11) | 0.54-0.92 | -11.1% | 0.56 |
| no cap (reference, not allowed) | | | | 1.11 (0.05) | 1.02-1.17 | | |

**Reading it:** the pattern is non-monotonic and has no economic reason (a longer pause should cost a little trend exposure, not swing Sharpe
from 1.00 to 1.24 to 0.73). The swings are stable across start dates, so they are a sample-specific timing effect of the 20+gap cycle
(every position's clock runs together), not something to select on. The gap should therefore be chosen on compliance grounds, not
performance, and v7's headline numbers carry timing noise of roughly +/-0.3 Sharpe from this mechanism.
