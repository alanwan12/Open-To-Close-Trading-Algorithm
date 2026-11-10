# BSE Quant Track: Strategy Write-up (Multi-Day Trend, Volatility-Targeted)

Alan Wan, 2026-11-09. A copy of the live document; all figures are development-sample results.

## Summary

The strategy is a long-only, multi-day trend follower over six assets, sized by inverse volatility to a 10% annual volatility target. It reached a Sharpe of 0.93 after costs on the 7-year development sample, with a maximum drawdown of -17.4%.

On the same sample, equal-weight buy-and-hold of the six assets had a Sharpe of 0.72 but a -46.8% drawdown, and a higher CAGR (19.1% against 10.5%). The strategy trades a lower return for much smaller losses: average gross exposure is only 0.45.

All figures here are development-sample results. About 24 variants were tried on the same data, so they are optimistic. I expect the hidden 3-year period to look worse than the full-sample numbers, and I do not claim otherwise.

## Trading hypothesis

Stocks with sustained positive medium- and long-term returns tend to keep earning a risk premium, and cutting exposure when trend turns negative or volatility jumps reduces drawdowns. The edge claimed is risk-timing of equity-like exposure, not stock picking.

This was reached after short-horizon ideas failed. Intraday and 1-to-5-day reversal and momentum signals had no edge after 10 bps of round-trip cost in the development data, so the strategy holds positions for days to weeks, where costs are small relative to the moves.

What it does not claim: no market-neutral alpha, no short selling, and no prediction of individual returns. In a strong, steady bull market it will lag buy-and-hold, because it runs below full exposure.

## Assets and market behaviors targeted

The strategy trades six assets, Asset_A to Asset_F. Asset_G is an exact duplicate of Asset_B on every day (open and close), found by comparing the provided development files, so it always gets weight 0.

The behavior targeted is trend persistence: assets that have risen steadily over 3, 6 and 12 months tend to keep rising over the next few weeks. Assets are anonymized, so no sector or fundamental information is used.

## Signal generation

Each asset gets a trend score from closing prices of completed days only. The score averages three lookbacks, then is floored at zero so the strategy is long-only.

```
score_i = max(0, (1/3) * sum over L in {63,126,252} of tanh( (C_i(t)/C_i(t-L) - 1) / (sigma60_i * sqrt(L)) ))
```

sigma60 is the standard deviation of the last 60 daily close-to-close returns. Dividing by sigma*sqrt(L) makes the return a volatility-scaled number, and tanh bounds it between -1 and 1. Averaging three lookbacks avoids betting on one tuned window. No parameter is fitted.

## Allocation and risk management

1. Raw weight = score / 20-day volatility of that asset. The short window cuts exposure quickly when volatility jumps.
2. Scale all raw weights so the portfolio's annualized volatility, from the 20-day covariance matrix, equals 10%.
3. If total gross exposure (sum of |w|) exceeds 1.0, scale down to 1.0, the competition limit.
4. No-trade band: an existing position is resized only if its target moved by more than 5% of equity. Exits to zero and sign changes always execute.

The returned weights are the total target book each day, never increments, so open positions never need more than 100% of equity. Average gross exposure in the development run was 0.45, because the 10% volatility target usually binds before the gross cap.

## Holding period, costs and execution assumptions

- **Timing.** The function is called after each day's close and uses only data up to that day. Its weights are executed at the next day's open and held to the following decision's open (open-to-open). On the last day, the position is held open to close.
- **Costs.** 5 bps per side, charged on turnover: 5 bps x sum of |change in weight|. In the development run this cost about 87 bps a year.
- **Hold cap.** The organizer said positions must close within a month. The strategy tracks its own positions and force-closes any position held 20 consecutive trading days (about 4 calendar weeks), then keeps it flat for 1 trading day before it can reopen.
- **Capital.** Weights are the total book, so gross exposure never exceeds 1.0.

**Open assumptions, not yet confirmed with the organizer:** (a) whether the evaluator carries positions overnight and charges cost only on changes in weight. If it instead closes everything daily and charges 10 bps daily, this strategy's weights would lose about 25.6% in the development data. The organizer said evaluators wrap each person's strategy individually, which should avoid this, but I have not confirmed it. (b) whether re-opening a stock one day after a forced one-month close is allowed. Results move by roughly +/-0.3 Sharpe with the length of this gap, with no economic pattern, which I treat as timing noise.

## Backtesting and validation

- **Split.** The first 5/7 of the data is train; the last 2/7 is validation. Both are shown separately below. The strategy has no fitted parameters, so "train" means the period I looked at first while choosing the design.
- **The validation split is contaminated.** About 24 variants were tried, and later rounds were judged on both halves, so validation is no longer untouched. Treat it as a second look, not an out-of-sample test.
- **Pre-registered adoption rules.** Before each round of tests, I fixed the rule a change had to pass (for example: rolling 3-year Sharpe median and minimum both higher, train and validation Sharpe no lower, worst drawdown no worse by more than 1 point). Most candidates failed and were dropped.
- **Rolling 3-year windows** (756 days, step 21), because the hidden evaluation is about 3 years.
- **Cost stress** at 2x and 3x the stated cost.
- **No look-ahead test.** For six random dates, a fresh copy of the strategy shown only data up to that date produced identical weights to the full run (max difference 0).
- **Constraint checks.** Maximum gross exposure 1.0, no negative weights, nothing on Asset_G, longest position 20 days.
- **Selection effects.** The deflated Sharpe (Bailey and Lopez de Prado) was 0.24 at an assumed 50 trials, meaning the evidence that the true Sharpe is above zero is weak once selection is accounted for. The trial count is an assumption.

## Development results

All numbers are development-sample, after 5 bps per side, from the executed notebook `bse_quant_strategy.ipynb` (1,746 trading days, 2016-10-28 to 2023-10-06; first 299 days are warm-up). The buy-and-hold benchmark is equal-weight over the six assets with no costs, so it is slightly flattered.

| Period | Series | Sharpe | CAGR | Max drawdown | Total return |
| --- | --- | --- | --- | --- | --- |
| Train | Strategy | 1.15 | 13.7% | -11.9% | 61.8% |
| Train | Buy-and-hold | 1.02 | 30.5% | -46.8% | 171.7% |
| Validation | Strategy | 0.48 | 4.7% | -17.4% | 9.5% |
| Validation | Buy-and-hold | 0.17 | 0.2% | -42.6% | 0.3% |
| Full | Strategy | 0.93 | 10.5% | -17.4% | 77.2% |
| Full | Buy-and-hold | 0.72 | 19.1% | -46.8% | 172.5% |

The strategy gives up return in strong markets (2019 to 2021, 2023) and loses much less in weak ones (2022). Its edge over buy-and-hold is mostly drawdown control; it has lower CAGR over the full sample.

**Calendar years**

| Year | Strategy | Buy-and-hold |
| --- | --- | --- |
| 2018 | -7.8% | -12.8% |
| 2019 | 23.2% | 44.4% |
| 2020 | 35.5% | 76.7% |
| 2021 | 20.7% | 43.1% |
| 2022 | -13.0% | -38.8% |
| 2023 (to Oct 6) | 9.5% | 39.9% |

**Rolling 3-year windows** (33 windows of 756 days, step 21; windows overlap heavily)

| | Min | 25th pct | Median | 75th pct | Max |
| --- | --- | --- | --- | --- | --- |
| Sharpe | 0.71 | 1.10 | 1.46 | 1.65 | 2.03 |
| CAGR | 7.3% | 12.2% | 17.7% | 20.6% | 26.2% |
| Max drawdown | -17.4% | -17.4% | -10.2% | -9.6% | -7.1% |

No window had a negative Sharpe. The rolling median (1.46) is well above the full-sample 0.93 because most windows skip the weak final stretch; the full-sample and validation numbers are the more cautious reading.

**Cost stress**

| Cost per side | Sharpe | CAGR | Max drawdown |
| --- | --- | --- | --- |
| 5 bps (stated) | 0.93 | 10.5% | -17.4% |
| 10 bps | 0.85 | 9.5% | -17.8% |
| 15 bps | 0.78 | 8.6% | -18.2% |

## Limitations and failure conditions

- **Weak validation half.** Sharpe fell from 1.15 (train) to 0.48 (validation), and CAGR to 4.7%. The hidden period could look like either half.
- **Chosen at the top of its own neighborhood.** Nearby parameter settings have a median Sharpe of about 0.84, below this version's 0.93. Some of the gap is selection, so expect regression toward that lower figure.
- **Selection effects.** About 24 variants were tried. The deflated Sharpe was 0.24 at an assumed 50 trials.
- **Timing noise from the hold cap.** Changing the re-entry gap after a forced close moves Sharpe by roughly +/-0.3 with no economic pattern, so small differences between versions of this strategy are not meaningful.
- **Return versus the benchmark.** Because gross exposure averages 0.45, CAGR trails buy-and-hold in sustained rallies. If the hidden period is a steady bull run, this strategy will rank worse on return than on Sharpe and drawdown.
- **Regimes that hurt it.** Sharp reversals after a trend is established (whipsaw), and fast V-shaped rebounds that the 63-to-252-day signals are slow to rejoin. 2018 (-7.8%) is an example of a choppy year.
- **Long-only.** It cannot profit from falling assets, only avoid them.
- **Evaluator assumptions.** Results assume open-to-open accounting, costs only on weight changes, and a 20-day cap with a 1-day gap. A different evaluator could change results materially.
- **Anonymized data.** Asset_G was identified as a duplicate from the development data alone. If the hidden data differs in structure, the code still ignores G, which would then be a missed asset.

## Reproducibility

- **Submission:** `strategy.py` (v8). It needs Python 3, numpy and pandas only.
- **Interface (provisional):** `on_day_close(daily_data, portfolio_state) -> {"Asset_A": w, ..., "Asset_G": w}`. It accepts a DataFrame or a dict of per-asset rows, tolerates `$`-prefixed price strings and a `Close/Last` key, and forward-fills missing closes. Optional helpers: `warm_start(closes)`, `reset()`, and `holdings()`.
- **No fitted parameters or saved models.** Every constant is in `PARAMS`.
- **Notebook:** `bse_quant_strategy.ipynb`, executed with outputs saved. Point `BSE_DATA` at the folder of Asset_A..G CSV files (default `data/`).
- **Research code:** `research/` holds the scripts for each round of tests; `iterations/` holds every version, with `ITERATIONS.md` as the log.
- **Command line check:** `python strategy.py <data folder>` prints the train and validation report.

## Iteration history

Every version is saved in `iterations/`, with the full log in `iterations/ITERATIONS.md`. v2 and v3 were in-place edits with no separate file.

| Version | What it was | Outcome |
| --- | --- | --- |
| v1 | Intraday reversal and momentum blend | Train Sharpe -1.28, validation -1.81 after costs. Abandoned. |
| v4 | Intraday walk-forward gap-momentum model | Still unprofitable after 10 bps daily round-trip cost. |
| v5 | Multi-day trend baseline | Moving to multi-day holds avoided the cost wall. |
| v6 | Adds fast 20-day volatility sizing | Adopted under a pre-stated rule. |
| v7 | Sets 10% portfolio volatility target | Adopted: train Sharpe 1.15, validation 0.48. |
| v8 | Adds position tracking, 20-day hold cap and re-entry gap | Same trading behavior as v7 under default settings; this is the submission. |

**Rejected ideas** (each failed its pre-stated rule): reversal sleeves, pooled ridge-regression models, long/short variants, a market filter, a drawdown throttle, SMA and Donchian blends, a covariance blend, a neighborhood ensemble, and 50/50 blends. About 24 variants in total were tried, which is why the results above should be read as optimistic.
