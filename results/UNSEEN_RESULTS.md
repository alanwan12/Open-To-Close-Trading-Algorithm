# Unseen-period results (organizer's evaluation)

Source: the organizer's "Unseen performance report" (released 2026-11-24) and the interactive animation, both in this folder. Nine participant strategies, fresh $100,000 each, 5 bp per side on traded notional, 751 sessions from 2023-10-09 to 2026-10-06. The report applies the organizer's later rules (100% capital cap including fees, one-calendar-month maximum hold). Scoring: Sharpe 50, CAGR 30, max drawdown 20 points, by rank within the nine participants.

## This strategy (v8, submitted as `strategy.py`)

| Metric | Unseen result |
| --- | --- |
| Rank | 6 of 9 |
| Score | 33.75 / 100 (Sharpe 18.75, CAGR 7.50, drawdown 7.50) |
| Net return | -8.29% (end equity $91,705) |
| CAGR | -2.86% |
| Sharpe | -0.187 |
| Max drawdown | 19.46% |
| Annual volatility | 11.81% |
| Fees paid | $3,172 |
| Fill days | 743 of 751 |

Field for context: first place Grant scored 87.50 (+24.92%, Sharpe 0.534); Hester had the highest return (+58.59%) and Sharpe (0.770); Rian had the smallest drawdown (8.81%). Three of nine strategies finished above their starting equity.

## How this compares with the development results

The development sample (2016-10-28 to 2023-10-06) showed Sharpe 0.93, CAGR 10.5% and max drawdown -17.4% over the full sample, and 0.48 on the validation half. The unseen period came in clearly worse: Sharpe -0.187 and a -2.86% CAGR. The write-up already warned that development numbers were optimistic (about 24 variants tried on the same data, deflated Sharpe 0.24, validation half contaminated, parameters at the top of their neighborhood). The unseen result is consistent with that warning.

## What the organizer's data says about the cause

`pnl_evaluation_unseen.html` also contains the organizer's daily P&L for this strategy over the development period (2016-10-28 to 2023-10-06). Computed from that series (my calculation, not the organizer's report), his evaluator gives a development Sharpe of about 0.98 and a max drawdown of about -17.4%, against 0.93 and -17.4% in my own backtest. The daily returns line up (correlation 0.97) when my weights earn close-to-close returns, so his evaluator effectively fills at the close of the decision day, whereas my backtest fills at the next open. Fees are also consistent (about $3,172 over three years on $100,000, close to my estimated cost drag of about 87 bps a year).

So the evaluator ran the strategy as intended, and the weak unseen result is not an evaluator mismatch. On the same series, the continuous account (carried positions) was about -7.6% over the unseen period, with calendar-year returns of +2.1% (2024), -6.8% (2025) and -6.6% (2026 to Oct 6). The most likely explanation is that the trend signal and its settings did not generalize to 2023-2026, consistent with the overfitting warnings above. I cannot test that further without the unseen price data.
