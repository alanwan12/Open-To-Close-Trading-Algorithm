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

I have not yet diagnosed why it lost money in this period. The report says the strategy had fills on 743 of 751 days, which is more trading than I expected from the 5% no-trade band, so it is worth checking how the organizer's evaluator drove the function (for example whether it passed `portfolio_state`, applied the one-month limit itself, or reset state) before drawing conclusions about the signal itself.
