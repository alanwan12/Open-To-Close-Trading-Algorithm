# BSE Quant Track: multi-day trend strategy

Long-only, volatility-targeted trend follower for the Bruin Software Engineers Quant Track. Submission code: `strategy.py` (function `on_day_close`). Write-up: `docs/WRITEUP.md`.

## Unseen-period result

On the organizer's unseen evaluation (2023-10-09 to 2026-10-06, 751 sessions, 5 bp per side), this strategy returned -8.29% (CAGR -2.86%, Sharpe -0.187, max drawdown 19.46%) and ranked 6th of 9 with 33.75 / 100. That is much worse than the development-sample figures below, which were optimistic as the write-up warned. Details and the organizer's report are in `results/`.

All results are development-sample (2016-10-28 to 2023-10-06), after 5 bps per side, and optimistic: about 24 variants were tried on the same data. See the write-up's limitations section.

| Path | What |
| --- | --- |
| `strategy.py` | Submission (v8). Needs python 3, numpy, pandas. |
| `bse_quant_strategy.ipynb` | Executed notebook: train/validation, rolling windows, cost stress, look-ahead and constraint checks, charts. |
| `docs/WRITEUP.md` | Strategy write-up and development results. |
| `iterations/` | Every saved version (v1, v4 to v8) and `ITERATIONS.md`, the full log. v2 and v3 were in-place edits. |
| `results/` | The organizer's unseen performance report (PDF), the interactive animation (HTML) and `UNSEEN_RESULTS.md` summarising this strategy's result. |
| `tests/` | 12 unit tests on synthetic prices (no data needed): output format, long-only, gross cap, Asset_G unused, hold cap and re-entry gap, input formats, reset, warm-start. Run `python -m pytest -q`. |
| `evaluate_close_to_close.py` | Replays the strategy with close-to-close fills, which approximates how the organizer's evaluator scored it (daily-return correlation 0.97 with his P&L on the development period; Sharpe close but not identical). |
| `research/` | Scripts for each test round; see its README. `research/legacy/` keeps earlier scratch scripts with their original absolute paths (`/home/claude/...`), which need editing to run elsewhere. |

The competition data is not committed. Put `Asset_A.csv` to `Asset_G.csv` in `data/` or set `BSE_DATA` to their folder. Asset_G is an exact duplicate of Asset_B and is never traded. It is simply a mistake made by the track leader.

```
pip install numpy pandas matplotlib jupyter
python strategy.py data          # train/validation report
jupyter nbconvert --to notebook --execute --inplace bse_quant_strategy.ipynb
```
