# Research code (reproduces every table in iterations/ITERATIONS.md)

Data: the seven `Asset_*.csv` files, expected in `data/` at the repo root or in the folder named by the `BSE_DATA` environment variable (the path in
`legacy/mh*.py` if yours differs). Requires python 3, numpy, pandas. Run scripts from inside their own folder.

* `common.py` : shared loader, features, sizing, execution simulator (5 bps/side on turnover, 20-day hold cap, 5% band), metrics, deflated Sharpe.
* `round5_screen.py` : train-only IC screen of the advice-list features.
* `round5_compare.py` : reversal sleeves, pooled ridge, combos vs v7 (asserts its v7 reference matches the submitted strategy).
* `round5b_followup.py` : weekly-rebalance ridge and 50/50 blend.
* `legacy/` : earlier rounds (v5-v7 variants, risk-level sweep, rolling windows, cost stress, round 4, tests). Run from inside `legacy/`;
  `mh.py`/`mh2.py` are the shared harnesses these scripts load.
* The submission itself is `../strategy.py`; `legacy/tests2.py` checks it against the research backtester.
* `round6.py` : parameter-neighbourhood ensemble (E1) and v7 + N4w blend (E2).
* `test_v8.py` : v8 checks (default identical to v7, gap enforced, research vs submission). `round7_cooldown.py`, `round7_phase.py` : re-entry gap analysis.
