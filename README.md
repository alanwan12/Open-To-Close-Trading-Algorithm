# BSE Quant Track: multi-day trend strategy

Long-only, volatility-targeted trend follower for the Bruin Software Engineers Quant Track. Submission code: `strategy.py` (function `on_day_close`). Write-up: `docs/WRITEUP.md`.

All results are development-sample (2016-10-28 to 2023-10-06), after 5 bps per side, and optimistic: about 24 variants were tried on the same data. See the write-up's limitations section.

| Path | What |
| --- | --- |
| `strategy.py` | Submission (v8). Needs python 3, numpy, pandas. |
| `bse_quant_strategy.ipynb` | Executed notebook: train/validation, rolling windows, cost stress, look-ahead and constraint checks, charts. |
| `docs/WRITEUP.md` | Strategy write-up and development results. |
| `iterations/` | Every saved version (v1, v4 to v8) and `ITERATIONS.md`, the full log. v2 and v3 were in-place edits. |
| `research/` | Scripts for each test round; see its README. `research/legacy/` keeps earlier scratch scripts with their original absolute paths (`/home/claude/...`), which need editing to run elsewhere. |

The competition data is not committed. Put `Asset_A.csv` to `Asset_G.csv` in `data/` or set `BSE_DATA` to their folder. Asset_G is an exact duplicate of Asset_B and is never traded.

```
pip install numpy pandas matplotlib jupyter
python strategy.py data          # train/validation report
jupyter nbconvert --to notebook --execute --inplace bse_quant_strategy.ipynb
```
