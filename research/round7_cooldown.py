"""Round 7 (compliance analysis, NOT a performance search): cost of a longer re-entry gap after the one-month forced close."""
import warnings; warnings.filterwarnings("ignore")
from common import *
D = Data(); T = tgt_matrix(D.trend_signed().clip(lower=0), D)
rows = {}
for cd in (1, 3, 5, 10):
    d = execute(T, D, cooldown=cd); rows[f"gap={cd}d"] = {**summarize(d, D), "sh_2x_cost": met(execute(T, D, cost=1e-3, cooldown=cd).net)[0], "in_market": float((d.gross > 0).mean())}
df = pd.DataFrame(rows).T; pd.set_option("display.width", 240)
print(df[["tr_sh", "va_sh", "full_sh", "full_total", "roll_sh_min", "roll_sh_med", "roll_cagr_med", "roll_dd_worst", "sh_2x_cost", "gross", "in_market", "cost_bps"]].round(3).to_string())
