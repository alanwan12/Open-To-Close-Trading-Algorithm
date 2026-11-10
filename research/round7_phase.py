"""Round 7b: how much of the development result is luck of the monthly cycle's phase? Re-run with 40 different start rows
(each shifts when every position's 20-day clock starts), for several re-entry gaps. Information only; nothing is selected from it."""
import warnings; warnings.filterwarnings("ignore")
from common import *
D = Data(); T = tgt_matrix(D.trend_signed().clip(lower=0), D)
out = {}
for cd in (1, 3, 5, 10):
    sh, tot = [], []
    for s0 in range(300, 340):
        d = execute(T, D, start=s0, cooldown=cd); sh.append(met(d.net)[0]); tot.append(float((1 + d.net).prod() - 1))
    out[f"gap={cd}d"] = dict(sharpe_mean=np.mean(sh), sharpe_sd=np.std(sh), sharpe_min=np.min(sh), sharpe_max=np.max(sh), total_mean=np.mean(tot), total_min=np.min(tot), total_max=np.max(tot))
d = execute(T, D, start=300, max_hold=10**6); nc = [met(execute(T, D, start=s0, max_hold=10**6).net)[0] for s0 in range(300, 340)]
out["no cap (reference)"] = dict(sharpe_mean=np.mean(nc), sharpe_sd=np.std(nc), sharpe_min=np.min(nc), sharpe_max=np.max(nc), total_mean=np.nan, total_min=np.nan, total_max=np.nan)
pd.set_option("display.width", 220); print(pd.DataFrame(out).T.round(3).to_string())
