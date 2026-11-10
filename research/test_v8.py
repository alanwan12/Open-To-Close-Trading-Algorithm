"""Checks for strategy.py v8 (adds cooldown parameter and holdings()): default behaviour identical to v7; gap enforced; research/submission agree."""
import sys, warnings, importlib.util; warnings.filterwarnings("ignore"); import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np, pandas as pd, strategy as s
from common import Data, tgt_matrix, execute
spec = importlib.util.spec_from_file_location("v7", ROOT + "/iterations/v7_multiday_trend_risk_10pct.py"); v7 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v7)
O, C = s.load_dev(os.environ.get("BSE_DATA", ROOT + "/data"))
d8, W8 = s.simulate(O, C, 300); d7, W7 = v7.simulate(O, C, 300)
print("1) default cooldown=1: weights identical to v7 snapshot, max |diff| =", float(np.abs(W8 - W7).max()), "| net diff", float(np.abs(d8.net.values - d7.net.values).max()))
def runs(col):
    out, run, gap_after = [], 0, []
    for v in col:
        if v != 0: run += 1
        elif run: out.append(run); run = 0
    if run: out.append(run)
    return out
def gaps_after_cap(col, cap):
    """flat-day counts that follow a run that hit the cap"""
    g, i, n = [], 0, len(col)
    while i < n:
        if col[i] != 0:
            j = i
            while j < n and col[j] != 0: j += 1
            if j - i == cap and j < n:
                k = j
                while k < n and col[k] == 0: k += 1
                if k < n: g.append(k - j)
            i = j
        else: i += 1
    return g
for cd in (1, 5):
    d, W = s.simulate(O, C, 300, dict(s.PARAMS, cooldown=cd))
    mx = max(max(runs(W[:, j]), default=0) for j in range(7)); gp = [x for j in range(7) for x in gaps_after_cap(W[:, j], 20)]
    print(f"2) cooldown={cd}: longest run {mx} (cap 20) | flat gap after every capped run: min {min(gp)} over {len(gp)} cases | gross max {W.sum(1).max():.3f}")
    assert mx <= 20 and min(gp) >= cd
D = Data(); T = tgt_matrix(D.trend_signed().clip(lower=0), D)
for cd in (1, 5):
    r = execute(T, D, cooldown=cd); sm, _ = s.simulate(O, C, 300, dict(s.PARAMS, cooldown=cd))
    print(f"3) research vs submission, cooldown={cd}: max |net diff| = {float(np.abs(r.net.values - sm.net.values).max()):.2e}")
st = s.Strategy(); st.warm_start(C.iloc[:900]); 
for i in range(900, 960):
    st.on_day_close({a: {"Open": O.iloc[i][a], "Close": C.iloc[i][a]} for a in s.ASSETS}, None)
h = st.holdings(); print("4) holdings() after 60 days:", {a: (round(v['weight'], 3), v['days_held'], v['days_left']) for a, v in h.items() if v['weight'] != 0}, "| total gross", round(sum(abs(v['weight']) for v in h.values()), 3))
assert all(v["days_held"] <= 20 for v in h.values())
