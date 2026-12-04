"""Score strategy.py with close-to-close fills, which is how the organizer's evaluator appears to work:
weights decided after day t's close are held from that close to the next close. This is inferred from his published
daily P&L (which matches closely), not from his code.

Usage: python evaluate_close_to_close.py <data folder> [organizer_html]
Prints development-period metrics for open-to-open fills (strategy.py's own harness) and close-to-close fills,
and, if the organizer's HTML is given, compares with his daily P&L for "Alan" on the same dates.
"""
import json, re, sys
import numpy as np, pandas as pd
import strategy as S

folder = sys.argv[1] if len(sys.argv) > 1 else "data"
html = sys.argv[2] if len(sys.argv) > 2 else None
COST = S.COST_PER_SIDE


def metrics(r):
    e = (1 + r).cumprod()
    return dict(days=len(r), sharpe=round(r.mean() / r.std() * np.sqrt(252), 3), cagr=round(e.iloc[-1] ** (252 / len(r)) - 1, 4),
                max_dd=round(float((e / e.cummax() - 1).min()), 4), total=round(float(e.iloc[-1] - 1), 4))


O, C = S.load_dev(folder)
strat = S.Strategy()
W = []
for i in range(len(C)):                                    # weights decided after the close of day i
    w = strat.on_day_close({a: {"Open": O.iloc[i][a], "Close": C.iloc[i][a]} for a in S.ASSETS}, None)
    W.append([w[a] for a in S.ASSETS])
W = pd.DataFrame(W, index=C.index, columns=S.ASSETS)

# close-to-close: weights decided after close i are held from close i to close i+1, cost 5 bps on |change in weight|
fwd = C.shift(-1) / C - 1
gross = (W * fwd).sum(axis=1)
turn = W.diff().abs().sum(axis=1).fillna(W.abs().sum(axis=1))
r_cc = (gross - COST * turn).iloc[:-1]
r_cc = r_cc[W.abs().sum(axis=1).iloc[:-1].cumsum() > 0]   # start at the first day with a position

d, _ = S.simulate(O, C, 300)
print("open-to-open (strategy.py harness, from day 300):", metrics(d.net))
print("close-to-close fills (this script)              :", metrics(r_cc))

if html:
    txt = open(html, encoding="utf-8", errors="ignore").read()
    script = max(re.findall(r"<script[^>]*>(.*?)</script>", txt, flags=re.S), key=len)
    D, _ = json.JSONDecoder().raw_decode(script[script.index("const D=") + 8:])
    dates = pd.to_datetime(D["dates"][1:])
    pnl = np.array(next(x for x in D["series"] if x["name"] == "Alan")["pnl"])
    eq = 100000 + pnl[1:]
    org = pd.Series(eq / np.r_[100000, eq[:-1]] - 1, index=dates)
    dev = org[org.index <= C.index[-1]]
    print("organizer evaluator, same dates (from his P&L)  :", metrics(dev))
    # his return on date t corresponds to weights decided after the close of day t-1
    mine = r_cc.copy(); mine.index = [C.index[C.index.get_loc(t) + 1] for t in r_cc.index]
    both = pd.concat([dev.rename("organizer"), mine.rename("close_to_close")], axis=1).dropna()
    print("daily-return correlation with the close-to-close replay:", round(both.corr().iloc[0, 1], 3), "over", len(both), "days")
