"""Round 5a: descriptive screen of the advice-list features. TRAIN ONLY (first 5/7 of the data)."""
import warnings; warnings.filterwarnings("ignore")
from common import *
D = Data(); F = D.features(); tr_end = D.split
print("== cross-sectional rank IC vs forward h-day open-to-open return (non-overlapping dates, train only): mean IC (t)")
print("   40 tests -> expect ~2 false positives at |t|>2; treat |t|>3 as interesting")
for name, f in F.items():
    if name == "trend": f = cz(D.trend_signed())
    out = []
    for h in (1, 5, 10, 20):
        y = D.fwd(h); ic = pd.Series([f.iloc[u].rank().corr(y.iloc[u].rank()) for u in range(260, tr_end - h - 2, h)]).dropna()
        out.append(f"h={h:2d}: {ic.mean():+.3f} ({ic.mean()/ic.std()*np.sqrt(len(ic)):+.1f})")
    print(f"{name:10s}", " | ".join(out))
o2c = (D.C / D.O - 1).iloc[:tr_end]
print("\n== claim check: lag-1 autocorrelation of open-to-close returns, train:", {a: round(o2c[a].autocorr(1), 3) for a in A6})
mon = o2c.mean(axis=1)[o2c.index.dayofweek == 0].mean() * 1e4; allm = o2c.mean(axis=1).mean() * 1e4
print(f"== claim check: Monday EW open-to-close mean {mon:.1f} bp/day vs all days {allm:.1f} bp/day (train); round-trip cost is 10 bp")
