exec(open('mh.py').read())
# TRAIN ONLY. 1) descriptive IC screen (non-overlapping dates), 2) pre-specified candidates.
def fwd(h): return O.shift(-(h+1))/O.shift(-1)-1
sig={'mom63':C/C.shift(63)-1,'mom126':C/C.shift(126)-1,'mom252':C/C.shift(252)-1,'mom126_skip21':C.shift(21)/C.shift(147)-1,
     'rev5':-(C/C.shift(5)-1),'rev21':-(C/C.shift(21)-1)}
print("== TRAIN cross-sectional rank IC (non-overlapping dates) : mean IC (t) per horizon")
for k,f in sig.items():
    out=[]
    for h in (5,10,20):
        ds=range(260,split-h-2,h); ic=pd.Series([f.iloc[u].rank().corr(fwd(h).iloc[u].rank()) for u in ds]).dropna()
        out.append(f"h={h:2d}: {ic.mean():+.3f} ({ic.mean()/ic.std()*np.sqrt(len(ic)):+.1f})")
    print(f"{k:14s}"," | ".join(out))
print("\n== TRAIN buy&hold reference (daily-rebalanced equal weight, no cost):")
bh=(O.shift(-1)/O-1).iloc[300:split].mean(axis=1); m=metrics(bh); print(f"EW long  sharpe={m['sharpe']:+.2f} cagr={m['cagr']:+.3f} maxdd={m['maxdd']:+.3f}")
for a in A:
    x=(O[a].shift(-1)/O[a]-1).iloc[300:split]; m=metrics(x); print(f"  {a} sharpe={m['sharpe']:+.2f} cagr={m['cagr']:+.3f} maxdd={m['maxdd']:+.3f}")
print("\n== TRAIN candidates (tv=15%, band=3%, hold cap=20 trading days, costs on turnover)")
for name,S in SCORES.items(): print(line(name,backtest(S,300,split)))
