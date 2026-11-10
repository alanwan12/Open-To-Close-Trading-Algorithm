import sys, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,'/home/claude')
import numpy as np, pandas as pd, strategy as s
O,C=s.load_dev('/home/claude/fellows_data'); n=len(C); split=int(n*5/7)
d,W=s.simulate(O,C,300); Wd=pd.DataFrame(W,index=d.index,columns=s.ASSETS)
ew=(O.shift(-1)/O-1)[s.TRADED].mean(axis=1).reindex(d.index)
print("== by calendar year: strategy vs equal-weight buy&hold, avg gross")
for y,g in d.net.groupby(d.index.year):
    print(y,f"strat {((1+g).prod()-1):+.3f}  EW {((1+ew[g.index]).prod()-1):+.3f}  avg gross {d.gross[g.index].mean():.2f}  {'(validation)' if g.index[-1]>=C.index[split] else ''}")
v=d[d.index>=C.index[split]]; eq=(1+v.net).cumprod(); dd=eq/eq.cummax()-1
tr=dd.idxmin(); pk=eq[:tr].idxmax()
print("\nvalidation max drawdown: peak",pk.date(),"trough",tr.date(),f"depth {dd.min():.3f}")
print("avg gross at peak..trough:",round(v.gross[pk:tr].mean(),2))
a=(O.shift(-1)/O-1)[s.TRADED].loc[pk:tr]; contrib=(Wd.loc[pk:tr,s.TRADED]*a).sum()
print("contribution to P&L by asset during that drawdown:\n",contrib.round(3).to_string())
print("equal-weight buy&hold over same window:",round(float((1+ew[pk:tr]).prod()-1),3))
print("\nmonthly strategy return / avg gross, validation:")
m=v.net.groupby([v.index.year,v.index.month]).apply(lambda g:(1+g).prod()-1); gm=v.gross.groupby([v.index.year,v.index.month]).mean()
print(pd.DataFrame({'ret':m.round(3),'gross':gm.round(2)}).T.to_string())
