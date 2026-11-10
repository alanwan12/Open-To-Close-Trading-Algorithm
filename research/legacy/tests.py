import sys, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,'/home/claude')
import numpy as np, pandas as pd, strategy as s
O,C=s.load_dev('/home/claude/fellows_data'); n=len(C)
d,W=s.simulate(O,C,300)
# 1) equivalence with research backtester (differences only; no performance printed)
exec(open('mh.py').read())
R=backtest(SCORES['TS_long'],300,n,tv=0.20,band=0.05,max_hold=20)
O,C=s.load_dev('/home/claude/fellows_data')   # exec above rebinds O,C to 6 assets: reload all 7
print("equivalence: n days",len(d),len(R),"| max |net diff|",float(np.abs(d.net.values-R.net.values).max()),"| max |gross-exposure diff|",float(np.abs(d.gross.values-R.expo.values).max()))
# 2) constraints over the whole run
assert np.isfinite(W).all() and (W>=-1e-12).all()
print("max gross",W.sum(1).max().round(4),"| Asset_G always 0:",bool((W[:,6]==0).all()),"| active days",int((W.sum(1)>0).sum()),"of",len(W))
# 3) hold cap: longest consecutive non-zero run per asset
mx=0
for j in range(7):
    run=0
    for v in W[:,j]:
        run=run+1 if v!=0 else 0; mx=max(mx,run)
print("longest consecutive holding (trading days):",mx,"(cap 20)"); assert mx<=20
# 4) look-ahead: corrupt every row from t onward; weights decided after close t-1 must not change
def weights_at(Cx,Ox,t):
    st=s.Strategy(); st.warm_start(Cx.iloc[:t-1])
    return st.on_day_close({a:{"Open":Ox.iloc[t-1][a],"Close":Cx.iloc[t-1][a]} for a in s.ASSETS},None)
bad=0; chk=0
for t in range(600,1700,37):
    A=weights_at(C,O,t); C2,O2=C.copy(),O.copy(); C2.iloc[t:]*=0.2; O2.iloc[t:]*=5
    B=weights_at(C2,O2,t); chk+=1; bad+= not all(abs(A[a]-B[a])<1e-12 for a in s.ASSETS)
print("look-ahead checks",chk,"mismatches",bad)
# 5) input formats give identical output
st1=s.Strategy(); st2=s.Strategy(); st3=s.Strategy()
for st in (st1,st2,st3): st.warm_start(C.iloc[:1000])
i=1000
dct={a:{"Open":O.iloc[i][a],"High":1,"Low":1,"Close":C.iloc[i][a],"Volume":1} for a in s.ASSETS}
raw={a:{"Open":f"${O.iloc[i][a]:.4f}","Close/Last":f"${C.iloc[i][a]:,.4f}","Volume":"1,000"} for a in s.ASSETS}
dfa=pd.DataFrame(dct).T
o1,o2,o3=st1.on_day_close(dct,None),st2.on_day_close(raw,None),st3.on_day_close(dfa,None)
print("formats agree:",all(abs(o1[a]-o2[a])<1e-3 and abs(o1[a]-o3[a])<1e-12 for a in s.ASSETS), "| sample",{k:round(v,3) for k,v in o1.items()})
# 6) module-level API + portfolio_state with previous allocations + missing close
s.reset(); s.warm_start(C.iloc[:1000]); w=s.on_day_close(dct,{"equity":1.0,"peak_equity":1.0,"previous_weights":{a:0.0 for a in s.ASSETS}})
dct2=dict(dct); dct2["Asset_C"]={"Open":1,"Close":np.nan}
w2=s.on_day_close(dct2,None); print("module API ok; NaN close handled, gross",round(sum(w2.values()),3),"finite",all(np.isfinite(list(w2.values()))))
