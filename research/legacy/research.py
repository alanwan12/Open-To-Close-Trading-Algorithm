import sys; sys.path.insert(0,'/home/claude')
import numpy as np, pandas as pd, strategy as s
O,C=s.load_dev('/home/claude/fellows_data')
A=[a for a in s.ASSETS if a!='Asset_G']; O,C=O[A],C[A]
split=int(len(C)*5/7)
o2c=C/O-1; gap=O/C.shift(1)-1
vol=o2c.rolling(20).std().shift(1)            # known before day t
def cz(x): return x.sub(x.mean(1),axis=0).div(x.std(1,ddof=0),axis=0)
F={ 'prev_o2c_rev': cz(-o2c.shift(1)/vol),
    'prev_gap':     cz(gap.shift(1)/vol),
    'mom120':       cz(C.shift(6)/C.shift(126)-1),
    'rev5':         cz(-(C.shift(1)/C.shift(6)-1)) }
y=o2c/vol
tr=slice(130,split)
print("== TRAIN rank IC vs next-day o2c (mean, t-stat)")
for k,f in F.items():
    v=pd.Series([f.iloc[t].rank().corr(y.iloc[t].rank()) for t in range(130,split)]).dropna()
    print(f"{k:14s} {v.mean():+.4f}  t={v.mean()/v.std()*np.sqrt(len(v)):+.2f}")
def run(feats,hurdle_bps,gross=0.5,refit=20,start=300):
    X={k:F[k].values for k in feats}; Y=y.values; V=vol.values; R=o2c.values; Cc=C.values; Oo=O.values
    beta=None; rets=[]; active=0
    for t in range(start,split):
        if beta is None or (t-start)%refit==0:
            rows=[]; ys=[]
            for u in range(130,t):
                m=np.isfinite(Y[u])&np.all([np.isfinite(X[k][u]) for k in feats],axis=0)
                rows.append(np.column_stack([X[k][u][m] for k in feats])); ys.append(Y[u][m])
            beta=np.linalg.lstsq(np.vstack(rows),np.concatenate(ys),rcond=None)[0]
        x=np.column_stack([X[k][t] for k in feats]); pred=(x@beta)*V[t]   # expected return
        ok=np.isfinite(pred)&(np.abs(pred)>hurdle_bps*1e-4)
        w=np.zeros(len(A))
        if ok.any():
            raw=np.where(ok,pred/V[t],0.0); w=raw/np.abs(raw).sum()*gross; active+=1
        cost=(np.abs(w)*(s.COST_PER_SIDE+s.COST_PER_SIDE*Cc[t]/Oo[t])).sum()
        rets.append(float((w*R[t]).sum()-cost))
    r=pd.Series(rets); m=s.metrics(r); m['active_days']=active; return m,beta
print("\n== walk-forward linear model, TRAIN only (net of costs, gross 0.5 on active days)")
sets={'all4':list(F),'mom+prev_o2c':['mom120','prev_o2c_rev'],'prev_o2c':['prev_o2c_rev']}
for name,fs in sets.items():
    for h in [0,5,10,15]:
        m,b=run(fs,h)
        print(f"{name:13s} hurdle={h:2d}bps sharpe={m['sharpe']:+.2f} cagr={m['cagr']:+.3f} maxdd={m['max_dd']:+.3f} active={m['active_days']}  beta={np.round(b,3)}")
