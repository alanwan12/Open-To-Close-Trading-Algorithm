import sys, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,'/home/claude')
import numpy as np, pandas as pd
import strategy as base
O7,C7=base.load_dev('/home/claude/fellows_data')
A=base.TRADED; O,C=O7[A],C7[A]; n=len(C); split=int(n*5/7)
ret=C.pct_change(); vol60=ret.rolling(60).std(); vol20=ret.rolling(20).std()
def tsm(L): return np.tanh((C/C.shift(L)-1)/(vol60*np.sqrt(L)))
def ens(Ls): return (sum(tsm(L) for L in Ls)/len(Ls)).clip(lower=0)
idx=(1+ret.mean(axis=1)).cumprod(); mkt_up=(idx>idx.rolling(100).mean()).astype(float)

def backtest2(S,start=300,end=None,vol_size=vol60,cov_lb=60,tv=0.20,band=0.05,max_hold=20,cost=5e-4,cap=1.0,gscale=None,throttle=False):
    end=end or n; Sv,Vv,Rv=S.values,vol_size.values,ret.values; Ov,Cv=O.values,C.values
    k=len(A); cur=np.zeros(k); age=np.zeros(k,int); rows=[]; eq=[1.0]
    for t in range(start,end):
        u=t-1; s=Sv[u]; v=Vv[u]
        if not (np.isfinite(s).all() and np.isfinite(v).all()) or np.abs(s).sum()==0: tgt=np.zeros(k)
        else:
            raw=s/v; cov=np.cov(Rv[u-cov_lb+1:u+1].T)*252; pv=np.sqrt(max(raw@cov@raw,1e-12)); tgt=raw*tv/pv
            if gscale is not None: tgt=tgt*gscale.values[u]
            if throttle and len(eq)>2:                          # own-equity drawdown, lagged one period (no overnight look-ahead)
                e=np.array(eq[:-1]); dd=1-e[-1]/e.max(); tgt=tgt*(1.0 if dd<0.10 else 0.5 if dd<0.20 else 0.25)
            g=np.abs(tgt).sum()
            if g>cap: tgt*=cap/g
        new=cur.copy()
        for i in range(k):
            if tgt[i]==0 and cur[i]!=0: new[i]=0
            elif abs(tgt[i]-cur[i])>band or (np.sign(tgt[i])!=np.sign(cur[i]) and tgt[i]!=0): new[i]=tgt[i]
            if age[i]>=max_hold: new[i]=0
        g=np.abs(new).sum()
        if g>cap: new*=cap/g
        px1=Ov[t+1] if t+1<n else Cv[t]
        r=float(new@(px1/Ov[t]-1)); c=cost*np.abs(new-cur).sum(); rows.append((r-c,np.abs(new).sum(),c)); eq.append(eq[-1]*(1+r-c))
        age=np.where((new!=0)&(np.sign(new)==np.sign(cur)),age+1,np.where(new!=0,1,0)); cur=new
    return pd.DataFrame(rows,columns=['net','gross','cost'],index=C.index[start:end])
def met(r):
    eq=(1+r).cumprod(); return r.mean()/r.std()*np.sqrt(252),eq.iloc[-1]**(252/len(r))-1,(eq/eq.cummax()-1).min()
def row(name,d):
    tr,va=d[d.index<C.index[split]],d[d.index>=C.index[split]]; a,b=met(tr.net),met(va.net)
    return dict(name=name,tr_sh=a[0],tr_cagr=a[1],tr_dd=a[2],va_sh=b[0],va_cagr=b[1],va_dd=b[2],gross=d.gross.mean(),cost_bps=d.cost.mean()*252*1e4)
