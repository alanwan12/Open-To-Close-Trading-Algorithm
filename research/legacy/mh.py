"""Multi-day research harness. Timing: decide after close u (rows <= u only), execute at open u+1,
hold until next decision's open. Period return = w * (O[t+1]/O[t]-1); cost = 5bps * |w_t - w_{t-1}|."""
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,'/home/claude')
import numpy as np, pandas as pd
import strategy_intraday_v1 as s1
O,C = s1.load_dev('/home/claude/fellows_data')
A=[a for a in s1.ASSETS if a!='Asset_G']; O,C=O[A],C[A]
n=len(C); split=int(n*5/7)
ret=C.pct_change(); vol=ret.rolling(60).std()

def tsm(L): return np.tanh((C/C.shift(L)-1)/(vol*np.sqrt(L)))
def cz(x): return x.sub(x.mean(axis=1),axis=0).div(x.std(axis=1,ddof=0).replace(0,np.nan),axis=0)
TS = sum(tsm(L) for L in (63,126,252))/3
CS = (sum(cz(C.shift(21)/C.shift(21+L)-1) for L in (126,252))/2).clip(-2,2)/2
SCORES = {'TS_long':TS.clip(lower=0), 'TS_longshort':TS, 'CS_neutral':CS, 'TS_ls+CS':0.5*TS+0.5*CS, 'TS_long+CS':0.5*TS.clip(lower=0)+0.5*CS}

def backtest(S,start,end,tv=0.15,band=0.03,max_hold=20,cost=5e-4,cap=1.0):
    Sv,Vv=S.values,vol.values; Rv=ret.values; Ov,Cv=O.values,C.values
    k=len(A); cur=np.zeros(k); age=np.zeros(k,int); rows=[]
    for t in range(start,end):
        u=t-1; s=Sv[u]; v=Vv[u]
        if not (np.isfinite(s).all() and np.isfinite(v).all()): tgt=np.zeros(k)
        else:
            raw=s/v
            if np.abs(raw).sum()==0: tgt=np.zeros(k)
            else:
                cov=np.cov(Rv[u-59:u+1].T)*252; pv=np.sqrt(max(raw@cov@raw,1e-12))
                tgt=raw*tv/pv
                g=np.abs(tgt).sum()
                if g>cap: tgt*=cap/g
        new=cur.copy()
        for i in range(k):
            if tgt[i]==0 and cur[i]!=0: new[i]=0
            elif abs(tgt[i]-cur[i])>band or (np.sign(tgt[i])!=np.sign(cur[i]) and tgt[i]!=0): new[i]=tgt[i]
            if age[i]>=max_hold: new[i]=0                       # hold cap: forced flat
        g=np.abs(new).sum()
        if g>cap: new*=cap/g
        px1 = Ov[t+1] if t+1<n else Cv[t]                       # last day: open->close
        r=float(new@(px1/Ov[t]-1)); c=cost*np.abs(new-cur).sum()
        rows.append((r-c,r,c,np.abs(new).sum(),np.abs(new-cur).sum()))
        age=np.where((new!=0)&(np.sign(new)==np.sign(cur)),age+1,np.where(new!=0,1,0)); cur=new
    d=pd.DataFrame(rows,columns=['net','gross','cost','expo','turn'],index=C.index[start:end]); return d

def metrics(r):
    eq=(1+r).cumprod(); yrs=len(r)/252
    return dict(sharpe=r.mean()/r.std()*np.sqrt(252), cagr=eq.iloc[-1]**(1/yrs)-1, maxdd=(eq/eq.cummax()-1).min())
def line(name,d):
    m=metrics(d.net); h=len(d)//2; m1=metrics(d.net.iloc[:h]); m2=metrics(d.net.iloc[h:])
    return f"{name:22s} sharpe={m['sharpe']:+.2f} cagr={m['cagr']:+.3f} maxdd={m['maxdd']:+.3f} | halves {m1['sharpe']:+.2f}/{m2['sharpe']:+.2f} | avg gross {d.expo.mean():.2f} turn/day {d.turn.mean():.3f} cost/yr {d.cost.mean()*252*1e4:.0f}bps"
