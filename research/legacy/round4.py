exec(open('mh2.py').read())
import numpy as np
BASE=ens((63,126,252))
def sma_ens(Ls=(50,100,200)): return (sum(np.tanh((C/C.rolling(L).mean()-1)/(vol60*np.sqrt(L/2))) for L in Ls)/len(Ls)).clip(lower=0)
def don_ens(Ls=(63,126,252)):
    out=0
    for L in Ls:
        lo,hi=C.rolling(L).min(),C.rolling(L).max(); out=out+((C-lo)/(hi-lo)*2-1)
    return (out/len(Ls)).clip(lower=0)
SMA,DON=sma_ens(),don_ens()
def bt(S,vs=vol20,cl=20,cl2=None,tv=0.10,band=0.05,max_hold=20,cost=5e-4,cap=1.0,start=300):
    Sv,Vv,Rv=S.values,vs.values,ret.values; Ov,Cv=O.values,C.values; k=len(A); cur=np.zeros(k); age=np.zeros(k,int); rows=[]
    for t in range(start,n):
        u=t-1; s=Sv[u]; v=Vv[u]
        if not (np.isfinite(s).all() and np.isfinite(v).all()) or np.abs(s).sum()==0: tgt=np.zeros(k)
        else:
            raw=s/v; cov=np.cov(Rv[u-cl+1:u+1].T)*252
            if cl2: cov=0.5*cov+0.5*np.cov(Rv[u-cl2+1:u+1].T)*252
            pv=np.sqrt(max(raw@cov@raw,1e-12)); tgt=raw*tv/pv; g=np.abs(tgt).sum()
            if g>cap: tgt*=cap/g
        new=cur.copy()
        for i in range(k):
            if tgt[i]==0 and cur[i]!=0: new[i]=0
            elif abs(tgt[i]-cur[i])>band or (np.sign(tgt[i])!=np.sign(cur[i]) and tgt[i]!=0): new[i]=tgt[i]
            if age[i]>=max_hold: new[i]=0
        g=np.abs(new).sum()
        if g>cap: new*=cap/g
        px1=Ov[t+1] if t+1<n else Cv[t]; r=float(new@(px1/Ov[t]-1)); c=cost*np.abs(new-cur).sum(); rows.append((r-c,np.abs(new).sum(),c))
        age=np.where((new!=0)&(np.sign(new)==np.sign(cur)),age+1,np.where(new!=0,1,0)); cur=new
    return pd.DataFrame(rows,columns=['net','gross','cost'],index=C.index[start:n])
W=756
def summ(d):
    r=d.net; tr,va=r[r.index<C.index[split]],r[r.index>=C.index[split]]; a,b=met(tr),met(va)
    ms=[]
    for i in range(0,len(r)-W+1,21):
        x=r.iloc[i:i+W]; eq=(1+x).cumprod(); ms.append((x.mean()/x.std()*np.sqrt(252),eq.iloc[-1]**(252/W)-1,(eq/eq.cummax()-1).min()))
    ms=np.array(ms)
    return dict(tr_sh=a[0],va_sh=b[0],roll_sh_min=ms[:,0].min(),roll_sh_med=np.median(ms[:,0]),roll_cagr_med=np.median(ms[:,1]),roll_dd_worst=ms[:,2].min(),gross=d.gross.mean(),cost_bps=d.cost.mean()*252*1e4)
V={'v7 baseline':dict(S=BASE),
   'T1 blend SMA-distance trend':dict(S=0.5*BASE+0.5*SMA),
   'T2 blend Donchian-position trend':dict(S=0.5*BASE+0.5*DON),
   'T3 blend all three (1/3 each)':dict(S=(BASE+SMA+DON)/3),
   'T4 cov = avg(20d,60d)':dict(S=BASE,cl2=60)}
df=pd.DataFrame({k:summ(bt(**v)) for k,v in V.items()}).T
pd.set_option('display.width',240); print(df.round(3).to_string())
b=df.loc['v7 baseline']; print("\nAdoption rule vs v7:")
for k,r in df.iterrows():
    if k=='v7 baseline': continue
    ok=(r.roll_sh_med>b.roll_sh_med)&(r.roll_sh_min>b.roll_sh_min)&(r.tr_sh>=b.tr_sh)&(r.va_sh>=b.va_sh)&(r.roll_dd_worst>=b.roll_dd_worst-0.01)&(r.roll_cagr_med>=b.roll_cagr_med-0.01)
    print(f"  {k:36s} {'PASS' if ok else 'fail'}")
print("\n== plateau check: sizing/covariance window for v7 (everything else fixed)")
P={}
for w in (10,15,20,30,40,60):
    P[f'window={w}']=summ(bt(BASE,vs=ret.rolling(w).std(),cl=w))
print(pd.DataFrame(P).T.round(3).to_string())
