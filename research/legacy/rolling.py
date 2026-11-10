exec(open('mh2.py').read())
S=ens((63,126,252)); kw=dict(vol_size=vol20,cov_lb=20)
def full(r):
    eq=(1+r).cumprod(); return dict(total=eq.iloc[-1]-1,sharpe=r.mean()/r.std()*np.sqrt(252),cagr=eq.iloc[-1]**(252/len(r))-1,mdd=(eq/eq.cummax()-1).min())
print("== 1) v7 over the whole development run vs your naive strategy (26.63% total, Sharpe 0.35)")
for st in (253,300):
    d,_=base.simulate(O7,C7,st); m=full(d.net); yrs=len(d)/252
    print(f"  start row {st} ({yrs:.1f} yrs): total {m['total']:+.1%}  Sharpe {m['sharpe']:.2f}  CAGR {m['cagr']:+.1%}  maxDD {m['mdd']:.1%}")
ew=(O.shift(-1)/O-1).iloc[300:].mean(axis=1); m=full(ew); print(f"  reference EW buy&hold (no costs, from row 300): total {m['total']:+.1%} Sharpe {m['sharpe']:.2f} maxDD {m['mdd']:.1%}")

print("\n== 2) cost stress on v7 (cost multiplier on 5bps/side), full run from row 300")
for mult in (1,2,3):
    d=backtest2(S,tv=0.10,cost=5e-4*mult,**kw); m=full(d.net); print(f"  {mult}x costs: total {m['total']:+.1%}  Sharpe {m['sharpe']:.2f}  maxDD {m['mdd']:.1%}")
d=backtest2(S,tv=0.10,max_hold=10**6,**kw); m=full(d.net); print(f"  (info) no hold cap, 1x costs: total {m['total']:+.1%}  Sharpe {m['sharpe']:.2f}  maxDD {m['mdd']:.1%}")

print("\n== 3) rolling 3-year windows (756 days, step 21): distribution, and proxy points by risk level")
W=756
SCEN={'weak field':(0.6,0.06,0.06),'modest field':(0.8,0.10,0.05),'solid field':(1.2,0.20,0.10),'strong field':(1.6,0.35,0.15)}
def pts(s,c,dd,sc):
    S_,R_,D_=sc; return 50*min(1,max(0,s)/S_)+30*min(1,max(0,c)/R_)+20*min(1,D_/max(abs(dd),1e-9))
out=[]
for tv in (0.08,0.10,0.12,0.15,0.20):
    d=backtest2(S,tv=tv,**kw); r=d.net; ms=[]
    for i in range(0,len(r)-W+1,21):
        x=r.iloc[i:i+W]; eq=(1+x).cumprod(); ms.append((x.mean()/x.std()*np.sqrt(252),eq.iloc[-1]**(252/W)-1,(eq/eq.cummax()-1).min()))
    ms=np.array(ms); P=np.array([[pts(*m,sc) for sc in SCEN.values()] for m in ms])
    out.append(dict(tv=tv,windows=len(ms),sharpe_min=ms[:,0].min(),sharpe_med=np.median(ms[:,0]),cagr_min=ms[:,1].min(),cagr_med=np.median(ms[:,1]),dd_med=np.median(ms[:,2]),dd_worst=ms[:,2].min(),
                    pts_mean=P.mean(),pts_p10=np.percentile(P,10),**{f"pts_{k}":P[:,j].mean() for j,k in enumerate(SCEN)}))
df=pd.DataFrame(out).set_index('tv'); pd.set_option('display.width',240); print(df.round(3).to_string())
