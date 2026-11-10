exec(open('mh2.py').read())
Ls=(63,126,252); raw_ts=sum(tsm(L) for L in Ls)/len(Ls)            # signed trend score in [-1,1]
LONG=raw_ts.clip(lower=0)
LS=raw_ts
GATED=raw_ts.where(raw_ts>0, raw_ts.mul(1-mkt_up,axis=0))          # shorts only when EW index < its 100d SMA
kw=dict(vol_size=vol20,cov_lb=20)
V={'V3a long-only (new baseline)':LONG,'R1 long/short trend':LS,'R2 shorts gated by market regime':GATED}
df=pd.DataFrame([row(k,backtest2(S,**kw)) for k,S in V.items()]).set_index('name')
pd.set_option('display.width',200); print(df.round(3).to_string())
b=df.iloc[0]
for k,r in df.iloc[1:].iterrows():
    ok=(r.tr_sh>b.tr_sh)&(r.va_sh>b.va_sh)&(r.tr_dd>=b.tr_dd-1e-9)&(r.va_dd>=b.va_dd-1e-9)&(r.tr_cagr>=b.tr_cagr-0.02)&(r.va_cagr>=b.va_cagr-0.02)
    print(f"  {k:40s} {'PASS' if ok else 'fail'}")
