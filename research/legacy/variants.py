exec(open('mh2.py').read())
BASE=ens((63,126,252)); sma50=(C>C.rolling(50).mean()).astype(float)
# sanity: baseline here == submitted strategy.py
d0=backtest2(BASE); sim,_=base.simulate(O7,C7,300); print("baseline matches strategy.py: max |diff|",float(np.abs(d0.net.values-sim.net.values).max()))
V={ 'V0 baseline':dict(S=BASE),
    'V1 add 21d lookback':dict(S=ens((21,63,126,252))),
    'V2 fast exit (below 50d SMA)':dict(S=BASE*sma50),
    'V3a faster vol (20d size+cov)':dict(S=BASE,vol_size=vol20,cov_lb=20),
    'V3b vol=max(20d,60d)':dict(S=BASE,vol_size=np.maximum(vol20,vol60)),
    'V4 market filter (half gross if EW idx<100d SMA)':dict(S=BASE,gscale=pd.DataFrame(np.repeat((0.5+0.5*mkt_up.values)[:,None],6,axis=1),index=C.index)),
    'V5 own-drawdown throttle (10%->.5, 20%->.25)':dict(S=BASE,throttle=True),
    'C1 V2+V3a':dict(S=BASE*sma50,vol_size=vol20,cov_lb=20),
    'C2 V2+V4':dict(S=BASE*sma50,gscale=pd.DataFrame(np.repeat((0.5+0.5*mkt_up.values)[:,None],6,axis=1),index=C.index)) }
R=[row(k,backtest2(**v)) for k,v in V.items()]
df=pd.DataFrame(R).set_index('name')
pd.set_option('display.width',200); print(df.round(3).to_string())
b=df.loc['V0 baseline']; print("\nAdoption test vs baseline (Sharpe up in BOTH periods, drawdown no worse in both, CAGR give-up <= 2pts in both):")
for k,r in df.iterrows():
    if k=='V0 baseline': continue
    ok=(r.tr_sh>b.tr_sh)&(r.va_sh>b.va_sh)&(r.tr_dd>=b.tr_dd-1e-9)&(r.va_dd>=b.va_dd-1e-9)&(r.tr_cagr>=b.tr_cagr-0.02)&(r.va_cagr>=b.va_cagr-0.02)
    print(f"  {k:50s} {'PASS' if ok else 'fail'}")
