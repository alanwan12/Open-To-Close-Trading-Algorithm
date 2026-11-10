exec(open('mh2.py').read())
S=ens((63,126,252)); kw=dict(vol_size=vol20,cov_lb=20)
# Proxy scoring: points = 50*Sharpe/Sharpe_best + 30*CAGR/CAGR_best + 20*DD_best/|DD|, each capped at full weight, floored at 0.
# Peer "best" values are ASSUMED scenarios (the real field is unknown): (Sharpe*, CAGR*, MaxDD*)
SCEN={'modest field':(0.8,0.10,0.05),'solid field':(1.2,0.20,0.10),'strong field':(1.6,0.35,0.15),'very strong':(2.0,0.50,0.20)}
def pts(m,sc):
    S_,R_,D_=sc; s,c,dd=m
    return 50*min(1,max(0,s)/S_)+30*min(1,max(0,c)/R_)+20*min(1,D_/max(abs(dd),1e-9))
rows=[]; res={}
for tv in (0.10,0.15,0.20,0.25,0.30,0.40):
    d=backtest2(S,tv=tv,**kw); tr,va=d[d.index<C.index[split]],d[d.index>=C.index[split]]
    res[tv]={'train':met(tr.net),'val':met(va.net)}
    sc=[pts(res[tv][w],s) for w in ('train','val') for s in SCEN.values()]
    rows.append(dict(tv=tv,gross=d.gross.mean(),tr_sh=res[tv]['train'][0],tr_cagr=res[tv]['train'][1],tr_dd=res[tv]['train'][2],
                     va_sh=res[tv]['val'][0],va_cagr=res[tv]['val'][1],va_dd=res[tv]['val'][2],score_mean=np.mean(sc),score_min=np.min(sc)))
df=pd.DataFrame(rows).set_index('tv'); pd.set_option('display.width',220); print(df.round(3).to_string())
print("\nproxy points by scenario (train / validation windows):")
for tv in res:
    print(f"tv={tv:.2f}: "+"  ".join(f"{k}: {pts(res[tv]['train'],s):4.1f}/{pts(res[tv]['val'],s):4.1f}" for k,s in SCEN.items()))
