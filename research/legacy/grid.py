import sys, itertools; sys.path.insert(0,'/home/claude')
import numpy as np, pandas as pd, strategy as s
O,C=s.load_dev('/home/claude/fellows_data')
split=int(len(C)*5/7); warm=s.PARAMS['mom_lb']+s.PARAMS['mom_skip']+2
rows=[]
for rev_w,db,k in itertools.product([0.0,0.25],[0.5,1.0],[None,2]):
    p=dict(s.PARAMS, rev_w=rev_w, deadband=db, top_k=k)
    r=s.backtest(O,C,warm,split,p)
    m=s.metrics(r); h=len(r)//2
    m1=s.metrics(r.iloc[:h]); m2=s.metrics(r.iloc[h:])
    rows.append((rev_w,db,k,round(m['sharpe'],2),round(m['cagr'],3),round(m['max_dd'],3),m['active_days'],round(m1['sharpe'],2),round(m2['sharpe'],2)))
print(pd.DataFrame(rows,columns=['rev_w','deadband','top_k','sharpe','cagr','maxdd','active','sh_half1','sh_half2']).to_string(index=False))
