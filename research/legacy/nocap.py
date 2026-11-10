exec(open('mh2.py').read())
S=ens((63,126,252)); kw=dict(vol_size=vol20,cov_lb=20)
df=pd.DataFrame([row("v6 with 20d hold cap",backtest2(S,**kw)),row("v6 no hold cap",backtest2(S,max_hold=10**6,**kw))]).set_index('name')
pd.set_option('display.width',200); print(df.round(3).to_string())
