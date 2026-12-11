import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime, timedelta
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
agg=ev.group_by('agent_id').agg(n=pl.len(),first=pl.col('created_at').min(),last=pl.col('created_at').max(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=5).sort('agent_id')
rows=[]
for a,f,l,gs in zip(agg['agent_id'].to_list(),agg['first'].to_list(),agg['last'].to_list(),agg['gaps'].to_list()):
    x=np.array([v for v in gs if v>=1],float)
    if len(x)>=4 and x.mean()>0: rows.append((a,f,x.std(ddof=1)/x.mean(),(l-f).total_seconds()/3600))
d=pd.DataFrame(rows,columns=['agent_id','first','cov','span']);d['irr']=d['cov']>1
cut=datetime(2026,2,8); out=[]; t=datetime(2026,1,31)
while t<=datetime(2026,2,8,12):
    t1=t+timedelta(hours=6)
    if t in (datetime(2026,2,3,0),datetime(2026,2,3,6)): t+=timedelta(hours=6);continue
    act=set(ev.filter((pl.col('created_at')>=t)&(pl.col('created_at')<t1)).select('agent_id').unique().to_pandas()['agent_id'])
    y=d['agent_id'].isin(act).values; irr=d['irr'].values; early=(d['first']<cut).values; hist=(d['first']<t).values; u=(~hist)&early
    c9=(d['first']<datetime(2026,2,9)).values; c10=(d['first']<datetime(2026,2,10)).values; sp=(d['span']>=24).values
    hh=(d['first']<t).values
    out.append(dict(gap_histret_all=float(irr[y&hh].mean()-irr.mean()),irr_ret=float(irr[y].mean()),irr_all=float(irr.mean()),gap_drop9=float(irr[y&c9].mean()-irr[c9].mean()),gap_drop10=float(irr[y&c10].mean()-irr[c10].mean()),gap_span24=float(irr[y&sp].mean()-irr[sp].mean()),start=str(t),gap_all=float(irr[y].mean()-irr.mean()),gap_drop=float(irr[y&early].mean()-irr[early].mean()),irr_unposted_early=float(irr[u].mean()) if u.sum() else None,ret_posted=float(y[hist].mean()),ret_unposted=float(y[~hist].mean())))
    t+=timedelta(hours=6)
json.dump(dict(n=len(d),irr_by_first_day={str(k):float(v) for k,v in d.groupby(d['first'].dt.date)['irr'].mean().items()},windows=out),open('results/dropcohort.json','w'),indent=1)
print(len(out),np.median([o['gap_all'] for o in out]),np.median([o['gap_drop'] for o in out]))
