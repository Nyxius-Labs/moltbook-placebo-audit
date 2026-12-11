"""Direct test that observed span lowers CoV mechanically: accounts first seen before 31 Jan 12:00, CoV recomputed from posts within h hours of their first post, for the same accounts (those with enough posts at every horizon) and for all accounts qualifying at each horizon."""
import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
first=ev.group_by('agent_id').agg(f=pl.col('created_at').min()).sort('agent_id')
early=first.filter(pl.col('f')<datetime(2026,1,31,12)); ids=set(early['agent_id'].to_list())
e=ev.filter(pl.col('agent_id').is_in(list(ids))).join(early,on='agent_id').with_columns(((pl.col('created_at')-pl.col('f')).dt.total_seconds()/3600).alias('h'))
H=[6,12,24,48,96,168,None]
def cov(g):
    g=np.array([v for v in g if v>=1],float)
    return g.std(ddof=1)/g.mean() if len(g)>=4 and g.mean()>0 else None
res={}
tab={}
for h in H:
    d=e if h is None else e.filter(pl.col('h')<=h)
    a=d.group_by('agent_id').agg(n=pl.len(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=5).sort('agent_id')
    tab[h]={aid:cov(g) for aid,g in zip(a['agent_id'].to_list(),a['gaps'].to_list())}
    tab[h]={k:v for k,v in tab[h].items() if v is not None}
common=set.intersection(*[set(v) for v in tab.values()])
out={'n_early':len(ids),'n_common':len(common),'by_horizon':{}}
for h in H:
    allv=np.array(list(tab[h].values())); cv=np.array([tab[h][k] for k in sorted(common)])
    out['by_horizon'][str(h)]=dict(n_qualify=len(allv),irr_qualify=float((allv>1).mean()),irr_common=float((cv>1).mean()),median_cov_common=float(np.median(cv)))
json.dump(out,open('results/span_trunc.json','w'),indent=1)
print(json.dumps(out,indent=1))
