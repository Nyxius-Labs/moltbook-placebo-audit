import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime
OUT='results/'
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
agg=ev.group_by('agent_id').agg(n=pl.len(),first=pl.col('created_at').min(),gaps=(pl.col('created_at').diff().dt.total_milliseconds()/1000.0).drop_nulls()).filter(pl.col('n')>=5).sort('agent_id')
rows=[]
for a,f,gs in zip(agg['agent_id'].to_list(),agg['first'].to_list(),agg['gaps'].to_list()):
    x=np.array([v for v in gs if v>=1],float)
    if len(x)>=4 and x.mean()>0: rows.append((f,x.std(ddof=1)/x.mean()))
d=pd.DataFrame(rows,columns=['first','cov']); d['irr']=d['cov']>1
late=d['first']>=datetime(2026,2,8)
out=dict(n=len(d),share_first_on_or_after_0208=float(late.mean()),irr_late=float(d['irr'][late].mean()),irr_early=float(d['irr'][~late].mean()),share_first_on_or_after_0209=float((d['first']>=datetime(2026,2,9)).mean()))
json.dump(out,open(OUT+'cohort.json','w'),indent=1); print(out)
