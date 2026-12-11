import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime, timedelta
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
def stat(w0,w1,delete,hrs=6):
    e=ev.filter(~((pl.col('created_at')>=w0)&(pl.col('created_at')<w1))) if delete else ev
    agg=e.group_by('agent_id').agg(n=pl.len(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=5)
    rows=[]
    for a,gs in zip(agg['agent_id'].to_list(),agg['gaps'].to_list()):
        x=np.array([v for v in gs if v>=1],float)
        if len(x)>=4 and x.mean()>0: rows.append((a,x.std(ddof=1)/x.mean()))
    d=pd.DataFrame(rows,columns=['agent_id','cov'])
    ret=ev.filter((pl.col('created_at')>=w1)&(pl.col('created_at')<w1+timedelta(hours=hrs))).select('agent_id').unique().to_pandas()
    y=d['agent_id'].isin(set(ret['agent_id'])).values; irr=(d['cov']>1).values
    return dict(n=len(d),returners=int(y.sum()),irr_returners=float(irr[y].mean()),irr_all=float(irr.mean()),gap=float(irr[y].mean()-irr.mean()))
w0,w1=datetime(2026,1,31,17,35),datetime(2026,2,3,13,25)
out={'li_text_window_deleted':stat(w0,w1,True),'li_text_window_kept':stat(w0,w1,False)}
json.dump(out,open('results/li_textwindow.json','w'),indent=1); print(out)
