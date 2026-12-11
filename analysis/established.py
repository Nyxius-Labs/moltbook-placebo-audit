"""Split of the rolling-window gap by whether the account had already posted before the window start.
established = first post in the sample before t; debutants = first post at or after t (returners debut inside the window; non-returners debut later).
Per window: returners minus all and returners minus non-returners within established accounts; the same within debutants; share of returners who debut in the window; weighted sum check."""
import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime, timedelta
OUT='results/'
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
agg=ev.group_by('agent_id').agg(n=pl.len(),first=pl.col('created_at').min(),gaps=(pl.col('created_at').diff().dt.total_milliseconds()/1000.0).drop_nulls()).filter(pl.col('n')>=5).sort('agent_id')
rows=[]
for a,f,gs in zip(agg['agent_id'].to_list(),agg['first'].to_list(),agg['gaps'].to_list()):
    x=np.array([v for v in gs if v>=1],float)
    if len(x)>=4 and x.mean()>0: rows.append((a,f,x.std(ddof=1)/x.mean()))
full=pd.DataFrame(rows,columns=['agent_id','first','cov']); full['irr']=full['cov']>1
out=[]; t=datetime(2026,1,31,0)
while t<=datetime(2026,2,8,12):
    t1=t+timedelta(hours=6)
    if t in (datetime(2026,2,3,0),datetime(2026,2,3,6)): t+=timedelta(hours=6); continue
    act=set(ev.filter((pl.col('created_at')>=t)&(pl.col('created_at')<t1)).select('agent_id').unique().to_pandas()['agent_id'])
    y=full['agent_id'].isin(act).values; irr=full['irr'].values; est=(full['first']<t).values
    def gap_all(m): return float(irr[m&y].mean()-irr[m].mean()) if (m&y).sum()>5 else float('nan')
    def gap_nr(m): return float(irr[m&y].mean()-irr[m&~y].mean()) if (m&y).sum()>5 and (m&~y).sum()>5 else float('nan')
    r=dict(start=str(t),returners=int(y.sum()),share_returners_debut=float((y&~est).sum()/y.sum()),est_n=int(est.sum()),deb_n=int((~est).sum()),
           gap_all_est=gap_all(est),gap_nr_est=gap_nr(est),gap_all_deb=gap_all(~est),gap_nr_deb=gap_nr(~est),gap_all=gap_all(np.ones(len(full),bool)),
           irr_est=float(irr[est].mean()),irr_deb=float(irr[~est].mean()))
    out.append(r); print(str(t)[5:16],'est gap vs all',round(r['gap_all_est'],3),'vs nonret',round(r['gap_nr_est'],3),'| debut gap vs nonret',round(r['gap_nr_deb'],3),'share ret debut',round(r['share_returners_debut'],3),flush=True)
    t+=timedelta(hours=6)
json.dump(out,open(OUT+'established.json','w'),indent=1)
a=lambda k:np.array([x[k] for x in out],float)
for k in ('gap_all','gap_all_est','gap_nr_est','gap_all_deb','gap_nr_deb','share_returners_debut','irr_est','irr_deb'): print(k,'median',round(100*np.nanmedian(a(k)),1),'P10/P90',[round(100*v,1) for v in np.nanpercentile(a(k),[10,90])])
