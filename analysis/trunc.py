"""Dose-response: original statistic when CoV uses posts only up to H hours after the window end (H = 6, 12, 24, 60, 120 h, full sample to 10 Feb).
(a) rolling six-hour windows, no deletion, start every 12 h from 1 Feb to 6 Feb; (b) the five 44-hour windows with posts inside deleted (emulates absent posts), same horizons."""
import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime, timedelta
OUT='results/'
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
END=datetime(2026,2,10,23,59,59)
def covtable(e,minn=5):
    agg=e.group_by('agent_id').agg(n=pl.len(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=minn).sort('agent_id')
    rows=[]
    for a,gs in zip(agg['agent_id'].to_list(),agg['gaps'].to_list()):
        x=np.array([v for v in gs if v>=1],float)
        if len(x)>=minn-1 and x.mean()>0: rows.append((a,x.std(ddof=1)/x.mean()))
    return pd.DataFrame(rows,columns=['agent_id','cov'])
HOR=[6,12,24,60,120,None]
def stat(w0,w1,delete,H,hrs=6,hist_n=5):
    cut=END if H is None else min(END,w1+timedelta(hours=H))
    e=ev.filter(pl.col('created_at')<cut)
    if delete: e=e.filter(~((pl.col('created_at')>=w0)&(pl.col('created_at')<w1)))
    full=covtable(e); full['irr']=full['cov']>1
    pre=covtable(ev.filter(pl.col('created_at')<w0)).rename(columns={'cov':'cov_pre'})
    d=full.merge(pre,on='agent_id',how='left'); Hm=d['cov_pre'].notna().values
    act=set(ev.filter((pl.col('created_at')>=w1)&(pl.col('created_at')<w1+timedelta(hours=hrs))).select('agent_id').unique().to_pandas()['agent_id'])
    y=d['agent_id'].isin(act).values; irr=d['irr'].values
    g=lambda m:float(irr[m&y].mean()-irr[m].mean()) if (m&y).sum()>5 else float('nan')
    return dict(n=len(d),returners=int(y.sum()),gap_all=g(np.ones(len(d),bool)),gap_hist=g(Hm),gap_little=g(~Hm),irr_ret=float(irr[y].mean()) if y.sum() else None,irr_all=float(irr.mean()))
res={'rolling':[], 'five':{}}
t=datetime(2026,2,1,0)
while t<=datetime(2026,2,6,0):
    w1=t+timedelta(hours=6)
    if t==datetime(2026,2,3,0): t+=timedelta(hours=12); continue
    r={'start':str(t)}
    for H in HOR: r[f'H{H}']=stat(t,w1,False,H)
    res['rolling'].append(r); print('roll',str(t)[5:16],{h:round(r[f'H{h}']['gap_all'],3) for h in HOR},flush=True); t+=timedelta(hours=12)
pub0=datetime(2026,2,1,17,35)
for name,k in (('published',0),('placebo_-1',-1),('placebo_+1',1),('placebo_+2',2),('placebo_+3',3)):
    w0=pub0+timedelta(hours=44*k); w1=(datetime(2026,2,3,13,25) if k==0 else w0+timedelta(hours=43,minutes=50))
    res['five'][name]={f'H{H}':stat(w0,w1,True,H) for H in HOR}
    print(name,{h:(round(res['five'][name][f'H{h}']['gap_all'],3),round(res['five'][name][f'H{h}']['irr_ret'] or 0,3),round(res['five'][name][f'H{h}']['irr_all'],3)) for h in HOR},flush=True)
json.dump(res,open(OUT+'trunc.json','w'),indent=1)
