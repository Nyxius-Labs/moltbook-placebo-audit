"""Sensitivity of the rolling-window gap and the age-matched gap to the sample end (10, 8, 7 Feb), the one-second filter (keep all positive gaps) and the minimum posts (10).
Windows start every six hours from 31 Jan 00:00 to 8 Feb 12:00 (35 windows less the two near the dip = 33), skipped when fewer than 20 returners."""
import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime, timedelta
OUT='results/'
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
EV=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
def covtable(e,minn,mingap):
    agg=e.group_by('agent_id').agg(n=pl.len(),gaps=(pl.col('created_at').diff().dt.total_milliseconds()/1000.0).drop_nulls()).filter(pl.col('n')>=minn).sort('agent_id')
    rows=[]
    for a,n,gs in zip(agg['agent_id'].to_list(),agg['n'].to_list(),agg['gaps'].to_list()):
        x=np.array([v for v in gs if v>=mingap],float)
        if len(x)>=minn-1 and x.mean()>0: rows.append((a,n,x.std(ddof=1)/x.mean()))
    return pd.DataFrame(rows,columns=['agent_id','n','cov'])
def mgap(y,irr,cells):
    num=den=0.0
    for c in np.unique(cells):
        m=cells==c; a=y&m; b=(~y)&m
        if a.sum()>0 and b.sum()>0: num+=a.sum()*(irr[a].mean()-irr[b].mean()); den+=a.sum()
    return float(num/den) if den else float('nan')
variants={'base_end10':dict(end=datetime(2026,2,10,23,59,59),minn=5,mingap=1.0),'end8':dict(end=datetime(2026,2,8,23,59,59),minn=5,mingap=1.0),'end7':dict(end=datetime(2026,2,7,23,59,59),minn=5,mingap=1.0),
          'keep_subsecond':dict(end=datetime(2026,2,10,23,59,59),minn=5,mingap=0.0005),'min10':dict(end=datetime(2026,2,10,23,59,59),minn=10,mingap=1.0),'subsecond_min10':dict(end=datetime(2026,2,10,23,59,59),minn=10,mingap=0.0005)}
res={}
for name,v in variants.items():
    ev=EV.filter(pl.col('created_at')<=v['end']); full=covtable(ev,v['minn'],v['mingap']); full['irr']=full['cov']>1
    first=ev.group_by('agent_id').agg(first=pl.col('created_at').min()).sort('agent_id').to_pandas(); full=full.merge(first,on='agent_id',how='left')
    rows=[]; t=datetime(2026,1,31,0)
    while t<=datetime(2026,2,8,12):
        t1=t+timedelta(hours=6)
        if t in (datetime(2026,2,3,0),datetime(2026,2,3,6)): t+=timedelta(hours=6); continue
        act=set(ev.filter((pl.col('created_at')>=t)&(pl.col('created_at')<t1)).select('agent_id').unique().to_pandas()['agent_id'])
        y=full['agent_id'].isin(act).values; irr=full['irr'].values
        age=((pd.Timestamp(t)-full['first']).dt.total_seconds()/3600).values; agebin=np.digitize(age,[0,12,24,48,96])
        if y.sum()<20: t+=timedelta(hours=6); continue
        rows.append(dict(start=str(t),n=len(full),gap_all=float(irr[y].mean()-irr.mean()),matched_age=mgap(y,irr,agebin),share_unborn=float((agebin==0).mean())))
        t+=timedelta(hours=6)
    res[name]=rows
    a=lambda k:np.array([r[k] for r in rows],float)
    print(name,len(rows),'N classified',int(np.median(a('n'))),'gap_all',round(100*np.median(a('gap_all')),1),'matched_age',round(100*np.nanmedian(a('matched_age')),1),'share unborn',round(np.median(a('share_unborn')),2),flush=True)
json.dump(res,open(OUT+'sens.json','w'),indent=1)
