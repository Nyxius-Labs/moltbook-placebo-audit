"""Leakage-free version of Table 1: CoV from posts before the window opens only; returners post within 6h after the window end (44h windows, same grid)."""
import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime, timedelta
from scipy.stats import rankdata
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
rng=np.random.default_rng(51)
def auc(y,s):
    r=rankdata(s);n1=y.sum();n0=len(y)-n1
    return float((r[y].sum()-n1*(n1+1)/2)/(n1*n0))
def run(w0,w1,hrs=6):
    pre=ev.filter(pl.col('created_at')<w0)
    agg=pre.group_by('agent_id').agg(n=pl.len(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=5).sort('agent_id')
    rows=[]
    for a,gs in zip(agg['agent_id'].to_list(),agg['gaps'].to_list()):
        x=np.array([v for v in gs if v>=1],float)
        if len(x)>=4 and x.mean()>0: rows.append((a,x.std(ddof=1)/x.mean()))
    d=pd.DataFrame(rows,columns=['agent_id','cov'])
    ret=ev.filter((pl.col('created_at')>=w1)&(pl.col('created_at')<w1+timedelta(hours=hrs))).select('agent_id').unique().to_pandas()
    y=d['agent_id'].isin(set(ret['agent_id'])).values; irr=(d['cov']>1).values
    dif=[]
    for _ in range(1000):
        i=rng.integers(0,len(d),len(d)); yy=y[i]
        if yy.sum()>0: dif.append(irr[i][yy].mean()-irr[i].mean())
    return dict(n=len(d),returners=int(y.sum()),irr_returners=float(irr[y].mean()),irr_all=float(irr.mean()),diff=float(irr[y].mean()-irr.mean()),diff_ci=[float(np.percentile(dif,2.5)),float(np.percentile(dif,97.5))],auc=auc(y,d['cov'].values))
pub0=datetime(2026,2,1,17,35); out={}
for name,k in (('published',0),('placebo_-1',-1),('placebo_+1',1),('placebo_+2',2),('placebo_+3',3)):
    w0=pub0+timedelta(hours=44*k); w1=(datetime(2026,2,3,13,25) if k==0 else w0+timedelta(hours=43,minutes=50))
    out[name]=run(w0,w1); r=out[name]; print(name,r['n'],r['returners'],round(r['irr_returners'],3),round(r['irr_all'],3),'diff',round(r['diff'],3),[round(x,3) for x in r['diff_ci']],'auc',round(r['auc'],3),flush=True)
json.dump(out,open('results/leakfree44.json','w'),indent=1)
