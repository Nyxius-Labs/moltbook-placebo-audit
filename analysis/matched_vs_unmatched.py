"""Volume check for the original gap at the 44-hour windows: returners-minus-non-returners gap unmatched vs matched on post-count deciles, and a volume-preserving label shuffle (null gap against all)."""
import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime, timedelta
OUT='results/'
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
rng=np.random.default_rng(61)
def run(w0,w1,hrs=6):
    e=ev.filter(~((pl.col('created_at')>=w0)&(pl.col('created_at')<w1)))
    agg=e.group_by('agent_id').agg(n=pl.len(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=5).sort('agent_id')
    rows=[]
    for a,n,gs in zip(agg['agent_id'].to_list(),agg['n'].to_list(),agg['gaps'].to_list()):
        x=np.array([v for v in gs if v>=1],float)
        if len(x)>=4 and x.mean()>0: rows.append((a,n,x.std(ddof=1)/x.mean()))
    d=pd.DataFrame(rows,columns=['agent_id','n','cov'])
    act=set(ev.filter((pl.col('created_at')>=w1)&(pl.col('created_at')<w1+timedelta(hours=hrs))).select('agent_id').unique().to_pandas()['agent_id'])
    y=d['agent_id'].isin(act).values; irr=(d['cov']>1).values; dec=pd.qcut(d['n'].rank(method='first'),10,labels=False).values
    un=float(irr[y].mean()-irr[~y].mean()); vs_all=float(irr[y].mean()-irr.mean())
    num=den=0.0
    for q in range(10):
        m=dec==q; a=y&m; b=(~y)&m
        if a.sum() and b.sum(): num+=a.sum()*(irr[a].mean()-irr[b].mean()); den+=a.sum()
    matched=num/den
    # volume-preserving shuffle: permute return labels within deciles, gap vs all
    sh=[]
    for _ in range(200):
        yy=y.copy()
        for q in range(10):
            idx=np.where(dec==q)[0]; yy[idx]=rng.permutation(y[idx])
        sh.append(irr[yy].mean()-irr.mean())
    return dict(returners=int(y.sum()),gap_vs_all=vs_all,gap_unmatched=un,gap_matched=float(matched),shuffle_gap_vs_all_mean=float(np.mean(sh)),shuffle_gap_vs_all_sd=float(np.std(sh)))
pub0=datetime(2026,2,1,17,35); out={}
for name,k in (('published',0),('placebo_-1',-1),('placebo_+1',1),('placebo_+2',2),('placebo_+3',3)):
    w0=pub0+timedelta(hours=44*k); w1=(datetime(2026,2,3,13,25) if k==0 else w0+timedelta(hours=43,minutes=50))
    out[name]=run(w0,w1); print(name,{a:round(b,3) for a,b in out[name].items()},flush=True)
json.dump(out,open(OUT+'matched_vs_unmatched.json','w'),indent=1)
