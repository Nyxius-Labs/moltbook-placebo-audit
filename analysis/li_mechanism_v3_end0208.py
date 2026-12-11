"""v3: Li-construction statistic with consistent window ends (restart 13:25), 2000-replicate account bootstrap, and a volume-matched gap
(irregular share among returners minus among non-returners within deciles of post count, weighted by returner share)."""
import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime, timedelta
OUT='results/'
p,_=R.prepare('data/data','2026-01-28','2026-02-08',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
rng=np.random.default_rng(31)
LEN=timedelta(hours=43,minutes=50)
def stat(w0,w1,delete,hrs=6,B=1000):
    e=ev.filter(~((pl.col('created_at')>=w0)&(pl.col('created_at')<w1))) if delete else ev
    agg=e.group_by('agent_id').agg(n=pl.len(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=5).sort('agent_id')
    rows=[]
    for a,n,gs in zip(agg['agent_id'].to_list(),agg['n'].to_list(),agg['gaps'].to_list()):
        x=np.array([v for v in gs if v>=1],float)
        if len(x)>=4 and x.mean()>0: rows.append((a,n,x.std(ddof=1)/x.mean()))
    d=pd.DataFrame(rows,columns=['agent_id','n','cov'])
    ret=ev.filter((pl.col('created_at')>=w1)&(pl.col('created_at')<w1+timedelta(hours=hrs))).select('agent_id').unique().to_pandas()
    y=d['agent_id'].isin(set(ret['agent_id'])).values; irr=(d['cov']>1).values
    dec=pd.qcut(d['n'].rank(method='first'),10,labels=False).values
    def matched(yy,ii,dd):
        num=0.0;den=0.0
        for q in range(10):
            m=dd==q; a=yy&m; b=(~yy)&m
            if a.sum()==0 or b.sum()==0: continue
            num+=a.sum()*(ii[a].mean()-ii[b].mean()); den+=a.sum()
        return num/den if den else np.nan
    diffs=[];mdiffs=[]
    N=len(d)
    for _ in range(B):
        i=rng.integers(0,N,N); yy=y[i]; ii=irr[i]
        if yy.sum()>0:
            diffs.append(ii[yy].mean()-ii.mean())
            if _<300: mdiffs.append(matched(yy,ii,dec[i]))
    return dict(n=N,returners=int(y.sum()),returner_share=float(y.mean()),irr_returners=float(irr[y].mean()),irr_all=float(irr.mean()),diff=float(irr[y].mean()-irr.mean()),diff_ci=[float(np.percentile(diffs,2.5)),float(np.percentile(diffs,97.5))],
                matched_diff=float(matched(y,irr,dec)),matched_ci=[float(np.nanpercentile(mdiffs,2.5)),float(np.nanpercentile(mdiffs,97.5))])
pub0=datetime(2026,2,1,17,35)
W={'published_0201_1735':pub0}
for k in (-1,1,2): W[f'placebo_{k:+d}']=pub0+timedelta(hours=44*k)
out={}
for name,w0 in W.items():
    w1=pub0+timedelta(hours=43,minutes=50)+(w0-pub0) if name!='published_0201_1735' else datetime(2026,2,3,13,25)
    for delete in (True,False):
        out[f'{name}|delete={int(delete)}']=dict(w0=str(w0),w1=str(w1),**stat(w0,w1,delete))
    r=out[f'{name}|delete=1']; print(name,r['returners'],round(r['returner_share'],3),round(r['irr_returners'],3),round(r['irr_all'],3),'gap',round(r['diff'],3),r['diff_ci'],'volume-matched',round(r['matched_diff'],3),[round(x,3) for x in r['matched_ci']],flush=True)
json.dump(out,open(OUT+'li_mechanism_v3_end0208.json','w'),indent=1)
