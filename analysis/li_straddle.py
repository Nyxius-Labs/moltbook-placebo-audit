"""Mechanism test: split classified accounts by whether their posts straddle the (deleted) window (>=1 post before w0 and >=1 after w1)."""
import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime, timedelta
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
rng=np.random.default_rng(41)
def run(w0,w1,hrs=6,delete=True):
    e=ev.filter(~((pl.col('created_at')>=w0)&(pl.col('created_at')<w1))) if delete else ev
    agg=e.group_by('agent_id').agg(n=pl.len(),first=pl.col('created_at').min(),last=pl.col('created_at').max(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=5)
    rows=[]
    for a,f,l,gs in zip(agg['agent_id'].to_list(),agg['first'].to_list(),agg['last'].to_list(),agg['gaps'].to_list()):
        x=np.array([v for v in gs if v>=1],float)
        if len(x)>=4 and x.mean()>0: rows.append((a,x.std(ddof=1)/x.mean(),f<w0 and l>=w1))
    d=pd.DataFrame(rows,columns=['agent_id','cov','straddle'])
    ret=ev.filter((pl.col('created_at')>=w1)&(pl.col('created_at')<w1+timedelta(hours=hrs))).select('agent_id').unique().to_pandas()
    y=d['agent_id'].isin(set(ret['agent_id'])).values; irr=(d['cov']>1).values; st=d['straddle'].values
    def gap(m):
        a=y&m;b=(~y)&m
        return dict(n=int(m.sum()),returners=int(a.sum()),irr_ret=float(irr[a].mean()) if a.sum() else None,irr_nonret=float(irr[b].mean()) if b.sum() else None,gap=float(irr[a].mean()-irr[b].mean()) if a.sum() and b.sum() else None)
    return dict(all=gap(np.ones(len(d),bool)),straddlers=gap(st),non_straddlers=gap(~st),share_straddle_returners=float(st[y].mean()),share_straddle_nonreturners=float(st[~y].mean()),irr_share_straddlers=float(irr[st].mean()),irr_share_nonstraddlers=float(irr[~st].mean()))
pub0=datetime(2026,2,1,17,35); out={}
for name,k in (('published',0),('placebo_-1',-1),('placebo_+1',1),('placebo_+2',2),('placebo_+3',3)):
    w0=pub0+timedelta(hours=44*k); w1=(datetime(2026,2,3,13,25) if k==0 else w0+timedelta(hours=43,minutes=50))
    out[name]=run(w0,w1); r=out[name]
    print(name,'all gap',round(r['all']['gap'],3),'| straddlers gap',None if r['straddlers']['gap'] is None else round(r['straddlers']['gap'],3),r['straddlers']['returners'],'| non-straddlers gap',None if r['non_straddlers']['gap'] is None else round(r['non_straddlers']['gap'],3),'| straddle share returners/non',round(r['share_straddle_returners'],2),round(r['share_straddle_nonreturners'],2),'| irr share strad/non',round(r['irr_share_straddlers'],2),round(r['irr_share_nonstraddlers'],2),flush=True)
json.dump(out,open('results/li_straddle.json','w'),indent=1)
