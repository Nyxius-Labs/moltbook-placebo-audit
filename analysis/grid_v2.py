"""Robustness grid on the primary specification (posts only, ddof=1, gaps>=1s), non-overlapping placebos (12h spacing)."""
import sys, json, itertools
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime, timedelta
from scipy.stats import rankdata
p,c=R.prepare('data/data','2026-01-28','2026-02-10',None)
EV={True:pl.concat([p.select(['agent_id','created_at']).drop_nulls()]).sort(['agent_id','created_at']).with_columns(pl.col('created_at').dt.replace_time_zone(None)),
    False:pl.concat([p.select(['agent_id','created_at']),c.select(['agent_id','created_at'])]).drop_nulls().sort(['agent_id','created_at']).with_columns(pl.col('created_at').dt.replace_time_zone(None))}
def auc(y,s):
    r=rankdata(s);n1=y.sum();n0=len(y)-n1
    return float((r[y].sum()-n1*(n1+1)/2)/(n1*n0))
def run(ev,g0,g1,hrs,minn):
    pre=ev.filter(pl.col('created_at')<g0)
    agg=pre.group_by('agent_id').agg(n=pl.len(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=minn)
    rows=[]
    for a,n,gs in zip(agg['agent_id'].to_list(),agg['n'].to_list(),agg['gaps'].to_list()):
        x=np.array([v for v in gs if v>=1],float)
        if len(x)>=4 and x.mean()>0: rows.append((a,n,x.std(ddof=1)/x.mean()))
    d=pd.DataFrame(rows,columns=['agent_id','n','cov'])
    post=ev.filter(pl.col('created_at')>=g1).group_by('agent_id').agg(first=pl.col('created_at').min()).to_pandas()
    d=d.merge(post,on='agent_id',how='left'); y=(((d['first']-g1).dt.total_seconds()/3600)<=hrs).fillna(False).values
    irr=(d['cov']>1).values
    return dict(n=len(d),ret=float(y.mean()),auc_cov=auc(y,d['cov'].values),auc_n=auc(y,d['n'].values),irr_ret=float(irr[y].mean()) if y.sum() else None,irr_all=float(irr.mean()))
out={}
starts=[];t=datetime(2026,2,1,6)
while t<datetime(2026,2,8,0):
    if not (datetime(2026,2,2,21)<=t<=datetime(2026,2,3,9)): starts.append(t)
    t+=timedelta(hours=12)
for po in (True,False):
    ev=EV[po]
    for hrs,minn in itertools.product((1,6,24),(5,10,20)):
        r={'real':run(ev,datetime(2026,2,3,3),datetime(2026,2,3,6),hrs,minn),'pub':run(ev,datetime(2026,2,1,17,35),datetime(2026,2,3,13,25),hrs,minn)}
        pls=[run(ev,s,s+timedelta(hours=3),hrs,minn) for s in starts]
        a=np.array([x['auc_cov'] for x in pls]);an=np.array([x['auc_n'] for x in pls])
        key=f"{'posts' if po else 'posts+comments'}|ret{hrs}h|min{minn}"
        out[key]=dict(real=r['real'],pub=r['pub'],placebo_auc_mean=float(a.mean()),placebo_auc_sd=float(a.std(ddof=1)),placebo_auc_min=float(a.min()),placebo_auc_max=float(a.max()),placebo_auc_n_mean=float(an.mean()),n_placebos=len(pls),
                      placebo_irr_ret_mean=float(np.mean([x['irr_ret'] for x in pls if x['irr_ret'] is not None])),placebo_irr_all_mean=float(np.mean([x['irr_all'] for x in pls])))
        print(key,round(r['real']['auc_cov'],3),round(r['pub']['auc_cov'],3),round(a.mean(),3),[round(a.min(),3),round(a.max(),3)],round(r['real']['auc_n'],3),flush=True)
json.dump(out,open('results/grid_v2.json','w'),indent=1)
