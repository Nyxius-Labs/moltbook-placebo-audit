"""Leakage-free placebo test, posts-only and posts+comments, non-overlapping gaps (12h spacing), with recency and account-age covariates in the logit."""
import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
import statsmodels.api as sm
from datetime import datetime, timedelta
from scipy.stats import rankdata
p,c=R.prepare('data/data','2026-01-28','2026-02-10',None)
def mk(posts_only):
    parts=[p.select(['agent_id','created_at']).drop_nulls()]
    if not posts_only: parts.append(c.select(['agent_id','created_at']))
    return pl.concat(parts).sort(['agent_id','created_at']).with_columns(pl.col('created_at').dt.replace_time_zone(None))
EV={True:mk(True),False:mk(False)}
rng=np.random.default_rng(4)
def auc(y,s):
    y=np.asarray(y,bool);r=rankdata(s);n1=y.sum();n0=len(y)-n1
    return float((r[y].sum()-n1*(n1+1)/2)/(n1*n0))
def boot(y,s,B=1000):
    y=np.asarray(y,bool);s=np.asarray(s);n=len(y);v=[]
    for _ in range(B):
        i=rng.integers(0,n,n)
        if 0<y[i].sum()<n: v.append(auc(y[i],s[i]))
    return [float(np.percentile(v,2.5)),float(np.percentile(v,97.5))]
def run(ev,g0,g1,hrs=6,minn=5):
    pre=ev.filter(pl.col('created_at')<g0)
    agg=pre.group_by('agent_id').agg(n=pl.len(),first=pl.col('created_at').min(),last=pl.col('created_at').max(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=minn).sort('agent_id')
    rows=[]
    for a,n,f,l,gs in zip(agg['agent_id'].to_list(),agg['n'].to_list(),agg['first'].to_list(),agg['last'].to_list(),agg['gaps'].to_list()):
        x=np.array([v for v in gs if v>=1],float)
        if len(x)>=4 and x.mean()>0: rows.append((a,n,x.std(ddof=1)/x.mean(),(g0-l).total_seconds()/3600,(g0-f).total_seconds()/3600))
    d=pd.DataFrame(rows,columns=['agent_id','n','cov','recency_h','age_h'])
    post=ev.filter(pl.col('created_at')>=g1).group_by('agent_id').agg(first=pl.col('created_at').min()).to_pandas()
    d=d.merge(post,on='agent_id',how='left'); y=(((d['first']-g1).dt.total_seconds()/3600)<=hrs).fillna(False).values
    X=np.column_stack([np.log(d['n']),np.log1p(d['recency_h']),np.log1p(d['age_h']),(d['cov']-d['cov'].mean())/d['cov'].std()])
    m=sm.Logit(y.astype(float),sm.add_constant(X)).fit(disp=0)
    return dict(n=len(d),ret=float(y.mean()),auc_cov=auc(y,d['cov']),ci=boot(y,d['cov']),auc_n=auc(y,d['n']),auc_recency=auc(y,-d['recency_h']),b_cov=float(m.params[4]),se_cov=float(m.bse[4]))
out={}
for po in (True,False):
    ev=EV[po]; tag='posts_only' if po else 'posts_comments'
    res={'published':run(ev,datetime(2026,2,1,17,35),datetime(2026,2,3,13,25)),'real_gap':run(ev,datetime(2026,2,3,3),datetime(2026,2,3,6))}
    pls=[]
    for h0 in (6,3):
        t=datetime(2026,2,1,h0)
        while t<datetime(2026,2,8,0):
            g0,g1=t,t+timedelta(hours=3)
            if not (datetime(2026,2,2,21)<=t<=datetime(2026,2,3,9)): pls.append(dict(start=str(t),family=('06/18' if h0==6 else '03/15'),**run(ev,g0,g1)))
            t+=timedelta(hours=12)
    res['placebos_nonoverlap']=pls
    def nearest(target,k=2):
        return sorted(pls,key=lambda x:abs((datetime.fromisoformat(x['start'])-target).total_seconds()))[:k]
    def nb(target):
        before=[x for x in pls if datetime.fromisoformat(x['start'])<=target]; after=[x for x in pls if datetime.fromisoformat(x['start'])>target]
        b=min(before,key=lambda x:(target-datetime.fromisoformat(x['start'])).total_seconds()); a=min(after,key=lambda x:(datetime.fromisoformat(x['start'])-target).total_seconds()); return [b,a]
    nr=nb(datetime(2026,2,3,3)); npb=nb(datetime(2026,2,1,17,35))
    fam={f:[x for x in pls if x['family']==f] for f in ('06/18','03/15')}
    res['summary']=dict(n=len(pls),nearest_to_real=[dict(start=x['start'],auc=x['auc_cov']) for x in nr],nearest_to_published=[dict(start=x['start'],auc=x['auc_cov']) for x in npb],
        by_family={f:dict(n=len(v),auc_mean=float(np.mean([x['auc_cov'] for x in v])),auc_min=float(min(x['auc_cov'] for x in v)),auc_max=float(max(x['auc_cov'] for x in v)),b_cov_min=float(min(x['b_cov'] for x in v)),b_cov_max=float(max(x['b_cov'] for x in v))) for f,v in fam.items()},
        auc_min=float(min(x['auc_cov'] for x in pls)),auc_max=float(max(x['auc_cov'] for x in pls)),b_cov_min=float(min(x['b_cov'] for x in pls)),b_cov_max=float(max(x['b_cov'] for x in pls)),
        trend_corr_with_time=float(np.corrcoef([ (datetime.fromisoformat(x['start'])-datetime(2026,2,1)).total_seconds() for x in pls],[x['auc_cov'] for x in pls])[0,1]))
    out[tag]=res
    print(tag,json.dumps(res['summary'])[:900],'real',round(res['real_gap']['auc_cov'],3),res['real_gap']['ci'],'pub',round(res['published']['auc_cov'],3),res['published']['ci'],'b real/pub',round(res['real_gap']['b_cov'],3),round(res['published']['b_cov'],3),flush=True)
json.dump(out,open('results/placebo_v3b.json','w'),indent=1)
