"""Real-data positive control: on the real pre-pause accounts (>=5 posts, >=4 usable gaps) and their real six-hour returns, thin the returns of regular accounts (CoV <= 1) with probability p, which makes returners more irregular, and record the AUC of pre-pause CoV. Also the cohort-by-span cross-tab of irregular shares."""
import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime, timedelta
from scipy.stats import rankdata
OUT='results/'
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
def covtab(e):
    agg=e.group_by('agent_id').agg(n=pl.len(),first=pl.col('created_at').min(),last=pl.col('created_at').max(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=5).sort('agent_id')
    rows=[]
    for a,f,l,gs in zip(agg['agent_id'].to_list(),agg['first'].to_list(),agg['last'].to_list(),agg['gaps'].to_list()):
        x=np.array([v for v in gs if v>=1],float)
        if len(x)>=4 and x.mean()>0: rows.append((a,f,(l-f).total_seconds()/3600,x.std(ddof=1)/x.mean()))
    return pd.DataFrame(rows,columns=['agent_id','first','span','cov'])
def auc(y,s):
    r=rankdata(s); n1=y.sum(); n0=len(y)-n1; return (r[y].sum()-n1*(n1+1)/2)/(n1*n0)
rng=np.random.default_rng(13); res={}
PLMAX=json.load(open(OUT+'placebo_v3b.json'))['posts_only']['placebos_nonoverlap']; PLMAX=max(x['auc_cov'] for x in PLMAX)
for name,g0,g1 in (('published',datetime(2026,2,1,17,35),datetime(2026,2,3,13,25)),('real_gap',datetime(2026,2,3,3),datetime(2026,2,3,6))):
    pre=covtab(ev.filter(pl.col('created_at')<g0)); act=set(ev.filter((pl.col('created_at')>=g1)&(pl.col('created_at')<g1+timedelta(hours=6))).select('agent_id').unique().to_pandas()['agent_id'])
    y0=pre['agent_id'].isin(act).values; cov=pre['cov'].values; reg=cov<=1
    out=dict(n=len(pre),returners=int(y0.sum()),auc_base=float(auc(y0,cov)),placebo_max=PLMAX,by_p={})
    for pr in (0.0,0.2,0.4,0.6,0.8):
        a=[];sh=[]
        for _ in range(200):
            y=y0.copy(); drop=y&reg&(rng.random(len(y))<pr); y[drop]=False
            a.append(auc(y,cov)); sh.append(float((cov[y]>1).mean()))
        out['by_p'][str(pr)]=dict(auc_mean=float(np.mean(a)),auc_min=float(np.min(a)),irr_share_returners=float(np.mean(sh)),frac_above_placebo_max=float(np.mean(np.array(a)>PLMAX)))
    res[name]=out
# cohort by span cross-tab, original construction population (28 Jan to 10 Feb)
d=covtab(ev); d['irr']=d['cov']>1; d['late']=d['first']>=datetime(2026,2,8)
bins=[0,24,48,96,1e9]; d['sb']=pd.cut(d['span'],bins,right=False,labels=['<24','24-48','48-96','96+'])
ct={}
for sb,g in d.groupby('sb',observed=True):
    ct[str(sb)]={c:dict(n=int(len(h)),irr=float(h['irr'].mean())) for c,h in (('early',g[~g['late']]),('late',g[g['late']])) if len(h)}
ct['all_ge24']={c:dict(n=int(len(h)),irr=float(h['irr'].mean())) for c,h in (('early',d[(d.span>=24)&~d.late]),('late',d[(d.span>=24)&d.late]))}
res['crosstab']=ct
# finer cells inside the under-24-hour band: span bins by post-count bins (post counts from the original construction population)
cnt=ev.group_by('agent_id').agg(npost=pl.len()).to_pandas()
d2=d.merge(cnt,on='agent_id',how='left'); d2['pb']=pd.cut(d2['npost'],[0,9,10**9],labels=['5-9','10+'],right=True)
d2['sb2']=pd.cut(d2['span'],[0,6,12,24],right=False,labels=['<6','6-12','12-24'])
fine={}
for (sb,pb),g in d2[d2['span']<24].groupby(['sb2','pb'],observed=True):
    fine[f'{sb}|{pb}']={c:dict(n=int(len(h)),irr=float(h['irr'].mean())) for c,h in (('early',g[~g['late']]),('late',g[g['late']])) if len(h)}
res['fine_under24']=fine
json.dump(res,open(OUT+'real_inject.json','w'),indent=1); print(json.dumps(res,indent=1))
