import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime, timedelta
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
def covtab(e,ddof=1):
    agg=e.group_by('agent_id').agg(n=pl.len(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=5).sort('agent_id')
    rows=[]
    for a,gs in zip(agg['agent_id'].to_list(),agg['gaps'].to_list()):
        x=np.array([v for v in gs if v>=1],float)
        if len(x)>=4 and x.mean()>0: rows.append((a,x.std(ddof=ddof)/x.mean()))
    return pd.DataFrame(rows,columns=['agent_id','cov'])
full=covtab(ev); full['irr']=full['cov']>1
first=ev.group_by('agent_id').agg(first=pl.col('created_at').min()).to_pandas().set_index('agent_id')['first']
full['first']=full['agent_id'].map(first)
def wins():
    t=datetime(2026,1,31)
    while t<=datetime(2026,2,8,12):
        if t not in (datetime(2026,2,3,0),datetime(2026,2,3,6)): yield t
        t+=timedelta(hours=6)
act_of=lambda t,h=6:set(ev.filter((pl.col('created_at')>=t)&(pl.col('created_at')<t+timedelta(hours=h))).select('agent_id').unique().to_pandas()['agent_id'])
OUTJ={}
rows=[]
for t in wins():
    y=full['agent_id'].isin(act_of(t)).values; irr=full['irr'].values; est=(full['first']<t).values
    rows.append((irr[y].mean()-irr.mean(), irr[y&est].mean()-irr.mean()))
r=np.array(rows);print('median all',np.median(r[:,0]),'est-returners vs all',np.median(r[:,1]),len(r),flush=True)
f0=covtab(ev,0); f0['irr']=f0['cov']>1
g=[]
for t in wins():
    y=f0['agent_id'].isin(act_of(t)).values; g.append(f0['irr'].values[y].mean()-f0['irr'].mean())
print('ddof0 median gap',np.median(g),'irr share',f0['irr'].mean(),len(f0),flush=True)
pub0=datetime(2026,2,1,17,35)
for name,k in (('pub',0),('p-1',-1),('p+1',1),('p+2',2),('p+3',3)):
    w0=pub0+timedelta(hours=44*k); w1=datetime(2026,2,3,13,25) if k==0 else w0+timedelta(hours=43,minutes=50)
    pre=covtab(ev.filter(pl.col('created_at')<w0)); hs=set(pre['agent_id']); act=act_of(w1)
    res={}
    for nm,e in (('nodelete',ev),('delete',ev.filter(~((pl.col('created_at')>=w0)&(pl.col('created_at')<w1))))):
        f=covtab(e); f['irr']=f['cov']>1; H=f['agent_id'].isin(hs).values; y=f['agent_id'].isin(act).values; irr=f['irr'].values
        res[nm]=round(float(irr[H&y].mean()-irr[H].mean()),3)
    print(name,'hist N',len(hs),res,flush=True); OUTJ[name]=dict(hist_n=len(hs),**res)
import os; json.dump(OUTJ,open('results/nodeletion.json','w'),indent=1)
