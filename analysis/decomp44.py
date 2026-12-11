"""History decomposition for the five 44-hour windows (posts inside deleted) and a rolling leakage-free 44-hour distribution."""
import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime, timedelta
from scipy.stats import rankdata
OUT='results/'
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
def covtable(e):
    agg=e.group_by('agent_id').agg(n=pl.len(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=5).sort('agent_id')
    rows=[]
    for a,gs in zip(agg['agent_id'].to_list(),agg['gaps'].to_list()):
        x=np.array([v for v in gs if v>=1],float)
        if len(x)>=4 and x.mean()>0: rows.append((a,x.std(ddof=1)/x.mean()))
    return pd.DataFrame(rows,columns=['agent_id','cov'])
def auc(y,s):
    r=rankdata(s);n1=y.sum();n0=len(y)-n1
    return float((r[y].sum()-n1*(n1+1)/2)/(n1*n0))
def one(w0,w1,hrs=6):
    e=ev.filter(~((pl.col('created_at')>=w0)&(pl.col('created_at')<w1)))
    full=covtable(e); full['irr']=full['cov']>1
    pre=covtable(ev.filter(pl.col('created_at')<w0)).rename(columns={'cov':'cov_pre'})
    d=full.merge(pre,on='agent_id',how='left'); H=d['cov_pre'].notna().values
    act=set(ev.filter((pl.col('created_at')>=w1)&(pl.col('created_at')<w1+timedelta(hours=hrs))).select('agent_id').unique().to_pandas()['agent_id'])
    y=d['agent_id'].isin(act).values; irr=d['irr'].values
    g=lambda m:float(irr[m&y].mean()-irr[m].mean()) if (m&y).sum()>5 else float('nan')
    lf=d[H]; yl=lf['agent_id'].isin(act).values; il=(lf['cov_pre']>1).values
    return dict(n_all=len(d),n_H=int(H.sum()),returners=int(y.sum()),returners_H=int((y&H).sum()),gap_all=g(np.ones(len(d),bool)),gap_H_fullcov=g(H),gap_L=g(~H),gap_H_precov=float(il[yl].mean()-il.mean()),auc_H_precov=auc(yl,lf['cov_pre'].values))
pub0=datetime(2026,2,1,17,35); res={'five':{}}
for name,k in (('published',0),('placebo_-1',-1),('placebo_+1',1),('placebo_+2',2),('placebo_+3',3)):
    w0=pub0+timedelta(hours=44*k); w1=(datetime(2026,2,3,13,25) if k==0 else w0+timedelta(hours=43,minutes=50))
    res['five'][name]=one(w0,w1); r=res['five'][name]; print(name,{a:(round(b,3) if isinstance(b,float) else b) for a,b in r.items()},flush=True)
roll=[]; t=datetime(2026,1,31,12)
while t<=datetime(2026,2,6,12):
    w1=t+timedelta(hours=43,minutes=50); r=one(t,w1); r['start']=str(t); roll.append(r); print('roll',str(t)[5:16],round(r['gap_H_precov'],3),round(r['auc_H_precov'],3),round(r['gap_all'],3),flush=True); t+=timedelta(hours=6)
res['rolling44']=roll
a=np.array([r['auc_H_precov'] for r in roll]); b=np.array([r['gap_H_precov'] for r in roll])
res['rolling44_summary']=dict(n=len(roll),auc_median=float(np.median(a)),auc_min=float(a.min()),auc_max=float(a.max()),gap_median=float(np.median(b)),gap_min=float(b.min()),gap_max=float(b.max()))
json.dump(res,open(OUT+'decomp44.json','w'),indent=1); print(res['rolling44_summary'])
