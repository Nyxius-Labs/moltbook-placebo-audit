"""Same-population decomposition of the original gap for each rolling six-hour window (no pause, no deletion).
Strata by history: H = classified accounts with >=5 posts and >=4 gaps (>=1 s) before the window (the leakage-free population); L = every other classified account.
Original CoV = full 14-day sample. Gap = irregular share among accounts posting in the window minus irregular share among all in the same set."""
import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime, timedelta
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
def covtable(e):
    agg=e.group_by('agent_id').agg(n=pl.len(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=5).sort('agent_id')
    rows=[]
    for a,gs in zip(agg['agent_id'].to_list(),agg['gaps'].to_list()):
        x=np.array([v for v in gs if v>=1],float)
        if len(x)>=4 and x.mean()>0: rows.append((a,x.std(ddof=1)/x.mean()))
    return pd.DataFrame(rows,columns=['agent_id','cov'])
full=covtable(ev); full['irr']=full['cov']>1
out=[]
t=datetime(2026,1,31,0)
while t<=datetime(2026,2,8,12):
    t1=t+timedelta(hours=6)
    if t in (datetime(2026,2,3,0),datetime(2026,2,3,6)): t+=timedelta(hours=6); continue   # windows that contain or abut the real dip
    pre=covtable(ev.filter(pl.col('created_at')<t)).rename(columns={'cov':'cov_pre'})
    d=full.merge(pre,on='agent_id',how='left'); d['H']=d['cov_pre'].notna()
    act=set(ev.filter((pl.col('created_at')>=t)&(pl.col('created_at')<t1)).select('agent_id').unique().to_pandas()['agent_id'])
    d['ret']=d['agent_id'].isin(act); irr=d['irr'].values; y=d['ret'].values; H=d['H'].values
    if y.sum()<20 or H.sum()<200: t+=timedelta(hours=6); continue
    def gap(m): return float(irr[m&y].mean()-irr[m].mean()) if (m&y).sum()>5 else float('nan')
    allm=np.ones(len(d),bool)
    w_ret_L=float((y&~H).sum()/y.sum()); w_all_L=float((~H).sum()/len(d)); p_all={True:irr[H].mean(),False:irr[~H].mean()}
    comp=sum(((y&(H==s)).sum()/y.sum()-(H==s).sum()/len(d))*p_all[s] for s in (True,False)); within=sum(((y&(H==s)).sum()/y.sum())*(irr[y&(H==s)].mean()-p_all[s]) for s in (True,False) if (y&(H==s)).sum()>0)
    lf=d[H]; yl=lf['ret'].values; il=(lf['cov_pre']>1).values
    r=dict(start=str(t),n_all=len(d),n_H=int(H.sum()),returners=int(y.sum()),returners_H=int((y&H).sum()),gap_all=gap(allm),gap_H_fullcov=gap(H),gap_L=gap(~H),gap_H_precov=float(il[yl].mean()-il.mean()),
           share_ret_in_L=w_ret_L,share_all_in_L=w_all_L,irr_H=float(irr[H].mean()),irr_L=float(irr[~H].mean()),composition=float(comp),within=float(within))
    out.append(r); print(r['start'][5:16],'all',round(r['gap_all'],3),'| H fullcov',round(r['gap_H_fullcov'],3),'| H precov',round(r['gap_H_precov'],3),'| L',round(r['gap_L'],3),'| L share ret/all',round(w_ret_L,2),round(w_all_L,2),'| irr H/L',round(r['irr_H'],2),round(r['irr_L'],2),'| comp/within',round(comp,3),round(within,3),flush=True)
    t+=timedelta(hours=6)
json.dump(out,open('results/decomp.json','w'),indent=1)
a=lambda k:np.array([x[k] for x in out])
print('median gap_all',np.median(a('gap_all')),'gap_H_fullcov',np.median(a('gap_H_fullcov')),'gap_H_precov',np.nanmedian(a('gap_H_precov')),'gap_L',np.nanmedian(a('gap_L')),'comp share',np.median(a('composition')/a('gap_all')),'n windows',len(out))
