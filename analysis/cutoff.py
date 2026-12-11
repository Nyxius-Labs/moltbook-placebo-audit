"""History-cutoff sensitivity of the rolling-window decomposition: history = at least k posts and k-1 usable gaps before the window, k = 3, 5, 10; midpoint (Shapley) composition share."""
import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime, timedelta
OUT='results/'
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
def covtable(e,minn):
    agg=e.group_by('agent_id').agg(n=pl.len(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=minn).sort('agent_id')
    rows=[]
    for a,gs in zip(agg['agent_id'].to_list(),agg['gaps'].to_list()):
        x=np.array([v for v in gs if v>=1],float)
        if len(x)>=minn-1 and x.mean()>0: rows.append((a,x.std(ddof=1)/x.mean()))
    return pd.DataFrame(rows,columns=['agent_id','cov'])
full=covtable(ev,5); full['irr']=full['cov']>1
out={k:[] for k in (3,5,10)}
t=datetime(2026,1,31,0)
while t<=datetime(2026,2,8,12):
    t1=t+timedelta(hours=6)
    if t in (datetime(2026,2,3,0),datetime(2026,2,3,6)): t+=timedelta(hours=6); continue
    act=set(ev.filter((pl.col('created_at')>=t)&(pl.col('created_at')<t1)).select('agent_id').unique().to_pandas()['agent_id'])
    pre_ev=ev.filter(pl.col('created_at')<t)
    for k in (3,5,10):
        pre=covtable(pre_ev,k).rename(columns={'cov':'cov_pre'})
        d=full.merge(pre,on='agent_id',how='left'); H=d['cov_pre'].notna().values; y=d['agent_id'].isin(act).values; irr=d['irr'].values
        if y.sum()<20 or H.sum()<100 or (y&H).sum()<10: continue
        gH=float(irr[H&y].mean()-irr[H].mean()); gL=float(irr[(~H)&y].mean()-irr[~H].mean()) if ((~H)&y).sum()>5 else float('nan'); gA=float(irr[y].mean()-irr.mean())
        gHp=float((d['cov_pre'][H&y]>1).mean()-(d['cov_pre'][H]>1).mean())
        wr={s:(y&(H==s)).sum()/y.sum() for s in (True,False)}; wa={s:(H==s).sum()/len(d) for s in (True,False)}
        pa={s:irr[H==s].mean() for s in (True,False)}; pr={s:irr[y&(H==s)].mean() if (y&(H==s)).sum()>0 else pa[s] for s in (True,False)}
        comp_mid=sum((wr[s]-wa[s])*(pa[s]+pr[s])/2 for s in (True,False)); comp_ref_all=sum((wr[s]-wa[s])*pa[s] for s in (True,False)); comp_ref_ret=sum((wr[s]-wa[s])*pr[s] for s in (True,False))
        out[k].append(dict(start=str(t),n_H=int(H.sum()),gap_all=gA,gap_H_full=gH,gap_H_pre=gHp,gap_L=gL,comp_mid=float(comp_mid),comp_ref_all=float(comp_ref_all),comp_ref_ret=float(comp_ref_ret)))
    t+=timedelta(hours=6)
for k in (3,5,10):
    a=lambda key:np.array([x[key] for x in out[k]])
    print(k,len(out[k]),'gap_all',round(np.median(a('gap_all')),3),'H full',round(np.median(a('gap_H_full')),3),'H pre',round(np.median(a('gap_H_pre')),3),'L',round(np.nanmedian(a('gap_L')),3),'comp mid/all/ret share',round(np.median(a('comp_mid')/a('gap_all')),2),round(np.median(a('comp_ref_all')/a('gap_all')),2),round(np.median(a('comp_ref_ret')/a('gap_all')),2),flush=True)
json.dump({str(k):v for k,v in out.items()},open(OUT+'cutoff.json','w'),indent=1)
