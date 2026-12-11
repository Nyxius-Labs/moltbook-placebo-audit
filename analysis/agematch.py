"""Account-age and volume matching of the original gap, and fixed-population truncation.
Rolling six-hour windows (same grid as decomp.py). Original CoV = full 14-day sample.
Reported per window: headline gap (returners minus all), returners minus non-returners (unmatched), and the same matched within cells of
(a) total-post deciles, (b) account age at the window start (bins: not yet posted, <12 h, 12-24, 24-48, 48-96, >=96 h), (c) age x total-post decile.
Also the 2x2 cross-tab history (>=5 usable posts before) x future (>=5 usable posts after the window end), and fixed-population truncation."""
import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime, timedelta
OUT='results/'
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
END=datetime(2026,2,10,23,59,59)
def covtable(e,minn=5):
    agg=e.group_by('agent_id').agg(n=pl.len(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=minn).sort('agent_id')
    rows=[]
    for a,n,gs in zip(agg['agent_id'].to_list(),agg['n'].to_list(),agg['gaps'].to_list()):
        x=np.array([v for v in gs if v>=1],float)
        if len(x)>=minn-1 and x.mean()>0: rows.append((a,n,x.std(ddof=1)/x.mean()))
    return pd.DataFrame(rows,columns=['agent_id','n','cov'])
full=covtable(ev); full['irr']=full['cov']>1
firsts=ev.group_by('agent_id').agg(first=pl.col('created_at').min()).sort('agent_id').to_pandas()
full=full.merge(firsts,on='agent_id',how='left')
ndec=pd.qcut(full['n'].rank(method='first'),10,labels=False).values
def mgap(y,irr,cells):
    num=den=0.0
    for c in np.unique(cells):
        m=cells==c; a=y&m; b=(~y)&m
        if a.sum()>0 and b.sum()>0: num+=a.sum()*(irr[a].mean()-irr[b].mean()); den+=a.sum()
    return float(num/den) if den else float('nan')
out={'windows':[],'fixedpop':[]}
t=datetime(2026,1,31,0)
while t<=datetime(2026,2,8,12):
    t1=t+timedelta(hours=6)
    if t in (datetime(2026,2,3,0),datetime(2026,2,3,6)): t+=timedelta(hours=6); continue
    act=set(ev.filter((pl.col('created_at')>=t)&(pl.col('created_at')<t1)).select('agent_id').unique().to_pandas()['agent_id'])
    y=full['agent_id'].isin(act).values; irr=full['irr'].values
    age=((pd.Timestamp(t)-full['first']).dt.total_seconds()/3600).values
    agebin=np.digitize(age,[0,12,24,48,96])   # 0 = first post at or after window start
    pre=covtable(ev.filter(pl.col('created_at')<t)); post=covtable(ev.filter(pl.col('created_at')>=t1))
    Hh=full['agent_id'].isin(set(pre['agent_id'])).values; Ff=full['agent_id'].isin(set(post['agent_id'])).values
    r=dict(start=str(t),returners=int(y.sum()),n=len(full),gap_all=float(irr[y].mean()-irr.mean()),unmatched=float(irr[y].mean()-irr[~y].mean()),
           matched_n=mgap(y,irr,ndec),matched_age=mgap(y,irr,agebin),matched_age_n=mgap(y,irr,agebin*100+ndec),
           irr_by_age=[float(irr[agebin==b].mean()) if (agebin==b).sum() else None for b in range(6)],ret_share_by_age=[float(y[agebin==b].mean()) if (agebin==b).sum() else None for b in range(6)],all_share_by_age=[float((agebin==b).mean()) for b in range(6)])
    cells={}
    for hn,hm in (('hist',Hh),('nohist',~Hh)):
        for fn,fm in (('future',Ff),('nofuture',~Ff)):
            m=hm&fm; cells[f'{hn}_{fn}']=dict(n=int(m.sum()),gap=float(irr[m&y].mean()-irr[m].mean()) if (m&y).sum()>5 else None)
    r['crosstab']=cells
    out['windows'].append(r); print(str(t)[5:16],'all',round(r['gap_all'],3),'unm',round(r['unmatched'],3),'m_n',round(r['matched_n'],3),'m_age',round(r['matched_age'],3),'m_age_n',round(r['matched_age_n'],3),flush=True)
    t+=timedelta(hours=6)
# fixed-population truncation: population = accounts classified with posts up to 6 h after the window end; CoV recomputed at longer horizons for the same accounts
t=datetime(2026,2,1,0)
while t<=datetime(2026,2,6,0):
    w1=t+timedelta(hours=6)
    if t==datetime(2026,2,3,0): t+=timedelta(hours=12); continue
    act=set(ev.filter((pl.col('created_at')>=t)&(pl.col('created_at')<w1)).select('agent_id').unique().to_pandas()['agent_id'])
    base=covtable(ev.filter(pl.col('created_at')<min(END,w1+timedelta(hours=6)))); pop=set(base['agent_id'])
    row={'start':str(t),'pop_n':len(pop)}
    for H in (6,12,24,60,120,None):
        cut=END if H is None else min(END,w1+timedelta(hours=H))
        tab=covtable(ev.filter(pl.col('created_at')<cut)); tab_fixed=tab[tab['agent_id'].isin(pop)]; tab_all=tab
        for nm,tb in (('fixed',tab_fixed),('varying',tab_all)):
            yy=tb['agent_id'].isin(act).values; ii=(tb['cov']>1).values
            row[f'{nm}_H{H}']=float(ii[yy].mean()-ii.mean()) if yy.sum()>5 else None; row[f'{nm}_n_H{H}']=len(tb)
    out['fixedpop'].append(row); print('fixedpop',str(t)[5:16],{k:(round(v,3) if isinstance(v,float) else v) for k,v in row.items() if k.startswith('fixed_H')},flush=True)
    t+=timedelta(hours=12)
json.dump(out,open(OUT+'agematch.json','w'),indent=1)
W=out['windows']; a=lambda k:np.array([x[k] for x in W])
print('median gap_all',np.median(a('gap_all')),'unmatched',np.median(a('unmatched')),'matched_n',np.nanmedian(a('matched_n')),'matched_age',np.nanmedian(a('matched_age')),'matched_age_n',np.nanmedian(a('matched_age_n')),'P10/P90 age_n',np.nanpercentile(a('matched_age_n'),[10,90]))
for c in ('hist_future','hist_nofuture','nohist_future','nohist_nofuture'):
    v=[x['crosstab'][c]['gap'] for x in W if x['crosstab'][c]['gap'] is not None]; print(c,'median gap',round(float(np.median(v)),3),'n windows',len(v))
