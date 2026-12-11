"""Account-level bootstrap CIs for the median six-hour-window gaps (original, already-posted, drop-cohort, 24-hour-span), a within-window label-shuffle control,
and a paired bootstrap of the deletion effect among accounts with history in the five 44-hour windows."""
import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime, timedelta
OUT='results/'
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
def covtab(e):
    agg=e.group_by('agent_id').agg(n=pl.len(),first=pl.col('created_at').min(),last=pl.col('created_at').max(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=5).sort('agent_id')
    rows=[]
    for a,f,l,gs in zip(agg['agent_id'].to_list(),agg['first'].to_list(),agg['last'].to_list(),agg['gaps'].to_list()):
        x=np.array([v for v in gs if v>=1],float)
        if len(x)>=4 and x.mean()>0: rows.append((a,f,(l-f).total_seconds()/3600,x.std(ddof=1)/x.mean()))
    d=pd.DataFrame(rows,columns=['agent_id','first','span','cov']); d['irr']=(d['cov']>1).astype(float); return d
d=covtab(ev); N=len(d); irr=d['irr'].values; first=d['first']; ids=d['agent_id']
wins=[]; t=datetime(2026,1,31)
while t<=datetime(2026,2,8,12):
    if t not in (datetime(2026,2,3,0),datetime(2026,2,3,6)): wins.append(t)
    t+=timedelta(hours=6)
Y=np.zeros((len(wins),N),bool)
for i,t in enumerate(wins):
    act=set(ev.filter((pl.col('created_at')>=t)&(pl.col('created_at')<t+timedelta(hours=6))).select('agent_id').unique().to_pandas()['agent_id']); Y[i]=ids.isin(act).values
Hs=np.array([(first<t).values for t in wins]); early=(first<datetime(2026,2,8)).values; sp=(d['span']>=24).values
def gaps(w):
    """w: weights per account (counts); returns dict of per-window gap arrays."""
    out={}
    def g(mask_pop):  # irregular share among returners in pop minus share in pop; pop: bool (W,N) or (N,)
        P=np.broadcast_to(mask_pop,Y.shape)
        num=(w*irr*(Y&P)).sum(1); den=(w*(Y&P)).sum(1); a=(w*irr*P).sum(1); b=(w*P).sum(1)
        with np.errstate(all='ignore'): return num/den-a/b
    out['all']=g(np.ones(N,bool)); out['already_posted']=g(Hs); out['drop_cohort']=g(early); out['span24']=g(sp)
    return out
rng=np.random.default_rng(11); rng_c=np.random.default_rng(12); rng_s=np.random.default_rng(13); rng_d=np.random.default_rng(14)
base=gaps(np.ones(N)); res={'n_classified':N,'n_windows':len(wins),'median':{k:float(np.nanmedian(v)) for k,v in base.items()}}
B=500; bs={k:[] for k in base}
for _ in range(B):
    w=rng.multinomial(N,np.ones(N)/N).astype(float); gg=gaps(w)
    for k in gg: bs[k].append(float(np.nanmedian(gg[k])))
res['ci']={k:[float(np.percentile(v,2.5)),float(np.percentile(v,97.5))] for k,v in bs.items()}

# cluster bootstrap by first-post day (14 clusters)
day=pd.Series(first).dt.floor('D').values; days=np.unique(day); idx_by_day={d:np.where(day==d)[0] for d in days}
bc={k:[] for k in base}
for _ in range(2000):
    pick=rng_c.choice(len(days),len(days),replace=True); w=np.zeros(N)
    for j in pick: w[idx_by_day[days[j]]]+=1
    gg=gaps(w)
    for k in gg: bc[k].append(float(np.nanmedian(gg[k])))
res['ci_cluster_day']={k:[float(np.nanpercentile(v,2.5)),float(np.nanpercentile(v,97.5))] for k,v in bc.items()}
res['early_late']={k:dict(first10=float(np.nanmedian(v[:10])),last10=float(np.nanmedian(v[-10:]))) for k,v in base.items()}
# span threshold sweep (median gap among returners vs all, restricted to accounts observed at least T hours)
thr={}
for T in (12,18,24,30,48,96):
    P=d['span'].values>=T; num=(irr*(Y&P)).sum(1); den=(Y&P).sum(1); a=(irr*P).sum(); bsum=P.sum()
    with np.errstate(all='ignore'): gg=num/den-a/bsum
    thr[str(T)]=dict(median=float(np.nanmedian(gg)),first10=float(np.nanmedian(gg[:10])),last10=float(np.nanmedian(gg[-10:])))
res['span_threshold']=thr
# shuffle control: permute returner labels within each window among all classified accounts
sh=[]
for _ in range(200):
    gs=[]
    for i in range(len(wins)):
        y=rng_s.permutation(Y[i]); gs.append(irr[y].mean()-irr.mean())
    sh.append(float(np.median(gs)))
res['shuffle']=dict(median_of_medians=float(np.median(sh)),p2_5=float(np.percentile(sh,2.5)),p97_5=float(np.percentile(sh,97.5)),reps=200)
# paired deletion effect, five 44-h windows, accounts with history
pub0=datetime(2026,2,1,17,35); dele={}
for name,k in (('published',0),('placebo_-1',-1),('placebo_+1',1),('placebo_+2',2),('placebo_+3',3)):
    w0=pub0+timedelta(hours=44*k); w1=datetime(2026,2,3,13,25) if k==0 else w0+timedelta(hours=43,minutes=50)
    keep=covtab(ev); dl=covtab(ev.filter(~((pl.col('created_at')>=w0)&(pl.col('created_at')<w1))))
    pre=covtab(ev.filter(pl.col('created_at')<w0)); hist=set(pre['agent_id'])
    act=set(ev.filter((pl.col('created_at')>=w1)&(pl.col('created_at')<w1+timedelta(hours=6))).select('agent_id').unique().to_pandas()['agent_id'])
    ids_h=sorted(hist&set(keep['agent_id'])&set(dl['agent_id']))
    ik=keep.set_index('agent_id').loc[ids_h,'irr'].values; idl=dl.set_index('agent_id').loc[ids_h,'irr'].values; y=np.array([a in act for a in ids_h])
    def gp(w,iv): return (w*iv*y).sum()/(w*y).sum()-(w*iv).sum()/w.sum()
    one=np.ones(len(ids_h)); est=gp(one,idl)-gp(one,ik); dd=[]
    for _ in range(2000):
        w=rng_d.multinomial(len(ids_h),one/len(ids_h)).astype(float); dd.append(gp(w,idl)-gp(w,ik))
    dele[name]=dict(n_hist=len(ids_h),gap_deleted=float(gp(one,idl)),gap_kept=float(gp(one,ik)),diff=float(est),ci=[float(np.percentile(dd,2.5)),float(np.percentile(dd,97.5))])
res['deletion_paired']=dele
json.dump(res,open(OUT+'ci_bootstrap.json','w'),indent=1); print(json.dumps(res,indent=1))
