"""v4 latent-cadence power simulation: includes the null (no cadence effect) distribution, detection against the null's 95th percentile and against the placebo maximum,
three base irregular shares, two latent separabilities, return depending on volume. Accounts sorted by id; null agent ids dropped."""
import sys, json
sys.path.insert(0,'repo/scripts')
import numpy as np, polars as pl, pandas as pd, run_rigor as R
from datetime import datetime
from scipy.stats import rankdata
from scipy.optimize import brentq
OUT='results/'
PLA=json.load(open(OUT+'placebo_v3.json'))['posts_only']; P=PLA
PLMAX=max(x['auc_cov'] for x in PLA['placebos_nonoverlap'])
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort(['agent_id','created_at'])
def pop(g0):
    pre=ev.filter(pl.col('created_at')<g0)
    agg=pre.group_by('agent_id').agg(n=pl.len(),gaps=pl.col('created_at').diff().dt.total_seconds().drop_nulls()).filter(pl.col('n')>=5).sort('agent_id')
    k=[]
    for gs in agg['gaps'].to_list():
        x=np.array([v for v in gs if v>=1],float)
        if len(x)>=4 and x.mean()>0: k.append(len(x))
    return np.array(k)
def auc(y,s):
    r=rankdata(s);n1=y.sum();n0=len(y)-n1
    return (r[y].sum()-n1*(n1+1)/2)/(n1*n0)
sig=lambda x:1/(1+np.exp(-x))
rng=np.random.default_rng(29)
def solve_beta(z,rate,vol_auc):
    def alpha_for(b,g,irr): return brentq(lambda a:sig(a+b*z+g*irr).mean()-rate,-12,12)
    def vauc(b):
        a=alpha_for(b,0,0); y=rng.random(len(z))<sig(a+b*z); return auc(y,z)-vol_auc
    return brentq(vauc,0.0,4.0,xtol=1e-3),alpha_for
def solve_gamma(z,irr,b,alpha_for,rate,share):
    def sh(g):
        a=alpha_for(b,g,irr); pr=sig(a+b*z+g*irr); return (pr*irr).sum()/pr.sum()-share
    g=brentq(sh,-3,8); return g,alpha_for(b,g,irr)
SEP={'high':(16.0,1.1),'moderate':(4.0,0.8)}   # regular gamma shape; irregular lognormal sigma
def sim_cov(k,irr,sep):
    shape,sg=SEP[sep]; out=np.empty(len(k))
    for i,(kk,ir) in enumerate(zip(k,irr)):
        x=rng.lognormal(0,sg,kk) if ir else rng.gamma(shape,1/shape,kk)
        out[i]=x.std(ddof=1)/x.mean()
    return out
res={'placebo_max':float(PLMAX)}
for name,(g0,rate,vol_auc) in {'published':(datetime(2026,2,1,17,35),P['published']['ret'],P['published']['auc_n']),'real_gap':(datetime(2026,2,3,3),P['real_gap']['ret'],P['real_gap']['auc_n'])}.items():
    k=pop(g0); z=(np.log(k+1)-np.log(k+1).mean())/np.log(k+1).std(); res[name]={'n':len(k),'return_rate':rate,'target_volume_auc':vol_auc}
    b,alpha_for=solve_beta(z,rate,vol_auc); res[name]['beta']=float(b)
    for sep in SEP:
        for q in (0.44,0.50,0.60):
            # null: no cadence effect (gamma 0)
            nulls=[]
            for _ in range(200):
                irr=rng.random(len(k))<q; est=sim_cov(k,irr,sep); a0=alpha_for(b,0,0); y=rng.random(len(k))<sig(a0+b*z); nulls.append(auc(y,est))
            nulls=np.array(nulls); thr=float(np.percentile(nulls,95))
            cell={'null_mean':float(nulls.mean()),'null_p95':thr,'null_max':float(nulls.max())}
            for lab,sh in (('li_877',0.877),('p65',0.65),('p57',0.57)):
                if sh<=q+0.02: continue
                irr0=rng.random(len(k))<q
                try: g,a=solve_gamma(z,irr0.astype(float),b,alpha_for,rate,sh)
                except Exception: cell[lab]='unsolved'; continue
                aucs=[]
                for _ in range(200):
                    irr=rng.random(len(k))<q; est=sim_cov(k,irr,sep); y=rng.random(len(k))<sig(a+b*z+g*irr); aucs.append(auc(y,est))
                aucs=np.array(aucs)
                cell[lab]=dict(lift_vs_li=float((sh-q)/(0.877-q)),gamma=float(g),auc_mean=float(aucs.mean()),auc_min=float(aucs.min()),frac_above_null_p95=float((aucs>thr).mean()),frac_above_placebo_max=float((aucs>PLMAX).mean()))
            res[name][f'{sep}|q{q}']=cell
            print(name,sep,q,{a_:(round(v,3) if isinstance(v,float) else (v if isinstance(v,str) else {x:round(y_,3) for x,y_ in v.items()})) for a_,v in cell.items()},flush=True)
json.dump(res,open(OUT+'positive_control_v4.json','w'),indent=1)
