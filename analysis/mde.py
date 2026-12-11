"""Analytic minimum detectable AUC (Hanley-McNeil, two-sided 80% power as 0.5 + 2.8*SE under H0) and placebo spread, from placebo_v3b.json."""
import json, math, numpy as np
R='results/'
P=json.load(open(R+'placebo_v3b.json'))['posts_only']
def mde(n,r):
    n1=r*n; n0=n-n1; se=math.sqrt((n1+n0+1)/(12*n1*n0)); return se,0.5+2.8*se
out={}
for k in ('published','real_gap'):
    x=P[k]; se,m=mde(x['n'],x['ret']); out[k]=dict(n=x['n'],returners=x['n']*x['ret'],se=se,mde=m)
pls=[x['auc_cov'] for x in P['placebos_nonoverlap']]
out['placebo']=dict(sd=float(np.std(pls,ddof=1)),min=min(pls),max=max(pls),n=len(pls),two_sd_above_half=0.5+2*float(np.std(pls,ddof=1)))
json.dump(out,open(R+'mde.json','w'),indent=1); print(json.dumps(out,indent=1))
