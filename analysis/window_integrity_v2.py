import glob, json
import polars as pl
from datetime import datetime, timedelta
D='data/data'
fs=[f for f in sorted(glob.glob(f'{D}/posts/*.parquet')) if 'NaT' not in f]
p=pl.concat([pl.scan_parquet(f).select(['id','agent_id','created_at','fetched_at','dump_date']) for f in fs],how='vertical_relaxed').collect()
p=p.with_columns(pl.col('created_at').dt.replace_time_zone(None),pl.col('fetched_at').dt.replace_time_zone(None))
u=p.sort('dump_date').unique(subset='id',keep='last'); first=u.group_by('agent_id').agg(f=pl.col('created_at').min())
def win(t0,t1):
    w=u.filter((pl.col('created_at')>=t0)&(pl.col('created_at')<t1)); lag=(w['fetched_at']-w['created_at']).dt.total_hours(); j=w.join(first,on='agent_id')
    us=w['created_at'].dt.microsecond()
    return dict(unique_posts=w.height,agents=w['agent_id'].n_unique(),whole_second_share=float((us==0).mean()),second00_share=float((w['created_at'].dt.second()==0).mean()),minute00_share=float((w['created_at'].dt.minute()==0).mean()),debut_share=float((j['f']>=t0).mean()),lag_median=float(lag.median()),lag_p05=float(lag.quantile(0.05)),lag_p95=float(lag.quantile(0.95)))
out={'published_window':win(datetime(2026,2,1,17,35),datetime(2026,2,3,13,25))}
for k,s in (('control_0130_2135',datetime(2026,1,30,21,35)),('control_0204_1335',datetime(2026,2,3,13,35)),('control_0205_0935',datetime(2026,2,5,9,35)),('control_0207_0535',datetime(2026,2,7,5,35))):
    out[k]=win(s,s+timedelta(hours=43,minutes=50))
json.dump(out,open('results/window_integrity_v2.json','w'),indent=1)
for k,v in out.items(): print(k,{a:round(b,4) for a,b in v.items()})
