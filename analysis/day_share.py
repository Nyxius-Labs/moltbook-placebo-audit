import sys, json
sys.path.insert(0,'repo/scripts')
import polars as pl, run_rigor as R
p,_=R.prepare('data/data','2026-01-28','2026-02-10',None)
ev=p.select(['agent_id','created_at']).drop_nulls().with_columns(pl.col('created_at').dt.replace_time_zone(None))
c=ev.group_by(pl.col('created_at').dt.date().alias('d')).agg(n=pl.len()).sort('d')
d={str(a):int(b) for a,b in zip(c['d'].to_list(),c['n'].to_list())}
tot=sum(d.values()); d['total']=tot; d['share_0209']=d['2026-02-09']/tot; d['share_0208_0210']=(d['2026-02-08']+d['2026-02-09']+d['2026-02-10'])/tot
json.dump(d,open('results/day_share_v2.json','w'),indent=1); print(d)
