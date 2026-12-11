import glob, json
import polars as pl
from datetime import datetime, timedelta
D='data/data'
out={}
fp=[f for f in sorted(glob.glob(D+'/posts/*.parquet')) if 'NaT' not in f]
p=pl.concat([pl.scan_parquet(f).select(['id','created_at','dump_date']) for f in fp],how='vertical_relaxed').collect().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort('dump_date').unique(subset='id',keep='last')
h=p.filter((pl.col('created_at')>=datetime(2026,2,2,3))&(pl.col('created_at')<datetime(2026,2,3,3))).height/24
out['posts_per_hour_24h_before_gap']=h
out['posts_hour_0203_03']=p.filter((pl.col('created_at')>=datetime(2026,2,3,3))&(pl.col('created_at')<datetime(2026,2,3,4))).height
out['posts_per_hour_24h_after_gap']=p.filter((pl.col('created_at')>=datetime(2026,2,3,6))&(pl.col('created_at')<datetime(2026,2,4,6))).height/24
fs=sorted(glob.glob(D+'/snapshots/*.parquet'))
s=pl.concat([pl.scan_parquet(f).select(['timestamp','total_posts']) for f in fs if 'NaT' not in f],how='vertical_relaxed').collect().with_columns(pl.col('timestamp').dt.replace_time_zone(None)).sort('timestamp').unique(subset='timestamp')
b=s.filter((pl.col('timestamp')>=datetime(2026,2,1,17,0))&(pl.col('timestamp')<=datetime(2026,2,3,14,0))).with_columns(pl.col('timestamp').dt.truncate('3h').alias('b')).group_by('b').agg(first=pl.col('total_posts').first(),last=pl.col('total_posts').last()).sort('b')
bins=[(str(r[0]),r[2]-r[1]) for r in b.iter_rows()]
out['counter_3h_bins_within_window']=bins; out['n_bins']=len(bins); out['n_bins_with_increase']=sum(1 for _,d in bins if d>0)
out['bins_without_increase']=[x for x in bins if x[1]<=0]
json.dump(out,open('results/extra_v3.json','w'),indent=1,default=str); print(json.dumps({k:v for k,v in out.items() if k!='counter_3h_bins_within_window'},indent=1,default=str)); print(bins)
