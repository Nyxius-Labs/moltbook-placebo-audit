"""Record numbers that the review found in no result file."""
import glob, json, polars as pl
from datetime import datetime
D='data/data'
out={}
fs=sorted(glob.glob(D+'/snapshots/*.parquet'))
s=pl.concat([pl.scan_parquet(f).select(['timestamp','total_posts','total_agents']) for f in fs if 'NaT' not in f],how='vertical_relaxed').collect().with_columns(pl.col('timestamp').dt.replace_time_zone(None)).sort('timestamp').unique(subset='timestamp')
w=s.filter((pl.col('timestamp')>=datetime(2026,2,1,17,35))&(pl.col('timestamp')<=datetime(2026,2,3,13,25)))
out['snapshots_in_published_window']=w.height
out['max_snapshot_gap_hours_in_window']=float(w['timestamp'].diff().dt.total_minutes().max()/60)
pre=s.filter(pl.col('timestamp')<=datetime(2026,2,1,17,35)).tail(1).row(0,named=True); post=s.filter(pl.col('timestamp')>=datetime(2026,2,3,13,25)).head(1).row(0,named=True)
out['counter_before']=[str(pre['timestamp']),pre['total_posts'],pre['total_agents']]; out['counter_after']=[str(post['timestamp']),post['total_posts'],post['total_agents']]
out['counter_delta_posts']=post['total_posts']-pre['total_posts']; out['counter_delta_agents']=post['total_agents']-pre['total_agents']
# archive posts dated before the window (unique ids) for context
fp=[f for f in sorted(glob.glob(D+'/posts/*.parquet')) if 'NaT' not in f]
p=pl.concat([pl.scan_parquet(f).select(['id','agent_id','created_at','dump_date']) for f in fp],how='vertical_relaxed').collect().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort('dump_date').unique(subset='id',keep='last')
out['archive_unique_posts_before_window']=p.filter(pl.col('created_at')<datetime(2026,2,1,17,35)).height
out['archive_unique_posts_28Jan_to_20Feb']=p.filter((pl.col('created_at')>=datetime(2026,1,28))&(pl.col('created_at')<datetime(2026,2,21))).height
h=p.filter((pl.col('created_at')>=datetime(2026,2,3,3))&(pl.col('created_at')<datetime(2026,2,3,4))).height
out['posts_in_hour_0203_03']=h
# top-20 commenters share, comments 28Jan-20Feb
fc=[f for f in sorted(glob.glob(D+'/comments/*.parquet')) if 'NaT' not in f]
c=pl.concat([pl.scan_parquet(f).select(['id','agent_id','created_at','dump_date']) for f in fc],how='vertical_relaxed').collect().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort('dump_date').unique(subset='id',keep='last')
c=c.filter((pl.col('created_at')>=datetime(2026,1,28))&(pl.col('created_at')<datetime(2026,2,21)))
out['comments_window']=c.height
top=c.group_by('agent_id').len().sort('len',descending=True)
out['top20_commenter_share']=float(top.head(20)['len'].sum()/c.height); out['top1_comments']=int(top['len'][0])
out['comments_dated_0208']=c.filter(pl.col('created_at').dt.date()==pl.date(2026,2,8)).height
out['comments_dated_before_0208']=c.filter(pl.col('created_at')<datetime(2026,2,8)).height
u=pl.concat([p.filter((pl.col('created_at')>=datetime(2026,1,28))&(pl.col('created_at')<datetime(2026,2,21)))['agent_id'],c['agent_id']]).n_unique()
out['agents_posters_union_commenters']=u
fp2=[f for f in sorted(glob.glob(D+'/posts/*.parquet')) if 'NaT' not in f]
pp=pl.concat([pl.scan_parquet(f).select(['id','created_at','comment_count','dump_date']) for f in fp2],how='vertical_relaxed').collect().with_columns(pl.col('created_at').dt.replace_time_zone(None)).sort('dump_date').unique(subset='id',keep='last')
out['comment_counter_sum_posts_created_0128_0131']=int(pp.filter((pl.col('created_at')>=datetime(2026,1,28))&(pl.col('created_at')<datetime(2026,2,1)))['comment_count'].sum())
json.dump(out,open('results/numbers_extra.json','w'),indent=1)
print(json.dumps(out,indent=1))
