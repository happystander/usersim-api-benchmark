#!/usr/bin/env python3
"""CPU-only, source-grounded KuaiRec / KuaiRand candidate preparation.

Output is deliberately not a model-tokenized final cohort. The parent builder
keeps whole recent history rows within the actual Decider 10,000-token budget,
then selects equal counts per task/label without inspecting model predictions.
"""
from __future__ import annotations
import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/processed/decider_usersim_ood4_20261009'
RATIO_OPTIONS=['no playback (ratio 0)','0 < playback/duration < 0.25',
 '0.25 <= playback/duration < 0.5','0.5 <= playback/duration < 0.9',
 '0.9 <= playback/duration < 1','playback/duration >= 1']
RAW_FB=['is_click','is_like','is_follow','is_comment','is_forward','is_hate',
 'long_view','play_time_ms','profile_stay_time','comment_stay_time','is_profile_enter']
TASKS={
 'click_or_valid_play':('is_click','click the video in a two-column feed, or have a valid play in a single-column autoplay feed (playback at least video duration when duration <= 7 seconds; otherwise playback > 7 seconds)'),
 'like':('is_like','press the like button for the candidate video'),
 'long_view':('long_view','accumulate at least min(18 seconds, video duration) of playback'),
 'complete_view':('complete_view','accumulate playback time at least as long as the candidate video duration'),
 'short_view':('short_view','accumulate less than min(3 seconds, video duration) of playback'),
}

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def dump(path,obj):
 Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def ratio_label(value):
 if not np.isfinite(value) or value<0:return -1
 if value==0:return 0
 return 1+sum(value>=b for b in [.25,.5,.9,1.])

def clean_text(value,limit=384):
 if pd.isna(value):return ''
 return ' '.join(str(value).split())[:limit]

def canonical_deduplicate(df,feedback):
 """Drop exact event copies; exclude contradictory keys instead of choosing GT."""
 keys=['user_id','video_id','time_ms']
 # Vectorized equality on event key + observable fields avoids Python loops
 # over millions of overlap rows while preserving NaN-aware duplicate semantics.
 unique_observed=df.drop_duplicates(keys+feedback,keep='first')
 conflicting=unique_observed.loc[unique_observed.duplicated(keys,keep=False),keys].drop_duplicates()
 conflicts=list(conflicting.itertuples(index=False,name=None))
 n=len(df)
 if conflicts:
  bad=pd.MultiIndex.from_tuples(conflicts,names=keys)
  df=df.loc[~pd.MultiIndex.from_frame(df[keys]).isin(bad)].copy()
 conflict_rows=n-len(df)
 df=df.drop_duplicates(keys,keep='first').copy()
 return df,{'input_rows':n,'conflicting_event_keys_excluded':len(conflicts),
  'conflicting_rows_excluded':conflict_rows,'duplicate_copies_removed':n-conflict_rows-len(df)}

def strict_history_positions(times,target_time,limit=512):
 end=int(np.searchsorted(times,target_time,side='left'))
 return max(0,end-limit),end

def source_key(domain,user,video,timestamp):
 return f'{domain}:{int(user)}:{int(video)}:{int(timestamp)}'

def balanced_pool(df,labels,desired,used,max_per_user=12):
 """Cap user/task contribution; prioritize long available history then seed hash."""
 choices=[]; capacities={}; users=Counter()
 for label in range(len(desired)):
  valid=df[(labels==label)&(~df.index.isin(used))].copy()
  capacities[str(label)]=int(len(valid))
  valid['_tie']=pd.util.hash_pandas_object(valid[['user_id','video_id','time_ms']],index=False).to_numpy(dtype='uint64')
  valid=valid.sort_values(['history_count','_tie'],ascending=[False,True],kind='stable')
  selected=[]
  for idx,r in valid.iterrows():
   u=int(r.user_id)
   if users[u]>=max_per_user:continue
   users[u]+=1;selected.append(int(idx));used.add(int(idx))
   if len(selected)>=desired[label]:break
  choices.extend((i,label) for i in selected)
 return choices,capacities

def item_text(row,items):
 vid=int(row.video_id);parts=[f'video={vid}',f'duration_ms={int(row.duration_ms)}']
 if vid in items:
  for key,value in items[vid].items():
   if value not in ('',None):parts.append(f'{key}={value}')
 return '; '.join(parts)

def history_line(domain,row,items):
 if domain=='kuairec':
  fb={'playback_ms':int(row.play_time_ms),'watch_ratio':float(row.watch_ratio)}
 else:
  fb={key:int(getattr(row,key)) for key in RAW_FB}
 payload={'time_ms':int(row.time_ms),'video':item_text(row,items),'past_feedback':fb}
 if domain=='kuairand':payload.update(tab=int(row.tab),random_exposure=int(row.is_rand))
 return json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False)

def build_candidates(domain,df,items,targets,sources,proof,quotas):
 out=OUT/domain;out.mkdir(parents=True,exist_ok=True)
 df=df.sort_values(['user_id','time_ms','video_id'],kind='stable').reset_index(drop=True)
 grouped={int(u):(g.index.to_numpy(),g.time_ms.to_numpy()) for u,g in df.groupby('user_id',sort=False)}
 counts=np.empty(len(df),dtype=np.int64)
 for ix,times in grouped.values():counts[ix]=np.searchsorted(times,times,side='left')
 df['history_count']=counts
 eligible=df[targets(df)&(df.history_count>=51)].copy()
 capacities={};selected=[];used=set()
 for task,per_class in quotas.items():
  labels=eligible.watch_ratio.map(ratio_label) if task=='watch_ratio' else eligible[TASKS[task][0]]
  desired=[int(np.ceil(per_class*1.5))]*(6 if task=='watch_ratio' else 2)
  rows,cap=balanced_pool(eligible,labels,desired,used,max_per_user=12)
  capacities[task]={'available_by_label':cap,'final_requested_per_label':per_class,
    'candidate_requested_by_label':desired,'candidate_selected_by_label':dict(Counter(str(y) for _,y in rows))}
  selected.extend((i,task,y) for i,y in rows)
 dump(out/'capacity.json',capacities)
 print(json.dumps({'domain':domain,'capacity':capacities}),flush=True)
 hist_cache={};serialized_rows={};history_stats=[];target_ids=set();sample_users=Counter()
 path=out/'candidates.jsonl';tmp=path.with_suffix('.jsonl.part')
 with tmp.open('w') as f:
  for index,task,label in selected:
   row=df.loc[index];uid=int(row.user_id);ix,times=grouped[uid]
   lo,hi=strict_history_positions(times,int(row.time_ms))
   hist_ix=ix[lo:hi]
   history=[];history_ids=[];history_times=[];history_raw_rows=[]
   for hi_idx in hist_ix:
    hi_idx=int(hi_idx)
    if hi_idx not in serialized_rows:
     hrow=df.loc[hi_idx]
     serialized_rows[hi_idx]=(history_line(domain,hrow,items),source_key(domain,hrow.user_id,hrow.video_id,hrow.time_ms),int(hrow.time_ms),str(hrow.source_file),int(hrow.source_row))
    line,key,ts,sf,sr=serialized_rows[hi_idx]
    history.append(line);history_ids.append(key);history_times.append(ts);history_raw_rows.append([sf,sr])
   target_id=source_key(domain,uid,row.video_id,row.time_ms)
   assert target_id not in target_ids and target_id not in history_ids
   assert history_times and max(history_times)<int(row.time_ms)
   target_ids.add(target_id);sample_users[uid]+=1
   options=RATIO_OPTIONS if task=='watch_ratio' else ['No','Yes']
   if task=='watch_ratio':question="Predict this user's playback/duration ratio for the candidate video. Select the most likely interval."
   else:question="Using the user's past behavior and the candidate content, will this user "+TASKS[task][1]+'?'
   prefix=(f'Dataset: {domain}. Predict a future response using strictly earlier interactions. '
     'History is in chronological order, oldest first; each feedback belongs only to its own past video. '
     'Captions and category names are original content metadata; numerical item/tag IDs are anonymized.\n'
     f'Candidate video: {item_text(row,items)}')
   if domain=='kuairand':
    prefix+=f'; tab={int(row.tab)}; random_exposure=1. '
    prefix+='The tab is an anonymized feed scenario; its UI layout mapping is not supplied. The is_click field means click in two-column UI or valid_play in single-column UI, not pure clicking.'
   result={'id':f'{target_id}:{task}','domain':domain,'task':task,'user_id':str(uid),
    'context_prefix':prefix,'history_lines':history,'question':question,'options':options,
    'label':int(label),'option_values':list(range(len(options))),'ordered':True,
    'metadata':{'target_source_id':target_id,'target_timestamp':int(row.time_ms),
     'target_source_file':str(row.source_file),'target_source_row':int(row.source_row),
     'target_video_id':int(row.video_id),'target_is_rand':int(row.is_rand) if domain=='kuairand' else None,
     'history_original_count':int(row.history_count),'history_provided_count':len(history),
     'history_source_ids':history_ids,'history_timestamps':history_times,'history_source_rows':history_raw_rows,
     'source_files':sources,'semantic_domain':'Kuaishou same-platform transfer; not a new-platform dataset',
     'source_target_raw_feedback':{'watch_ratio':float(row.watch_ratio),'play_time_ms':int(row.play_time_ms),'duration_ms':int(row.duration_ms),**({k:int(row[k]) for k in RAW_FB if k!='play_time_ms'} if domain=='kuairand' else {})}}}
   f.write(json.dumps(result,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
   history_stats.append(len(history))
 tmp.replace(path)
 proof.update({'status':'CANDIDATES_READY','domain':domain,'created_at':datetime.now(timezone.utc).isoformat(),
  'unique_candidate_targets':len(target_ids),'candidate_rows':len(selected),'candidate_users':len(sample_users),
  'max_candidates_per_user_all_tasks':max(sample_users.values(),default=0),'per_user_per_task_cap':12,
  'eligibility':'strictly >=51 earlier observed interactions; only past timestamps, ties excluded',
  'history_format':'most recent <=512 complete events, chronological; parent chooses whole recent rows using actual tokenizer',
  'provided_history_min':min(history_stats,default=0),'provided_history_max':max(history_stats,default=0),
  'target_content_whitelist':['video_id','duration_ms','caption','cover','category','author_id','tag','tab','is_rand'],
  'forbidden_target_inputs':['target feedback','future history','user summary statistics','item daily/monthly feedback statistics'],
  'content_string_limit_chars':384,'source_files':{s:sha(ROOT/s) for s in sources},
  'candidate_sha256':sha(path),'capacity':capacities,
  'selection_note':'Label-balanced diagnostic, not natural-frequency/calibration benchmark. Selection does not use model outputs.',
  'current_model_training_provenance':'Fresh original Decider v8 then KuaiSAR + MovieLens + MMLU only. KuaiRand was used in older abandoned Laya experiments; target dates after Apr29 avoid those temporal-train targets. No claim about original v8 pretraining contamination.'})
 dump(out/'source_protocol.json',proof)
 print(json.dumps({'event':'complete','domain':domain,'candidates':len(selected),'users':len(sample_users),'sha256':proof['candidate_sha256']}),flush=True)


def load_kuairec():
 base=ROOT/'data/raw/KuaiRec/data';files=[base/'big_matrix.csv',base/'small_matrix.csv']
 if not all(p.exists() for p in files):raise FileNotFoundError(files)
 frames=[];source_rows={}
 for p in files:
  x=pd.read_csv(p,usecols=['user_id','video_id','play_duration','video_duration','timestamp','watch_ratio'])
  x['source_row']=np.arange(len(x),dtype=np.int64);x['source_file']=str(p.relative_to(ROOT))
  x['_small']=p.name=='small_matrix.csv';source_rows[p.name]=len(x);frames.append(x)
 df=pd.concat(frames,ignore_index=True);n=len(df)
 valid=np.isfinite(df.timestamp)&np.isfinite(df.watch_ratio)&(df.timestamp>0)&(df.video_duration>0)&(df.play_duration>=0)&(df.watch_ratio>=0)
 df=df.loc[valid].copy();df['time_ms']=np.rint(df.timestamp*1000).astype('int64')
 df=df.rename(columns={'play_duration':'play_time_ms','video_duration':'duration_ms'})
 # Preserve small-matrix membership even if its event duplicates a big-matrix row.
 skeys=pd.MultiIndex.from_frame(df.loc[df._small,['user_id','video_id','time_ms']])
 df,audit=canonical_deduplicate(df,['play_time_ms','duration_ms','watch_ratio'])
 df['_small']=pd.MultiIndex.from_frame(df[['user_id','video_id','time_ms']]).isin(skeys)
 derived=df.play_time_ms/df.duration_ms
 consistent=np.isclose(derived,df.watch_ratio,atol=1e-5,rtol=1e-5)
 ratio_inconsistencies=int((~consistent).sum());df=df.loc[consistent].copy()
 cap=base/'kuairec_caption_category.csv'
 parsed=[];caption_bad_lines=0
 with cap.open() as f:
  header=next(csv.reader([next(f)]))
  for line in f:
   try:
    r=next(csv.reader([line],strict=True))
    assert len(r)==10
    for k in [0,4,6,8]:int(r[k])
    parsed.append(r)
   except (csv.Error,ValueError,AssertionError):caption_bad_lines+=1
 captions=pd.DataFrame(parsed,columns=header);captions['video_id']=captions.video_id.astype(int)
 assert not captions.video_id.duplicated().any()
 items={}
 for r in captions.to_dict('records'):
  cat='/'.join(clean_text(r.get(c,'')) for c in ['first_level_category_name','second_level_category_name','third_level_category_name'])
  items[int(r['video_id'])]={'caption':clean_text(r.get('caption','')),'cover':clean_text(r.get('manual_cover_text','')),'category':cat}
 proof={'official_sources':['https://github.com/chongminggao/KuaiRec','https://zenodo.org/records/18164998'],
  'source_row_counts':source_rows,'invalid_source_rows':n-int(valid.sum()),'deduplication':audit,
  'excluded_ratio_duration_inconsistency_rows':ratio_inconsistencies,'ratio_consistency_tolerance':{'atol':1e-5,'rtol':1e-5},
  'target_policy':'small_matrix observed interactions only; history is deduplicated union of big+small strictly earlier',
  'rating_semantics':'Observed playback/video_duration, six original KuaiSAR bins; ordinal values are bin indices, not 1-5 star ratings',
  'metadata_coverage_video_ids':len(items),'caption_bad_physical_lines_excluded':caption_bad_lines,'no_like_label':'KuaiRec has no actual like label; none synthesized',
  'time_period':'2020; current KuaiSAR training events are 2023, hence no identical source events'}
 sources=[str(p.relative_to(ROOT)) for p in [*files,cap]]
 build_candidates('kuairec',df,items,lambda x:x._small,sources,proof,{'watch_ratio':800})


def load_kuairand():
 base=ROOT/'data/raw/KuaiRand-1K/data';files=sorted(base.glob('log*.csv'))
 if len(files)!=3:raise FileNotFoundError('Expected three 1K logs')
 frames=[];counts={}
 cols=['user_id','video_id','time_ms','duration_ms','is_rand','tab']+RAW_FB
 for p in files:
  x=pd.read_csv(p,usecols=cols);x['source_row']=np.arange(len(x),dtype=np.int64);x['source_file']=str(p.relative_to(ROOT));counts[p.name]=len(x);frames.append(x)
 df=pd.concat(frames,ignore_index=True);n=len(df)
 valid=(df.time_ms>0)&(df.duration_ms>0)&(df.play_time_ms>=0)
 for c in RAW_FB:
  if c not in ['play_time_ms','profile_stay_time','comment_stay_time']:valid&=df[c].isin([0,1])
 df=df.loc[valid].copy();df,audit=canonical_deduplicate(df,['duration_ms','is_rand','tab',*RAW_FB])
 df['watch_ratio']=df.play_time_ms/df.duration_ms
 df['complete_view']=(df.play_time_ms>=df.duration_ms).astype('int8')
 df['short_view']=(df.play_time_ms<df.duration_ms.clip(upper=3000)).astype('int8')
 features=base/'video_features_basic_1k.csv';items={}
 needed=set(df.video_id.unique())
 for chunk in pd.read_csv(features,chunksize=200000):
  for r in chunk[chunk.video_id.isin(needed)].to_dict('records'):
   items[int(r['video_id'])]={'author_id':int(r['author_id']),'tag':clean_text(r.get('tag',''))}
 # 1K uses a separate re-indexed ID space; never join semantic text by raw ID.
 # Derive a one-to-one mapping for the random pool using all 11 released
 # basic video attributes. Ambiguous or unmatched mappings fail closed.
 prefix=ROOT/'data/raw/KuaiRand-1K/captions_random_pool.csv';captions=pd.read_csv(prefix)
 captions['duration']=pd.to_numeric(captions['duration'],errors='coerce')
 pure_file=ROOT/'data/raw/KuaiRand-Pure/data/video_features_basic_pure.csv'
 pure=pd.read_csv(pure_file)
 one_k_pool=pd.read_csv(features,nrows=7388)
 match_cols=[c for c in pure.columns if c!='video_id']
 if pure.duplicated(match_cols).any() or one_k_pool.duplicated(match_cols).any():raise ValueError('Ambiguous video metadata mapping')
 mapping=one_k_pool.merge(pure,on=match_cols,suffixes=('_1k','_pure'),validate='one_to_one')
 if len(mapping)!=7388:raise ValueError('Incomplete random pool ID mapping')
 join=mapping.merge(captions,left_on='video_id_pure',right_on='final_video_id',validate='one_to_one')
 duration_valid=join.duration.notna()
 agreement=float(np.isclose(join.loc[duration_valid,'video_duration'],join.loc[duration_valid,'duration'],atol=1,rtol=0).mean())
 if agreement<.999 or len(join)!=7388:raise ValueError(f'Caption mapping validation failed: {agreement}')
 for r in join.to_dict('records'):
  vid=int(r['video_id_1k'])
  if vid in items:items[vid].update(caption=clean_text(r.get('caption','')),cover=clean_text(r.get('show_cover_text','')))
 mapping_path=OUT/'kuairand'/'video_id_mapping.csv';mapping_path.parent.mkdir(parents=True,exist_ok=True)
 mapping[['video_id_1k','video_id_pure']].to_csv(mapping_path,index=False)
 proof={'official_sources':['https://kuairand.com/','https://zenodo.org/records/10439422','https://zenodo.org/records/18159199'],
  'source_row_counts':counts,'invalid_source_rows':n-int(valid.sum()),'deduplication':audit,
  'target_policy':'is_rand == 1; timestamp >= 2022-04-30 00:00 Asia/Shanghai; excludes former Laya temporal training period',
  'history_policy':'Complete provided 1K standard+random logs before target; no Pure-only history restriction',
  'caption_id_join_validation_rows':len(join),'caption_duration_agreement':agreement,
  'caption_rows_numeric_duration':int(duration_valid.sum()),'caption_rows_missing_or_malformed_duration':int((~duration_valid).sum()),
  'caption_mapping':'Exact unique match on all 11 basic video fields; 1K ID -> Pure/global ID, then caption join',
  'caption_mapping_file':str(mapping_path.relative_to(ROOT)),'caption_mapping_sha256':sha(mapping_path),
  'metadata_limitations':'Content captions available for random item pool; remaining historical videos retain author, tags, duration. Monthly statistics excluded.',
  'click_semantics':'is_click = click (two-column UI) OR valid_play (single-column UI), per official documentation; tab-to-UI mapping not supplied',
  'time_period':'April-May 2022 vs current KuaiSAR training May-June2023; no identical source events',
  'binary_metrics_note':'Report click_or_valid_play, never rename as literal click'}
 sources=[str(p.relative_to(ROOT)) for p in [*files,features,prefix,pure_file]]
 build_candidates('kuairand',df,items,lambda x:(x.is_rand==1)&(x.time_ms>=1651248000000),sources,proof,
  {'like':100,'watch_ratio':100,'click_or_valid_play':400,'long_view':400,'complete_view':400,'short_view':400})


COMPACT_COLUMNS={
 'kuairec':(['time_ms','video','past_feedback'],['playback_ms','watch_ratio']),
 'kuairand':(['time_ms','video','past_feedback','tab','random_exposure'],RAW_FB),
}

def compact_history_line(domain,line):
 cols,fb_cols=COMPACT_COLUMNS[domain];original=json.loads(line)
 if set(original)!=set(cols) or set(original['past_feedback'])!=set(fb_cols):raise ValueError('Unexpected history fields; refusing lossy compaction')
 result=[([original[c][k] for k in fb_cols] if c=='past_feedback' else original[c]) for c in cols]
 restored={c:({k:result[i][j] for j,k in enumerate(fb_cols)} if c=='past_feedback' else result[i]) for i,c in enumerate(cols)}
 if restored!=original:raise ValueError('Compaction roundtrip changed an original value')
 return json.dumps(result,ensure_ascii=False,separators=(',',':'),allow_nan=False)

def compact_candidates(domain):
 src=OUT/domain;dest=OUT/(domain+'_compact');dest.mkdir(parents=True,exist_ok=True)
 original=src/'candidates.jsonl';source_sha=sha(original);raw_audit=src/'candidate_audit.json'
 if not raw_audit.exists() or json.loads(raw_audit.read_text())['status']!='PASS':raise ValueError('Raw candidate audit must pass first')
 target=dest/'candidates.jsonl'
 if target.exists():raise FileExistsError('Immutable compact candidates already exist')
 cols,fb_cols=COMPACT_COLUMNS[domain]
 schema=('\nHistory row schema (all rows use these fixed columns): '+json.dumps(cols,separators=(',',':'))+
  '. The past_feedback column is a fixed-column array: '+json.dumps(fb_cols,separators=(',',':'))+
  '. time_ms is the interaction Unix timestamp in milliseconds. Each video string describes only that historical video. '
  'Playback/duration values are milliseconds; watch_ratio is playback divided by duration. '
  'Binary feedback flags are 0=no and 1=yes. Profile/comment dwell retain raw dataset units. '
  'tab is the anonymized feed scenario and random_exposure records the historical exposure policy where present. '
  'Every value is an observed past value; no feedback belongs to the target video.')
 n=0;history_rows=0
 with original.open() as source,target.with_suffix('.jsonl.part').open('w') as out:
  for line in source:
   row=json.loads(line);row['history_lines']=[compact_history_line(domain,x) for x in row['history_lines']]
   row['context_prefix']+=schema
   out.write(json.dumps(row,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
   n+=1;history_rows+=len(row['history_lines'])
 assert sha(original)==source_sha
 target.with_suffix('.jsonl.part').replace(target)
 protocol=json.loads((src/'source_protocol.json').read_text())
 protocol.update(candidate_sha256=sha(target),history_format='Lossless fixed-column arrays; most recent <=512 complete past events, oldest to newest',
  compact_columns=cols,compact_feedback_columns=fb_cols,original_candidates={'path':str(original.resolve()),'sha256':source_sha},
  original_protocol_sha256=sha(src/'source_protocol.json'),original_raw_audit_sha256=sha(raw_audit))
 dump(dest/'source_protocol.json',protocol)
 audit={'status':'PASS','candidate_rows':n,'all_history_lines_roundtrip_verified':history_rows,
  'only_transformation':'All history object fields preserved in fixed-column arrays; shared schema appended to context_prefix; all other candidate fields unchanged',
  'source_candidates_sha256':source_sha,'compact_candidates_sha256':sha(target),
  'raw_source_audit_path':str(raw_audit.resolve()),'raw_source_audit_sha256':sha(raw_audit),
  'raw_source_audit_status':'PASS','candidate_builder_sha256':sha(Path(__file__)),
  'candidate_sha256':sha(target),'source_files':{str((ROOT/p).resolve()):v for p,v in protocol['source_files'].items()},
  'parent_candidate_sha256':source_sha,'parent_candidate_audit_sha256':sha(raw_audit),
  'parent_source_protocol_sha256':sha(src/'source_protocol.json')}
 dump(dest/'candidate_audit.json',audit)
 dump(dest/'capacity.json',json.loads((src/'capacity.json').read_text()))
 print(json.dumps({'compact_complete':domain,'rows':n,'history_rows':history_rows,'sha256':audit['compact_candidates_sha256']}),flush=True)


def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['kuairec','kuairand','both'],default='both');p.add_argument('--compact',action='store_true');a=p.parse_args()
 if a.compact:
  for domain in (['kuairec','kuairand'] if a.dataset=='both' else [a.dataset]):compact_candidates(domain)
  return
 if a.dataset in ['kuairec','both']:load_kuairec()
 if a.dataset in ['kuairand','both']:load_kuairand()
if __name__=='__main__':main()
