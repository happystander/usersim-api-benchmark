"""Full chronological KuaiRand-Pure split, stored without duplicated history text."""
import _bootstrap
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from laya_usersim.schema import BINARY, ORDINAL, QUESTIONS


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='data/processed/kuairand_temporal_v1')
    parser.add_argument('--history',type=int,default=64)
    args=parser.parse_args()
    out=Path(args.out)
    if out.exists(): raise FileExistsError('Use a new split directory')
    out.mkdir(parents=True)
    base=Path('data/raw/KuaiRand-Pure/data')
    fields=['user_id','video_id','time_ms','date','tab','is_rand','duration_ms']+[v[0] for v in BINARY.values() if not v[0].startswith('derived_')]+[v[0] for v in ORDINAL.values() if not v[0].startswith('derived_')]
    frames=[];sources={}
    for path in sorted(base.glob('log*.csv')):
        frame=pd.read_csv(path,usecols=fields);frames.append(frame)
        sources[path.name]={'n':len(frame),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    df=pd.concat(frames,ignore_index=True)
    timestamp_date=pd.to_datetime(df.time_ms,unit='ms',utc=True).dt.tz_convert('Asia/Shanghai').dt.strftime('%Y%m%d').astype(np.int32)
    date_mismatches=int((df.date!=timestamp_date).sum())
    df['date']=timestamp_date
    duplicate=df.duplicated(['user_id','video_id','time_ms','tab'],keep=False)
    excluded_duplicates=int(duplicate.sum())
    df=df[~duplicate].sort_values(['user_id','time_ms','video_id'],kind='stable').reset_index(drop=True)
    valid=(df.duration_ms>0)&(df.play_time_ms>=0)
    df['derived_complete']=(df.play_time_ms>=df.duration_ms).astype(float).where(valid)
    df['derived_short']=(df.play_time_ms<df.duration_ms.clip(upper=3000)).astype(float).where(valid)
    df['derived_over_duration']=(df.play_time_ms>df.duration_ms).astype(float).where(valid)
    df['derived_watch_ratio']=(df.play_time_ms/df.duration_ms).where(valid)
    keys=list(QUESTIONS);feedback=[];labels=[]
    for key in keys:
        definition=BINARY.get(key,ORDINAL.get(key));values=df[definition[0]].to_numpy(dtype=np.float64)
        feedback.append(values)
        if key in BINARY:
            lab=np.where(np.isin(values,[0,1]),values,-1).astype(np.int8)
        else:
            bounds=ORDINAL[key][1];lab=(1+np.searchsorted(np.asarray(bounds[1:]),values,side='right')).astype(np.int8)
            lab[values==0]=0;lab[(values<0)|~np.isfinite(values)]=-1
        labels.append(lab)
    feedback=np.stack(feedback,axis=1);labels=np.stack(labels,axis=1)
    for key,dtype in [('user_id',np.int32),('video_id',np.int32),('time_ms',np.int64),('date',np.int32),('tab',np.int8)]:
        np.save(out/(key+'.npy'),df[key].to_numpy(dtype=dtype))
    np.save(out/'feedback.npy',feedback);np.save(out/'labels.npy',labels)
    caps=pd.read_csv('data/raw/captions_prefix.csv').fillna({'caption':'','show_cover_text':''})
    caps['duration']=pd.to_numeric(caps.duration,errors='coerce')
    basic=pd.read_csv(base/'video_features_basic_pure.csv')
    joined=basic.merge(caps,left_on='video_id',right_on='final_video_id',how='left',validate='one_to_one')
    durations=joined[['video_duration','duration']].dropna()
    assert joined.final_video_id.notna().all() and ((durations.video_duration-durations.duration).abs()<1).all()
    items={str(int(r.video_id)):{'video_id':int(r.video_id),'title':str(r.show_cover_text),'description':str(r.caption),'duration_ms':float(r.video_duration) if pd.notna(r.video_duration) else None,'tag_ids':str(r.tag) if pd.notna(r.tag) else ''} for r in joined.itertuples()}
    (out/'items.json').write_text(json.dumps(items,ensure_ascii=False,allow_nan=False))
    # Within-user timestamp ties never become one another's history.
    dates=df.date.to_numpy();times=df.time_ms.to_numpy();uids=df.user_id.to_numpy();random_mask=df.is_rand.to_numpy()==1
    boundaries=np.r_[0,np.flatnonzero(uids[1:]!=uids[:-1])+1,len(df)]
    split_specs={'train':(20220422,20220429,None),'validation':(20220429,20220430,20220429),'calibration':(20220430,20220501,20220430),'test':(20220501,20220509,20220501)}
    buffers={k:[] for k in split_specs}
    for lo,hi in zip(boundaries[:-1],boundaries[1:]):
        local_dates=dates[lo:hi];local_times=times[lo:hi]
        for split,(start,stop,history_cutoff) in split_specs.items():
            candidates=np.flatnonzero(random_mask[lo:hi]&(local_dates>=start)&(local_dates<stop))+lo
            if not len(candidates):continue
            if history_cutoff is None: ends=lo+np.searchsorted(local_times,times[candidates],side='left')
            else:ends=np.full(len(candidates),lo+np.searchsorted(local_dates,history_cutoff,side='left'),dtype=np.int64)
            good=ends-lo>=5;candidates=candidates[good];ends=ends[good]
            if not len(candidates):continue
            starts=np.maximum(lo,ends-args.history)
            assert (times[ends-1]<times[candidates]).all()
            assert (uids[starts]==uids[candidates]).all()
            buffers[split].append(np.stack([candidates,starts,ends],axis=1).astype(np.int32))
    manifest={'dataset':'KuaiRand-Pure','seed':42,'target_policy':'observed random exposures only; no class balancing','history_max':args.history,'min_history':5,'timestamp_timezone':'Asia/Shanghai','source_date_disagreements':date_mismatches,'excluded_duplicate_event_rows':excluded_duplicates,'action_keys':keys,'source_files':sources,'splits':{},'limitations':['Pure drops exposures outside candidate pool','Held-out history frozen before its split; no within-test feedback in inputs','Previously inspected zero-shot pilot overlaps later dates; test is held out from fitting, not a newly collected unseen benchmark','Profile/comment dwell units remain unspecified dataset units']}
    all_indices=[]
    for split,parts in buffers.items():
        targets=np.concatenate(parts);targets=targets[np.argsort(times[targets[:,0]],kind='stable')]
        np.save(out/(split+'_targets.npy'),targets);idx=targets[:,0];all_indices.append(idx)
        pairs=np.stack(np.nonzero(labels[idx]>=0),axis=1).astype(np.int32)
        np.save(out/(split+'_pairs.npy'),pairs)
        counts={key:{'valid':int((labels[idx,j]>=0).sum()),'class_counts':np.bincount(labels[idx,j][labels[idx,j]>=0],minlength=2 if key in BINARY else len(ORDINAL[key][2])).tolist()} for j,key in enumerate(keys)}
        manifest['splits'][split]={'n_exposures':len(targets),'n_questions':len(pairs),'date_min':int(dates[idx].min()),'date_max':int(dates[idx].max()),'time_min':int(times[idx].min()),'time_max':int(times[idx].max()),'history_cutoff_exclusive':split_specs[split][2],'labels':counts,'targets_sha256':hashlib.sha256((out/(split+'_targets.npy')).read_bytes()).hexdigest()}
        print(split,manifest['splits'][split]['n_exposures'],len(pairs),flush=True)
    assert len(np.unique(np.concatenate(all_indices)))==sum(map(len,all_indices))
    names=list(split_specs)
    for a,b in zip(names[:-1],names[1:]):assert manifest['splits'][a]['time_max']<manifest['splits'][b]['time_min']
    (out/'questions.json').write_text(json.dumps(QUESTIONS,indent=2))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Full chronological split and per-label counts saved:',out,flush=True)


if __name__=='__main__':main()
