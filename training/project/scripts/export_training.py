"""Export proper temporal training pairs; never recycle held-out test labels."""
import _bootstrap
import argparse
import json
from pathlib import Path
import pandas as pd
from laya_usersim.schema import BINARY, ORDINAL, labels_from_row


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data/raw/KuaiRand-Pure/data')
    p.add_argument('--captions',default='data/raw/captions_prefix.csv')
    p.add_argument('--out',default='data/processed/kuairand_pilot/train.jsonl')
    p.add_argument('--size',type=int,default=2000)
    p.add_argument('--seed',type=int,default=43)
    a=p.parse_args()
    caps=pd.read_csv(a.captions).fillna({'caption':'','show_cover_text':''})
    basic=pd.read_csv(Path(a.data)/'video_features_basic_pure.csv')
    join=basic.merge(caps,left_on='video_id',right_on='final_video_id',validate='one_to_one')
    items={int(r.video_id):{'video_id':int(r.video_id),'title':str(r.show_cover_text),'description':str(r.caption),'duration_ms':float(r.video_duration) if pd.notna(r.video_duration) else None,'tag_ids':str(r.tag) if pd.notna(r.tag) else ''} for r in join.itertuples()}
    frames=[]
    for path in sorted(Path(a.data).glob('log*.csv')):
        df=pd.read_csv(path)
        frames.append(df[df.date<20220429])
    df=pd.concat(frames,ignore_index=True).sort_values(['time_ms','user_id','video_id'],kind='stable')
    dur_ok=(df.duration_ms>0)&(df.play_time_ms>=0)
    df['derived_complete']=(df.play_time_ms>=df.duration_ms).astype(float).where(dur_ok)
    df['derived_short']=(df.play_time_ms<df.duration_ms.clip(upper=3000)).astype(float).where(dur_ok)
    df['derived_over_duration']=(df.play_time_ms>df.duration_ms).astype(float).where(dur_ok)
    df['derived_watch_ratio']=(df.play_time_ms/df.duration_ms).where(dur_ok)
    before=df[df.date<20220422].groupby('user_id').size()
    pool=df[(df.date>=20220422)&(df.is_rand==1)&df.user_id.isin(before[before>=5].index)]
    targets=pool.sample(n=min(a.size,len(pool)),random_state=a.seed)
    users={uid:g for uid,g in df[df.user_id.isin(targets.user_id)].groupby('user_id')}
    output=Path(a.out);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w') as f:
        for r in targets.sort_values('time_ms').to_dict('records'):
            uid=int(r['user_id']);past=users[uid]
            past=past[past.time_ms<r['time_ms']].tail(64)
            history=[]
            for h in past.to_dict('records'):
                fb={k:int(h[col]) for k,(col,_) in BINARY.items() if h[col] in (0,1)}
                fb.update({k+'_raw':float(h[col]) for k,(col,_,_) in ORDINAL.items() if pd.notna(h[col])})
                history.append({'time_ms':int(h['time_ms']),'item':items[int(h['video_id'])],'feedback':fb})
            e={'event_id':f'train:{uid}:{int(r["time_ms"])}:{int(r["video_id"])}','user_id':uid,'time_ms':int(r['time_ms']),'date':int(r['date']),'tab':int(r['tab']),'candidate':items[int(r['video_id'])],'history':history,'labels':labels_from_row(r)}
            f.write(json.dumps(e,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({'output':str(output),'n':len(targets),'seed':a.seed,'dates':[int(targets.date.min()),int(targets.date.max())],'history':'strictly earlier, same user, last 64; incomplete Pure logs','trained':False},indent=2))


if __name__=='__main__':main()
