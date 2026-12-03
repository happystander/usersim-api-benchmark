#!/usr/bin/env python3
"""CPU-only native-length matched Tenrec cohort; do not modify old data."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import sys,json,csv,hashlib,collections,random,multiprocessing,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from prepare_usersim_tenrec_ood import read_rows,candidate,sha256,TASKS
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw/Tenrec/QB-video.csv'
OUT=ROOT/'data/processed/decider_usersim_ood4_20261009/tenrec_matched'
H={};TOKENIZER=None;SHA=None

def init_worker():
 global TOKENIZER
 from transformers import AutoTokenizer
 TOKENIZER=AutoTokenizer.from_pretrained(ROOT/'data/models/decider_2b_v8',local_files_only=True)

def pack(x):
 from usersim_ood4_common import pack_candidate
 task,u,j=x
 row=candidate(H[u][j],H[u][:j],task,str(RAW),SHA,600)
 _,m=pack_candidate(row,TOKENIZER,10000)
 return {'task':task,'user':u,'position':j,'label':row['label'],'source_order':H[u][j]['source_order'],'history':m['history_kept_count'],'tokens':m['n_tokens'],'input_ids_sha256':m['input_ids_sha256']}

def sample_pool():
 buckets=collections.defaultdict(list)
 for u,h in H.items():
  for j in range(51,len(h)):
   r=h[j]
   for t in TASKS:
    if r[t] and t in ('share','follow'):
     buckets[t,1,'all'].append((t,u,j));continue
    # Exact raw history counts below the native context ceiling; one broad long bucket.
    b=j if j<=430 else 431
    buckets[t,r[t],b].append((t,u,j))
 rng=random.Random(20261009);result=[]
 for (t,y,b),lst in sorted(buckets.items(),key=lambda x:str(x[0])):
  if b=='all':result.extend(lst);continue
  rng.shuffle(lst)
  limit=1800 if b==431 else (10 if not y else 5)
  per=collections.Counter();chosen=[]
  for x in lst:
   if per[x[1]]>=4:continue
   chosen.append(x);per[x[1]]+=1
   if len(chosen)>=limit:break
  result.extend(chosen)
 return result

def auc(items,key):
 from scipy.stats import rankdata
 import numpy as np
 y=np.array([r['label']for r in items]);x=np.array([r[key]for r in items]);rank=rankdata(x);n1=y.sum();n0=len(y)-n1
 return float((rank[y==1].sum()-n1*(n1+1)/2)/(n1*n0))

def select_task(rows,n=300,cap=3,width=1):
 buckets=collections.defaultdict(lambda:{0:[],1:[]})
 for r in rows:
  if r['history']>=51:buckets[r['history']//width][r['label']].append(r)
 used=collections.Counter();selected=[];pairs=[]
 for b,d in sorted(buckets.items(),reverse=True):
  # Favor different users and minimal within-bin history/token difference.
  for y in (0,1):
   d[y].sort(key=lambda r:(r['history'],r['tokens'],r['source_order']),reverse=True)
  while len(selected)<2*n:
   p=next((r for r in d[1] if used[r['user']]<cap),None)
   if p is None:break
   neg=[r for r in d[0] if used[r['user']]<cap-(r['user']==p['user'])]
   if not neg:break
   q=min(neg,key=lambda r:(abs(r['history']-p['history']),abs(r['tokens']-p['tokens']),used[r['user']],r['source_order']))
   selected.extend([p,q]);used[p['user']]+=1;used[q['user']]+=1;d[1].remove(p);d[0].remove(q)
   pairs.append({'positive_source_order':p['source_order'],'negative_source_order':q['source_order'],'positive_history':p['history'],'negative_history':q['history'],'positive_tokens':p['tokens'],'negative_tokens':q['tokens']})
  if len(selected)>=2*n:break
 return selected,pairs

def main():
 global H,SHA
 OUT.mkdir(parents=True,exist_ok=True);SHA=sha256(RAW)
 for r in read_rows(RAW):H.setdefault(r['user_id'],[]).append(r)
 print(json.dumps({'event':'raw_loaded','users':len(H)}),flush=True)
 spool=OUT/'packed_pool.jsonl'
 if spool.exists():
  packed=[json.loads(l)for l in spool.open()];print(json.dumps({'event':'packed_pool_reused','n':len(packed)}),flush=True)
 else:
  work=sample_pool();print(json.dumps({'event':'packing_start','n':len(work)}),flush=True)
  with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork'),initializer=init_worker)as pool, spool.with_suffix('.jsonl.tmp').open('w')as f:
   packed=[]
   for i,r in enumerate(pool.map(pack,work,chunksize=8),1):
    packed.append(r);f.write(json.dumps(r)+'\n')
    if i%256==0:print(json.dumps({'event':'packed','n':i,'total':len(work)}),flush=True)
  spool.with_suffix('.jsonl.tmp').rename(spool)
 chosen=[];pairing={};diagnostics={}
 for t in TASKS:
  rr=[r for r in packed if r['task']==t];solution=None
  for width in (1,2,5):
   for cap in (3,5):
    ss,pp=select_task(rr,300,cap,width)
    print(json.dumps({'event':'selection_attempt','task':t,'width':width,'cap':cap,'n':len(ss),'history_auc':auc(ss,'history')if ss else None}),flush=True)
    if len(ss)==600:
     solution=(ss,pp,width,cap);break
   if solution:break
  if not solution:raise RuntimeError('Insufficient matched capacity: '+t)
  ss,pp,width,cap=solution;chosen.extend(ss);pairing[t]=pp
  cc=collections.Counter(r['user']for r in ss)
  diagnostics[t]={'n':len(ss),'width':width,'max_user_task_cap':cap,'max_user_actual_count':max(cc.values()),'unique_users':len(cc),'history_auc':auc(ss,'history'),'tokens_auc':auc(ss,'tokens'),'history_bins_by_class':{str(y):dict(collections.Counter(str(r['history']//width)for r in ss if r['label']==y))for y in (0,1)},'per_class':{str(y):{'n':sum(r['label']==y for r in ss),'unique_users':len({r['user']for r in ss if r['label']==y}),'history_min':min(r['history']for r in ss if r['label']==y),'history_max':max(r['history']for r in ss if r['label']==y),'history_mean':sum(r['history']for r in ss if r['label']==y)/300,'tokens_mean':sum(r['tokens']for r in ss if r['label']==y)/300}for y in (0,1)}}
 dest=OUT/'candidates.jsonl'
 if dest.exists():raise FileExistsError(dest)
 with dest.open('x')as f:
  for r in sorted(chosen,key=lambda x:(x['task'],x['source_order'])):
   c=candidate(H[r['user']][r['position']],H[r['user']][:r['position']],r['task'],str(RAW),SHA,600)
   c['metadata']['selection_protocol']='native_history_matched_v1'
   c['metadata']['matched_history_count']=r['history'];c['metadata']['matched_n_tokens']=r['tokens'];c['metadata']['matched_input_ids_sha256']=r['input_ids_sha256']
   f.write(json.dumps(c,ensure_ascii=False,separators=(',',':'))+'\n')
 (OUT/'pairing.json').write_text(json.dumps(pairing,indent=2)+'\n')
 report={'status':'CANDIDATES_READY_WITH_SOURCE_LIMITATION','candidate_sha256':sha256(dest),'source_files':{str(RAW):SHA},'n':len(chosen),'quotas':{t:600 for t in TASKS},'diagnostics':diagnostics,'source_limitations':['Partial research mirror, not official full-file checksum verified','No timestamps; official within-user order claim applied to research mirror','No semantic content text'],'matching':'Actual native 10000-token visible counts; long common bins first; no artificial history crop; user/task cap applies across both GT classes'}
 (OUT/'candidate_report.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
