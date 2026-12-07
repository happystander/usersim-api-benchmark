#!/usr/bin/env python3
"""Frozen joint-RL4 native pointwise rating rewards. No observed target labels."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT=Path('/data2/lyq/laya_usersim/laya_usersim')
NEW=Path('/data3/lyq/wmg_rl_decider_20261027')
BASE=ROOT/'archives/l20_return_20261015/root/data/models/decider_2b_v8'
ADAPTER=ROOT/'runs/sidreasoner_joint_rl4_20261021_v2/train/checkpoints/step_00010360'
ADAPTER_SHA='94cad9a662e6dd5225d3cde8d85d32f3e25a0bb4e28e464be6538681a9d59014'
QUESTION="Based on this user's past ratings and the target item, which rating will the user give the target item?"
REGISTERED_INPUT=None
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'vendor/decider')]

def require(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def atomic(p,v):
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def load_engine():
    path=ROOT/'scripts/baselines/native_decider_adapter_v3.py'
    require(sha(path)=='ba2a56ae1478f2f27287ccf1524d59fcfd1fc15dedfd5571b75cad6ff084ce09','Native V3 changed')
    spec=importlib.util.spec_from_file_location('_wmg_private_native',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def gt_guard(event,args):
    if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
        path=Path(os.fsdecode(args[0])).resolve()
        forbidden_roots=(NEW/'data',ROOT/'data/raw',ROOT/'data/processed',Path('/data3/lyq/usersim_baselines_20261022/runs/data'))
        in_data=any(path.is_relative_to(root) for root in forbidden_roots)
        if path.name in ('labels.jsonl','golds.bin') or ('gold' in path.name and path.suffix=='.npy') or '/labels/' in str(path) or (in_data and path!=REGISTERED_INPUT):
            raise PermissionError('Reward worker forbids real target GT: '+str(path))

def validate_input(row):
    allowed={'schema','reward_uid','row_uid','domain','split','candidate_index','candidate','target_item',
        'history_lines','question','options','option_values','metadata_sanitized','context','context_prefix'}
    require(isinstance(row,dict) and not set(row)-allowed,'Unknown/possibly supervised reward-input columns')
    require(not {'correct_index','answer_index','target_rating','rating','label','label_index','gold','ground_truth'}.intersection(row),'Observed GT in reward input')
    uid=row.get('reward_uid');require(isinstance(uid,str) and uid,'Missing reward UID')
    candidate=row.get('candidate',row.get('target_item'))
    require(isinstance(candidate,dict) and candidate.get('item_id') and not set(candidate)-{'item_id','title','categories','attributes'},'Candidate must contain only registered static fields')
    attrs=candidate.get('attributes',{})
    require(isinstance(attrs,dict) and not set(attrs)-{'main_category','directors','starring','studio','authors'},'Unregistered candidate attributes')
    def check_static(v):
        if isinstance(v,dict):
            require(not {'rating','review','review_text','label','feedback','answer_index','correct_index','ground_truth','target_rating','score','gold','labels'}.intersection(v),'Nested target feedback in candidate')
            for child in v.values():check_static(child)
        elif isinstance(v,list):
            for child in v:check_static(child)
    check_static(candidate)
    require(not set(row.get('metadata_sanitized',{}))-{'history_sha256','catalog_sha256'},'Unexpected reward metadata')
    history=row['history_lines'];require(isinstance(history,list) and history and all(isinstance(x,str) for x in history),'Missing full visible history')
    require(row.get('options',['1','2','3','4','5'])==['1','2','3','4','5'],'Not the five-star task')
    prefix='Target item: '+json.dumps(candidate,ensure_ascii=False,separators=(',',':'))+"\nUser's prior interactions (oldest to newest):"
    if 'context_prefix' in row:
        supplied=row['context_prefix']
        require(isinstance(supplied,str) and supplied.endswith("\nUser's prior interactions (oldest to newest):") and supplied.startswith('Target item: '),'Wrong native context prefix')
        require(len(supplied.splitlines())==2,'Only target metadata and the fixed history header may occur in the prefix')
        require(json.loads(supplied.split('\n',1)[0][len('Target item: '):])==candidate,'Prefix target differs from registered candidate')
        prefix=supplied
    context=prefix+'\n'+'\n'.join(history)
    if 'context' in row:require(row['context']==context,'Reward context must match the canonical native rating view')
    return uid,context,candidate

class Canonical:
    def shuffle(self,values):pass
    def sample(self,*args):raise ValueError('Option subsampling forbidden')

def encode(row,tok,max_length):
    from decider.prompt import build,MAX_OPTIONS
    uid,context,candidate=validate_input(row)
    question=row.get('question',QUESTION)
    require(question==QUESTION,'Native rating instruction changed')
    q=SimpleNamespace(text=question,options=['1','2','3','4','5'],gold=0)
    length=len(tok.encode('Context:\n'+context,add_special_tokens=False))
    item=build(SimpleNamespace(context=context,qs=[q]),tok,rng=Canonical(),max_options=MAX_OPTIONS,max_ctx_tokens=length,layout='state_first',chat=None)
    require(item['perms']==[[0,1,2,3,4]] and item['golds']==[0] and item['nopts']==[5] and item['slots']==[len(item['ids'])-1],'Native slot/options changed')
    require(len(item['ids'])<=max_length,'Full history exceeds registered reward max_length: '+uid)
    return item,{'reward_uid':uid,'row_uid':row.get('row_uid',row.get('sample_id',uid.rsplit('::',1)[0])),
        'candidate_index':row.get('candidate_index'), 'candidate_item_id':candidate['item_id'],
        'input_sha256':digest(row),'history_sha256':digest(row['history_lines']),
        'native_ids_sha256':digest(item['ids']),'n_tokens':len(item['ids'])}

def check_record(r,meta,configsha):
    require(r.get('record_sha256')==digest({k:v for k,v in r.items() if k!='record_sha256'}),'Corrupt reward record')
    require(all(r.get(k)==v for k,v in meta.items()) and r['config_sha256']==configsha,'Recovered reward identity differs')
    z,p=r['logits'],r['probabilities'];require(len(z)==len(p)==5 and all(math.isfinite(v) for v in z+p),'Invalid rating vector')
    m=max(z);normal=math.fsum(math.exp(v-m) for v in z)
    require(all(math.isclose(a,math.exp(b-m)/normal,rel_tol=3e-6,abs_tol=3e-7) for a,b in zip(p,z)),'Rating softmax differs')
    require(r['reward_argmax_rating']==1+max(range(5),key=lambda i:z[i]),'Hard reward not rating argmax')
    require(math.isclose(r['expected_rating'],math.fsum((i+1)*v for i,v in enumerate(p)),rel_tol=2e-6),'Expected rating differs')

def main():
    global REGISTERED_INPUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',required=True);parser.add_argument('--out',required=True)
    parser.add_argument('--shard-index',type=int,required=True);parser.add_argument('--n-shards',type=int,default=3)
    parser.add_argument('--batch-rows',type=int,default=12);parser.add_argument('--batch-tokens',type=int,default=32768)
    parser.add_argument('--max-length',type=int,default=10000);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--limit',type=int,default=0);args=parser.parse_args()
    source=Path(args.inputs).resolve();out=Path(args.out).resolve()
    require(source.is_relative_to(NEW/'data') and source.name!='labels.jsonl','Reward input must be a new GT-free dataset')
    require(out.is_relative_to(NEW) and 0<=args.shard_index<args.n_shards,'Invalid reward output/shard')
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','');require(visible in ('0','3','6'),'One idle authorized physical GPU is required')
    apps=subprocess.run(['nvidia-smi','-i',visible,'--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
    require(not apps.stdout.strip(),'Authorized GPU has a compute process; do not displace it')
    memory=subprocess.run(['nvidia-smi','-i',visible,'--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    require(float(memory.stdout.strip())<512,'Authorized GPU is not idle')
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    REGISTERED_INPUT=source
    sys.addaudithook(gt_guard)
    import torch
    from transformers import AutoTokenizer
    engine=load_engine();common=engine.common
    lockpath=ROOT/'configs/decider_model_lock.json'
    base,_=common.model_identity(BASE,None,lockpath)
    seal=read(ADAPTER/'COMPLETE');cfg=read(ADAPTER/'run_config.json');progress=read(ADAPTER/'progress.json')
    require(seal['status']=='PASS' and progress['epoch']==4 and progress['update']==10360 and progress['epoch_endpoint'] is True,'Not the complete joint RL4 endpoint')
    require(sha(ADAPTER/'adapter_model.safetensors')==ADAPTER_SHA,'Joint RL4 weights changed')
    require(cfg.get('training_scope')=='joint_three_domains' and cfg.get('schema')=='sidreasoner_joint_rl_run_v1'
        and cfg.get('stage')=='sidreasoner_joint_tiger_prior_rl4_v1' and cfg.get('arm')=='tiltsoft'
        and cfg.get('objective_revision')=='tiger_prior_adaptive_exact_kl_tilt_v1'
        and cfg.get('production_result_eligible') is True and cfg.get('extra_kl')==.001,'Wrong joint source/objective')
    require(cfg['model_lock_sha256']==base['model_lock_sha256'] and all(base['files_sha256'].get(k)==v for k,v in cfg['base_files_sha256'].items()),'Adapter and measured base differ')
    for name,pin in seal['files_sha256'].items():
        if name in ('adapter_model.safetensors','adapter_config.json','run_config.json','progress.json'):
            require(sha(ADAPTER/name)==pin,'Changed measured checkpoint payload: '+name)
    ac=read(ADAPTER/'adapter_config.json')
    require(ac['peft_type']=='LORA' and ac['r']==16 and ac['lora_alpha']==32 and ac.get('bias')=='none' and not ac.get('modules_to_save'),'Wrong adapter structure')
    source_files=[Path(__file__).resolve(),Path(engine.__file__).resolve(),Path(common.__file__).resolve(),
        ROOT/'src/decider_usersim/runtime.py',ROOT/'vendor/decider/decider/model.py',ROOT/'vendor/decider/decider/prompt.py']
    config={'schema':'wmg_frozen_joint_rl4_rating_cache_v1','source':str(source),'source_sha256':sha(source),
        'base':base,'adapter_path':str(ADAPTER),'adapter_sha256':ADAPTER_SHA,'adapter_complete_sha256':sha(ADAPTER/'COMPLETE'),
        'script_sha256':sha(__file__),'native_engine_sha256':sha(engine.__file__),
        'shard_index':args.shard_index,'n_shards':args.n_shards,'batch_rows':args.batch_rows,'batch_tokens':args.batch_tokens,
        'max_length':args.max_length,'limit':args.limit,'temperature':1.,'main_reward':'argmax rating 1..5',
        'real_target_labels_read':False,'golds_forwarded':False,'production_result_eligible':args.limit==0,
        'source_files_sha256':{str(p):sha(p) for p in source_files}}
    configsha=digest(config)
    if (out/'run_config.json').exists():require(args.resume and read(out/'run_config.json')==config,'Reward recipe changed')
    else:atomic(out/'run_config.json',config)
    if (out/'COMPLETE').exists():
        previous=read(out/'COMPLETE')
        require(args.resume and previous['status']=='PASS' and previous['config_sha256']==configsha,'Completed reward identity differs')
        require(all(sha(out/name)==pin for name,pin in previous['files_sha256'].items()),'Completed reward payload changed')
        print(json.dumps({'status':'already_complete','n_rows':previous['n_rows']}),flush=True);return
    journal=out/'rewards.jsonl';recovered=[]
    if journal.exists():
        require(args.resume,'Existing reward output needs --resume');position=0
        with journal.open('rb+') as f:
            while True:
                line=f.readline()
                if not line:break
                if not line.endswith(b'\n'):f.truncate(position);break
                recovered.append(json.loads(line));position=f.tell()
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    model=None;done=0;seen=set();chunk=[];started=time.monotonic()
    def flush(handle):
        nonlocal model,done
        if not chunk:return
        if model is None:
            model,loading=common.load_model(BASE,ADAPTER)
            require(loading.get('adapter_tensors_exactly_verified')==372,'Adapter load not exact')
            model.requires_grad_(False);model.eval();model.to('cuda:0')
            atomic(out/'loading_info.json',loading)
        lengths=[len(x[0]['ids']) for x in chunk]
        def score(indices):
            batch=engine.native_batch([chunk[i][0] for i in indices],tok.pad_token_id,'cuda:0')
            with torch.inference_mode():logits=model.slot_logits(**batch).float()
            values=[]
            for i,z in zip(indices,logits):
                z=z[:5];p=z.softmax(-1);v=dict(chunk[i][1],config_sha256=configsha,
                    logits=z.cpu().tolist(),probabilities=p.cpu().tolist(),reward_argmax_rating=int(z.argmax())+1,
                    expected_rating=float((p*torch.arange(1,6,device=p.device)).sum()),teacher_adapter_sha256=ADAPTER_SHA)
                v['record_sha256']=digest(v);check_record(v,chunk[i][1],configsha);values.append(v)
            return values
        for indices in engine.microbatches(range(len(chunk)),lengths,args.batch_rows,args.batch_tokens):
            result=common.split_on_oom(indices,score,lambda n:print(json.dumps({'event':'oom_split','rows':n}),flush=True))
            for value in result:handle.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n');done+=1
            handle.flush();os.fsync(handle.fileno())
            atomic(out/'progress.json',{'status':'RUNNING','n_completed':done,'new_rows':done-len(recovered),'elapsed_seconds':time.monotonic()-started})
        print(json.dumps({'n_completed':done,'elapsed_seconds':time.monotonic()-started}),flush=True);chunk.clear()
    with source.open() as fi,journal.open('a') as fo:
        assigned=0
        for index,line in enumerate(fi):
            if index%args.n_shards!=args.shard_index:continue
            if args.limit and assigned>=args.limit:break
            row=json.loads(line);item,meta=encode(row,tok,args.max_length)
            require(meta['reward_uid'] not in seen,'Duplicate reward UID');seen.add(meta['reward_uid'])
            if assigned<len(recovered):check_record(recovered[assigned],meta,configsha);done+=1
            else:chunk.append((item,meta))
            assigned+=1
            if len(chunk)>=96:flush(fo)
        flush(fo)
    require(done==assigned and len(recovered)<=done,'Reward cache is incomplete')
    if model is None and assigned:require((out/'loading_info.json').exists(),'Recovered cache lacks loading proof')
    require(sha(source)==config['source_sha256'] and all(sha(p)==pin for p,pin in config['source_files_sha256'].items()),'Reward source changed during inference')
    atomic(out/'progress.json',{'status':'PASS','n_completed':done,'elapsed_seconds':time.monotonic()-started})
    atomic(out/'COMPLETE',{'status':'PASS','schema':config['schema'],'n_rows':done,'real_target_labels_read':False,
        'production_result_eligible':config['production_result_eligible'],'config_sha256':configsha,
        'files_sha256':{n:sha(out/n) for n in ['run_config.json','rewards.jsonl','loading_info.json','progress.json']}})
    print(json.dumps({'status':'PASS','n_rows':done,'out':str(out)}),flush=True)

if __name__=='__main__':main()
