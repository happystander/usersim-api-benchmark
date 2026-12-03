#!/usr/bin/env python3
"""Joint-probability Decider reranking of sealed natural pools, with GT-free scoring.

Evaluate final Amazon RL step2084 or the exact pre-RL SFT4375 on identical native
inputs. Metrics are a separate CPU command joining independent supervision only
after predictions COMPLETE. No target injection, candidate regrouping, or fitting.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'vendor/decider')]
from decider_usersim.amazon_natural_rerank import (
    NaturalRerankDataset,canonical,digest,inference_collate,paired_user_bootstrap,prediction_record,
    ranking_metrics,require,validate_prediction,
)
import evaluate_decider_benchmarks as common
SOURCES=('scripts/evaluate_decider_amazon_natural_rerank_four_gpu.py','scripts/evaluate_decider_amazon_natural_rerank.py','src/decider_usersim/amazon_natural_rerank.py',
         'scripts/evaluate_decider_benchmarks.py','src/decider_usersim/runtime.py',
         'vendor/decider/decider/model.py','vendor/decider/decider/prompt.py',
         'vendor/decider/decider/systemone.py')
SCHEMA='decider_amazon_natural_pool_probability_rerank_v1'
OWNED_OUTPUT=None
ARCHIVE_ROOT=ROOT/'archives/l20_return_20261015/root'
POLICIES={
 'rl2084':(ARCHIVE_ROOT/'runs/decider_amazon_sasrec_rl50k_20261011/rl/checkpoints/step_00002084',2084,2,100000,'amazon_sasrec_nominal_candidate_exact_reward50k_v1'),
 'sft4375':(ARCHIVE_ROOT/'runs/decider_joint_sft210k_then_rl50k_20261007/sft/checkpoints/step_00004375',4375,1,210000,'joint_sft_stage1_stage2_native210k'),
}


def read(path): return json.loads(Path(path).read_text())
def rows(path): return [json.loads(line) for line in Path(path).read_text().splitlines()]
def atomic(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.tmp');temporary.write_bytes(canonical(value)+b'\n');temporary.replace(path)


def verify_policy(identity,policy):
    expected,step,epoch,seen,stage=POLICIES[policy]
    require(Path(identity['path']).resolve()==expected.resolve(), 'Policy is not the authorized fixed endpoint')
    progress=identity['progress'];training=read(Path(identity['path'])/'run_config.json')
    require(all(type(progress.get(k)) is int for k in ('update','epoch','questions_seen','next_batch'))
            and progress.get('update')==step and progress.get('epoch')==epoch and progress.get('questions_seen')==seen
            and progress.get('next_batch')==0 and progress.get('epoch_endpoint') is True
            and training.get('stage')==stage and training.get('smoke') is False, 'Wrong fixed endpoint or training provenance')
    marker=read(Path(identity['path'])/'COMPLETE')
    require(marker.get('adapter_sha256')==identity['files_sha256']['adapter_model.safetensors']
            and marker.get('run_config_sha256')==identity['files_sha256']['run_config.json'], 'Policy checkpoint seal changed')
    require(read(Path(identity['path'])/'progress.json')==progress
            and read(Path(identity['path'])/'adapter_config.json')==identity['config'], 'Checkpoint metadata differs from measured identity')
    require(identity['config'].get('r')==16 and identity['config'].get('lora_alpha')==32
            and identity['config'].get('bias')=='none' and not identity['config'].get('modules_to_save'),'Expected complete r16 LoRA-only policy')


def validate_loading(info):
    require(info.get('adapter_tensors_exactly_verified')==372 and all(info.get(key)==[] for key in
            ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')), 'Every rank must verify all 372 adapter tensors')


def read_journal(path,expected,*,repair_tail=False):
    records={};path=Path(path)
    if not path.exists():return records
    with path.open('r+b' if repair_tail else 'rb') as handle:
        while True:
            start=handle.tell();line=handle.readline()
            if not line:break
            if not line.endswith(b'\n'):
                require(repair_tail,'Unterminated sealed prediction')
                handle.truncate(start);handle.flush();os.fsync(handle.fileno());break
            row=json.loads(line);index=row.get('index')
            require(type(index) is int and index in expected and index not in records,'Duplicate or unassigned inference query')
            validate_prediction(row,expected[index]);records[index]=row
    return records


def audit_evaluation(out,dataset=None):
    out=Path(out).resolve();cfg=read(out/'run_config.json');done=read(out/'COMPLETE')
    dataset=dataset or NaturalRerankDataset(cfg['data']);fingerprint=common.json_hash(cfg)
    world=cfg['world_size']
    require(type(world) is int and world in (3,4) and world==len(cfg['physical_devices']) and cfg['physical_devices'] in ([3,6,7],[0,3,6,7]), 'Invalid sealed inference topology')
    require(cfg.get('single_joint_softmax_per_query') is True and cfg.get('candidate_pool_unchanged') is True
            and cfg.get('metric_supervision_not_read') is True and cfg.get('temperature')==1.0
            and cfg.get('requested_k')==dataset.manifest['requested_k']
            and Path(cfg['data']).resolve()==dataset.directory, 'Scoring recipe/input pool changed')
    require(cfg['schema']==SCHEMA and cfg['data_manifest_sha256']==digest(dataset.directory/'manifest.json')
            and cfg['n_questions']==len(dataset) and done.get('status')=='PASS' and done.get('config_sha256')==fingerprint,
            'Completed evaluation binds another cache/config')
    require(not any((out/f'{label}_rank{rank}.json').exists() for rank in range(world) for label in ('FAILED','STOPPED')),
            'Evaluation contains unresolved failure/stop')
    expected_files={'run_config.json','predictions.jsonl',*[f'loading_info.rank{rank}.json' for rank in range(world)],
                    *[f'shards/rank{rank}.jsonl' for rank in range(world)],*[f'shards/rank{rank}.COMPLETE.json' for rank in range(world)]}
    require(set(done.get('files_sha256',{}))==expected_files,'Completion seal omitted inference evidence')
    for name,expected in done['files_sha256'].items():
        path=(out/name).resolve();require(path.is_relative_to(out) and digest(path)==expected,'Sealed inference file changed')
    for name,expected in cfg['source_sha256'].items():require(digest(ROOT/name)==expected,'Frozen scoring source changed')
    for key in ('base','adapter'):
        identity=cfg[key]
        for name,expected in identity['files_sha256'].items():require(digest(Path(identity['path'])/name)==expected,'Frozen measured model changed')
    require(digest(cfg['base']['model_lock_path'])==cfg['base']['model_lock_sha256'],'Measured model lock changed')
    verify_policy(cfg['adapter'],cfg['policy'])
    merged={}
    for rank in range(world):
        validate_loading(read(out/f'loading_info.rank{rank}.json'))
        path=out/f'shards/rank{rank}.jsonl';part=read(path.with_suffix('.COMPLETE.json'))
        assigned={i:dataset.rows[i] for i in range(rank,len(dataset),world)}
        require(part.get('config_sha256')==fingerprint and part.get('sha256')==digest(path)
                and part.get('n_questions')==len(assigned),'Rank completion differs')
        local=read_journal(path,assigned);require(set(local)==set(assigned),'Missing rank queries, including absent/empty pools')
        merged.update(local)
    require(sorted(merged)==list(range(len(dataset))),'Incomplete natural query coverage')
    predictions=rows(out/'predictions.jsonl')
    require(predictions==[merged[i] for i in range(len(dataset))],'Published probability mappings differ from rank journals')
    return cfg,predictions


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    e=sub.add_parser('evaluate');e.add_argument('--data',required=True);e.add_argument('--out',required=True)
    e.add_argument('--model',default=str(ARCHIVE_ROOT/'data/models/decider_2b_v8'));e.add_argument('--model-lock',default=str(ARCHIVE_ROOT/'configs/decider_model_lock.json'))
    e.add_argument('--adapter',required=True);e.add_argument('--policy',choices=tuple(POLICIES),default='rl2084')
    e.add_argument('--devices',default='3,6,7');e.add_argument('--micro-max-rows',type=int,default=12);e.add_argument('--micro-max-tokens',type=int,default=100480)
    e.add_argument('--resume',action='store_true');e.add_argument('--prepare-only',action='store_true')
    a=sub.add_parser('audit');a.add_argument('--out',required=True)
    m=sub.add_parser('metrics');m.add_argument('--evaluation',required=True);m.add_argument('--labels',required=True);m.add_argument('--out',required=True)
    m.add_argument('--bootstrap-resamples',type=int,default=2000);m.add_argument('--seed',type=int,default=42)
    return p.parse_args(argv)


def evaluate(args):
    global OWNED_OUTPUT
    rank,world,local=map(int,(os.environ.get('RANK','0'),os.environ.get('WORLD_SIZE','1'),os.environ.get('LOCAL_RANK','0')))
    devices=[int(value) for value in args.devices.split(',')]
    require(devices in ([3,6,7],[0,3,6,7]),'This experiment uses the reserved three/four physical GPUs')
    require((args.prepare_only and rank==0 and world==1) or (not args.prepare_only and world==len(devices) and os.environ.get('CUDA_VISIBLE_DEVICES')==args.devices and 0<=local<len(devices)), 'Wrong inference topology')
    require(args.micro_max_rows>0 and args.micro_max_tokens>=10048,'Microbatch must fit a complete native 10000-token input')
    out=Path(args.out).resolve();data=Path(args.data).resolve();adapter=Path(args.adapter).resolve();model_path=Path(args.model).resolve()
    require(all(out!=path and not out.is_relative_to(path) and not path.is_relative_to(out) for path in (data,adapter.parents[1],model_path)), 'Output overlaps immutable cache/model/run')
    out.mkdir(parents=True,exist_ok=True);lock=(out/f'.rank{rank}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    OWNED_OUTPUT=out
    execution_id=os.environ.get('TORCHELASTIC_RUN_ID') or f'cpu{os.getpid()}'
    if args.resume and rank==0:
        for r in range(len(devices)):
            for label in ('FAILED','STOPPED'):
                previous=out/f'{label}_rank{r}.json'
                if previous.exists() and read(previous).get('execution_id')!=execution_id:
                    previous.rename(previous.with_name(previous.name+f'.previous.{time.time_ns()}'))
    stop=[False]
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:stop.__setitem__(0,True))
    dataset=NaturalRerankDataset(data,verify_hashes=rank==0)
    base,identity=common.model_identity(model_path,adapter,args.model_lock);verify_policy(identity,args.policy)
    for name,expected in dataset.manifest['tokenizer_files_sha256'].items():require(digest(model_path/name)==expected,'Native tokenizer differs from model')
    cfg={'schema':SCHEMA,'policy':args.policy,'base':base,'adapter':identity,'data':str(data),
         'data_manifest_sha256':digest(data/'manifest.json'),'n_questions':len(dataset),'world_size':len(devices),'physical_devices':devices,
         'requested_k':dataset.manifest['requested_k'],'temperature':1.0,'precision':'bf16','max_length':10000,
         'single_joint_softmax_per_query':True,'candidate_pool_unchanged':True,'metric_supervision_not_read':True,
         'micro_max_rows':args.micro_max_rows,'micro_max_tokens':args.micro_max_tokens,
         'outside_training_option_counts':dataset.manifest['requested_k']>10,
         'source_sha256':{name:digest(ROOT/name) for name in SOURCES},
         'packages':{name:importlib.metadata.version(name) for name in ('torch','transformers','peft','numpy')}}
    fingerprint=common.json_hash(cfg)
    if rank==0:
        if (out/'run_config.json').exists():require(read(out/'run_config.json')==cfg and (args.resume or args.prepare_only),'Resume requires identical config')
        else:require(not args.resume,'No run config to resume');atomic(out/'run_config.json',cfg)
    def waiting(path):
        while not path.exists():
            require(not stop[0] and not any((out/f'{label}_rank{r}.json').exists() and (not args.resume or read(out/f'{label}_rank{r}.json').get('execution_id')==execution_id) for label in ('FAILED','STOPPED') for r in range(len(devices))),'Peer failed/stopped')
            time.sleep(1)
    waiting(out/'run_config.json');require(read(out/'run_config.json')==cfg,'Ranks disagree about frozen scoring config')
    if args.prepare_only:atomic(out/'PREPARED',{'status':'PASS','config_sha256':fingerprint,'gpu_started':False});return
    if (out/'COMPLETE').exists():require(args.resume,'Already complete');audit_evaluation(out,dataset);return
    import torch
    from decider_usersim.runtime import microbatches
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA BF16 required')
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    model,loading=common.load_model(model_path,adapter);validate_loading(loading);model.to(device).eval()
    require(all(not parameter.requires_grad for parameter in model.parameters()),'Inference policy parameters must be frozen')
    atomic(out/f'loading_info.rank{rank}.json',loading);(out/'shards').mkdir(exist_ok=True)
    path=out/f'shards/rank{rank}.jsonl';assigned={i:dataset.rows[i] for i in range(rank,len(dataset),len(devices))}
    require(args.resume or not path.exists(),'Existing probability journal requires --resume')
    restored=read_journal(path,assigned,repair_tail=args.resume)
    todo=[i for i in assigned if i not in restored];empty=[i for i in todo if not assigned[i]['n_options']]
    batches=microbatches([i for i in todo if assigned[i]['n_options']],dataset.lengths,args.micro_max_rows,args.micro_max_tokens)
    with path.open('ab') as handle:
        def append(index,z,p):
            record=prediction_record(assigned[index],z,p);handle.write(canonical(record)+b'\n');handle.flush()
        for index in empty:append(index,[],[])
        def score(indices):
            if stop[0]:raise KeyboardInterrupt('Natural reranker safely stopped')
            try:
                batch={key:value.to(device) for key,value in inference_collate([dataset[i] for i in indices],model.tok.pad_token_id).items()}
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):z=model(batch).float()
                p=torch.softmax(z,dim=-1)
                result=[(i,z[j,:assigned[i]['n_options']].cpu().tolist(),p[j,:assigned[i]['n_options']].cpu().tolist()) for j,i in enumerate(indices)]
            except torch.cuda.OutOfMemoryError:
                require(len(indices)>1,'One complete pool/native query cannot fit GPU')
                if 'batch' in locals(): del batch
                if 'z' in locals(): del z
                if 'p' in locals(): del p
                torch.cuda.empty_cache()
                middle=len(indices)//2;score(indices[:middle]);score(indices[middle:]);return
            for index,logits,probabilities in result:append(index,logits,probabilities)
        completed=len(restored)+len(empty)
        for indices in batches:
            score(indices);completed+=len(indices)
            print(json.dumps({'time':datetime.now().astimezone().isoformat(),'rank':rank,'completed':completed,'total':len(assigned)}),flush=True)
        os.fsync(handle.fileno())
    require(set(read_journal(path,assigned))==set(assigned),'Rank did not score every query')
    atomic(path.with_suffix('.COMPLETE.json'),{'config_sha256':fingerprint,'sha256':digest(path),'n_questions':len(assigned)})
    if rank==0:
        for other in range(len(devices)):waiting(out/f'shards/rank{other}.COMPLETE.json')
        merged={}
        for other in range(len(devices)):merged.update(read_journal(out/f'shards/rank{other}.jsonl',{i:dataset.rows[i] for i in range(other,len(dataset),len(devices))}))
        require(sorted(merged)==list(range(len(dataset))),'Merged query coverage changed')
        with (out/'predictions.jsonl').open('wb') as handle:
            for i in range(len(dataset)):handle.write(canonical(merged[i])+b'\n')
        files={'run_config.json','predictions.jsonl',*[f'loading_info.rank{r}.json' for r in range(len(devices))],*[f'shards/rank{r}.jsonl' for r in range(len(devices))],*[f'shards/rank{r}.COMPLETE.json' for r in range(len(devices))]}
        atomic(out/'COMPLETE',{'status':'PASS','config_sha256':fingerprint,'n_questions':len(dataset),'files_sha256':{name:digest(out/name) for name in sorted(files)}})
        audit_evaluation(out,dataset)


def metrics(args):
    cfg,predictions=audit_evaluation(args.evaluation)
    labeldir=Path(args.labels).resolve();marker=read(labeldir/'COMPLETE');manifest=read(labeldir/'manifest.json')
    require(marker.get('status')=='PASS' and marker.get('manifest_sha256')==digest(labeldir/'manifest.json')
            and manifest['native_manifest_sha256']==cfg['data_manifest_sha256'],'Independent labels bind another input cohort')
    path=(labeldir/manifest['labels_file']).resolve();require(path.is_relative_to(labeldir) and digest(path)==manifest['labels_sha256'],'Metric supervision changed')
    result=ranking_metrics(predictions,rows(path));per_query=result.pop('per_query')
    result.update(status='PASS',policy=cfg['policy'],n_questions=cfg['n_questions'],requested_k=cfg['requested_k'],
                  user_paired_bootstrap=paired_user_bootstrap(per_query,resamples=args.bootstrap_resamples,seed=args.seed),
                  evaluation_complete_sha256=digest(Path(args.evaluation)/'COMPLETE'),supervision_manifest_sha256=digest(labeldir/'manifest.json'))
    out=Path(args.out).resolve();require(not out.exists(),'Do not overwrite sealed ranking metrics');out.mkdir(parents=True)
    atomic(out/'metrics.json',result)
    with (out/'per_query.jsonl').open('wb') as handle:
        for row in per_query:handle.write(canonical(row)+b'\n')
    atomic(out/'COMPLETE',{'status':'PASS','files_sha256':{name:digest(out/name) for name in ('metrics.json','per_query.jsonl')}})
    print(json.dumps(result))


def main(argv=None):
    global OWNED_OUTPUT
    OWNED_OUTPUT=None
    args=parse_args(argv)
    if args.command=='metrics':return metrics(args)
    if args.command=='audit':cfg,_=audit_evaluation(args.out);print(json.dumps({'status':'PASS','n_questions':cfg['n_questions']}));return
    try:evaluate(args)
    except BaseException as error:
        out=Path(args.out);rank=int(os.environ.get('RANK','0'))
        if OWNED_OUTPUT==out.resolve():atomic(out/f'{"STOPPED" if isinstance(error,KeyboardInterrupt) else "FAILED"}_rank{rank}.json',{'error':repr(error),'execution_id':os.environ.get('TORCHELASTIC_RUN_ID') or f'cpu{os.getpid()}'})
        raise


if __name__=='__main__':main()
