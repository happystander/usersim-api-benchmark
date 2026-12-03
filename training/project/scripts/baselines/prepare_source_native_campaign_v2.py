#!/usr/bin/env python3
"""Seal the matched30k native Decider inference DAG; never read response labels."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/baselines'))
import native_decider_adapter_v2 as native
import run_campaign_v2 as scheduler
from select_source_test_main_cohort import hash_value

BASE=native.BASE
MODELS={'decider_v8_zero':'base','sft4375':'sft4375','joint_rl4':'joint_rl4'}
SCHEMA='source_native_matched30000_campaign_v2_precached_selector_sha'
OWN_SOURCE='scripts/baselines/prepare_source_native_campaign_v2.py'
CONTROLLER='scripts/baselines/run_campaign_v2.py'
COMPILED=BASE/'runs/native_source_test_main30000'
SELECTION=BASE/'runs/data/source_test_main30000'
COMPAT=BASE/'runs/native_validation_compat3_u4le'
OUT=BASE/'runs/source_native'
PLAN=BASE/'runs/campaign/source_native_plan_v2.json'


def require(value,message):
    if not value:raise ValueError(message)
def read(path):return native.read(path)
def sha(path):return native.sha(path)
def atomic(path,value):return native.atomic(path,value)
def pin(path):return {'path':str(Path(path).resolve()),'sha256':sha(path)}


def install_cohort_guard():
    # The registered selector itself is input-only and must remain readable;
    # the frozen inference adapter additionally blocks that whole data folder.
    blocked=(BASE/'runs/data/test',BASE/'runs/data/source_test',
        *(ROOT/'data/processed'/name for name in ('decider_usersim_ood4_20261009',
            'decider_rating_ood_hist50_capped10k_8k_v1','decider_rating_ood_hist50_capped10k_v1')))
    def guard(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve();name=path.name.lower()
            if name=='labels.jsonl' or name=='golds.bin' or ('gold' in name and name.endswith('.npy')) or any(path.is_relative_to(p) for p in blocked):
                raise PermissionError('Matched native cohort audit forbids GT/source caches: '+str(path))
    sys.addaudithook(guard)


def source_pins():
    files={*native.SOURCES,OWN_SOURCE,CONTROLLER,'scripts/baselines/prepare_source_native_campaign.py',
        'scripts/baselines/compile_native_source_test.py',
        'scripts/baselines/derive_source_test_main_native.py',
        'scripts/baselines/select_source_test_main_cohort.py'}
    return {str(ROOT/name):sha(ROOT/name) for name in sorted(files)}


def cache_files(root):
    return [root/'READY.json',root/'COMPLETE.json',
        *(root/f'shard{i}'/name for i in range(4) for name in ('READY.json','COMPLETE.json'))]


def native_args(compiled,index,policy,out,smoke=False):
    argv=[str(BASE/'envs/response/bin/python'),'-B',str(ROOT/'scripts/baselines/native_decider_adapter_v2.py'),
        '--compiled',str(compiled),'--shard-index',str(index),'--policy',policy,'--out',str(out),
        '--device','cuda:0','--batch-rows','2','--batch-tokens','16384','--resume']
    if smoke:argv.append('--allow-smoke')
    return argv


def prepare(plan=PLAN):
    # These are all input-only declarations. Future compiled payloads enter the
    # DAG through a CPU verification stage whose completion pins every shard.
    receipt=BASE/'runs/native_decider_v2_cpu_validation/CPU_READY.json'
    proof=read(receipt)
    require(proof['status']=='CPU_READY' and proof['source_sha256']==native.source_identity(),
        'Native CPU/source verification is missing or stale')
    ready=read(COMPAT/'READY.json')
    require(ready['n_questions']==3 and ready['production_result_eligible'] is False and
        ready['labels_read'] is False,'GPU smoke must use fixed3 validation-only examples')
    selector_files=[SELECTION/name for name in ('selection_plan.json','selected_uids.jsonl','READY.json','INPUTS_COMPLETE.json')]
    sources=source_pins();stages=[]
    common={'workdir':str(ROOT),'env':{'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
        'TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1'},'max_retries':0}
    for key,policy in MODELS.items():
        destination=OUT/'smoke'/key
        stages.append({**common,'key':'smoke_'+key,'resource':'gpu','dependencies':[],
            'argv':native_args(COMPAT,0,policy,destination,True),
            'ready_files':[pin(receipt),pin(COMPAT/'READY.json'),pin(COMPAT/'COMPLETE.json')],
            'complete_files':[str(destination/'COMPLETE'),str(destination/'predictions.jsonl')]})
    audit=OUT/'cohort_audit_v2'
    stages.append({**common,'key':'verify_compiled_cohort','resource':'cpu','dependencies':[],
        'argv':[str(BASE/'envs/response/bin/python'),'-B',str(ROOT/OWN_SOURCE),'verify-cache',
            '--compiled',str(COMPILED),'--selection',str(SELECTION),'--out',str(audit)],
        'ready_files':[*(str(path) for path in cache_files(COMPILED)),*(pin(path) for path in selector_files)],
        'complete_files':[str(audit/'COMPLETE.json'),str(audit/'audit.json'),*(str(path) for path in cache_files(COMPILED))]})
    for key,policy in MODELS.items():
        for index in range(4):
            destination=OUT/key/f'shard{index}'
            stages.append({**common,'key':f'infer_{key}_{index}','resource':'gpu',
                'dependencies':['verify_compiled_cohort',*('smoke_'+name for name in MODELS)],
                'argv':native_args(COMPILED,index,policy,destination),
                'ready_files':[str(audit/'COMPLETE.json')],
                'complete_files':[str(destination/'COMPLETE'),str(destination/'predictions.jsonl')]})
    payload={'schema':scheduler.SCHEMA,'source_root':str(ROOT),'source_sha256':sources,
        'gpu_ids':list(scheduler.GPUS),'stages':stages,'protocol':{
            'schema':SCHEMA,'models':MODELS,'native_temperature':1.0,'calibration':'none',
            'selection':'fixed input-only UIDhash 2000 per each10 KuaiSAR tasks + all10000 MovieLens; no GT',
            'n_questions':30000,'original_source_questions':206165,'compiled_shards':4,'rows_per_shard':7500,
            'all_four_shards_required':True,'full_source_controls_reported_separately':True,
            'smoke':'first3 fixed validation rows per each3 policies; no labels, no prompt/parameter tuning',
            'compiled_cohort':str(COMPILED),'selection_ready_sha256':sha(SELECTION/'READY.json'),
            'gt_access':'forbidden in inference and cohort verification; scoring is a separate CPU program',
            'scheduler':'V2 single-card stages with shared flock on physical0/3/6/7; never signal foreign tasks'}}
    scheduler.validate_plan(payload);plan=Path(plan).resolve()
    if plan.exists():require(read(plan)==payload,'Source native plan is immutable')
    else:atomic(plan,payload)
    marker=plan.with_suffix('.COMPLETE.json')
    seal={'status':'PASS','schema':SCHEMA,'plan_sha256':sha(plan),'n_stages':len(stages),
        'n_gpu_stages':15,'n_cpu_stages':1,'gpu_started':False,'source_sha256':sources}
    if marker.exists():require(read(marker)==seal,'Plan completion seal changed')
    else:atomic(marker,seal)
    return seal


def verify_cache(compiled,selection,out):
    compiled,selection,out=map(lambda p:Path(p).resolve(),(compiled,selection,out))
    install_cohort_guard();r=read(selection/'READY.json')
    selected_path=Path(r['selection']['path']).resolve()
    selection_sha256=sha(selected_path)
    require(selected_path==selection/'selected_uids.jsonl' and selection_sha256==r['selection']['sha256']
        and r['selection']['rows']==30000,'Registered input-only selector changed')
    selected=[json.loads(line) for line in selected_path.read_text().splitlines()]
    require(len(selected)==30000 and len({x['row_uid'] for x in selected})==30000,'Selected UID denominator differs')
    domains=Counter(x['domain'] for x in selected);tasks=Counter((x['domain'],x['task']) for x in selected)
    require(domains=={'kuaisar':20000,'movielens':10000} and
        len([key for key in tasks if key[0]=='kuaisar'])==10 and
        all(value==2000 for key,value in tasks.items() if key[0]=='kuaisar'),'Matched task/domain sizes differ')
    observed=[];identities=[];evidence={str(path):sha(path) for path in cache_files(compiled)}
    for index in range(4):
        shard=native.CompiledShard(compiled,index)
        require(shard.n==7500 and shard.root_ready['n_questions']==30000 and
            shard.root_ready.get('source_rows')==206165 and
            shard.root_ready['production_result_eligible'] is True and
            shard.root_ready.get('mode',shard.root_ready.get('config',{}).get('mode'))=='matched_main30000_noGT_selection',
            'Production cache is not the predeclared matched30k/four7500 cohort')
        require(shard.root_ready['source_input_sha256']==r['source_input_sha256'],
            'Compiled source and selector originate from different source input')
        observed.extend({k:row[k] for k in ('row_uid','source_row_index','domain','task','native_input_ids_sha256','input_row_sha256')} for row in shard.metas)
        identities.append(shard.identity)
    fields=('row_uid','source_row_index','domain','task','native_input_ids_sha256','input_row_sha256')
    # Extra selection_hash records the fixed UID-only sampling policy. It is
    # not a model input; both native and original input hashes must still agree.
    projected=[{key:row[key] for key in fields} for row in sorted(selected,key=lambda row:(hash_value(row['row_uid']),row['row_uid']))]
    # observed was collected in exact compiler shard/cache order.
    require(observed==projected,'Native cache UID/source index/order differs from the input-only selector')
    require(all(sha(path)==expected for path,expected in evidence.items()),'Compiled cohort changed while auditing')
    result={'schema':SCHEMA+'_cohort_audit','status':'PASS','n_rows':30000,'n_shards':4,'rows_per_shard':7500,
        'domains':dict(domains),'tasks':{domain+'/'+task:n for (domain,task),n in sorted(tasks.items())},
        'uid_sequence_sha256':native.digest([row['row_uid'] for row in observed]),
        'selector_original_order_uid_sequence_sha256':native.digest([row['row_uid'] for row in selected]),
        'selection_sha256':selection_sha256,'test_labels_read':False,'shards':identities,'evidence_sha256':evidence}
    out.mkdir(parents=True,exist_ok=True)
    if (out/'COMPLETE.json').exists():
        old=read(out/'COMPLETE.json');require(old['audit_sha256']==sha(out/'audit.json') and read(out/'audit.json')==result,
            'Immutable cohort audit changed');return old
    atomic(out/'audit.json',result)
    seal={'schema':SCHEMA+'_cohort_audit','status':'PASS','n_rows':30000,'audit_sha256':sha(out/'audit.json'),
        'test_labels_read':False,'compiled_evidence_sha256':evidence}
    atomic(out/'COMPLETE.json',seal);return seal


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    q=sub.add_parser('prepare');q.add_argument('--plan',default=str(PLAN))
    q=sub.add_parser('verify-cache');q.add_argument('--compiled',required=True);q.add_argument('--selection',required=True);q.add_argument('--out',required=True)
    a=p.parse_args(argv)
    print(json.dumps(prepare(a.plan) if a.mode=='prepare' else verify_cache(a.compiled,a.selection,a.out),ensure_ascii=False))

if __name__=='__main__':main()
