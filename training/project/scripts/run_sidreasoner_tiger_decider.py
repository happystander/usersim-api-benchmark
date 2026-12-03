#!/usr/bin/env python3
"""Author-release TIGER training and fixed Decider reranking, with resumable stages."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import sidreasoner_reproduction_common as c
from run_amazon_tiger_decider_rerank_migrated import (
    bind_child_identity, descendant_workers, stop_child,
)

STOP = False
AUDIT = c.ROOT/'results/sidreasoner_reproduction_20261015/protocol_audit/author_protocol_audit.json'
RECIPE = {'global_batch':256,'micro_batch':256,'min_epochs':20,'max_epochs':200,
    'patience':10,'beam_size':10,'eval_batch_size':128,'seed':20261015,'log_every':50,
    'hidden_dim':128,'head_dim':64,'num_heads':6,'num_encoder_layers':4,
    'num_decoder_layers':4,'feedforward_dim':1024,'dropout':.1,'lr':.001}
SOURCES = (
    'scripts/sidreasoner_reproduction_common.py','scripts/run_sidreasoner_tiger_decider.py',
    'scripts/launch_sidreasoner_tiger_decider.py',
    'scripts/prepare_tiger_sidreasoner.py','scripts/train_tiger_sidreasoner.py',
    'scripts/rank_tiger_sidreasoner.py','src/decider_usersim/sidreasoner_tiger.py',
    'scripts/build_decider_sidreasoner_cache.py','src/decider_usersim/sidreasoner_rerank.py',
    'scripts/evaluate_decider_sidreasoner_rerank.py',
    'scripts/evaluate_decider_amazon_natural_rerank_four_gpu.py',
    'scripts/evaluate_decider_amazon_natural_rerank.py','src/decider_usersim/amazon_natural_rerank.py',
    'scripts/evaluate_decider_benchmarks.py','src/decider_usersim/runtime.py',
    'scripts/append_mixed_experiment_report.py',
    'vendor/decider/decider/model.py','vendor/decider/decider/prompt.py','vendor/decider/decider/systemone.py',
    'scripts/run_amazon_tiger_decider_rerank_migrated.py','scripts/amazon_rerank_campaign_common.py',
)


def check_stop():
    if STOP or (c.OUT/'control.json').exists():
        if (c.OUT/'control.json').exists():c.require(c.read(c.OUT/'control.json').get('stop') is True,'Unknown control request')
        raise InterruptedError('Author-split experiment stopped')


def verify_plan():
    plan=c.read(c.OUT/'plan.json')
    c.require(plan['schema']=='sidreasoner_tiger_decider_campaign_v1'
        and plan['devices']==[3,6,7] and plan['train_decider'] is False
        and plan['gt_injection'] is False,'Wrong fixed experiment plan')
    c.verify_files(plan['source_sha256']);c.verify_files(plan['evidence_sha256'])
    return plan


def freeze():
    from decider_usersim import sidreasoner_tiger as t
    import evaluate_decider_benchmarks as bench
    import evaluate_decider_sidreasoner_rerank as evaluation
    evidence={str(AUDIT):c.digest(AUDIT),str(AUDIT.parent/'COMPLETE'):c.digest(AUDIT.parent/'COMPLETE')}
    c.verify_seal(AUDIT.parent)
    cpu=c.ROOT/'results/sidreasoner_reproduction_20261015/tiger_cpu_preflight.json'
    proof=c.read(cpu)
    c.require(proof['status']=='PASS' and proof['optimizer_and_rng_exact_restore']
        and proof['ranking_supervision_not_read'] and proof['gpu_started'] is False,'Actual CPU train/resume/ranking proof required')
    for name,sha in proof['source_sha256'].items():
        c.require(c.digest(c.ROOT/name)==sha,'CPU proof source changed: '+name)
        evidence[str(c.ROOT/name)]=sha
    c.verify_files(proof['evidence_sha256']);evidence.update(proof['evidence_sha256'])
    evidence[str(cpu)]=c.digest(cpu)
    tokenizer_proof=c.ROOT/'results/sidreasoner_reproduction_20261015/real_tokenizer_preflight.json'
    c.require(c.read(tokenizer_proof)['status']=='PASS','Real tokenizer preflight required')
    evidence[str(tokenizer_proof)]=c.digest(tokenizer_proof)
    dataset={}
    for domain in c.DOMAINS:
        manifest, _, _=t.load_data(c.DATA/domain,{'train.jsonl','validation.jsonl','test.jsonl',
            'queries_validation.jsonl','queries_test.jsonl'})
        c.require(manifest.get('smoke') is False,'Production cannot use fixture corpus')
        dataset[domain]={key:manifest[key] for key in ('counts','n_items','n_sids','collision_items','category')}
        for name in ('manifest.json','COMPLETE'):evidence[str(c.DATA/domain/name)]=c.digest(c.DATA/domain/name)
    base,sft=bench.model_identity(c.MODEL,c.SFT,c.MODEL_LOCK)
    base2,rl=bench.model_identity(c.MODEL,c.RL,c.MODEL_LOCK)
    c.require(base==base2,'Fixed controls must share one original Decider v8 backbone')
    evaluation.verify_policy(sft,'sft4375');evaluation.verify_policy(rl,'rl2084')
    plan={'schema':'sidreasoner_tiger_decider_campaign_v1','devices':list(c.DEVICES),'created_at':c.now(),
        'data':str(c.DATA),'datasets':dataset,'author_commit':c.AUTHOR_COMMIT,
        'paper':c.PAPER,'official_repository':c.REPOSITORY,
        'data_protocol':'Use unchanged author-released CSV splits, row order, history windows and SID catalog',
        'split_caveat':'Paper states per-user chronological 8:1:1, parent preprocessing globally sorts target timestamps; release lacks timestamps, so per-user semantics cannot be independently certified',
        'baseline_caveat':'Independent original-architecture TIGER implementation; authors do not publish the TIGER baseline training implementation/hyperparameters',
        'evaluation_unit':'Unchanged author semantic-ID group; SID collisions are not exact physical-item hits',
        'recipe':RECIPE,'candidate_k':10,'gt_injection':False,'seen_mask':False,
        'train_decider':False,'policies':{'sft4375':sft,'rl2084':rl},'base':base,
        'rl_overlap_status':'not_provably_disjoint: old Amazon RL training split may overlap new author tests',
        'sft_status':'SFT4375 was trained on KuaiSAR/MovieLens/MMLU, not these Amazon domains',
        'test_used_for_tiger_selection':False,'selection_metric':'validation_sid_ndcg_at_10',
        'report_source_policy':'Reporting source sealed independently after training, before any report execution',
        'source_sha256':{str(c.ROOT/name):c.digest(c.ROOT/name) for name in SOURCES},
        'evidence_sha256':evidence}
    path=c.OUT/'plan.json'
    if path.exists():
        previous=c.read(path);plan['created_at']=previous['created_at']
        c.require(previous==plan,'Cannot modify a frozen author-split campaign')
    else:c.atomic_json(path,plan)
    provenance=c.OUT/'provenance'
    for name in SOURCES:
        target=provenance/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():c.require(c.digest(target)==c.digest(c.ROOT/name),'Frozen source copy changed')
        else:target.write_bytes((c.ROOT/name).read_bytes())
    return verify_plan()


def available_gpus():
    response=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
    used={int(parts[0]):int(parts[1]) for line in response.splitlines() if (parts:=line.split(','))}
    c.require(all(used[gpu]<1024 for gpu in c.DEVICES),'A reserved GPU is occupied; refusing to share another task')


def child(command,stage,devices):
    check_stop();scripts=[arg for arg in command if str(arg).endswith('.py') and Path(arg).parent==c.ROOT/'scripts']
    c.require(len(scripts)==1,'Subprocess must bind one exact owned script')
    logpath=c.OUT/'logs'/(stage+'.log');logpath.parent.mkdir(parents=True,exist_ok=True)
    with logpath.open('a',buffering=1) as log:
        process=subprocess.Popen(list(map(str,command)),cwd=c.ROOT,env=c.environment(devices),
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        parent=bind_child_identity(process,command,scripts[0])
        if parent is None:
            c.require(process.returncode==0,'Subprocess exited before ownership binding: '+stage);return
        c.atomic_json(c.OUT/'launches'/(stage+'.json'),{'time':c.now(),'command':list(map(str,command)),
            'devices':list(devices),'process_identity':parent})
        known={}
        try:
            while process.poll() is None:
                for worker in descendant_workers(parent):known[(worker['pid'],worker['process_start_ticks'])]=worker
                check_stop()
                try:process.wait(timeout=1)
                except subprocess.TimeoutExpired:pass
            c.require(process.returncode==0,'Subprocess failed: '+stage+'; inspect '+str(logpath))
        except BaseException:
            audit=stop_child(process,command,parent,known.values())
            c.atomic_json(c.OUT/'launches'/(stage+'.stop_audit.json'),audit)
            raise


def parallel(tasks,stage):
    global STOP
    verify_plan();check_stop();available_gpus();c.status('running',stage)
    errors=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(child,*task) for task in tasks]
        for future in as_completed(futures):
            try:future.result()
            except BaseException as error:errors.append(error);STOP=True
    if errors:raise errors[0]


def training(plan):
    tasks=[]
    for domain,device in zip(c.DOMAINS,c.DEVICES):
        out=c.OUT/'tiger'/domain
        if (out/'FINISHED.json').exists():continue
        command=[c.PYTHON,'-B',c.ROOT/'scripts/train_tiger_sidreasoner.py',
            '--data',c.DATA/domain,'--out',out,'--device',device,'--resume','latest']
        for key,value in plan['recipe'].items():command.extend(['--'+key.replace('_','-'),value])
        tasks.append((command,'train_'+domain,(device,)))
    if tasks:parallel(tasks,'independent_tiger_training')
    verify_plan()
    for domain in c.DOMAINS:
        done=c.read(c.OUT/'tiger'/domain/'FINISHED.json')
        c.require(done['status']=='PASS' and done['test_used_for_selection'] is False,'TIGER selection used test')


def ranking():
    for split in ('test',):
        tasks=[]
        for domain,device in zip(c.DOMAINS,c.DEVICES):
            out=c.OUT/'ranked'/split/domain
            if (out/'COMPLETE').exists():c.verify_seal(out);continue
            checkpoint=c.read(c.OUT/'tiger'/domain/'FINISHED.json')['best_checkpoint']
            command=[c.PYTHON,'-B',c.ROOT/'scripts/rank_tiger_sidreasoner.py','--data',c.DATA/domain,
                '--checkpoint',checkpoint,'--out',out,'--split',split,'--device',device,
                '--batch-size',128,'--k',10,'--beam-size',10]
            if (out/'run_config.json').exists():command.append('--resume')
            tasks.append((command,'rank_'+split+'_'+domain,(device,)))
        if tasks:parallel(tasks,'full_catalog_'+split+'_ranking')


def native_caches():
    # Use identical native input bytes for both fixed policies; labels remain external.
    for split in ('test',):
        for domain in c.DOMAINS:
            verify_plan();check_stop();out=c.OUT/'native'/split/domain
            if (out/'COMPLETE').exists():c.verify_seal(out);continue
            c.status('running','packing_'+split+'_'+domain)
            child([c.PYTHON,'-B',c.ROOT/'scripts/build_decider_sidreasoner_cache.py',
                '--data',c.DATA/domain,'--rankings',c.OUT/'ranked'/split/domain/'predictions.jsonl',
                '--model',c.MODEL,'--out',out,'--labels-out',c.OUT/'labels'/split/domain,
                '--split',split,'--seed',42],'pack_'+split+'_'+domain,())


def inference():
    import evaluate_decider_sidreasoner_rerank as evaluation
    for policy,adapter in (('sft4375',c.SFT),('rl2084',c.RL)):
        for domain in c.DOMAINS:
            verify_plan();check_stop();out=c.OUT/'inference'/policy/domain
            if (out/'COMPLETE').exists():evaluation.audit_evaluation(out);continue
            available_gpus();c.status('running','rerank_'+policy+'_'+domain)
            command=[c.PYTHON,'-B','-m','torch.distributed.run','--standalone','--nproc_per_node=3',
                c.ROOT/'scripts/evaluate_decider_sidreasoner_rerank.py','evaluate',
                '--data',c.OUT/'native/test'/domain,'--out',out,'--model',c.MODEL,
                '--model-lock',c.MODEL_LOCK,'--adapter',adapter,'--policy',policy,
                '--devices','3,6,7','--micro-max-rows',12,'--micro-max-tokens',100480]
            if (out/'run_config.json').exists():command.append('--resume')
            child(command,'infer_'+policy+'_'+domain,c.DEVICES)
            evaluation.audit_evaluation(out)


def report():
    verify_plan();check_stop()
    report_source=c.ROOT/'scripts/report_sidreasoner_tiger_decider.py'
    report_seal=c.OUT/'report_source.json'
    source_receipt={'schema':'sidreasoner_reporting_source_v1','source_sha256':{str(report_source):c.digest(report_source)}}
    if report_seal.exists():c.require(c.read(report_seal)==source_receipt,'Reporting source changed after freeze')
    else:c.atomic_json(report_seal,source_receipt)
    config={'schema':'sidreasoner_tiger_decider_report_config_v1','status':'PASS',
        'protocol_audit':str(AUDIT),'domains':{},'evidence_sha256':{
            str(c.OUT/'plan.json'):c.digest(c.OUT/'plan.json'),str(report_seal):c.digest(report_seal),str(report_source):c.digest(report_source)}}
    for domain in c.DOMAINS:
        config['domains'][domain]={'data':str(c.DATA/domain),'training':str(c.OUT/'tiger'/domain),
            'rank':str(c.OUT/'ranked/test'/domain),'native':str(c.OUT/'native/test'/domain),
            'labels':str(c.OUT/'labels/test'/domain),
            'evaluations':{policy:str(c.OUT/'inference'/policy/domain) for policy in ('sft4375','rl2084')}}
    path=c.OUT/'report_config.json'
    if path.exists():c.require(c.read(path)==config,'Report cohort changed')
    else:c.atomic_json(path,config)
    if not (c.OUT/'final_report/COMPLETE').exists():
        c.status('running','reporting')
        child([c.PYTHON,'-B',c.ROOT/'scripts/report_sidreasoner_tiger_decider.py',
            '--config',path,'--out',c.OUT/'final_report'],'report',())
    c.verify_seal(c.OUT/'final_report')
    from append_mixed_experiment_report import append_immutable_report
    report_path=c.OUT/'final_report/report.md'
    proof=append_immutable_report(report_path,'sidreasoner-tiger-decider-20261015',
        'SIDReasoner 作者划分：三域 TIGER＋SFT／现有 RL 重排',
        {str(path):c.digest(path) for path in (c.OUT/'plan.json',c.OUT/'final_report/COMPLETE')},
        c.OUT/'report_append',root=c.ROOT)
    c.require(proof['status']=='PASS','Canonical report append failed')
    c.atomic_json(c.OUT/'COMPLETE',{'status':'PASS','time':c.now(),
        'files_sha256':{str(path.relative_to(c.OUT)):c.digest(path) for path in
            (c.OUT/'plan.json',c.OUT/'report_config.json',c.OUT/'final_report/COMPLETE',c.OUT/'report_append/audit.json')}})
    c.status('complete','complete',report=str(c.OUT/'final_report'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    c.OUT.mkdir(parents=True,exist_ok=True)
    with (c.OUT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def stopped(*_):
            global STOP
            STOP=True
        signal.signal(signal.SIGTERM,stopped);signal.signal(signal.SIGINT,stopped)
        try:
            plan=freeze()
            if args.prepare_only:c.status('prepared','prepared');return
            training(plan);ranking();native_caches();inference();report()
        except BaseException as error:
            c.status('stopped' if isinstance(error,InterruptedError) else 'failed','controller',error=repr(error))
            raise


if __name__=='__main__':main()
