#!/usr/bin/env python3
"""One-card, input-only SFT4375 reranking and separate same-pool CPU scoring.

Consumes original GT-free native arrays unchanged. Only the five native option
forward tensors are supplied. Every score joins GT after complete SFT and old
joint-RL4 prediction audits; no retriever, checkpoint or threshold is selected.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import cross_retriever_sft_common as c
sys.path[:0]=[str(c.ROOT/'scripts'),str(c.ROOT/'src'),str(c.ROOT/'vendor/decider')]
import evaluate_decider_benchmarks as common
from evaluate_decider_amazon_natural_rerank import read_journal,validate_loading
from evaluate_sidreasoner_tiger_prior_c_extension import joint_distribution
from decider_usersim.amazon_natural_rerank import canonical,inference_collate,prediction_record,paired_user_bootstrap
from decider_usersim.sidreasoner_multi_retriever_rerank import exact_item_metrics
from decider_usersim.runtime import microbatches

SCHEMA=c.SCHEMA+'_single_gpu_prediction'
SCORE_SCHEMA=c.SCHEMA+'_same_pool_metrics'
METRIC_KEYS=('recall_at_1','recall_at_5','recall_at_10','ndcg_at_5','ndcg_at_10','mrr_at_pool')


def measured_policy():
    engine=c.native_engine();base,_=common.model_identity(c.MODEL,None,c.MODEL_LOCK)
    c.require(base['files_sha256']['model.safetensors']==c.BASE_SHA and base['files_sha256']['tokenizer.json']==c.TOKENIZER_SHA,'Wrong released base/tokenizer')
    adapter=engine.adapter_identity(c.ADAPTER,'sft4375',base)
    c.require(Path(adapter['path']).resolve()==c.ADAPTER.resolve() and adapter['files_sha256']['adapter_model.safetensors']==c.SFT_SHA,'Wrong predeclared SFT')
    alias=engine.legacy_base_config_alias(base,adapter)
    allowed={str((Path(identity['path'])/name).resolve()):h for identity in (base,adapter) for name,h in identity['files_sha256'].items()}
    allowed[str(c.MODEL_LOCK.resolve())]=base['model_lock_sha256'];allowed[alias['legacy_base_config']]=alias['config_sha256']
    c.require(str(Path(alias['legacy_base_config']).parent) not in allowed,'Legacy permission may only cover its exact config file')
    return base,adapter,alias,allowed


def prediction_config(recipe,spec,data,base,adapter,alias,allowed):
    return dict(schema=SCHEMA,policy='sft4375',model=dict(base_model_sha256=c.BASE_SHA,adapter_sha256=c.SFT_SHA,step=4375,epoch=1),
        cohort=spec,base=base,adapter=adapter,data_manifest_sha256=c.sha(data.directory/'manifest.json'),data_complete_sha256=c.sha(data.directory/'COMPLETE'),
        n_questions=len(data),temperature=1.0,calibration='none',precision='bf16',device='cuda:0',world_size=1,max_length=10000,
        micro_max_rows=recipe['micro_max_rows'],micro_max_tokens=recipe['micro_max_tokens'],candidate_unit='exact_catalog_item',
        candidate_pool_unchanged=True,history_and_options_unchanged=True,native_ids_reused_without_rendering=True,requested_k=10,
        single_joint_softmax_per_query=True,metric_supervision_not_read=True,forward_fields=['input_ids','attention_mask','slot_idx','slot_batch','nopts'],
        exact_legacy_base_config_alias=alias,guard_approved_exact_files_sha256=allowed,source_sha256=c.source_identity(),production_result_eligible=True)


def verify_files(directory,seal):
    directory=Path(directory).resolve()
    for name,h in seal['files_sha256'].items():
        path=(directory/name).resolve();c.require(path.is_relative_to(directory) and c.sha(path)==h,'Sealed payload changed: '+str(path))


def audit_evaluation(out,spec,data=None,*,require_production=True):
    out=Path(out).resolve();cfg=c.read(out/'run_config.json');seal=c.read(out/'COMPLETE')
    data=data or c.strict_dataset(spec)
    c.require(cfg['schema']==seal['schema']==SCHEMA and cfg['policy']=='sft4375' and cfg['cohort']==spec and cfg['n_questions']==seal['n_questions']==len(data) and
        cfg['model']==dict(base_model_sha256=c.BASE_SHA,adapter_sha256=c.SFT_SHA,step=4375,epoch=1) and cfg['temperature']==1.0 and cfg['calibration']=='none' and
        cfg['world_size']==1 and cfg['requested_k']==10 and cfg['candidate_unit']=='exact_catalog_item' and cfg['candidate_pool_unchanged'] is True and
        cfg['history_and_options_unchanged'] is True and cfg['native_ids_reused_without_rendering'] is True and cfg['metric_supervision_not_read'] is True and
        cfg['source_sha256']==c.source_identity() and cfg['forward_fields']==['input_ids','attention_mask','slot_idx','slot_batch','nopts'] and
        cfg['data_manifest_sha256']==spec['native_manifest_sha256'] and cfg['data_complete_sha256']==spec['native_complete_sha256'],
        'SFT prediction does not bind the complete unchanged cohort/model/recipe')
    c.require(Path(cfg['base']['path']).resolve()==c.MODEL.resolve() and Path(cfg['adapter']['path']).resolve()==c.ADAPTER.resolve() and
        cfg['base']['files_sha256']['model.safetensors']==c.BASE_SHA and cfg['base']['files_sha256']['tokenizer.json']==c.TOKENIZER_SHA and
        all(cfg['adapter']['files_sha256'].get(k)==h for k,h in c.SFT_FILES.items()),'Measured SFT/base identity differs from the predeclared weights')
    alias=c.native_engine().legacy_base_config_alias(cfg['base'],cfg['adapter'])
    expected_allowed={str((Path(identity['path'])/name).resolve()):h for identity in (cfg['base'],cfg['adapter']) for name,h in identity['files_sha256'].items()}
    expected_allowed[str(c.MODEL_LOCK.resolve())]=cfg['base']['model_lock_sha256'];expected_allowed[alias['legacy_base_config']]=alias['config_sha256']
    expected_allowed.update({str((data.directory/info['file']).resolve()):info['sha256'] for info in data.manifest['files'].values()})
    expected_allowed.update({str(data.directory/name):c.sha(data.directory/name) for name in ('manifest.json','COMPLETE')})
    c.require(cfg['exact_legacy_base_config_alias']==alias and cfg['guard_approved_exact_files_sha256']==expected_allowed and
        str(Path(alias['legacy_base_config']).parent) not in expected_allowed,'Guard permits more than the exact measured model/native/config files')
    if require_production:c.require(cfg['production_result_eligible'] is seal['production_result_eligible'] is True,'Nonproduction prediction')
    c.require(seal['status']=='PASS' and seal['n_failures']==0 and seal['config_sha256']==c.jhash(cfg) and
        set(seal['files_sha256'])=={'run_config.json','loading_info.json','predictions.jsonl','predictions.journal.jsonl','predictions.journal.COMPLETE.json'},'Incomplete SFT output')
    verify_files(out,seal);validate_loading(c.read(out/'loading_info.json'))
    expected=dict(enumerate(data.rows));records=read_journal(out/'predictions.journal.jsonl',expected)
    part=c.read(out/'predictions.journal.COMPLETE.json')
    c.require(part['config_sha256']==c.jhash(cfg) and part['sha256']==c.sha(out/'predictions.journal.jsonl') and part['n_questions']==len(data) and
        set(records)==set(expected),'SFT journal coverage differs')
    published=[json.loads(line) for line in (out/'predictions.jsonl').open()]
    c.require(published==[records[i] for i in expected],'SFT published UID/order/options differ from its journal')
    return cfg,published


def execute_inference(data,model,cfg,out,*,device,resume=False,loading,physical_gpu=None,stop=None):
    """Exact old joint-choice kernel; also exercised with tiny CPU fixtures."""
    import torch
    out=Path(out);out.mkdir(parents=True,exist_ok=True);stop=stop or [False]
    expected=dict(enumerate(data.rows));fingerprint=c.jhash(cfg);path=out/'predictions.journal.jsonl'
    if (out/'run_config.json').exists():c.require(resume and c.read(out/'run_config.json')==cfg,'Cannot resume another SFT configuration')
    else:c.stable(out/'run_config.json',cfg)
    if (out/'COMPLETE').exists():return audit_evaluation(out,cfg['cohort'],data,require_production=cfg['production_result_eligible'])[0]
    c.require(resume or not path.exists(),'Existing SFT journal requires explicit resume')
    restored=read_journal(path,expected,repair_tail=resume)
    c.stable(out/'loading_info.json',loading)
    batches=microbatches([i for i in expected if i not in restored],data.lengths,cfg['micro_max_rows'],cfg['micro_max_tokens'])
    with path.open('ab') as handle:
        def score(indices):
            c.require(not stop[0],'SFT safely stopped at a complete microbatch')
            try:
                inputs=inference_collate([data[i] for i in indices],model.tok.pad_token_id)
                c.require(set(inputs)==set(cfg['forward_fields']) and 'golds' not in inputs,'Only GT-free native forward tensors may pass')
                inputs={k:v.to(device) for k,v in inputs.items()}
                autocast=torch.autocast('cuda',dtype=torch.bfloat16) if str(device).startswith('cuda') else nullcontext()
                with torch.inference_mode(),autocast:raw=model(inputs).float()
                z,p=joint_distribution(raw,len(indices))
                values=[(i,z[j].cpu().tolist(),p[j].cpu().tolist()) for j,i in enumerate(indices)]
            except torch.cuda.OutOfMemoryError:
                c.require(len(indices)>1,'A full original query cannot fit')
                if 'inputs' in locals():del inputs
                if 'raw' in locals():del raw
                if 'z' in locals():del z
                if 'p' in locals():del p
                torch.cuda.empty_cache();middle=len(indices)//2;score(indices[:middle]);score(indices[middle:]);return
            for index,logits,probs in values:handle.write(canonical(prediction_record(expected[index],logits,probs))+b'\n')
            handle.flush();os.fsync(handle.fileno())
        completed=len(restored)
        for indices in batches:
            score(indices);completed+=len(indices)
            common.atomic_json(out/'progress.json',dict(completed=completed,total=len(data),physical_gpu=physical_gpu,time=time.time()))
    restored=read_journal(path,expected);c.require(set(restored)==set(expected),'SFT inference omitted official queries')
    c.stable(out/'predictions.journal.COMPLETE.json',dict(config_sha256=fingerprint,sha256=c.sha(path),n_questions=len(data)))
    with (out/'predictions.jsonl').open('wb') as stream:
        for i in expected:stream.write(canonical(restored[i])+b'\n')
    names=('run_config.json','loading_info.json','predictions.jsonl','predictions.journal.jsonl','predictions.journal.COMPLETE.json')
    c.stable(out/'COMPLETE',dict(schema=SCHEMA,status='PASS',n_questions=len(data),n_failures=0,config_sha256=fingerprint,
        production_result_eligible=cfg['production_result_eligible'],files_sha256={n:c.sha(out/n) for n in names}))
    return cfg


def require_priority(recipe):
    path=Path(recipe['out'])/'priority/COMPLETE.json';seal=c.read(path)
    c.require(seal['schema']==c.SCHEMA+'_priority' and seal['status']=='PASS','CE4 priority proof missing')
    for p,h in seal['evidence_sha256'].items():c.require(c.sha(p)==h,'CE4 priority evidence changed')


def infer(args):
    recipe,_=c.verify_recipe(args.plan);spec=c.get_cohort(recipe,args.cohort);require_priority(recipe)
    out=Path(recipe['out'])/'evaluations'/spec['key']
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','');c.require(visible in ('0','3','6','7'),'Exactly one authorized physical GPU must be assigned by the shared controller')
    # The irreversible first guard protects all GT before input/model proofs.
    engine=c.native_engine();labels=[s['labels'] for s in recipe['cohorts']]
    initial,_=engine.guard_policy(labels,{})
    sys.addaudithook(initial)
    data=c.strict_dataset(spec);base,adapter,alias,allowed=measured_policy()
    for filename,info in data.manifest['files'].items():allowed[str((data.directory/info['file']).resolve())]=info['sha256']
    for name in ('manifest.json','COMPLETE'):allowed[str(data.directory/name)]=c.sha(data.directory/name)
    broad,_=engine.guard_policy([*labels,str(c.ROOT/'data'),str(c.ROOT/'runs')],allowed)
    sys.addaudithook(broad)
    cfg=prediction_config(recipe,spec,data,base,adapter,alias,allowed)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'COMPLETE').exists():c.require(args.resume,'Already sealed');audit_evaluation(out,spec,data);return
        import torch
        c.require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA BF16 required')
        torch.cuda.set_device(0);model,loading=common.load_model(c.MODEL,c.ADAPTER);validate_loading(loading);model.to('cuda:0').eval()
        c.require(all(not p.requires_grad for p in model.parameters()),'Inference policy must be frozen')
        stop=[False]
        for signum in (signal.SIGTERM,signal.SIGINT):signal.signal(signum,lambda *_:stop.__setitem__(0,True))
        execute_inference(data,model,cfg,out,device='cuda:0',resume=args.resume,loading=loading,physical_gpu=int(visible),stop=stop)
        audit_evaluation(out,spec,data)


def audit_joint(spec,data):
    """Adopt exact old RL4 predictions; never re-infer or scan its weights."""
    out=Path(spec['joint']);cfg=c.read(out/'run_config.json');seal=c.read(out/'COMPLETE')
    c.require(cfg['schema']=='sidreasoner_joint_rl_probability_rerank_v1' and cfg['protocol']=='exact_item' and cfg['retriever']==spec['retriever'] and
        cfg['domain']==spec['domain'] and cfg['variant']==spec['variant'] and cfg['split']=='test' and cfg['epoch']==4 and cfg['training_scope']=='joint_three_domains' and
        cfg['adapter']['files_sha256']['adapter_model.safetensors']==c.JOINT_SHA and cfg['base']['files_sha256']['model.safetensors']==c.BASE_SHA and
        Path(cfg['data']).resolve()==data.directory.resolve() and
        cfg['data_manifest_sha256']==spec['native_manifest_sha256'] and cfg['data_complete_sha256']==spec['native_complete_sha256'] and
        cfg['n_questions']==seal['n_questions']==len(data) and cfg['temperature']==1.0 and cfg['candidate_pool_unchanged'] is True and
        cfg['single_joint_softmax_per_query'] is True and cfg['metric_supervision_not_read'] is True and cfg['candidate_unit']=='exact_catalog_item' and
        seal['status']=='PASS' and seal['config_sha256']==c.jhash(cfg),'Old RL4 reference is not the identical sealed pool/protocol')
    names={'run_config.json','loading_info.json','predictions.jsonl','predictions.journal.jsonl','predictions.journal.COMPLETE.json'}
    c.require(set(seal['files_sha256'])==names,'Old joint completion omits evidence');verify_files(out,seal)
    for p,h in cfg['source_sha256'].items():c.require(c.sha(c.ROOT/p)==h,'Old joint source changed')
    validate_loading(c.read(out/'loading_info.json'))
    expected=dict(enumerate(data.rows));journal=read_journal(out/'predictions.journal.jsonl',expected);part=c.read(out/'predictions.journal.COMPLETE.json')
    published=[json.loads(line) for line in (out/'predictions.jsonl').open()]
    c.require(set(journal)==set(expected) and published==[journal[i] for i in expected] and
        part['sha256']==c.sha(out/'predictions.journal.jsonl') and part['config_sha256']==c.jhash(cfg) and part['n_questions']==len(data),
        'Old joint prediction UID/history/options/math coverage differs')
    return cfg,published


def paired_contrast(rows,left,right,*,resamples=2000,seed=42):
    adapted=[dict(user_id=r['user_id'],sasrec=r[right],decider=r[left]) for r in rows]
    result=paired_user_bootstrap(adapted,resamples=resamples,seed=seed)
    result.update(left=left,right=right,delta_direction=left+' minus '+right,
        point={k:math.fsum(r[left][k]-r[right][k] for r in rows)/len(rows) for k in METRIC_KEYS})
    return result


def score(args):
    recipe,_=c.verify_recipe(args.plan);spec=c.get_cohort(recipe,args.cohort);out=Path(recipe['out'])/'metrics'/spec['key']
    # Same immutable-input resume; never open a GT row to validate a sealed score.
    if (out/'COMPLETE').exists():
        seal=c.read(out/'COMPLETE');c.require(seal['schema']==SCORE_SCHEMA and seal['status']=='PASS','Bad completed score')
        verify_files(out,seal)
        for p,h in seal['evidence_sha256'].items():c.require(c.sha(p)==h,'Completed score evidence changed')
        return c.read(out/'metrics.json')
    labeldir=Path(spec['labels']);lm=c.read(labeldir/'manifest.json');label=labeldir/lm['labels_file']
    state,guard=c.gt_guard(label);sys.addaudithook(guard)
    data=c.strict_dataset(spec);sft_dir=Path(recipe['out'])/'evaluations'/spec['key'];sft_cfg,sft=audit_evaluation(sft_dir,spec,data)
    joint_cfg,joint=audit_joint(spec,data)
    c.require(lm['schema']==spec['label_schema'] and lm['n_questions']==len(data) and lm['native_manifest_sha256']==spec['native_manifest_sha256'] and
        label.resolve().is_relative_to(labeldir.resolve()) and label.name=='labels.jsonl','Wrong GT sidecar schema/path/cohort')
    evidence={**spec['evidence_sha256'],str(sft_dir/'COMPLETE'):c.sha(sft_dir/'COMPLETE'),str(sft_dir/'predictions.jsonl'):c.sha(sft_dir/'predictions.jsonl'),
        str(Path(spec['joint'])/'predictions.jsonl'):c.sha(Path(spec['joint'])/'predictions.jsonl'),str(Path(args.plan).resolve()):c.sha(args.plan)}
    # Opening the one exact GT sidecar becomes possible only at this point.
    state['allowed_label']=state['candidate_label'];c.require(c.sha(label)==lm['labels_sha256'],'GT sidecar bytes changed');evidence[str(label)]=lm['labels_sha256']
    labels=[json.loads(line) for line in label.open()]
    sft_metrics=exact_item_metrics(sft,labels);joint_metrics=exact_item_metrics(joint,labels)
    paired=[]
    for a,b in zip(sft_metrics['per_query'],joint_metrics['per_query']):
        c.require(all(a[k]==b[k] for k in ('sample_id','domain','user_id','pool_size','retriever','collision_diagnostics')),'Three-way same-query/pool/GT join differs')
        row={k:a[k] for k in ('sample_id','domain','user_id','pool_size','collision_diagnostics')}
        row.update(retriever=a['retriever'],sft4375=a['decider'],joint_rl4=b['decider']);paired.append(row)
    c.require(len(paired)==spec['n_questions'] and len({str(r['user_id']) for r in paired})==spec['n_users'] and
        all(r[m]['recall_at_10']==r['retriever']['recall_at_10'] for r in paired for m in ('sft4375','joint_rl4')),'Full denominator/users or Top10 invariant changed')
    models={name:{k:math.fsum(r[name][k] for r in paired)/len(paired) for k in (*METRIC_KEYS,'pool_recall')} for name in ('retriever','sft4375','joint_rl4')}
    result=dict(schema=SCORE_SCHEMA,status='PASS',cohort=spec,n_questions=len(paired),n_users=spec['n_users'],metric_unit='exact_catalog_item_id',
        models=models,gt_absent_count=sum(not r['retriever']['pool_recall'] for r in paired),top10_recall_invariant=True,pool_unchanged=True,
        contrasts={left+'_minus_'+right:paired_contrast(paired,left,right,resamples=recipe['resamples'],seed=recipe['seed']) for left,right in
            [('sft4375','retriever'),('joint_rl4','retriever'),('joint_rl4','sft4375')]},collision_diagnostics=sft_metrics['collision_diagnostics'],
        source_sha256=c.source_identity(),evidence_sha256=evidence,test_selection='none; all predeclared30 complete cohorts; no fitting',
        legacy_joint_weight_verification='Inherited sealed RL4 adapter/base SHA and original complete inference; original weight bytes not rescanned here',
        legacy_joint_CI_untouched=True,new_bootstrap=dict(resamples=2000,seed=42,scope='each fixed cohort separately; pointwise; no training seed or multiplicity correction'),
        sft_adapter_sha256=c.SFT_SHA,joint_adapter_sha256=c.JOINT_SHA)
    c.stable(out/'metrics.json',result)
    with (out/'per_query.jsonl').open('wb') as stream:
        for r in paired:stream.write(canonical(r)+b'\n')
    c.stable(out/'COMPLETE',dict(schema=SCORE_SCHEMA,status='PASS',n_questions=len(paired),cohort_key=spec['key'],
        files_sha256={n:c.sha(out/n) for n in ('metrics.json','per_query.jsonl')},evidence_sha256=evidence,GT_read_only_after_both_model_audits=True))
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['infer','score']);parser.add_argument('--plan',type=Path,default=c.PLAN)
    parser.add_argument('--cohort',required=True);parser.add_argument('--resume',action='store_true');args=parser.parse_args(argv)
    if args.mode=='infer':infer(args)
    else:result=score(args);print(json.dumps({'status':result['status'],'n_questions':result['n_questions'],'cohort':args.cohort}))


if __name__=='__main__':main()
