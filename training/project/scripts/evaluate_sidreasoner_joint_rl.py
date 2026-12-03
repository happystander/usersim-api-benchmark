#!/usr/bin/env python3
"""Evaluate a genuine three-domain joint RL adapter on unchanged sealed cohorts.

Recommendation inference is GT-blind; its metrics command first audits complete
predictions and only then opens the independent labels. No adapter metadata or
old evaluator module is rewritten to impersonate independent-domain training.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime
import fcntl
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/name) for name in ('scripts','src','vendor/decider')]
from decider_usersim.amazon_natural_rerank import canonical,digest,inference_collate,prediction_record,require
from evaluate_decider_amazon_natural_rerank import read_journal,validate_loading
import evaluate_decider_benchmarks as common
import evaluate_sidreasoner_tiger_prior as sid
import evaluate_sidreasoner_tiger_prior_c_extension_ood as ood
import evaluate_sidreasoner_sasrec_transfer as sasrec
import evaluate_sidreasoner_multi_retriever as multi
import evaluate_sidreasoner_letter_collision_v2 as letter_v2
from decider_usersim.runtime import microbatches

SCHEMA='sidreasoner_joint_rl_probability_rerank_v1'
OOD_SCHEMA='sidreasoner_joint_rl_ood_v1'
TRAINING_SCOPE='joint_three_domains'
TRAINING_DOMAINS=('amazon_industrial','amazon_games','amazon_office')
RETRIEVERS=('sasrec','caser','gru4rec','hstu','letter')
SOURCES=tuple(sorted(set(sid.SOURCES)|set(ood.SOURCES)|set(sasrec.SOURCES)|set(multi.SOURCES)|set(letter_v2.SOURCES)|{
 'scripts/evaluate_sidreasoner_joint_rl.py','scripts/train_sidreasoner_joint_rl.py',
 'src/decider_usersim/sidreasoner_joint_rl_data.py'}))
OWNED_OUTPUT=None


def read(path):return json.loads(Path(path).read_text())
def rows(path):return [json.loads(line) for line in Path(path).read_text().splitlines()]
def atomic(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 temporary=path.with_name(path.name+f'.tmp.{os.getpid()}');temporary.write_bytes(canonical(value)+b'\n');os.replace(temporary,path)
def joint_trainer():return importlib.import_module('train_sidreasoner_joint_rl')
def source_identity(root=ROOT):
 sources=set(SOURCES)
 sources.update(joint_trainer().source_identity())
 sources.add('scripts/evaluate_sidreasoner_joint_rl.py')
 return {name:digest(Path(root)/name) for name in sorted(sources)}

def stage_plan(epochs=(1,2,3,4),retrievers=RETRIEVERS):
 """Fixed coverage, independent of outcomes: 80 core + 60 optional exact jobs."""
 require(tuple(epochs)==tuple(sorted(set(epochs))) and all(epoch in (1,2,3,4) for epoch in epochs),'Invalid joint evaluation epochs')
 require(len(set(retrievers))==len(retrievers) and set(retrievers)<=set(RETRIEVERS),'Unknown/duplicate transfer retriever')
 stages=[]
 for epoch in epochs:
  for domain in TRAINING_DOMAINS:
   for variant in ('A','B','C'):
    for split in ('validation','test'):
     stages.append({'epoch':epoch,'protocol':'tiger_sid','domain':domain,'variant':variant,'split':split})
  for kind in ('rating','usersim'):stages.append({'epoch':epoch,'protocol':'ood','kind':kind})
  if epoch==4:
   for retriever in retrievers:
    for domain in TRAINING_DOMAINS:
     for variant in ('A','C'):
      for split in ('validation','test'):
       stages.append({'epoch':epoch,'protocol':'exact_item','retriever':retriever,'domain':domain,'variant':variant,'split':split})
 return stages


def measured_model(model,adapter,model_lock,epoch):
 require(epoch in (1,2,3,4),'Joint evaluation needs an exact epoch 1..4 endpoint')
 base,_=common.model_identity(model,None,model_lock)
 verified=joint_trainer().verify_joint_adapter(Path(adapter).resolve(),epoch=epoch,require_production=True)
 require(verified.get('status')=='PASS','Joint checkpoint verifier did not accept production weights')
 config=verified['config'];progress=verified['progress'];identity=sid.adapter_identity(adapter)
 require(config.get('schema')=='sidreasoner_joint_rl_run_v1' and config.get('stage')=='sidreasoner_joint_tiger_prior_rl4_v1' and
  config.get('domain')=='joint_amazon_three_domains' and config.get('training_scope')==TRAINING_SCOPE and
  config.get('training_domains')==list(TRAINING_DOMAINS) and config.get('epochs')==4 and config.get('arm')=='tiltsoft' and
  config.get('rho')==.7 and config.get('reward_scale')==.5 and config.get('tiger_temperature')==1. and
  config.get('extra_kl')==.001 and config.get('n_train')==124316 and config.get('global_batch')==48 and
  config.get('updates_per_epoch')==2590 and config.get('total_updates')==10360,
  'Adapter is not the real mixed-domain four-epoch joint experiment')
 require(progress.get('epoch')==epoch and progress.get('epoch_endpoint') is True and progress.get('next_batch')==0 and
  progress.get('update')==2590*epoch and progress.get('questions_seen')==124316*epoch,
  'Joint evaluation requires a complete production epoch endpoint')
 require(verified['checkpoint_sha256']==identity['files_sha256']['COMPLETE'] and
  verified['adapter_sha256']==identity['files_sha256']['adapter_model.safetensors'] and
  all(identity['files_sha256'].get(name,digest(Path(adapter)/name))==sha for name,sha in verified['files_sha256'].items()),
  'Joint verified checkpoint differs from measured adapter bytes')
 require(read(Path(adapter)/'run_config.json')==config and read(Path(adapter)/'progress.json')==progress,
  'Joint config/cursor changed after verification')
 base_files=config.get('base_files_sha256')
 require(base_files and all(base['files_sha256'].get(name)==sha for name,sha in base_files.items()) and
  base['model_lock_sha256']==sid.LOCK_SHA256,'Joint adapter and released v8 base differ')
 ac=identity['config']
 require(ac.get('peft_type')=='LORA' and ac.get('r')==16 and ac.get('lora_alpha')==32 and ac.get('bias')=='none' and
  not ac.get('modules_to_save'),'Joint model must retain r16 alpha32 LoRA-only adaptation')
 from safetensors import safe_open
 with safe_open(Path(adapter)/'adapter_model.safetensors',framework='pt',device='cpu') as handle:
  keys=list(handle.keys());require(len(keys)==372 and all('.lora_A.' in key or '.lora_B.' in key for key in keys),'Expected all 372 joint LoRA A/B tensors')
  for key in keys:
   shape=handle.get_slice(key).get_shape()
   require(len(shape)==2 and shape[0 if '.lora_A.' in key else 1]==16,'Joint adapter rank changed')
 metadata={'policy':'joint_three_domain_tiger_prior','training_scope':TRAINING_SCOPE,'training_domains':list(TRAINING_DOMAINS),
  'training_policy_identity':verified,'arm':'tiltsoft','reference_policy':'sft4375','joint_epoch':epoch}
 return base,identity,metadata


def verified_dataset(directory,domain,variant,protocol,retriever=None):
 require(domain in TRAINING_DOMAINS,'Unknown evaluation domain')
 if protocol=='tiger_sid':
  require(retriever is None and variant in ('A','B','C'),'TIGER SID protocol uses A/B/C without a foreign retriever')
  return sid.verify_dataset(sid.NaturalRerankDataset(directory),domain,variant)
 require(protocol=='exact_item' and retriever in RETRIEVERS and variant in ('A','C'),'Invalid exact-item transfer protocol')
 if retriever=='sasrec':data=sasrec.verified_dataset(directory,domain,variant)
 elif retriever=='letter':data=letter_v2.verified_dataset(directory,domain,variant)
 else:data=multi.verified_dataset(directory,domain,variant)
 expected='SASRec' if retriever=='sasrec' else retriever
 require(data.manifest.get('retrieval_model')==expected,'Exact-item cache belongs to another retriever')
 if retriever!='letter':
  # Replay the original GT-blind pool->cache chain. Older generic readers check
  # native arrays/counts but do not themselves reopen the retriever-selection
  # seals, so a real joint run must bind those unchanged sources explicitly.
  builder=importlib.import_module('build_sidreasoner_sasrec_transfer_native' if retriever=='sasrec'
                                  else 'build_sidreasoner_multi_retriever_native')
  evidence=data.manifest.get('source_evidence_sha256',{})
  rank_paths=[Path(path) for path in evidence if Path(path).name=='rankings.jsonl']
  query_paths=[Path(path) for path in evidence if Path(path).name==f'queries_{data.manifest["split"]}.jsonl']
  catalog_paths=[Path(path) for path in evidence if Path(path).name=='catalog.json']
  require(len(rank_paths)==len(query_paths)==len(catalog_paths)==1,'Native pool lacks unique original retriever/query evidence')
  if retriever=='sasrec':pins=builder.verify_ranking_export(rank_paths[0],query_paths[0],catalog_paths[0])
  else:pins=builder.verify_ranking_export(rank_paths[0],query_paths[0],catalog_paths[0],retriever)
  require(all(evidence.get(path)==sha for path,sha in pins.items()),'Natural pool no longer binds its sealed retriever choice')
  for path,sha in evidence.items():require(Path(path).is_absolute() and digest(path)==sha,'Natural pool source evidence changed')
 return data


def audit_evaluation(out,dataset=None):
 out=Path(out).resolve();cfg=read(out/'run_config.json');done=read(out/'COMPLETE')
 require(cfg.get('schema')==SCHEMA and cfg.get('training_scope')==TRAINING_SCOPE and
  cfg.get('training_domains')==list(TRAINING_DOMAINS) and cfg.get('domain')==cfg.get('evaluation_domain') and
  cfg.get('world_size')==1 and len(cfg.get('physical_devices',[]))==1 and type(cfg['physical_devices'][0]) is int and
  cfg['physical_devices'][0]>=0 and cfg.get('temperature')==1. and cfg.get('requested_k')==10 and
  cfg.get('candidate_pool_unchanged') is True and cfg.get('single_joint_softmax_per_query') is True and
  cfg.get('metric_supervision_not_read') is True and cfg.get('score_fusion') is False,'Invalid genuine-joint evaluation protocol')
 data=dataset or verified_dataset(cfg['data'],cfg['domain'],cfg['rank_hint_variant'],cfg['protocol'],cfg.get('retriever'))
 require(data.directory==Path(cfg['data']).resolve() and cfg['data_manifest_sha256']==digest(data.directory/'manifest.json') and
  cfg['data_complete_sha256']==digest(data.directory/'COMPLETE') and cfg['n_questions']==len(data) and
  cfg['split']==data.manifest['split'] and done.get('status')=='PASS' and done.get('n_questions')==len(data) and
  done.get('config_sha256')==common.json_hash(cfg),'Joint inference completion binds another cache')
 require(not any((out/name).exists() for name in ('FAILED.json','STOPPED.json')),'Unresolved joint inference stop/failure')
 names={'run_config.json','predictions.jsonl','predictions.journal.jsonl','predictions.journal.COMPLETE.json','loading_info.json'}
 require(set(done.get('files_sha256',{}))==names,'Joint inference seal omits evidence')
 for name,sha in done['files_sha256'].items():require(digest(out/name)==sha,'Joint inference file changed')
 require(cfg['source_sha256']==source_identity(),'Joint evaluation runtime sources changed')
 base,identity,metadata=measured_model(cfg['base']['path'],cfg['adapter']['path'],cfg['base']['model_lock_path'],cfg['epoch'])
 require(base==cfg['base'] and identity==cfg['adapter'] and cfg['training_policy']==metadata,'Joint measured training identity changed')
 validate_loading(read(out/'loading_info.json'))
 expected=dict(enumerate(data.rows));journal=out/'predictions.journal.jsonl';part=read(out/'predictions.journal.COMPLETE.json')
 require(part.get('config_sha256')==common.json_hash(cfg) and part.get('sha256')==digest(journal) and
  part.get('n_questions')==len(data),'Joint prediction journal seal changed')
 restored=read_journal(journal,expected)
 require(set(restored)==set(expected),'Joint prediction journal omitted queries')
 predictions=rows(out/'predictions.jsonl');require(predictions==[restored[i] for i in expected],'Published joint predictions differ from journal')
 return cfg,predictions


def infer(args):
 global OWNED_OUTPUT
 require(args.device>=0 and int(os.environ.get('WORLD_SIZE','1'))==1 and int(os.environ.get('RANK','0'))==0,'Joint inference uses one reserved GPU process')
 require(args.prepare_only or os.environ.get('CUDA_VISIBLE_DEVICES')==str(args.device),'CUDA_VISIBLE_DEVICES must select the requested GPU')
 require(args.micro_max_rows>0 and args.micro_max_tokens>=10048,'Budget must fit an untruncated ten-option query')
 out,data,adapter,model=map(lambda p:Path(p).resolve(),(args.out,args.data,args.adapter,args.model))
 require(all(out!=p and not out.is_relative_to(p) and not p.is_relative_to(out) for p in (data,adapter,model)),'Evaluation output overlaps immutable inputs')
 out.mkdir(parents=True,exist_ok=True)
 with (out/'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);OWNED_OUTPUT=out
  if args.resume:
   for name in ('FAILED.json','STOPPED.json'):
    path=out/name
    if path.exists():path.rename(path.with_name(path.name+f'.previous.{time.time_ns()}'))
  stop=[False]
  for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:stop.__setitem__(0,True))
  dataset=verified_dataset(data,args.domain,args.variant,args.protocol,args.retriever)
  base,identity,metadata=measured_model(model,adapter,args.model_lock,args.epoch)
  for name,sha in dataset.manifest['tokenizer_files_sha256'].items():require(digest(model/name)==sha,'Joint cache tokenizer differs from pinned base')
  cfg={'schema':SCHEMA,'domain':args.domain,'evaluation_domain':args.domain,'epoch':args.epoch,'arm':'tiltsoft',
   'protocol':args.protocol,'retriever':args.retriever,'variant':args.variant,'rank_hint_variant':args.variant,
   **{key:metadata[key] for key in ('policy','training_scope','training_domains')},'training_policy':metadata,
   'base':base,'adapter':identity,'data':str(data),'data_manifest_sha256':digest(data/'manifest.json'),
   'data_complete_sha256':digest(data/'COMPLETE'),'n_questions':len(dataset),'split':dataset.manifest['split'],
   'world_size':1,'physical_devices':[args.device],'requested_k':10,'temperature':1.,'max_length':10000,'precision':'bf16',
   'candidate_unit':dataset.manifest['candidate_unit'],'retrieval_model':dataset.manifest.get('retrieval_model','TIGER'),
   'single_joint_softmax_per_query':True,'candidate_pool_unchanged':True,'metric_supervision_not_read':True,
   'score_fusion':False,'micro_max_rows':args.micro_max_rows,'micro_max_tokens':args.micro_max_tokens,
   'source_sha256':source_identity(),'packages':{name:importlib.metadata.version(name) for name in ('torch','transformers','peft','numpy')}}
  if args.protocol=='tiger_sid':
   cfg.update(inference_variant=sid.PROMPT_VARIANT,**{key:dataset.manifest[key] for key in
    ('baseline_native_manifest_sha256','baseline_complete_sha256','unchanged_fields_sha256')})
  fingerprint=common.json_hash(cfg);path=out/'run_config.json'
  if path.exists():require(read(path)==cfg and (args.resume or args.prepare_only),'Joint resume config differs')
  else:require(not args.resume,'Cannot resume uninitialized joint inference');atomic(path,cfg)
  if args.prepare_only:atomic(out/'PREPARED',{'status':'PASS','config_sha256':fingerprint,'gpu_started':False});return
  if (out/'COMPLETE').exists():require(args.resume,'Joint scoring already complete');audit_evaluation(out,dataset);return
  import torch
  require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA BF16 required')
  torch.cuda.set_device(0);device=torch.device('cuda',0)
  policy,loading=common.load_model(model,adapter);validate_loading(loading);policy.to(device).eval()
  require(all(not parameter.requires_grad for parameter in policy.parameters()),'Joint inference must freeze parameters')
  atomic(out/'loading_info.json',loading)
  expected=dict(enumerate(dataset.rows));journal=out/'predictions.journal.jsonl'
  require(args.resume or not journal.exists(),'Existing joint journal needs --resume')
  restored=read_journal(journal,expected,repair_tail=args.resume)
  batches=microbatches([i for i in expected if i not in restored],dataset.lengths,args.micro_max_rows,args.micro_max_tokens)
  with journal.open('ab') as stream:
   def score(indices):
    if stop[0]:raise KeyboardInterrupt('Joint inference safely stopped at a microbatch boundary')
    try:
     batch={key:value.to(device) for key,value in inference_collate([dataset[i] for i in indices],policy.tok.pad_token_id).items()}
     with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):logits=policy(batch).float()
     logits,probabilities=sid.joint_distribution(logits,len(indices))
     scored=[(i,logits[j].cpu().tolist(),probabilities[j].cpu().tolist()) for j,i in enumerate(indices)]
    except torch.cuda.OutOfMemoryError:
     require(len(indices)>1,'A complete joint ten-option query cannot fit GPU')
     if 'batch' in locals():del batch
     if 'logits' in locals():del logits
     if 'probabilities' in locals():del probabilities
     torch.cuda.empty_cache();middle=len(indices)//2;score(indices[:middle]);score(indices[middle:]);return
    for index,z,p in scored:stream.write(canonical(prediction_record(expected[index],z,p))+b'\n')
    stream.flush();os.fsync(stream.fileno())
   completed=len(restored)
   for indices in batches:
    score(indices);completed+=len(indices)
    progress={'time':datetime.now().astimezone().isoformat(),'domain':args.domain,'epoch':args.epoch,'protocol':args.protocol,
      'variant':args.variant,'completed':completed,'total':len(dataset)}
    atomic(out/'status.json',progress);print(json.dumps(progress),flush=True)
  restored=read_journal(journal,expected);require(set(restored)==set(expected),'Joint inference omitted official queries')
  atomic(out/'predictions.journal.COMPLETE.json',{'config_sha256':fingerprint,'sha256':digest(journal),'n_questions':len(dataset)})
  with (out/'predictions.jsonl').open('wb') as stream:
   for i in expected:stream.write(canonical(restored[i])+b'\n')
  names=('run_config.json','predictions.jsonl','predictions.journal.jsonl','predictions.journal.COMPLETE.json','loading_info.json')
  atomic(out/'COMPLETE',{'status':'PASS','config_sha256':fingerprint,'n_questions':len(dataset),
   'files_sha256':{name:digest(out/name) for name in names}})
  audit_evaluation(out,dataset)


def metrics(args):
 cfg,predictions=audit_evaluation(args.evaluation)
 labeldir=Path(args.labels).resolve();manifest=read(labeldir/'manifest.json');marker=read(labeldir/'COMPLETE')
 expected_schema=('sidreasoner_rerank_labels_v1' if cfg['protocol']=='tiger_sid' else
                  sasrec.LABEL_SCHEMA if cfg['retriever']=='sasrec' else multi.LABEL_SCHEMA)
 native_sha=cfg['baseline_native_manifest_sha256'] if cfg['protocol']=='tiger_sid' else cfg['data_manifest_sha256']
 require(marker.get('status')=='PASS' and marker.get('manifest_sha256')==digest(labeldir/'manifest.json') and
  manifest.get('schema')==expected_schema and manifest.get('n_questions')==cfg['n_questions'] and
  manifest.get('native_manifest_sha256')==native_sha,'Independent labels bind another joint evaluation cohort')
 path=(labeldir/manifest['labels_file']).resolve()
 require(path.is_relative_to(labeldir) and digest(path)==manifest['labels_sha256'],'Joint label payload changed')
 if cfg['protocol']=='tiger_sid':
  require(args.reference_evaluation,'TIGER joint probability diagnostics require same-cache SFT4375 reference')
  reference_cfg,reference=sid.audit_reference_evaluation(args.reference_evaluation,cfg,predictions)
  result=sid.probability_diagnostics(predictions,rows(path),reference)
  result.update(reference_evaluation=str(Path(args.reference_evaluation).resolve()),
    reference_evaluation_complete_sha256=digest(Path(args.reference_evaluation)/'COMPLETE'),
    reference_adapter_sha256=reference_cfg['adapter']['files_sha256']['adapter_model.safetensors'])
 else:
  kernel=sasrec if cfg['retriever']=='sasrec' else multi
  result=kernel.exact_item_metrics(predictions,rows(path))
  if cfg['retriever']=='sasrec':
   from decider_usersim.amazon_natural_rerank import paired_user_bootstrap as paired_retriever_bootstrap
  else:paired_retriever_bootstrap=multi.paired_retriever_bootstrap
  result['user_paired_bootstrap']=paired_retriever_bootstrap(result['per_query'],resamples=args.bootstrap_resamples,seed=args.seed)
 per_query=result.pop('per_query')
 result.update(status='PASS',domain=cfg['domain'],evaluation_domain=cfg['domain'],epoch=cfg['epoch'],arm='tiltsoft',
  training_scope=TRAINING_SCOPE,training_domains=list(TRAINING_DOMAINS),protocol=cfg['protocol'],retriever=cfg['retriever'],
  split=cfg['split'],variant=cfg['variant'],rank_hint_variant=cfg['variant'],policy=cfg['policy'],n_questions=cfg['n_questions'],
  evaluation_complete_sha256=digest(Path(args.evaluation)/'COMPLETE'),labels_manifest_sha256=digest(labeldir/'manifest.json'))
 out=Path(args.out).resolve();require(not out.exists(),'Refuse overwriting joint metric results');out.mkdir(parents=True)
 atomic(out/'metrics.json',result)
 with (out/'per_query.jsonl').open('wb') as stream:
  for row in per_query:stream.write(canonical(row)+b'\n')
 atomic(out/'COMPLETE',{'status':'PASS','files_sha256':{name:digest(out/name) for name in ('metrics.json','per_query.jsonl')}})
 return result


def prepare_ood(args):
 require(args.kind in ood.CACHE_PATHS and args.micro_max_rows>0 and args.micro_max_tokens>0,'Invalid joint OOD budget')
 cache_path=ood.CACHE_PATHS[args.kind]
 require(digest(cache_path/'manifest.json')==ood.CACHE_PINS[args.kind],'Joint OOD must reuse historical sealed cohort')
 cache=ood.RatingCache(cache_path) if args.kind=='rating' else ood.UserSimCache(cache_path)
 require(len(cache)==(16495 if args.kind=='rating' else 15200),'Incomplete joint OOD cache')
 base,identity,metadata=measured_model(args.model,args.adapter,args.model_lock,args.epoch)
 for name,sha in cache.manifest['tokenizer_files_sha256'].items():require(digest(Path(args.model)/name)==sha,'OOD cache tokenizer differs from joint base')
 out=Path(args.out).resolve()
 require(all(out!=path and not out.is_relative_to(path) and not path.is_relative_to(out) for path in
  (Path(args.model).resolve(),Path(args.adapter).resolve(),cache_path.resolve())),'Joint OOD output overlaps inputs')
 cfg={'schema':OOD_SCHEMA,'kind':args.kind,'epoch':args.epoch,'training_scope':TRAINING_SCOPE,'training_domains':list(TRAINING_DOMAINS),
  'domain_trained':'joint_amazon_three_domains','arm':'tiltsoft','base':base,'adapter':identity,'training_policy':metadata,
  'cache':str(cache_path),'cache_manifest_sha256':ood.CACHE_PINS[args.kind],'n_questions':len(cache),'temperature':1.,
  'selection':'every fixed joint epoch endpoint; OOD never used to choose checkpoint',
  'micro_max_rows':args.micro_max_rows,'micro_max_tokens':args.micro_max_tokens,'source_sha256':source_identity()}
 return cache,cfg,out


def seal_ood(out,config,records):
 require(len(records)==config['n_questions'] and sorted(row['index'] for row in records)==list(range(config['n_questions'])) and
  len({row['id'] for row in records})==len(records),'Cannot seal incomplete joint OOD cohort')
 grouped=defaultdict(list)
 for row in records:grouped[(row['domain'],row['task'])].append(row)
 tasks={}
 for (domain,task),group in sorted(grouped.items()):
  key=domain if domain==task else domain+'__'+task
  tasks[key]={'domain':domain,'task':task,**ood.task_metrics(group),**ood.calibration(group)}
 by_domain=defaultdict(list)
 for task in tasks.values():by_domain[task['domain']].append(task)
 domains={domain:{'n_questions':sum(x['n_questions'] for x in values),
  'accuracy':sum(x['accuracy']*x['n_questions'] for x in values)/sum(x['n_questions'] for x in values),
  'task_mean_macro_f1':sum(x['macro_f1'] for x in values)/len(values)} for domain,values in by_domain.items()}
 result={'status':'PASS','config':config,'tasks':tasks,'domains':domains,
  'calibration_caveat':'Balanced historical cohort; ECE is not natural-population calibration.',
  'metric_caveat':'Numeric correlations are per task, never pooled candidate positions or mixed domains.'}
 atomic(out/'metrics.json',result)
 lines=[f"# 联合三域 RL · epoch {config['epoch']} · 七域用户模拟测评",'',
   '| Domain / task | N | Accuracy | Macro-F1 | Expected Pearson | Expected Spearman |',
   '|---|---:|---:|---:|---:|---:|']
 fmt=lambda value:'—' if value is None else f'{value:.4f}'
 for name,r in tasks.items():lines.append(f"| {name} | {r['n_questions']} | {r['accuracy']:.2%} | {r['macro_f1']:.4f} | {fmt(r.get('expected_pearson'))} | {fmt(r.get('expected_spearman'))} |")
 (out/'report.md').write_text('\n'.join(lines)+'\n')
 atomic(out/'COMPLETE',{'status':'PASS','n_questions':len(records),'files_sha256':{name:digest(out/name) for name in
  ('run_config.json','predictions.jsonl','metrics.json','report.md','loading_info.json')}})
 return result


def audit_ood(out,config=None,cache=None):
 out=Path(out).resolve();saved=read(out/'run_config.json')
 require(saved.get('schema')==OOD_SCHEMA and saved.get('training_scope')==TRAINING_SCOPE and
  saved.get('training_domains')==list(TRAINING_DOMAINS),'Unknown or domain-specific OOD training identity')
 if config is None:
  args=argparse.Namespace(kind=saved['kind'],epoch=saved['epoch'],model=saved['base']['path'],adapter=saved['adapter']['path'],
   model_lock=saved['base']['model_lock_path'],out=str(out),micro_max_rows=saved['micro_max_rows'],micro_max_tokens=saved['micro_max_tokens'])
  cache,config,_=prepare_ood(args)
 require(saved==config and saved['source_sha256']==source_identity(),'Joint OOD source/config changed')
 require(not any((out/name).exists() for name in ('FAILED.json','STOPPED.json')),'Unresolved joint OOD failure or stop')
 marker=read(out/'COMPLETE');names={'run_config.json','predictions.jsonl','metrics.json','report.md','loading_info.json'}
 require(marker.get('status')=='PASS' and marker.get('n_questions')==config['n_questions'] and
  set(marker.get('files_sha256',{}))==names,'Incomplete joint OOD seal')
 for name,sha in marker['files_sha256'].items():require(digest(out/name)==sha,'Joint OOD report changed')
 validate_loading(read(out/'loading_info.json'))
 records=rows(out/'predictions.jsonl');require(len(records)==len(cache),'Joint OOD predictions omitted examples')
 require(sorted(row['index'] for row in records)==list(range(len(cache))) and len({row['id'] for row in records})==len(cache),'Joint OOD duplicate/missing examples')
 for row in records:ood.validate(row,ood.normalized_row(cache,row['index'],config['kind']))
 result=read(out/'metrics.json')
 require(result.get('config')==config and result.get('status')=='PASS' and
  sum(row['n_questions'] for row in result['tasks'].values())==len(cache),'Joint OOD metrics cohort differs')
 return config,records


def evaluate_ood(args):
 global OWNED_OUTPUT
 require(args.device>=0 and int(os.environ.get('WORLD_SIZE','1'))==1 and int(os.environ.get('RANK','0'))==0,
  'Joint OOD uses one reserved GPU process')
 require(args.prepare_only or os.environ.get('CUDA_VISIBLE_DEVICES')==str(args.device),'Joint OOD requires requested physical GPU visibility')
 cache,config,out=prepare_ood(args);out.mkdir(parents=True,exist_ok=True)
 with (out/'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);OWNED_OUTPUT=out
  if args.resume:
   for name in ('FAILED.json','STOPPED.json'):
    prior=out/name
    if prior.exists():prior.rename(prior.with_name(prior.name+f'.previous.{time.time_ns()}'))
  if args.prepare_only:atomic(out/'PREPARED',{'status':'PASS','config':config,'gpu_started':False});return
  path=out/'run_config.json'
  if path.exists():require(args.resume and read(path)==config,'Joint OOD resume identity differs')
  else:require(not args.resume,'Cannot resume uninitialized joint OOD');atomic(path,config)
  if (out/'COMPLETE').exists():audit_ood(out,config,cache);return
  expected={i:ood.normalized_row(cache,i,args.kind) for i in range(len(cache))}
  journal=out/'predictions.jsonl';restored=common.recover_journal(journal,expected,args.resume)
  for i,row in restored.items():ood.validate(row,expected[i])
  import torch
  from decider.model import collate
  require(torch.cuda.is_available() and torch.cuda.device_count()==1,'Joint OOD uses exactly one reserved GPU')
  device=torch.device('cuda',0);torch.cuda.set_device(device)
  model,loading=common.load_model(args.model,args.adapter);validate_loading(loading);model.to(device).eval().requires_grad_(False)
  atomic(out/'loading_info.json',loading);stop=[False]
  for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:stop.__setitem__(0,True))
  def score(indices):
   items=[dict(cache.item(i),golds=[-1]) for i in indices]
   batch={k:v.to(device) if torch.is_tensor(v) else v for k,v in collate(items,model.tok.pad_token_id).items()}
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):logits=model(batch).float()
   counts=torch.tensor([len(expected[i]['options']) for i in indices],device=device)
   logits=logits.masked_fill(torch.arange(logits.shape[-1],device=device)[None,:]>=counts[:,None],-torch.inf)
   logp=logits.log_softmax(-1);result=[]
   for offset,i in enumerate(indices):
    row=dict(expected[i]);k=len(row['options']);pred=int(logp[offset,:k].argmax())
    row.update(logits=logits[offset,:k].cpu().tolist(),probabilities=logp[offset,:k].exp().cpu().tolist(),prediction=pred,
     correct=pred==row['answer_index'],nll=-float(logp[offset,row['answer_index']]),input_ids_sha256=row['metadata']['input_ids_sha256'])
    ood.validate(row,expected[i]);result.append(row)
   return result
  todo=[i for i in expected if i not in restored]
  with journal.open('a') as stream:
   for indices in microbatches(todo,cache.lengths,args.micro_max_rows,args.micro_max_tokens):
    if stop[0]:raise KeyboardInterrupt('Joint OOD safely stopped at complete microbatch')
    for row in common.split_on_oom(indices,score,lambda _:torch.cuda.empty_cache()):
     stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');restored[row['index']]=row
    stream.flush();os.fsync(stream.fileno())
    print(json.dumps({'completed':len(restored),'total':len(cache),'kind':args.kind,'epoch':args.epoch}),flush=True)
  seal_ood(out,config,[restored[i] for i in range(len(cache))]);audit_ood(out,config,cache)


def parse_args(argv=None):
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
 for name in ('infer','ood'):
  q=sub.add_parser(name)
  for key in ('adapter','model','model-lock','out'):q.add_argument('--'+key,required=True)
  q.add_argument('--epoch',type=int,choices=(1,2,3,4),required=True);q.add_argument('--device',type=int,default=0)
  q.add_argument('--micro-max-rows',type=int,default=12);q.add_argument('--micro-max-tokens',type=int,default=32768)
  for key in ('prepare-only','resume'):q.add_argument('--'+key,action='store_true')
  if name=='infer':
   q.add_argument('--data',required=True);q.add_argument('--domain',choices=TRAINING_DOMAINS,required=True)
   q.add_argument('--variant',choices=('A','B','C'),required=True);q.add_argument('--protocol',choices=('tiger_sid','exact_item'),default='tiger_sid')
   q.add_argument('--retriever',choices=RETRIEVERS)
  else:q.add_argument('--kind',choices=('rating','usersim'),required=True)
 q=sub.add_parser('metrics')
 for key in ('evaluation','labels','out'):q.add_argument('--'+key,required=True)
 q.add_argument('--reference-evaluation');q.add_argument('--bootstrap-resamples',type=int,default=2000);q.add_argument('--seed',type=int,default=20261021)
 q=sub.add_parser('audit');q.add_argument('--out',required=True)
 q=sub.add_parser('plan');q.add_argument('--out',required=True)
 return p.parse_args(argv)


def main(argv=None):
 global OWNED_OUTPUT
 OWNED_OUTPUT=None;args=parse_args(argv)
 if args.command=='plan':
  plan=stage_plan();atomic(args.out,{'schema':SCHEMA+'_plan','status':'PASS','stages':plan,
   'n_inference_stages':len(plan),'core_inference_stages':80,'epoch4_transfer_stages':60,
   'ood_domains_per_kind':{'rating':3,'usersim':4},'same_joint_adapter_per_epoch':True});return
 if args.command=='metrics':return metrics(args)
 if args.command=='audit':
  cfg=read(Path(args.out)/'run_config.json');return audit_ood(args.out) if cfg.get('schema')==OOD_SCHEMA else audit_evaluation(args.out)
 try:return evaluate_ood(args) if args.command=='ood' else infer(args)
 except BaseException as error:
  if OWNED_OUTPUT==Path(args.out).resolve():atomic(OWNED_OUTPUT/('STOPPED.json' if isinstance(error,KeyboardInterrupt) else 'FAILED.json'),{'error':repr(error)})
  raise

if __name__=='__main__':main()
