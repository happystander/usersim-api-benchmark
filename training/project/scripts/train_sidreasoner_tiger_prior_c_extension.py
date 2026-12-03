#!/usr/bin/env python3
"""One extra all-C epoch from scheme-B epoch3, preserving Adam moments and SFT reference.

This is an independent fourth-epoch stage. Parent adapter/optimizer/RNG continue;
only the exhausted three-epoch learning-rate schedule is restarted. No ranks are
rendered in any training prompt. Parent experiment sources and artifacts remain
immutable.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'vendor/decider')]
import numpy as np
import torch
import train_sidreasoner_tiger_prior as parent
from decider_usersim.runtime import (
    StopRequest, atomic_json, audit_adapter_gradients, capture_rng,
    configure_gradient_checkpointing, epoch_order, global_batches, load_decision_model,
    lr_factor, microbatches, restore_rng, sha256_file, validate_item, write_training_state,
)
from decider_usersim.sidreasoner_domain_rl import validate_cursor as base_validate_cursor
from decider_usersim.sidreasoner_domain_rl_rank_curriculum import (
    audit_frozen_reference, state_digest, K_MIN,K_MAX,K_POLICY,RANK_PROVENANCE,
    SAMPLE_WEIGHTING,sample_weights_from_labels,sample_weight_summary,MODES,
    paired_policy_reference_logits,
)
from train_sidreasoner_tiger_prior import (
    STAT_NAMES,OBJECTIVE_REVISION,COUNTS,ALIASES,INIT_PINS,LOCK_SHA256,CHECKPOINT_FILES,
    objective_loss,objective_description,cache_aligned_tiger_scores,aligned_tiger_scores,
    group_metric_summaries,verify_initial_adapter,verify_base,verify_loaded_adapter,
    load_fixed_reference,frozen_config,write_pointer,read,
)

STAGE='sidreasoner_tiger_prior_c_only_extension_v1'
RUN_SCHEMA='sidreasoner_tiger_prior_c_extension_run_v1'
CHECKPOINT_SCHEMA='sidreasoner_tiger_prior_c_extension_checkpoint_v1'
PARENT_ROOT=ROOT/'runs/sidreasoner_tiger_prior_soft_20261018'
PARENT_FINAL_STEPS={'amazon_industrial':2268,'amazon_games':3072,'amazon_office':2433}
SOURCES=tuple(dict.fromkeys((
    'scripts/train_sidreasoner_tiger_prior_c_extension.py',
    'src/decider_usersim/sidreasoner_tiger_prior_c_extension_data.py',
    *parent.SOURCES)))
RUNTIME_CONTROLS={'resume','prepare_only'}
C_RATIOS={'A':0.,'B':0.,'C':1.}
C_RANK_PROVENANCE={**RANK_PROVENANCE,'rendered_retrieval_ranks':False}


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('model','model-lock','data','parent-checkpoint','out','domain'):
        p.add_argument('--'+key)
    p.add_argument('--init-adapter','--reference-adapter',dest='init_adapter')
    p.add_argument('--arm',choices=('tiltsoft',),default='tiltsoft')
    p.add_argument('--rho',type=float,default=.7)
    p.add_argument('--reward-scale',type=float,default=.5)
    p.add_argument('--tiger-temperature',type=float,default=1.)
    p.add_argument('--extra-kl',type=float,default=.001)
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--global-batch',type=int,default=48)
    p.add_argument('--micro-max-rows',type=int,default=12)
    p.add_argument('--micro-max-tokens',type=int,default=24576)
    p.add_argument('--max-length',type=int,default=10000)
    p.add_argument('--lr',type=float,default=1e-6)
    p.add_argument('--warmup',type=int,default=50)
    p.add_argument('--natural-sample-weight',type=float,default=1.)
    p.add_argument('--injected-sample-weight',type=float,default=.1)
    p.add_argument('--gradient-checkpointing',choices=('on',),default='on')
    p.add_argument('--seed',type=int,default=20261018)
    p.add_argument('--save-every',type=int,default=100)
    p.add_argument('--log-every',type=int,default=10)
    p.add_argument('--max-updates',type=int,default=0,help='Nonproduction GPU smoke-only stop limit')
    p.add_argument('--resume',help='latest or sealed checkpoint inside this extension run')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--cpu-smoke',action='store_true')
    a=p.parse_args(argv)
    if a.cpu_smoke:
        if not a.out:p.error('--cpu-smoke requires --out')
        return a
    missing=[k for k in ('model','model_lock','data','init_adapter','parent_checkpoint','out','domain') if not getattr(a,k)]
    if missing:p.error('Missing required arguments: '+', '.join(missing))
    a.domain=ALIASES.get(a.domain,a.domain)
    if a.domain not in COUNTS:p.error('Unknown domain')
    exact={'rho':.7,'reward_scale':.5,'tiger_temperature':1.,'extra_kl':.001,
        'epochs':1,'global_batch':48,'micro_max_rows':12,'micro_max_tokens':24576,
        'max_length':10000,'lr':1e-6,'warmup':50,'natural_sample_weight':1.,
        'injected_sample_weight':.1,'seed':20261018}
    if any(getattr(a,k)!=v for k,v in exact.items()):p.error('The authorized all-C extension recipe is immutable')
    if min(a.log_every,a.save_every)<1:p.error('Positive logging/save interval required')
    if a.max_updates<0:p.error('Nonnegative smoke stop limit required')
    return a


def validate_parent_checkpoint(directory,domain,reference_adapter=None):
    """Verify the exact complete production epoch3 source, including all files."""
    path=Path(directory).resolve()
    expected=PARENT_ROOT/'train'/domain/'tiltsoft'/'checkpoints'/f'step_{PARENT_FINAL_STEPS[domain]:08d}'
    if path!=expected.resolve():raise ValueError('Parent must be this domain scheme-B tiltsoft epoch3 endpoint')
    cfg=read(path/'run_config.json')
    parent.validate_checkpoint(path,path.parent.parent,cfg)
    progress=read(path/'progress.json')
    exact={'stage':parent.STAGE,'schema':'sidreasoner_tiger_prior_run_v1',
        'domain':domain,'arm':'tiltsoft','epochs':3,'global_batch':48,
        'rho':.7,'reward_scale':.5,'tiger_temperature':1.,'extra_kl':.001,
        'lr':1e-6,'warmup':50,'n_train':COUNTS[domain],
        'production_result_eligible':True,'objective_revision':OBJECTIVE_REVISION}
    if any(cfg.get(k)!=v for k,v in exact.items()):raise ValueError('Parent training contract changed')
    if (progress.get('epoch')!=3 or progress.get('update')!=PARENT_FINAL_STEPS[domain]
        or progress.get('questions_seen')!=3*COUNTS[domain] or progress.get('next_batch')!=0
        or progress.get('epoch_endpoint') is not True):raise ValueError('Parent is not a full three-epoch endpoint')
    if cfg.get('reference_identity',{}).get('files_sha256')!=INIT_PINS:
        raise ValueError('Parent reference identity is not original SFT4375')
    if reference_adapter is not None and str(Path(cfg['init_adapter']).resolve())!=str(Path(reference_adapter).resolve()):
        raise ValueError('Parent and extension reference paths differ')
    expected_sources={name:sha256_file(ROOT/name) for name in parent.SOURCES}
    if cfg.get('source_sha256')!=expected_sources:raise ValueError('Parent frozen source identity changed')
    seal=read(path/'COMPLETE')
    return {'path':str(path),'files_sha256':seal['files_sha256'],
        'complete_sha256':sha256_file(path/'COMPLETE'),'progress':progress,
        'run_config_sha256':sha256_file(path/'run_config.json'),'config':cfg}


def validate_cursor(progress,size,batch_size,parent_progress=None):
    """Extension cursor is local 0..1; cumulative counters identify total epoch4."""
    base_validate_cursor(progress,size,batch_size,epochs=1)
    if type(progress.get('tokens_seen')) is not int or progress['tokens_seen']<0:
        raise ValueError('Invalid extension token cursor')
    if parent_progress is not None:
        expected={'cumulative_epoch':3+progress['epoch'],
            'cumulative_update':parent_progress['update']+progress['update'],
            'cumulative_questions_seen':parent_progress['questions_seen']+progress['questions_seen'],
            'cumulative_tokens_seen':parent_progress['tokens_seen']+progress['tokens_seen']}
        if any(progress.get(k)!=v for k,v in expected.items()):
            raise ValueError('Local and cumulative extension cursor disagree')


def attach_cumulative_progress(progress,parent_progress):
    progress.update(cumulative_epoch=3+progress['epoch'],
        cumulative_update=parent_progress['update']+progress['update'],
        cumulative_questions_seen=parent_progress['questions_seen']+progress['questions_seen'],
        cumulative_tokens_seen=parent_progress['tokens_seen']+progress['tokens_seen'])
    return progress


def prepare(args):
    from decider_usersim.sidreasoner_tiger_prior_c_extension_data import TrainingDataset
    data=TrainingDataset(args.data,full_hashes=True)
    m=data.manifest
    if (len(data)!=COUNTS[args.domain] or m.get('domain')!=args.domain
        or m.get('curriculum_epoch')!=4 or m.get('mode_counts')!={'A':0,'B':0,'C':len(data)}
        or m.get('curriculum_ratios')!=C_RATIOS or m.get('validation_test_rows_used') is not False
        or m.get('rendered_retrieval_ranks') is not False):
        raise ValueError('Extension requires the full author train split and exclusively hidden ranks')
    if any(row.get('rank_hint_mode')!='C' or any(row.get('rank_hint_mask',[True])) for row in data.rows):
        raise ValueError('A rank was exposed in all-C training')
    cache_aligned_tiger_scores(data)
    parent_identity=validate_parent_checkpoint(args.parent_checkpoint,args.domain,args.init_adapter)
    parent_cfg=parent_identity['config']
    parent_data=parent_cfg['data_by_epoch']['3']
    if (m.get('source_parent_curriculum_manifest_sha256')!=parent_data['manifest_sha256']
        or m.get('source_parent_curriculum_complete_sha256')!=parent_data['complete_sha256']):
        raise ValueError('Extension data is not bound to the exact parent third-epoch data')
    reference=verify_initial_adapter(args.init_adapter)
    base=verify_base(args.model,args.model_lock)
    if base!=parent_cfg['base_files_sha256'] or base!=read(Path(args.init_adapter)/'run_config.json')['base_files_sha256']:
        raise ValueError('Parent, reference and current base differ')
    for name,expected in m['tokenizer_files_sha256'].items():
        tokenpath=(Path(args.model)/name).resolve()
        if not tokenpath.is_relative_to(Path(args.model).resolve()) or sha256_file(tokenpath)!=expected:
            raise ValueError('Extension cached tokenizer differs from the pinned base')
    steps=math.ceil(len(data)/args.global_batch)
    config={k:v for k,v in vars(args).items() if k not in RUNTIME_CONTROLS}
    for key in ('model','model_lock','data','init_adapter','parent_checkpoint','out'):
        config[key]=str(Path(config[key]).resolve())
    config.update(stage=STAGE,schema=RUN_SCHEMA,n_train=len(data),updates_per_epoch=steps,
        total_updates=steps,world_size=1,production_result_eligible=args.max_updates==0,
        smoke_max_updates=args.max_updates,
        data_sha256=sha256_file(data.directory/'manifest.json'),
        data_complete_sha256=sha256_file(data.directory/'COMPLETE'),
        parent_checkpoint_identity={k:v for k,v in parent_identity.items() if k!='config'},
        parent_epoch=3,target_cumulative_epoch=4,extension_epochs=1,
        curriculum_schedule={'4':C_RATIOS},primary_evaluation_variant='C',
        rank_hint_mode='C',rank_hint_masks='all_false',reference_prompt='same all-C native input as policy',
        policy_initialization='domain scheme-B tiltsoft epoch3 adapter',
        optimizer_carry='exact parent AdamW state including moments and step counters',
        rng_carry='exact parent checkpoint python/numpy/torch/CUDA states after model initialization',
        scheduler_transition='reset only LR: new one-epoch cosine warmup50 peak1e-6; parent schedule exhausted',
        shuffle_epoch_ordinal=3,batch_shuffle='torch randperm(seed+3), exactly one pass without replacement',
        base_files_sha256=base,model_lock_sha256=LOCK_SHA256,
        model_identity={'repo_id':'Mapika/decider-2b','tag':'v8','content_sha256':base},
        source_sha256={name:sha256_file(ROOT/name) for name in SOURCES},
        packages={name:importlib.metadata.version(name) for name in ('torch','transformers','peft','numpy','safetensors')},
        objective=objective_description(args.arm),objective_revision=OBJECTIVE_REVISION,
        objective_hyperparameters={'arm':'tiltsoft','rho':.7,'reward_scale':.5,'tiger_temperature':1.,'extra_kl':.001},
        kl_weight=.001,reference_policy='sft4375',
        reference_identity={'files_sha256':INIT_PINS,'frozen':True,'temperature':1.,'mode':'separate_frozen_gpu_model'},
        init_adapter_identity=reference,target_reference='original clean SFT4375, never epoch3',
        target_solver='adaptive exact KL tilt with GT target max(.7,p_ref_GT)',target_gradients=False,
        extra_kl_changes_unconstrained_soft_ce_optimum=True,
        tiger_score_source='candidate_tiger_scores recomputed SID+EOS loglikelihood including injected GT',
        tiger_score_alignment='candidate_item_ids SID map to prompt_candidate_item_ids, never candidate_scores',
        sample_weighting=SAMPLE_WEIGHTING,
        training_sample_weight_summary=sample_weight_summary(data.rows,1.,.1),
        gradient_accumulation='weighted microbatch numerators / optimizer-global weight sum',
        precision='bf16',adaptation='lora_only',lora_r=16,lora_alpha=32,training_dropout='disabled',
        weight_decay=0.,betas=[.9,.95],gradient_clip=1.,temperature=1.,
        runtime_topology='single_process_single_gpu_per_independent_domain',
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES',''),
        candidate_k_range=[8,14],candidate_k_policy=K_POLICY,**C_RANK_PROVENANCE,
        k_counts=m['k_counts'],validation_and_test='external natural TIGER pools, no injection, no training feedback')
    return data,config


def carry_optimizer_and_reset_schedule(optimizer,parent_state,total_updates,warmup=50,peak_lr=1e-6):
    """Preserve Adam moments exactly; intentionally replace exhausted parent LR cycle."""
    expected=state_digest(parent_state['optimizer'])
    optimizer.load_state_dict(parent_state['optimizer'])
    if state_digest(optimizer.state_dict())!=expected:
        raise ValueError('Parent AdamW state failed exact restoration')
    moments_before=state_digest(optimizer.state_dict()['state'])
    for group in optimizer.param_groups:
        group['lr']=peak_lr;group['initial_lr']=peak_lr
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:lr_factor(step,warmup,total_updates))
    if state_digest(optimizer.state_dict()['state'])!=moments_before or scheduler.last_epoch!=0:
        raise ValueError('Restarting LR changed Adam moments or schedule cursor')
    return scheduler,{'parent_optimizer_state_sha256':expected,
        'carried_adam_moments_sha256':moments_before,
        'parent_scheduler_state_sha256':state_digest(parent_state['scheduler']),
        'extension_scheduler_state_sha256':state_digest(scheduler.state_dict()),
        'new_schedule_last_epoch':scheduler.last_epoch,'new_schedule_initial_lr':optimizer.param_groups[0]['lr'],
        'optimizer_moments_preserved':True,'parent_scheduler_loaded':False,'lr_schedule_reset':True}


def validate_checkpoint(path,output,config):
    path,output=Path(path).resolve(),Path(output).resolve()
    if path.parent!=output/'checkpoints':raise ValueError('Extension checkpoint belongs to another run')
    seal=read(path/'COMPLETE')
    if (seal.get('schema')!=CHECKPOINT_SCHEMA or seal.get('stage')!=STAGE
        or seal.get('domain')!=config['domain'] or seal.get('data_sha256')!=config['data_sha256']
        or seal.get('arm')!='tiltsoft' or seal.get('objective_revision')!=OBJECTIVE_REVISION
        or seal.get('production_result_eligible')!=config['production_result_eligible']
        or seal.get('parent_complete_sha256')!=config['parent_checkpoint_identity']['complete_sha256']
        or set(seal.get('files_sha256',{}))!=set(CHECKPOINT_FILES)):
        raise ValueError('Extension checkpoint identity changed')
    for name in CHECKPOINT_FILES:
        if seal['files_sha256'][name]!=sha256_file(path/name):raise ValueError('Extension checkpoint seal mismatch: '+name)
    frozen_config(read(path/'run_config.json'),config)
    progress=read(path/'progress.json')
    validate_cursor(progress,config['n_train'],config['global_batch'],config['parent_checkpoint_identity']['progress'])
    if any(seal.get(k)!=progress[k] for k in ('epoch','update','cumulative_epoch','cumulative_update')):
        raise ValueError('Extension seal and local/cumulative cursor disagree')
    return seal


def verify_extension_adapter(directory,domain,cumulative_epoch=4,full_parent_hashes=True):
    """CPU-only complete epoch4 identity API for independent evaluation."""
    path=Path(directory).resolve();cfg=read(path/'run_config.json')
    seal=validate_checkpoint(path,path.parent.parent,cfg)
    progress=read(path/'progress.json')
    exact_recipe={'epochs':1,'arm':'tiltsoft','rho':.7,'reward_scale':.5,
        'tiger_temperature':1.,'extra_kl':.001,'global_batch':48,'lr':1e-6,'warmup':50,
        'micro_max_rows':12,'micro_max_tokens':24576,'max_length':10000,
        'natural_sample_weight':1.,'injected_sample_weight':.1,'gradient_checkpointing':'on',
        'seed':20261018,'n_train':COUNTS[domain],'parent_epoch':3,
        'target_cumulative_epoch':4,'extension_epochs':1,'rank_hint_mode':'C',
        'rank_hint_masks':'all_false','reference_policy':'sft4375',
        'model_lock_sha256':LOCK_SHA256,'rendered_retrieval_ranks':False}
    if any(cfg.get(k)!=v for k,v in exact_recipe.items()):
        raise ValueError('Extension recipe changed')
    if (cfg.get('schema')!=RUN_SCHEMA or cfg.get('domain')!=domain
        or cfg.get('target_cumulative_epoch')!=4 or cumulative_epoch!=4
        or cfg.get('production_result_eligible') is not True
        or cfg.get('reference_identity',{}).get('files_sha256')!=INIT_PINS
        or cfg.get('objective_hyperparameters')!=dict(arm='tiltsoft',rho=.7,reward_scale=.5,tiger_temperature=1.,extra_kl=.001)
        or cfg.get('curriculum_schedule')!={'4':C_RATIOS}
        or progress.get('epoch')!=1 or progress.get('epoch_endpoint') is not True
        or progress.get('cumulative_epoch')!=4 or progress.get('questions_seen')!=COUNTS[domain]):
        raise ValueError('Evaluation requires this domain complete fourth all-C epoch')
    if set(cfg['source_sha256'])!=set(SOURCES):raise ValueError('Extension source closure changed')
    for name,expected in cfg['source_sha256'].items():
        if sha256_file(ROOT/name)!=expected:raise ValueError('Extension training source changed: '+name)
    from decider_usersim.sidreasoner_tiger_prior_c_extension_data import TrainingDataset
    data=TrainingDataset(cfg['data'],full_hashes=True)
    if (len(data)!=COUNTS[domain] or data.manifest.get('domain')!=domain
        or sha256_file(data.directory/'manifest.json')!=cfg['data_sha256']
        or sha256_file(data.directory/'COMPLETE')!=cfg['data_complete_sha256']
        or data.manifest.get('mode_counts')!={'A':0,'B':0,'C':len(data)}
        or data.manifest.get('curriculum_ratios')!=C_RATIOS
        or data.manifest.get('validation_test_rows_used') is not False):
        raise ValueError('Extension complete all-C training cache identity changed')
    if full_parent_hashes:
        actual=validate_parent_checkpoint(cfg['parent_checkpoint'],domain,cfg['init_adapter'])
        if {k:v for k,v in actual.items() if k!='config'}!=cfg['parent_checkpoint_identity']:
            raise ValueError('Extension parent checkpoint binding changed')
        if cfg['base_files_sha256']!=actual['config']['base_files_sha256']:
            raise ValueError('Extension and parent base differ')
        parent_data=actual['config']['data_by_epoch']['3']
        if (data.manifest['source_parent_curriculum_manifest_sha256']!=parent_data['manifest_sha256']
            or data.manifest['source_parent_curriculum_complete_sha256']!=parent_data['complete_sha256']):
            raise ValueError('Extension data parent binding changed')
    adapter=read(path/'adapter_config.json')
    if (adapter.get('peft_type')!='LORA' or adapter.get('r')!=16 or adapter.get('lora_alpha')!=32
        or adapter.get('bias')!='none' or adapter.get('modules_to_save') is not None
        or set(adapter.get('target_modules',[]))!=set(parent.LORA_TARGETS)):
        raise ValueError('Extension LoRA structure changed')
    from safetensors import safe_open
    with safe_open(path/'adapter_model.safetensors',framework='pt',device='cpu') as handle:
        keys=list(handle.keys())
        if len(keys)!=372:raise ValueError('Expected372 adapter tensors')
        for key in keys:
            shape=handle.get_slice(key).get_shape()
            if ('.lora_A.' not in key and '.lora_B.' not in key) or len(shape)!=2 or shape[0 if '.lora_A.' in key else 1]!=16:
                raise ValueError('Extension adapter tensor changed')
    return {'path':str(path),'files_sha256':seal['files_sha256'],
        'complete_sha256':sha256_file(path/'COMPLETE'),'progress':progress,
        'parent_checkpoint_identity':cfg['parent_checkpoint_identity'],
        'reference_identity':cfg['reference_identity'],'base_files_sha256':cfg['base_files_sha256'],
        'source_sha256':cfg['source_sha256']}


def cpu_extension_resume_smoke():
    """Actual objective/Adam/RNG replay across parent carry and extension restart."""
    import io
    from decider_usersim.sidreasoner_domain_rl import capture_cpu_rng,restore_cpu_rng
    random.seed(317);np.random.seed(317);torch.manual_seed(317)
    policy=torch.nn.Parameter(torch.randn(3,20))
    reference=policy.detach().clone();reference_sha=state_digest(reference)
    scores=-torch.rand_like(policy)*6
    gold=torch.tensor([1,6,10]);counts=torch.tensor([8,11,14]);weights=torch.tensor([1.,.1,1.])
    a=parse_args(['--cpu-smoke','--out','unused'])
    optimizer=torch.optim.AdamW([policy],lr=a.lr,betas=(.9,.95),weight_decay=0.)
    schedule=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:lr_factor(step,0,3))
    def update(parameter,opt,scheduler):
        noise=torch.randn_like(parameter)*.01+(random.random()+float(np.random.random()))*.01
        opt.zero_grad(set_to_none=True)
        loss,_=objective_loss(parameter+noise,gold,counts,reference,scores,weights,float(weights.double().sum()),a)
        loss.backward();opt.step();scheduler.step()
        return float(loss.detach())
    for _ in range(3):update(policy,optimizer,schedule)
    if optimizer.param_groups[0]['lr']!=0.:raise ValueError('Synthetic parent LR is not exhausted')
    parent_state={'optimizer':optimizer.state_dict(),'scheduler':schedule.state_dict(),'rng':capture_cpu_rng()}
    schedule,proof=carry_optimizer_and_reset_schedule(optimizer,parent_state,100,a.warmup,a.lr)
    restore_cpu_rng(parent_state['rng'])
    update(policy,optimizer,schedule)
    saved={'parameter':policy.detach().clone(),'optimizer':optimizer.state_dict(),
        'scheduler':schedule.state_dict(),'rng':capture_cpu_rng()}
    stream=io.BytesIO();torch.save(saved,stream);stream.seek(0)
    expected_loss=update(policy,optimizer,schedule)
    expected=state_digest({'parameter':policy.detach(),'optimizer':optimizer.state_dict(),
        'scheduler':schedule.state_dict(),'rng':capture_cpu_rng()})
    state=torch.load(stream,map_location='cpu',weights_only=False)
    resumed=torch.nn.Parameter(state['parameter'].clone())
    opt=torch.optim.AdamW([resumed],lr=a.lr,betas=(.9,.95),weight_decay=0.)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:lr_factor(step,a.warmup,100))
    opt.load_state_dict(state['optimizer']);sched.load_state_dict(state['scheduler']);restore_cpu_rng(state['rng'])
    actual_loss=update(resumed,opt,sched)
    actual=state_digest({'parameter':resumed.detach(),'optimizer':opt.state_dict(),
        'scheduler':sched.state_dict(),'rng':capture_cpu_rng()})
    if expected!=actual or expected_loss!=actual_loss or state_digest(reference)!=reference_sha:
        raise ValueError('Extension Adam/scheduler/RNG exact resume failed')
    return {'status':'PASS','objective_revision':OBJECTIVE_REVISION,
        'parent_moments_carried':proof['optimizer_moments_preserved'],
        'parent_lr_exhausted':True,'new_schedule_reset':True,
        'extension_optimizer_scheduler_rng_exact_replay':True,'reference_unchanged':True,
        'reference_is_parent_policy':False,'next_loss':actual_loss,'state_sha256':actual,
        'cuda_initialized':torch.cuda.is_initialized()}


def save_checkpoint(model, optimizer, scheduler, progress, config, output):
    """Write adapter and complete resumable state before atomically publishing it."""
    output = Path(output); parent = output / 'checkpoints'; parent.mkdir(exist_ok=True)
    target = parent / f"step_{progress['update']:08d}"
    if target.exists():
        validate_checkpoint(target, output, config)
        if read(target / 'progress.json') != progress:
            raise ValueError('Refusing to change an already sealed checkpoint')
        return target
    temp = parent / f'.{target.name}.tmp.{os.getpid()}'
    temp.mkdir()
    model.lm.save_pretrained(temp, safe_serialization=True, save_embedding_layers=False)
    model.tok.save_pretrained(temp)
    decider = read(Path(config['model']) / 'decider_config.json')
    decider.update(temperature=1., temperature_schema_first=1., isolated_levels=False,
                   adapted=True, adaptation=STAGE, training_stage=STAGE,
                   base_model_local=config['model'], base_model_identity=config['model_identity'],
                   max_training_length=config['max_length'])
    atomic_json(temp / 'decider_config.json', decider)
    atomic_json(temp / 'run_config.json', config)
    write_training_state(temp, optimizer, scheduler, progress, config, [capture_rng()])
    atomic_json(temp / 'COMPLETE', {'schema': CHECKPOINT_SCHEMA,
        'files_sha256': {name: sha256_file(temp / name) for name in CHECKPOINT_FILES},
        'stage': STAGE, 'domain': config['domain'], 'arm':config['arm'],
        'objective_revision':OBJECTIVE_REVISION, 'production_result_eligible':config['production_result_eligible'],
        'epoch': progress['epoch'],
        'update': progress['update'], 'data_sha256': config['data_sha256'],
        'parent_complete_sha256':config['parent_checkpoint_identity']['complete_sha256'],
        'cumulative_epoch':progress['cumulative_epoch'],'cumulative_update':progress['cumulative_update']})
    os.replace(temp, target)
    # Retain extension epoch endpoint, extension initialization, and two recovery points.
    complete = sorted(path for path in parent.glob('step_*') if (path / 'COMPLETE').is_file())
    keep = set(complete[-2:])
    for path in complete:
        saved = read(path / 'progress.json')
        if saved['epoch_endpoint'] or saved['update'] == 0:
            keep.add(path)
    for path in complete:
        if path not in keep:
            shutil.rmtree(path)
    return target



def main(argv=None):
    args = parse_args(argv)
    output = Path(args.out).resolve(); output.mkdir(parents=True, exist_ok=True)
    if args.cpu_smoke:
        receipt = cpu_extension_resume_smoke(); atomic_json(output / 'CPU_SMOKE.json', receipt)
        print(json.dumps(receipt), flush=True); return
    data, config = prepare(args)
    if args.prepare_only:
        atomic_json(output / 'PREPARED.json', {'status': 'PASS', 'config': config,
                    'time': datetime.now().astimezone().isoformat(), 'cuda_loaded': False})
        print(json.dumps({'status': 'prepared', 'domain': args.domain, 'n_train': len(data)}), flush=True)
        return
    if int(os.environ.get('WORLD_SIZE', '1')) != 1 or torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU for this independent domain run')
    existing = (output / 'run_config.json').exists()
    if existing:
        frozen_config(read(output / 'run_config.json'), config)
        if not args.resume:
            raise ValueError('Existing training run requires explicit --resume')
    elif args.resume:
        raise ValueError('Cannot resume an uninitialized run')
    else:
        atomic_json(output / 'run_config.json', config)
        for name in SOURCES:
            target = output / 'provenance' / name; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
    for name, expected in config['source_sha256'].items():
        if sha256_file(output / 'provenance' / name) != expected:
            raise ValueError('Saved source snapshot differs: ' + name)
    device = torch.device('cuda', 0); torch.cuda.set_device(device)
    all_sample_weights = sample_weights_from_labels(data.rows, args.natural_sample_weight, args.injected_sample_weight)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    request = StopRequest(output / 'STOP_REQUEST.json')
    signal.signal(signal.SIGTERM, request.signal); signal.signal(signal.SIGINT, request.signal)
    log_handle = (output / 'metrics.jsonl').open('a', buffering=1)
    def log(event, **fields):
        value = {'event': event, 'time': datetime.now().astimezone().isoformat(timespec='seconds'),
                 'domain': args.domain, 'pid': os.getpid(), **fields}
        text = json.dumps(value, allow_nan=False)
        log_handle.write(text + '\n'); print(text, flush=True)
    resume = None
    if args.resume:
        resume = Path((output / 'latest_checkpoint.txt').read_text().strip() if args.resume == 'latest' else args.resume).resolve()
        validate_checkpoint(resume, output, config)
    model, loading = load_decision_model(args.model, str(resume or args.parent_checkpoint))
    loaded = verify_loaded_adapter(model, resume or args.parent_checkpoint)
    configure_gradient_checkpointing(model, args.gradient_checkpointing)
    model.to(device); model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            module.eval()
    trainable = [parameter for name, parameter in model.named_parameters() if parameter.requires_grad]
    if len(trainable) != 372 or any(parameter.requires_grad and '.lora_A.' not in name and '.lora_B.' not in name
                                  for name, parameter in model.named_parameters()):
        raise ValueError('Only the 372 initialization LoRA A/B tensors may be trainable')
    reference, reference_loading, reference_loaded = load_fixed_reference(args.model, args.init_adapter, device)
    atomic_json(output / 'reference_loading_info.json', {'loading_info': reference_loading,
        'reference_adapter': config['init_adapter'], 'identity': config['reference_identity'],
        **reference_loaded, **audit_frozen_reference(reference)})
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(.9, .95), weight_decay=0.)
    scheduler = None
    progress = attach_cumulative_progress({'update': 0, 'epoch': 0, 'next_batch': 0, 'questions_seen': 0,
                'tokens_seen': 0, 'epoch_endpoint': False}, config['parent_checkpoint_identity']['progress'])
    if resume:
        state = torch.load(resume / 'trainer_state.pt', map_location='cpu', weights_only=False)
        frozen_config(state['config'], config)
        progress = state['progress']; validate_cursor(progress,len(data),args.global_batch,config['parent_checkpoint_identity']['progress'])
        if progress != read(resume / 'progress.json') or len(state['rng_by_rank']) != 1:
            raise ValueError('Trainer state cursor/RNG rank count differs from checkpoint')
        expected = {key: state_digest(state[key]) for key in ('optimizer', 'scheduler')}
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:lr_factor(step,args.warmup,config['total_updates']))
        optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        restore_rng(state['rng_by_rank'][0])
        actual = {'optimizer': state_digest(optimizer.state_dict()), 'scheduler': state_digest(scheduler.state_dict())}
        if actual != expected or state_digest(capture_rng()) != state_digest(state['rng_by_rank'][0]):
            raise ValueError('Optimizer/scheduler/RNG exact restoration failed')
        atomic_json(output / f"resume_proof_step_{progress['update']:08d}.json", {
            'status': 'PASS', 'checkpoint': str(resume), 'progress': progress,
            'optimizer_sha256': actual['optimizer'], 'scheduler_sha256': actual['scheduler'],
            'rng_sha256': state_digest(capture_rng()), **loaded,
            'reference_identity': config['reference_identity'], **audit_frozen_reference(reference)})
    else:
        parent_state=torch.load(Path(args.parent_checkpoint)/'trainer_state.pt',map_location='cpu',weights_only=False)
        if (parent_state['progress']!=config['parent_checkpoint_identity']['progress']
            or parent_state['config']!=read(Path(args.parent_checkpoint)/'run_config.json')
            or len(parent_state['rng_by_rank'])!=1):
            raise ValueError('Parent optimizer/RNG/progress binding differs')
        scheduler,carry=carry_optimizer_and_reset_schedule(optimizer,parent_state,config['total_updates'],args.warmup,args.lr)
        restore_rng(parent_state['rng_by_rank'][0])
        if state_digest(capture_rng())!=state_digest(parent_state['rng_by_rank'][0]):
            raise ValueError('Parent RNG exact restoration failed')
        atomic_json(output/'initialization_proof.json',{'status':'PASS',**loaded,**carry,
            'policy_parent':config['parent_checkpoint_identity'],
            'reference_identity':config['reference_identity'],
            'rng_sha256':state_digest(capture_rng()),'parent_rng_restored_exactly':True,
            'source_progress_loaded_as_parent_only':True,**audit_frozen_reference(reference)})
        del parent_state
    for stale in ('FAILED.json', 'STOPPED.json', 'EPOCH_READY.json', 'SMOKE_FINISHED.json'):
        (output / stale).unlink(missing_ok=True)
    log('loaded', progress=progress, loading_info=loading, **loaded,
        trainable_parameters=sum(parameter.numel() for parameter in trainable),
        reference_identity=config['reference_identity'], **audit_frozen_reference(reference),
        physical_device=os.environ.get('CUDA_VISIBLE_DEVICES'), gpu_name=torch.cuda.get_device_name(device))
    def checkpoint(reason):
        audit_frozen_reference(reference)
        validate_cursor(progress,len(data),args.global_batch,config['parent_checkpoint_identity']['progress'])
        path = save_checkpoint(model, optimizer, scheduler, progress, config, output)
        write_pointer(output / 'latest_checkpoint.txt', path)
        log('checkpoint', reason=reason, progress=progress.copy(), path=str(path))
        return path
    def mark(name, reason, path):
        atomic_json(output / (name + '.json'), {'status': name.lower(), 'reason': reason,
            'domain': args.domain, 'arm':args.arm, 'production_result_eligible':config['production_result_eligible'],
            'progress': progress, 'checkpoint': str(path),
            'run_config_sha256': sha256_file(output / 'run_config.json'),
            'time': datetime.now().astimezone().isoformat(timespec='seconds')})
    if not resume:
        checkpoint('initialization')
    if args.max_updates and progress['update']>=args.max_updates:
        path=checkpoint('already_at_smoke_limit');mark('SMOKE_FINISHED','nonproduction_max_updates_limit',path);return
    from decider.model import collate
    first_backward = True
    for epoch in range(progress['epoch'], args.epochs):
        if config['data_sha256'] != sha256_file(data.directory / 'manifest.json'):
            raise ValueError('Next curriculum epoch cache changed after preparation')
        order = epoch_order(len(data), args.seed, 3 + epoch)
        cursor = progress['next_batch'] if epoch == progress['epoch'] else 0
        for batch_number, indices in global_batches(order, args.global_batch, cursor):
            if request.requested():
                path = checkpoint('stop_requested_before_update'); mark('STOPPED', 'stop_requested', path); return
            begin = time.monotonic(); optimizer.zero_grad(set_to_none=True)
            sums = torch.zeros(len(STAT_NAMES), dtype=torch.float64, device=device)
            weighted_sums = torch.zeros_like(sums)
            group_sums = torch.zeros((3, 2, len(STAT_NAMES)), dtype=torch.float64, device=device)
            group_weighted_sums = torch.zeros_like(group_sums)
            group_counts = np.zeros((3, 2), dtype=np.int64)
            group_weight_sums = np.zeros((3, 2), dtype=np.float64)
            global_weight_sum = float(all_sample_weights[indices].sum())
            actual_tokens, padded_tokens = 0, 0
            for group in microbatches(indices, data.lengths, args.micro_max_rows, args.micro_max_tokens):
                items = [data[index] for index in group]
                for index, item in zip(group, items):
                    validate_item(item)
                    if (len(item['ids']) > args.max_length or item['golds'] != [data.rows[index]['correct_index']]
                            or item['nopts'] != [int(data.nopts[index])]
                            or not K_MIN <= item['nopts'][0] <= K_MAX):
                        raise ValueError('Native input/gold differs from its sealed training row')
                batch = collate(items, model.tok.pad_token_id)
                batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
                logits, reference_logits = paired_policy_reference_logits(model, reference, batch)
                sample_weights = torch.as_tensor(all_sample_weights[group], dtype=torch.float32, device=device)
                injected_mask = torch.tensor([data.rows[index]['gt_injected'] for index in group],
                                             dtype=torch.bool, device=device)
                tiger_scores = aligned_tiger_scores(data, group, logits.shape[-1], device)
                loss, stats = objective_loss(logits, batch['golds'], batch['nopts'], reference_logits,
                    tiger_scores, sample_weights, global_weight_sum, args)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError('Nonfinite loss; optimizer update refused')
                loss.backward()
                audit_frozen_reference(reference)
                values = torch.stack([stats[name].double() for name in STAT_NAMES], dim=1)
                sums += values.sum(dim=0)
                weighted_sums += (values * sample_weights.double()[:, None]).sum(dim=0)
                for mode_index, mode in enumerate(MODES):
                    mode_mask = torch.tensor([data.rows[index]['rank_hint_mode'] == mode for index in group],
                                             dtype=torch.bool, device=device)
                    for position, source_mask in enumerate((~injected_mask, injected_mask)):
                        mask = mode_mask & source_mask
                        group_sums[mode_index, position] += values[mask].sum(dim=0)
                        group_weighted_sums[mode_index, position] += (values[mask] * sample_weights[mask].double()[:, None]).sum(dim=0)
                        group_counts[mode_index, position] += int(mask.sum())
                        # Derive in fp64 from sealed labels rather than rounding the fp32 tensor.
                        group_weight_sums[mode_index, position] += sum(
                            float(all_sample_weights[index]) for index in group
                            if data.rows[index]['rank_hint_mode'] == mode
                            and data.rows[index]['gt_injected'] == bool(position))
                actual_tokens += sum(len(item['ids']) for item in items)
                padded_tokens += batch['input_ids'].numel()
            if first_backward:
                log('first_backward_validation', **audit_adapter_gradients(model),
                    **audit_frozen_reference(reference)); first_backward = False
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
            used_lr = optimizer.param_groups[0]['lr']; optimizer.step(); scheduler.step()
            progress['update'] += 1; progress['questions_seen'] += len(indices); progress['tokens_seen'] += actual_tokens
            endpoint = batch_number + 1 == config['updates_per_epoch']
            progress.update(epoch=epoch + 1 if endpoint else epoch,
                            next_batch=0 if endpoint else batch_number + 1, epoch_endpoint=endpoint)
            attach_cumulative_progress(progress,config['parent_checkpoint_identity']['progress'])
            if progress['update'] <= 2 or progress['update'] % args.log_every == 0 or endpoint:
                grouped = group_metric_summaries(group_sums.cpu().numpy(), group_weighted_sums.cpu().numpy(),
                    group_counts, group_weight_sums, global_weight_sum)
                log('train', update=progress['update'], total_updates=config['total_updates'],
                    epoch=epoch, fraction_epochs=progress['questions_seen'] / len(data),
                    statistics_scope='single_update_sample_weighted_question_mean',
                    objective_revision=OBJECTIVE_REVISION, arm=args.arm, sample_weighting=SAMPLE_WEIGHTING,
                    weight_sum=global_weight_sum,
                    effective_sample_size=global_weight_sum ** 2 / float(np.square(all_sample_weights[indices]).sum()),
                    unweighted_mean={key: float(sums[j] / len(indices)) for j, key in enumerate(STAT_NAMES)},
                    weighted_mean={key: float(weighted_sums[j] / global_weight_sum) for j, key in enumerate(STAT_NAMES)},
                    groups=grouped['source_groups'], **grouped,
                    rank_hint_mode_counts={mode: int(group_counts[position].sum()) for position, mode in enumerate(MODES)},
                    curriculum_epoch=4, curriculum_ratios=C_RATIOS,
                    epoch_manifest_sha256=config['data_sha256'],
                    cumulative_epoch=progress['cumulative_epoch'],cumulative_update=progress['cumulative_update'],
                    candidate_k_counts=dict(sorted(Counter(int(data.nopts[index]) for index in indices).items())),
                    **{name: float(weighted_sums[position] / global_weight_sum) for position, name in enumerate(STAT_NAMES)},
                    grad_norm=float(norm), lr=used_lr, questions=len(indices),
                    actual_tokens=actual_tokens, padded_tokens=padded_tokens,
                    elapsed_s=time.monotonic() - begin,
                    questions_per_s=len(indices) / (time.monotonic() - begin),
                    peak_gpu_memory_gb=torch.cuda.max_memory_allocated(device) / 1e9,
                    peak_gpu_reserved_gb=torch.cuda.max_memory_reserved(device) / 1e9)
            smoke_done=bool(args.max_updates and progress['update']>=args.max_updates)
            if endpoint or smoke_done or request.requested() or (args.save_every and progress['update'] % args.save_every == 0):
                path = checkpoint('epoch_end' if endpoint else 'stop_requested' if request.requested() else 'recovery_interval')
            if request.requested():
                mark('STOPPED', 'stop_requested_after_complete_update', path); return
            if smoke_done:
                mark('SMOKE_FINISHED','nonproduction_max_updates_limit',path)
                log('smoke_completed',progress=progress,production_result_eligible=False)
                return
            if endpoint:
                mark('EPOCH_READY', 'completed_curriculum_epoch_checkpointed_for_external_evaluation', path)
    if progress['questions_seen'] != len(data) or progress['update'] != config['total_updates']:
        raise ValueError('Exact one-epoch extension coverage failed')
    path = checkpoint('finished'); mark('FINISHED', 'exactly_one_extra_complete_all_C_domain_epoch', path)
    log('completed', progress=progress)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        detail = traceback.format_exc(); print(detail, file=sys.stderr, flush=True)
        try:
            parser = argparse.ArgumentParser(add_help=False); parser.add_argument('--out')
            parsed, _ = parser.parse_known_args()
            if parsed.out:
                atomic_json(Path(parsed.out) / 'FAILED.json', {'status': 'failed', 'pid': os.getpid(),
                    'exception_type': type(error).__name__, 'exception': str(error), 'traceback': detail,
                    'time': datetime.now().astimezone().isoformat(timespec='seconds')})
        except Exception:
            traceback.print_exc()
        sys.exit(1)
