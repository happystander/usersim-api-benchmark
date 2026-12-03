#!/usr/bin/env python3
"""Matched hard-CE + identical KL control for the sealed joint RL4 experiment.

The same SFT4375 initialization/reference, author train examples, ABC3+C1
prompt realization, global permutations, weights, optimizer, LoRA and budgets
are preserved. Only the tilted soft target is replaced with one-hot GT.
The frozen RL trainer/checkpoints are never rewritten. No test selects a model.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timedelta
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

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('scripts', 'src', 'vendor/decider')]
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import train_sidreasoner_tiger_prior as parent
from decider_usersim.sidreasoner_joint_ce_control_objective import (
    objective_loss as ce_objective_loss, OBJECTIVE_REVISION as CE_OBJECTIVE_REVISION,
    OBJECTIVE as CE_OBJECTIVE, STAT_NAMES as CE_STAT_NAMES,
)
from decider_usersim.runtime import (
    StopRequest, atomic_json, audit_adapter_gradients, capture_rng,
    configure_gradient_checkpointing, global_batches, load_decision_model,
    lr_factor, microbatches, restore_rng, sha256_file, validate_item,
    validate_progress, write_training_state,
)
from decider_usersim.sidreasoner_domain_rl_rank_curriculum import (
    audit_frozen_reference, sample_weights_from_labels, state_digest,
    paired_policy_reference_logits,
)

STAGE = 'sidreasoner_joint_hard_ce_same_kl4_v1'
SCHEMA = 'sidreasoner_joint_ce_control_run_v1'
CHECKPOINT_SCHEMA = 'sidreasoner_joint_ce_control_checkpoint_v1'
DOMAINS = tuple(parent.COUNTS)
N_TRAIN = sum(parent.COUNTS.values())
SCHEDULE = {'1': {'A': .8, 'B': .1, 'C': .1},
            '2': {'A': .4, 'B': .3, 'C': .3},
            '3': {'A': 0., 'B': .3, 'C': .7},
            '4': {'A': 0., 'B': 0., 'C': 1.}}
CHECKPOINT_FILES = parent.CHECKPOINT_FILES
SOURCES = tuple(dict.fromkeys((*parent.SOURCES,
    'scripts/train_sidreasoner_joint_rl.py',
    'scripts/train_sidreasoner_joint_ce_control.py',
    'src/decider_usersim/sidreasoner_joint_ce_control_objective.py',
    'src/decider_usersim/sidreasoner_joint_rl_data.py',
    'scripts/build_sidreasoner_joint_rl_cache.py')))
RUNTIME_CONTROLS = {'resume', 'stop_after_epoch', 'stop_after_updates', 'prepare_only'}
PROTOCOL_SCHEMA = 'matched_joint_ce_control_protocol_v1'
MATCHED_RL_DATA_SHA256 = '05f0df3c0c123a7590f68afadc31b39aaf283e591672d22caaf619de86d45b60'
MATCHED_RL_CONFIG_SHA256 = 'a935afdab003badd726bd54eb11a8fb7ab3641035e51515ed577594bf746d384'
MATCHED_PROTOCOL_SHA256 = 'd8ae610c380f17619f5d66856c28ec59982568434386acf3b3b17d6ae09093e3'


def source_identity():
    return SOURCES


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def load_protocol(path):
    path = Path(path).resolve()
    require(sha256_file(path) == MATCHED_PROTOCOL_SHA256,
            'Matched CE protocol differs from the pre-training scientific declaration')
    protocol = read(path)
    require(protocol.get('schema') == PROTOCOL_SCHEMA
            and protocol.get('status') == 'SEALED_BEFORE_TRAINING'
            and protocol.get('only_training_objective_changed') is True,
            'Not a sealed objective-only matched control protocol')
    old_path = Path(protocol['matched_rl_config_path']).resolve()
    require(sha256_file(old_path) == protocol['matched_rl_config_sha256'] == MATCHED_RL_CONFIG_SHA256,
            'Matched original RL run configuration changed')
    original = read(old_path)
    require(original.get('schema') == 'sidreasoner_joint_rl_run_v1'
            and original.get('arm') == 'tiltsoft'
            and original.get('data_sha256') == MATCHED_RL_DATA_SHA256
            and original.get('production_result_eligible') is True,
            'Control must match the completed genuine joint RL4 run')
    require(all(original.get(k) == value for k, value in protocol['matched_recipe'].items()),
            'Declared matched recipe differs from the original RL run')
    require(protocol['matched_rl_source_sha256'] == original['source_sha256'],
            'Matched original RL source declaration differs')
    for name, expected in original['source_sha256'].items():
        require(sha256_file(ROOT / name) == expected, 'Frozen matched RL source changed: ' + name)
    require(CE_STAT_NAMES == parent.STAT_NAMES, 'Control diagnostic contract differs')
    return protocol, original


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'model-lock', 'init-adapter', 'data', 'out'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--protocol', required=True)
    p.add_argument('--world-size', type=int, default=4)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--global-batch', type=int, default=48)
    p.add_argument('--micro-max-rows', type=int, default=12)
    p.add_argument('--micro-max-tokens', type=int, default=32768)
    p.add_argument('--max-length', type=int, default=10000)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--warmup', type=int, default=50)
    p.add_argument('--seed', type=int, default=20261018)
    p.add_argument('--arm', choices=('ce_same_kl',), default='ce_same_kl')
    p.add_argument('--rho', type=float, default=.7)
    p.add_argument('--reward-scale', type=float, default=.5)
    p.add_argument('--tiger-temperature', type=float, default=1.)
    p.add_argument('--extra-kl', type=float, default=.001)
    p.add_argument('--natural-sample-weight', type=float, default=1.)
    p.add_argument('--injected-sample-weight', type=float, default=.1)
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--resume')
    p.add_argument('--stop-after-epoch', type=int, choices=(0, 1, 2, 3, 4), default=0)
    p.add_argument('--stop-after-updates', type=int, default=0)
    p.add_argument('--prepare-only', action='store_true')
    a = p.parse_args(argv)
    exact = {'world_size': 4, 'epochs': 4, 'global_batch': 48, 'max_length': 10000,
             'lr': 1e-6, 'warmup': 50, 'seed': 20261018, 'rho': .7,
             'reward_scale': .5, 'tiger_temperature': 1., 'extra_kl': .001,
             'natural_sample_weight': 1., 'injected_sample_weight': .1}
    require(all(getattr(a, k) == v for k, v in exact.items()), 'Joint experiment recipe changed')
    require(a.micro_max_rows > 0 and a.micro_max_tokens >= 10048
            and a.log_every > 0 and a.save_every >= 0, 'Invalid memory or logging budget')
    require(a.stop_after_updates >= 0 and (not a.stop_after_updates or a.smoke),
            'Update-limited runs must be explicitly nonproduction smoke experiments')
    return a


def prepare(args):
    protocol, matched = load_protocol(args.protocol)
    require(all(getattr(args, k) == v for k, v in protocol['matched_recipe'].items()
                if hasattr(args, k)), 'CE control CLI differs from matched RL recipe')
    require(Path(args.out).resolve().is_relative_to(Path('/data3/lyq/usersim_baselines_20261022'))
            and Path(args.out).resolve() != Path(matched['out']).resolve(),
            'CE control output must be independent on the data3 volume')
    from decider_usersim.sidreasoner_joint_rl_data import check_data
    manifest = check_data(args.data, full_hashes=False)
    require(manifest.get('n_questions_per_epoch', manifest.get('n_questions', manifest.get('n_train'))) == N_TRAIN,
            'Joint training must retain all 124316 author training examples')
    init = parent.verify_initial_adapter(args.init_adapter)
    base = parent.verify_base(args.model, args.model_lock)
    require(base == read(Path(args.init_adapter) / 'run_config.json')['base_files_sha256'],
            'SFT initialization base differs')
    cfg = {k: v for k, v in vars(args).items() if k not in RUNTIME_CONTROLS}
    for name in ('model', 'model_lock', 'init_adapter', 'data', 'out', 'protocol'):
        cfg[name] = str(Path(cfg[name]).resolve())
    steps = math.ceil(N_TRAIN / args.global_batch)
    cfg.update(schema=SCHEMA, stage=STAGE, domain='joint_amazon_three_domains',
        training_scope='joint_three_domains', training_domains=list(DOMAINS),
        domain_train_counts=parent.COUNTS, n_train=N_TRAIN,
        updates_per_epoch=steps, total_updates=steps * 4,
        data_sha256=sha256_file(Path(args.data) / 'manifest.json'),
        data_complete_sha256=sha256_file(Path(args.data) / 'COMPLETE'),
        curriculum_schedule=SCHEDULE, objective_revision=CE_OBJECTIVE_REVISION,
        objective=CE_OBJECTIVE,
        control_protocol_sha256=sha256_file(args.protocol),
        matched_rl_config_path=protocol['matched_rl_config_path'],
        matched_rl_config_sha256=protocol['matched_rl_config_sha256'],
        comparison='Only loss target changes: one-hot GT versus detached KL-tilted soft target; same reference KL and training budget',
        init_adapter_identity=init, base_files_sha256=base,
        model_lock_sha256=parent.LOCK_SHA256,
        model_identity={'repo_id': 'Mapika/decider-2b', 'tag': 'v8', 'content_sha256': base},
        reference_identity={'files_sha256': parent.INIT_PINS, 'frozen': True,
                            'temperature': 1., 'mode': 'separate_frozen_gpu_model_per_rank'},
        source_sha256={name: sha256_file(ROOT / name) for name in SOURCES},
        packages={name: importlib.metadata.version(name) for name in
                  ('torch', 'transformers', 'peft', 'numpy', 'safetensors')},
        production_result_eligible=not args.smoke, adaptation='lora_only',
        lora_r=16, lora_alpha=32, trainable_tensor_count=372,
        precision='bf16', training_dropout='disabled', gradient_checkpointing='on',
        weight_decay=0., betas=[.9, .95], gradient_clip=1.,
        temperature=1., ordered=False, kl_weight=args.extra_kl,
        reference_policy='sft4375', target_gradients=False,
        runtime_topology='one_shared_policy_four_rank_ddp',
        physical_gpus=[0, 3, 6, 7],
        sample_weighting={'natural': 1., 'injected': .1,
                          'normalization': 'sum_weights_of_entire_global_optimizer_batch'},
        shuffle='sealed joint global permutation per epoch; DDP disjoint strides; no padding/repeats',
        lr_schedule='warmup50+cosine over first3 mixed epochs; retain Adam moments, restart warmup50+cosine for all-C epoch4',
        lr_restart_after_epoch=3,
        gradient_reduction='world_size * local_weighted_numerator / global_weight_sum, then DDP mean',
        validation_and_test='fixed natural candidates, no GT injection, no checkpoint selection by OOD')
    return cfg


def verify_run_identity(cfg):
    """Bind evaluable adapters to the real recipe, sources, data and SFT reference."""
    protocol, original = load_protocol(cfg['protocol'])
    require(cfg['control_protocol_sha256'] == sha256_file(cfg['protocol'])
            and cfg['matched_rl_config_sha256'] == protocol['matched_rl_config_sha256']
            and cfg['matched_rl_config_path'] == protocol['matched_rl_config_path']
            and all(cfg.get(k) == v for k, v in protocol['matched_recipe'].items())
            and cfg.get('packages') == original['packages'],
            'Control config does not preserve the exact matched RL data/reference/optimizer/budget')
    exact = {'schema': SCHEMA, 'stage': STAGE, 'domain': 'joint_amazon_three_domains',
        'training_scope': 'joint_three_domains', 'training_domains': list(DOMAINS),
        'domain_train_counts': parent.COUNTS, 'epochs': 4, 'world_size': 4,
        'n_train': N_TRAIN, 'global_batch': 48, 'updates_per_epoch': 2590,
        'total_updates': 10360, 'arm': 'ce_same_kl', 'rho': .7, 'reward_scale': .5,
        'tiger_temperature': 1., 'extra_kl': .001, 'lr': 1e-6, 'warmup': 50,
        'natural_sample_weight': 1., 'injected_sample_weight': .1,
        'curriculum_schedule': SCHEDULE, 'adaptation': 'lora_only',
        'lora_r': 16, 'lora_alpha': 32, 'trainable_tensor_count': 372,
        'lr_restart_after_epoch': 3, 'max_length': 10000,
        'objective_revision': CE_OBJECTIVE_REVISION, 'objective': CE_OBJECTIVE}
    require(all(cfg.get(k) == v for k, v in exact.items()), 'Joint recipe or provenance differs')
    require(set(cfg.get('source_sha256', {})) == set(SOURCES), 'Joint runtime source closure differs')
    for name, expected in cfg['source_sha256'].items():
        require(sha256_file(ROOT / name) == expected, 'Joint runtime source changed: ' + name)
    data = Path(cfg['data'])
    require(sha256_file(data / 'manifest.json') == cfg['data_sha256']
            and sha256_file(data / 'COMPLETE') == cfg['data_complete_sha256'],
            'Joint training data identity changed')
    from decider_usersim.sidreasoner_joint_rl_data import check_data
    check_data(data, full_hashes=False)
    require(parent.verify_initial_adapter(cfg['init_adapter']) == cfg['init_adapter_identity'],
            'Exact SFT initialization/reference changed')
    require(cfg['reference_identity']['files_sha256'] == parent.INIT_PINS
            and cfg['reference_identity']['frozen'] is True
            and cfg['reference_identity']['temperature'] == 1.
            and cfg['base_files_sha256'] == read(Path(cfg['init_adapter']) / 'run_config.json')['base_files_sha256']
            and sha256_file(cfg['model_lock']) == parent.LOCK_SHA256,
            'Joint reference or base provenance differs')


def validate_checkpoint(path, config=None, *, epoch=None, require_production=True):
    path = Path(path).resolve()
    seal = read(path / 'COMPLETE')
    cfg = read(path / 'run_config.json')
    require(seal.get('status') == 'PASS' and seal.get('schema') == CHECKPOINT_SCHEMA and cfg.get('schema') == SCHEMA
            and cfg.get('stage') == STAGE and cfg.get('training_scope') == 'joint_three_domains'
            and cfg.get('training_domains') == list(DOMAINS)
            and cfg.get('epochs') == 4 and cfg.get('arm') == 'ce_same_kl'
            and cfg.get('n_train') == N_TRAIN and cfg.get('world_size') == 4,
            'Not a genuine objective-matched joint CE+sameKL4 checkpoint')
    require(set(seal.get('files_sha256', {})) == set(CHECKPOINT_FILES), 'Checkpoint payload set differs')
    for name, expected in seal['files_sha256'].items():
        require(sha256_file(path / name) == expected, 'Checkpoint hash differs: ' + name)
    require(sha256_file(path / 'run_config.json') == seal.get('run_config_sha256'), 'Checkpoint config pin differs')
    progress = read(path / 'progress.json')
    validate_progress(progress, N_TRAIN, cfg['global_batch'], 4)
    require(seal.get('update') == progress['update'] and seal.get('epoch') == progress['epoch']
            and seal.get('data_sha256') == cfg['data_sha256'], 'Checkpoint cursor identity differs')
    if config is not None:
        parent.frozen_config(cfg, config)
        require(path.parent == Path(config['out']) / 'checkpoints', 'Resume checkpoint belongs to another experiment')
    if require_production:
        require(cfg.get('production_result_eligible') is True and not cfg.get('smoke'),
                'Smoke adapter is ineligible for production evaluation')
    verify_run_identity(cfg)
    if epoch is not None:
        require(progress['epoch_endpoint'] is True and progress['epoch'] == epoch
                and progress['next_batch'] == 0
                and progress['update'] == epoch * cfg['updates_per_epoch'],
                'Evaluation must use the exact requested completed joint epoch')
    return {'status': 'PASS', 'path': str(path), 'config': cfg, 'progress': progress,
            'files_sha256': seal['files_sha256'],
            'checkpoint_sha256': sha256_file(path / 'COMPLETE'),
            'adapter_sha256': seal['files_sha256']['adapter_model.safetensors']}


def verify_ce_adapter(path, epoch=None, require_production=True):
    return validate_checkpoint(path, epoch=epoch, require_production=require_production)


def save_checkpoint(model, optimizer, scheduler, progress, cfg, output, rng_by_rank):
    output = Path(output)
    parent_dir = output / 'checkpoints'
    parent_dir.mkdir(exist_ok=True)
    target = parent_dir / f"step_{progress['update']:08d}"
    if target.exists():
        validate_checkpoint(target, cfg, require_production=False)
        require(read(target / 'progress.json') == progress, 'Refusing to overwrite a sealed cursor')
        return target
    temp = parent_dir / f'.{target.name}.tmp.{os.getpid()}'
    temp.mkdir()
    model.lm.save_pretrained(temp, safe_serialization=True, save_embedding_layers=False)
    model.tok.save_pretrained(temp)
    native = read(Path(cfg['model']) / 'decider_config.json')
    native.update(temperature=1., temperature_schema_first=1., isolated_levels=False,
                  adapted=True, adaptation=STAGE, training_stage=STAGE,
                  base_model_local=cfg['model'], base_model_identity=cfg['model_identity'],
                  max_training_length=cfg['max_length'])
    atomic_json(temp / 'decider_config.json', native)
    atomic_json(temp / 'run_config.json', cfg)
    write_training_state(temp, optimizer, scheduler, progress, cfg, rng_by_rank)
    atomic_json(temp / 'COMPLETE', {'schema': CHECKPOINT_SCHEMA, 'status': 'PASS',
        'stage': STAGE, 'epoch': progress['epoch'], 'update': progress['update'],
        'data_sha256': cfg['data_sha256'],
        'run_config_sha256': sha256_file(temp / 'run_config.json'),
        'files_sha256': {name: sha256_file(temp / name) for name in CHECKPOINT_FILES}})
    os.replace(temp, target)
    parent.write_pointer(output / 'latest_checkpoint.txt', target)
    completed = sorted(p for p in parent_dir.glob('step_*') if (p / 'COMPLETE').exists())
    keep = set(completed[-2:])
    for p in completed:
        cursor = read(p / 'progress.json')
        if cursor['epoch_endpoint'] or cursor['update'] == 0:
            keep.add(p)
    for p in completed:
        if p not in keep:
            shutil.rmtree(p)
    return target


def scheduler_for(optimizer, cfg, phase):
    total = cfg['updates_per_epoch'] * (3 if phase == 'abc' else 1)
    return torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda step: lr_factor(step, cfg['warmup'], total))


def batch_partition(indices, rank, world):
    require(world == 4 and 0 <= rank < world and len(indices) >= world,
            'Every rank must receive real questions; never pad the final global batch')
    return indices[rank::world]


def main(argv=None):
    args = parse_args(argv)
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg = prepare(args)
    if args.prepare_only:
        atomic_json(output / 'PREPARED.json', {'status': 'PASS', 'time': now(), 'config': cfg,
                                             'cuda_loaded': torch.cuda.is_initialized()})
        print(json.dumps({'status': 'prepared', 'n_train': N_TRAIN,
                          'total_updates': cfg['total_updates']}), flush=True)
        return
    rank, local, world = (int(os.environ.get(k, v)) for k, v in
                           [('RANK', '0'), ('LOCAL_RANK', '0'), ('WORLD_SIZE', '1')])
    require(world == args.world_size == 4 and torch.cuda.device_count() == 4,
            'Production and smoke require exactly four visible GPUs and four ranks')
    device = torch.device('cuda', local)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', timeout=timedelta(minutes=30), device_id=device)
    # One shared decision: rank zero may publish before another rank reaches this
    # line, so independent exists() reads would race on a fresh four-rank run.
    shared_existing = [(output / 'run_config.json').exists() if rank == 0 else None]
    dist.broadcast_object_list(shared_existing, src=0)
    existing = shared_existing[0]
    if existing:
        parent.frozen_config(read(output / 'run_config.json'), cfg)
        require(args.resume, 'Existing run requires explicit --resume')
    else:
        require(not args.resume, 'Cannot resume an uninitialized run')
        if rank == 0:
            atomic_json(output / 'run_config.json', cfg)
            for name in SOURCES:
                target = output / 'provenance' / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, target)
    dist.barrier()
    for name, expected in cfg['source_sha256'].items():
        require(sha256_file(output / 'provenance' / name) == expected, 'Saved source snapshot changed')
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed(args.seed + rank)
    request = StopRequest(output / 'STOP_REQUEST.json')
    signal.signal(signal.SIGTERM, request.signal)
    signal.signal(signal.SIGINT, request.signal)
    log_handle = (output / 'metrics.jsonl').open('a', buffering=1) if rank == 0 else None

    def log(event, **fields):
        if rank == 0:
            row = {'event': event, 'time': now(), 'pid': os.getpid(), **fields}
            text = json.dumps(row, allow_nan=False)
            log_handle.write(text + '\n')
            print(text, flush=True)

    def stop_requested():
        flag = torch.tensor(int(request.requested()), device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    resume = None
    if args.resume:
        resume = Path((output / 'latest_checkpoint.txt').read_text().strip()
                      if args.resume == 'latest' else args.resume).resolve()
        validate_checkpoint(resume, cfg, require_production=False)
    model, loading = load_decision_model(args.model, str(resume or args.init_adapter))
    loaded = parent.verify_loaded_adapter(model, resume or args.init_adapter)
    configure_gradient_checkpointing(model, 'on')
    model.to(device)
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            module.eval()
    trainable = [p for p in model.parameters() if p.requires_grad]
    require(len(trainable) == 372 and all(not p.requires_grad or '.lora_A.' in n or '.lora_B.' in n
                                        for n, p in model.named_parameters()), 'Only SFT4375 LoRA tensors may train')
    reference, reference_loading, reference_loaded = parent.load_fixed_reference(args.model, args.init_adapter, device)
    atomic_json(output / f'reference_rank{rank}.json', {'status': 'PASS', 'rank': rank,
        'reference': args.init_adapter, **reference_loaded, **audit_frozen_reference(reference)})
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(.9, .95), weight_decay=0.)
    progress = {'update': 0, 'epoch': 0, 'next_batch': 0, 'questions_seen': 0,
                'tokens_seen': 0, 'epoch_endpoint': False, 'lr_phase': 'abc'}
    saved = torch.load(resume / 'trainer_state.pt', map_location='cpu', weights_only=False) if resume else None
    scheduler = scheduler_for(optimizer, cfg, saved['progress']['lr_phase'] if saved else 'abc')
    if saved:
        parent.frozen_config(saved['config'], cfg)
        progress = saved['progress']
        validate_progress(progress, N_TRAIN, args.global_batch, 4)
        require(progress == read(resume / 'progress.json') and len(saved['rng_by_rank']) == world,
                'Resumable progress or rank RNG coverage differs')
        expected = {k: state_digest(saved[k]) for k in ('optimizer', 'scheduler')}
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        rank_rng = saved['rng_by_rank'][rank]
        require(expected == {'optimizer': state_digest(optimizer.state_dict()),
                             'scheduler': state_digest(scheduler.state_dict())},
                'Adam/scheduler restoration differs')
        del saved
    else:
        rank_rng = None
        require(not optimizer.state, 'Joint restart must use fresh optimizer state')
    ddp = DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False)
    if rank_rng:
        restore_rng(rank_rng)
        require(state_digest(capture_rng()) == state_digest(rank_rng), 'Per-rank RNG restoration differs')
    proof = {'status': 'PASS', 'rank': rank, 'world_size': world, 'physical_gpus': [0, 3, 6, 7],
             'progress': progress, 'initialization_is_sft4375': not bool(resume),
             'fresh_optimizer': not bool(resume), **loaded,
             'reference_is_sft4375': True, **audit_frozen_reference(reference)}
    atomic_json(output / f"{'resume' if resume else 'initialization'}_rank{rank}_step{progress['update']:08d}.json", proof)
    if rank == 0:
        for name in ('FAILED.json', 'STOPPED.json', 'EPOCH_READY.json', 'SMOKE_FINISHED.json'):
            (output / name).unlink(missing_ok=True)
    log('loaded', **proof, gpu_name=torch.cuda.get_device_name(device), loading_info=loading,
        trainable_parameters=sum(p.numel() for p in trainable))

    def checkpoint(reason):
        audit_frozen_reference(reference)
        validate_progress(progress, N_TRAIN, args.global_batch, 4)
        rngs = [None] * world if rank == 0 else None
        dist.gather_object(capture_rng(), rngs, dst=0)
        path = output / 'checkpoints' / f"step_{progress['update']:08d}"
        if rank == 0:
            save_checkpoint(model, optimizer, scheduler, progress, cfg, output, rngs)
            log('checkpoint', reason=reason, path=str(path), progress=progress.copy())
        dist.barrier()
        return path

    def mark(name, path, reason):
        if rank == 0:
            atomic_json(output / (name + '.json'), {'status': name.lower(), 'time': now(),
                'checkpoint': str(path), 'progress': progress.copy(), 'reason': reason,
                'run_config_sha256': sha256_file(output / 'run_config.json')})

    if not resume:
        checkpoint('initialization')
    if 0 < args.stop_after_epoch < 4 and progress['epoch'] == args.stop_after_epoch and not progress['next_batch']:
        mark('EPOCH_READY', checkpoint('already_at_epoch'), 'already_completed_requested_epoch')
        dist.destroy_process_group()
        return
    from decider.model import collate
    from decider_usersim.sidreasoner_joint_rl_data import JointTrainingDataset
    first_backward = True
    for epoch in range(progress['epoch'], 4):
        # One epoch's lightweight mapped views at a time; no duplicate token arrays.
        data = JointTrainingDataset(args.data, epoch + 1, full_hashes=False)
        require(len(data) == N_TRAIN, 'Joint epoch lost author training rows')
        weights = sample_weights_from_labels(data.rows, 1., .1)
        parent.cache_aligned_tiger_scores(data)
        cursor = progress['next_batch']
        log('epoch_started', epoch=epoch + 1, n_train=len(data), cursor=cursor,
            curriculum_ratios=SCHEDULE[str(epoch + 1)])
        for batch_no, indices in global_batches(list(range(N_TRAIN)), args.global_batch, cursor):
            if stop_requested():
                mark('STOPPED', checkpoint('stop_before_update'), 'saved_complete_update_cursor')
                dist.destroy_process_group()
                return
            if epoch == 3 and progress['lr_phase'] == 'abc':
                # Restart only when committing to a real epoch-four update. A
                # stop at step7770 must preserve the sealed epoch-three cursor.
                for group in optimizer.param_groups:
                    group['lr'] = group['initial_lr'] = args.lr
                scheduler = scheduler_for(optimizer, cfg, 'all_C')
                progress['lr_phase'] = 'all_C'
                log('lr_restart', epoch=4, optimizer_moments_retained=True)
            start = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            local_indices = batch_partition(indices, rank, world)
            groups = list(microbatches(local_indices, data.lengths, args.micro_max_rows, args.micro_max_tokens))
            denominator = float(weights[indices].sum())
            # domain x mode x natural/injected x statistics plus question/weight counters.
            stats_sum = torch.zeros((3, 3, 2, len(parent.STAT_NAMES) + 2), dtype=torch.float64, device=device)
            token_counts = torch.zeros(2, dtype=torch.int64, device=device)
            for position, group in enumerate(groups):
                items = [data[i] for i in group]
                for i, item in zip(group, items):
                    validate_item(item)
                    require(len(item['ids']) <= args.max_length
                            and item['golds'] == [int(data.golds[i])]
                            and item['nopts'] == [int(data.nopts[i])], 'Joint native row differs')
                batch = collate(items, model.tok.pad_token_id)
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                sync = nullcontext() if position == len(groups) - 1 else ddp.no_sync()
                with sync:
                    logits, ref_logits = paired_policy_reference_logits(ddp, reference, batch)
                    w = torch.as_tensor(weights[group], dtype=torch.float32, device=device)
                    scores = parent.aligned_tiger_scores(data, group, logits.shape[-1], device)
                    loss, stats = ce_objective_loss(logits, batch['golds'], batch['nopts'],
                        ref_logits, scores, w, denominator, args)
                    require(bool(torch.isfinite(loss)), 'Nonfinite objective; update refused')
                    # DDP averages rank gradients, so scale each globally normalized numerator by world.
                    (loss * world).backward()
                values = torch.stack([stats[k].double() for k in parent.STAT_NAMES], dim=1)
                for j, i in enumerate(group):
                    row = data.rows[i]
                    d = DOMAINS.index(row['domain'])
                    mode = ('A', 'B', 'C').index(row['rank_hint_mode'])
                    injected = int(row['gt_injected'])
                    stats_sum[d, mode, injected, :len(parent.STAT_NAMES)] += values[j] * float(weights[i])
                    stats_sum[d, mode, injected, -2] += 1
                    stats_sum[d, mode, injected, -1] += float(weights[i])
                token_counts[0] += sum(len(item['ids']) for item in items)
                token_counts[1] += batch['input_ids'].numel()
            if first_backward:
                atomic_json(output / f'first_backward_rank{rank}.json', {'status': 'PASS', 'rank': rank,
                    **audit_adapter_gradients(model), **audit_frozen_reference(reference)})
                first_backward = False
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
            used_lr = optimizer.param_groups[0]['lr']
            optimizer.step()
            scheduler.step()
            dist.all_reduce(stats_sum)
            dist.all_reduce(token_counts)
            require(int(stats_sum[..., -2].sum()) == len(indices)
                    and abs(float(stats_sum[..., -1].sum()) - denominator) < 1e-8,
                    'DDP reduction lost/duplicated questions or sample weights')
            progress['update'] += 1
            progress['questions_seen'] += len(indices)
            progress['tokens_seen'] += int(token_counts[0])
            endpoint = batch_no + 1 == cfg['updates_per_epoch']
            progress.update(epoch=epoch + 1 if endpoint else epoch,
                            next_batch=0 if endpoint else batch_no + 1, epoch_endpoint=endpoint)
            if progress['update'] <= 2 or progress['update'] % args.log_every == 0 or endpoint:
                sums = stats_sum[..., :len(parent.STAT_NAMES)].sum((0, 1, 2))
                weighted = {k: float(sums[j] / denominator) for j, k in enumerate(parent.STAT_NAMES)}
                per_domain = {}
                for d, name in enumerate(DOMAINS):
                    mass = float(stats_sum[d, ..., -1].sum())
                    per_domain[name] = {'questions': int(stats_sum[d, ..., -2].sum()), 'weight_sum': mass,
                        'weighted_mean': {k: float(stats_sum[d, ..., j].sum() / mass) if mass else None
                                          for j, k in enumerate(parent.STAT_NAMES)}}
                memories = torch.tensor([torch.cuda.max_memory_allocated(device),
                                         torch.cuda.max_memory_reserved(device)], device=device)
                dist.all_reduce(memories, op=dist.ReduceOp.MAX)
                log('train', update=progress['update'], total_updates=cfg['total_updates'],
                    progress=progress.copy(), epoch=epoch + 1,
                    fraction_epochs=progress['questions_seen'] / N_TRAIN,
                    curriculum_ratios=SCHEDULE[str(epoch + 1)], domain_groups=per_domain,
                    rank_hint_mode_counts={m: int(stats_sum[:, j, :, -2].sum()) for j, m in enumerate(('A', 'B', 'C'))},
                    sample_source_counts={s: int(stats_sum[:, :, j, -2].sum()) for j, s in enumerate(('natural', 'injected'))},
                    questions=len(indices), weight_sum=denominator, **weighted,
                    candidate_k_counts=dict(Counter(int(data.nopts[i]) for i in indices)),
                    actual_tokens=int(token_counts[0]), padded_tokens=int(token_counts[1]),
                    grad_norm=float(norm), lr=used_lr, elapsed_s=time.monotonic() - start,
                    questions_per_s=len(indices) / (time.monotonic() - start),
                    peak_gpu_memory_gb=float(memories[0]) / 1e9,
                    peak_gpu_reserved_gb=float(memories[1]) / 1e9)
            stop = stop_requested()
            smoke_done = bool(args.stop_after_updates and progress['update'] >= args.stop_after_updates)
            if endpoint or stop or smoke_done or (args.save_every and progress['update'] % args.save_every == 0):
                path = checkpoint('epoch_end' if endpoint else 'stop' if stop else 'smoke' if smoke_done else 'recovery')
            if stop or smoke_done:
                mark('STOPPED' if stop else 'SMOKE_FINISHED', path, 'saved_complete_update_cursor')
                dist.destroy_process_group()
                return
            if endpoint:
                mark('EPOCH_READY', path, 'completed_fixed_epoch_for_external_evaluation')
                if args.stop_after_epoch == progress['epoch'] and progress['epoch'] < 4:
                    dist.destroy_process_group()
                    return
        del data
    require(progress['questions_seen'] == 4 * N_TRAIN and progress['update'] == cfg['total_updates'],
            'Exactly four complete mixed epochs were not trained')
    mark('FINISHED', checkpoint('finished'), 'exactly_four_complete_joint_epochs')
    log('completed', progress=progress)
    dist.destroy_process_group()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        detail = traceback.format_exc()
        print(detail, file=sys.stderr, flush=True)
        try:
            p = argparse.ArgumentParser(add_help=False)
            p.add_argument('--out')
            a, _ = p.parse_known_args()
            if a.out:
                atomic_json(Path(a.out) / f"FAILED_rank{os.environ.get('RANK', '0')}.json",
                            {'status': 'failed', 'time': now(), 'exception': str(error), 'traceback': detail})
        except Exception:
            traceback.print_exc()
        sys.exit(1)
