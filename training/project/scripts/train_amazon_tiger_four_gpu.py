#!/usr/bin/env python3
"""Train genuine TIGER from strict Amazon fit prefixes; select by validation only."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timedelta
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
import amazon_tiger_four_gpu_runtime as tiger
from decider_usersim import amazon_sasrec_v2 as sas

SOURCES = ('src/decider_usersim/amazon_tiger.py', 'src/decider_usersim/amazon_sasrec_v2.py',
           'scripts/train_amazon_tiger.py', 'scripts/fit_semantics_amazon_tiger.py', 'scripts/rank_amazon_tiger.py',
           'scripts/train_amazon_tiger_four_gpu.py', 'scripts/rank_amazon_tiger_four_gpu.py',
           'scripts/amazon_tiger_four_gpu_runtime.py')
STOP = False


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def source_identity():
    return {name: tiger.digest(ROOT / name) for name in SOURCES}


def setup(args):
    if args.cpu:
        tiger.require(args.smoke and args.world_size in (1, 2, 3, 4), 'CPU execution is for explicit smoke only')
        torch.set_num_threads(2)
        if args.world_size == 1:
            return 0, 1, torch.device('cpu')
        rank, world = (int(os.environ[name]) for name in ('RANK', 'WORLD_SIZE'))
        tiger.require(world == args.world_size and 0 <= rank < world, 'Invalid CPU smoke ranks')
        dist.init_process_group('gloo', timeout=timedelta(minutes=20))
        return rank, world, torch.device('cpu')
    tiger.require(os.environ.get('CUDA_VISIBLE_DEVICES') == args.devices, 'TIGER requires the reserved three/four GPU topology')
    rank, world, local = (int(os.environ[name]) for name in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK'))
    tiger.require(world == args.world_size == len(args.devices.split(',')) and rank == local and 0 <= rank < world, 'Invalid TIGER GPU ranks')
    torch.cuda.set_device(local)
    dist.init_process_group('nccl', timeout=timedelta(hours=2))
    return rank, world, torch.device('cuda', local)


def barrier(world):
    if world > 1:
        dist.barrier()


def sum_all(value, world):
    if world > 1:
        dist.all_reduce(value)
    return value


def checkpoint(out, model, optimizer, config, progress, rank, world, device):
    states = [None] * world
    state = tiger.capture_rng(device)
    if world > 1:
        dist.all_gather_object(states, state)
    else:
        states[0] = state
    name = f"warmup_step_{progress['warmup_update']:09d}" if progress.get('phase') == 'continuous_warmup' else f"epoch_{progress['epoch']:03d}_step_{progress['update']:09d}"
    directory = out / 'checkpoints' / name
    if rank == 0:
        tiger.write_checkpoint(directory, model, optimizer, config, progress, states)
        tiger.atomic_json(out / 'latest_checkpoint.json', {'path': str(directory), 'progress': progress})
        (out / 'latest_checkpoint.txt').write_text(str(directory) + '\n')
    barrier(world)
    return directory


def prune(out, keep):
    protected = {Path(path).resolve() for path in keep}
    removed = []
    for directory in sorted([*(out / 'checkpoints').glob('epoch_*_step_*'), *(out / 'checkpoints').glob('warmup_step_*')]):
        if directory.resolve() in protected:
            continue
        identity = tiger.checkpoint_identity(directory)
        tiger.require(identity['config']['out'] == str(out), 'Cannot prune another run checkpoint')
        removed.append({'path': str(directory), 'complete_sha256': identity['complete_sha256'],
                        'files_sha256': identity['files_sha256']})
        shutil.rmtree(directory)
    if removed:
        with (out / 'checkpoint_pruning.jsonl').open('a') as stream:
            stream.write(json.dumps({'time': now(), 'removed': removed}) + '\n')


def get_fit_seen(records, users):
    wanted = set(map(str, users))
    return {row['user_id']: set(map(int, row['items'])) for row in records if row['user_id'] in wanted}


def validation_metrics(model, semantic, trie, corpus, rows, fit_seen, rank, world, device, batch_size, beam_size):
    model.eval(); local = rows[rank::world]; totals = np.zeros(10, np.float64)
    for start in range(0, len(local), batch_size):
        batch = local[start:start + batch_size]
        extra = [fit_seen.get(str(row['user_id']), set()) for row in batch]
        histories = [row['history'] for row in batch]
        tops = tiger.constrained_topk(model, histories, [row['user_id'] for row in batch], semantic, trie,
                beam_size=beam_size, fit_seen=extra, item_counts=corpus['counts'])
        # Cohort metadata uses exactly the complete seen set that retrieval masks.
        metadata = [{**row, 'history': sorted(set(row['history']) | seen)} for row, seen in zip(batch, extra)]
        totals += sas.ranking_totals(metadata, tops, corpus['pool'])
    tensor = torch.tensor(totals, device=device); sum_all(tensor, world)
    result = sas.metrics_from_totals(tensor.cpu().numpy())
    result['scope'] = 'Fixed validation all-cohort; entire strict T1 fit catalog eligible; constrained approximate AR beam; full fit-prefix plus complete query-history exclusions; empty-history fit-popularity fallback'
    result['beam_size'] = beam_size
    return result


def smoke_subset(dataset, limit):
    if len(dataset) <= limit:
        return
    longest = int(np.argmax(dataset.lengths)); shortest = int(np.argmin(dataset.lengths))
    chosen = list(dict.fromkeys([longest, shortest, *range(limit)]))[:limit]
    dataset.specs = dataset.specs[chosen]; dataset.lengths = dataset.lengths[chosen]


def prepare(args):
    corpus = tiger.load_corpus(args.data, training=True)
    semantic = tiger.load_semantics(args.semantic, corpus['identity'])
    dataset = tiger.TrainingQueries(corpus['train'], semantic, args.max_history)
    if args.smoke:
        smoke_subset(dataset, args.train_limit)
        corpus['validation'] = corpus['validation'][:args.validation_limit]
    model_config = asdict(tiger.TIGERConfig(semantic['config']['vocab_size'], args.hidden_dim,
            args.num_heads, args.num_encoder_layers, args.num_decoder_layers, args.feedforward_dim,
            args.dropout, args.max_history, args.head_dim))
    config = {key: value for key, value in vars(args).items() if key not in
              {'prepare_only', 'resume', 'stop_after_epoch'}}
    config.update(schema='amazon_tiger_training_v1', domain=corpus['manifest']['domain'],
        data=str(Path(args.data).resolve()), semantic=str(Path(args.semantic).resolve()), out=str(Path(args.out).resolve()),
        model=model_config, data_identity=corpus['identity'], semantic_identity=semantic['identity'], source_sha256=source_identity(),
        packages={name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'transformers')},
        physical_devices=[] if args.cpu else list(map(int, args.devices.split(','))), n_questions=len(dataset),
        training_queries_per_epoch=len(dataset), validation_count=len(corpus['validation']),
        objective='Mean teacher-forced CE over four unique semantic-ID tokens plus EOS; full token vocabulary softmax',
        train_policy='Every strictly increasing adjacent fit-prefix next-item query once per epoch; full prefix history sliced to latest200; timestamp ties skipped',
        batching='Deterministic seed/epoch randomized length-bucketed global batches, invalid DDP padding rows masked; no duplicate queries',
        paper='https://papers.nips.cc/paper_files/paper/2023/file/20dcab0f14046a5c6b02b61da9f13229-Paper-Conference.pdf',
        architecture_deviation='Independent paper-architecture TIGER reproduction (T5 128 hidden, six 64d heads, FF1024, four encoder+four decoder layers). Dataset adaptation: latest200 items versus paper latest20; static embedding encoder identity is sealed separately',
        optimizer={'name': 'AdamW', 'lr': args.lr, 'betas': [.9, .98], 'eps': 1e-8, 'weight_decay': .01,
                   'clip_norm': 1., 'schedule': '1000-update warmup then inverse-square-root decay'},
        selection_metric='all_cohort_ndcg_at_10', test_used_for_selection=False,
        validation_beam_size=args.beam_size, checkpoint_retention='Best validation and latest only; smoke keeps all')
    if args.migration_source_checkpoint:
        config['migration'] = tiger.migration_config(args, config)
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out / 'run_config.json').exists():
        tiger.require(tiger.read(out / 'run_config.json') == config, 'TIGER frozen configuration differs')
    else:
        tiger.atomic_json(out / 'run_config.json', config)
    return corpus, semantic, dataset, config


def early_stop(progress, args):
    return progress['epoch'] >= args.min_epochs and progress['bad_validation_checks'] >= args.patience


def train(args):
    rank, world, device = setup(args)
    lock = None
    try:
        out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
        if rank == 0:
            lock = (out / 'training.lock').open('a')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        barrier(world)
        corpus, semantic, dataset, config = prepare(args)
        if args.migration_source_checkpoint:
            if rank == 0:
                tiger.import_migration_checkpoints(out, config, device)
            barrier(world)
        random.seed(args.seed + rank); np.random.seed(args.seed + rank); torch.manual_seed(args.seed)
        if device.type == 'cuda':
            torch.cuda.manual_seed(args.seed)
        model = tiger.TIGER(tiger.TIGERConfig(**config['model'])).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(.9, .98), weight_decay=.01)
        progress = {'epoch': 0, 'next_batch': 0, 'update': 0, 'queries_seen': 0, 'tokens_seen': 0,
                    'best_ndcg_at_10': -1., 'best_epoch': None, 'best_validation': None, 'bad_validation_checks': 0}
        resume = args.resume
        if resume == 'latest':
            resume = (out / 'latest_checkpoint.txt').read_text().strip() if (out / 'latest_checkpoint.txt').exists() else None
        if resume:
            progress = tiger.load_training_checkpoint(resume, model, optimizer, config, rank, world, device)
            tiger.atomic_json(out / f'resume_audit.rank{rank}.json', {'status': 'PASS', 'checkpoint': str(resume),
                        'optimizer_and_rank_rng_loaded': True, 'progress': progress,
                        **tiger.resume_evidence(resume, optimizer, rank, device)})
        if (out / 'FINISHED.json').exists():
            finished = tiger.read(out / 'FINISHED.json')
            tiger.require(finished['config_sha256'] == tiger.digest(out / 'run_config.json'), 'Finished TIGER config changed')
            tiger.checkpoint_identity(finished['best_checkpoint'], config)
            return
        wrapped = torch.nn.parallel.DistributedDataParallel(model,
                    device_ids=[device.index] if device.type == 'cuda' else None) if world > 1 else model
        # Smoke deliberately mixes the longest query into short batches: exercise
        # worst 801-token padding, while preserving exactly ceil(n/global_batch) updates.
        sampler_lengths = np.ones_like(dataset.lengths) if args.smoke else dataset.lengths
        sampler = tiger.BucketedDistributedSampler(sampler_lengths, rank, world, args.global_batch, args.seed)
        generator = torch.Generator().manual_seed(args.seed)
        loader = DataLoader(dataset, batch_size=math.ceil(args.global_batch / world), sampler=sampler, collate_fn=tiger.collate_queries,
                num_workers=args.workers, pin_memory=device.type == 'cuda', generator=generator,
                persistent_workers=bool(args.workers), **({'multiprocessing_context': 'spawn', 'prefetch_factor': 2} if args.workers else {}))
        trie = tiger.SemanticTrie(semantic)
        fit_seen = get_fit_seen(corpus['train'], [row['user_id'] for row in corpus['validation']])
        for row in corpus['validation']:
            tiger.require(fit_seen.get(str(row['user_id']), set()) <= set(row['history']),
                'Fixed validation complete history omits fitted past interactions')
        event_path = out / f'events.rank{rank}.jsonl'
        def log(event, **fields):
            row = {'time': now(), 'rank': rank, 'event': event, **fields}
            with event_path.open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
            print(json.dumps(row, allow_nan=False), flush=True)
        log('training_started', n_questions=len(dataset), updates_per_epoch=sampler.n_batches,
            n_parameters=sum(value.numel() for value in model.parameters()), **progress)
        while progress['epoch'] < args.max_epochs and not early_stop(progress, args):
            epoch = progress['epoch']
            if args.stop_after_epoch and epoch >= args.stop_after_epoch:
                break
            sampler.set_epoch(epoch); model.train()
            for batch_index, batch in enumerate(loader):
                if batch_index < progress['next_batch']:
                    continue
                halt = torch.tensor(int(STOP), device=device)
                if world > 1:
                    dist.all_reduce(halt, op=dist.ReduceOp.MAX)
                if int(halt):
                    path = checkpoint(out, model, optimizer, config, progress, rank, world, device)
                    if rank == 0:
                        tiger.atomic_json(out / 'STOPPED.json', {'status': 'STOPPED', 'checkpoint': str(path), 'progress': progress})
                    return
                inputs, labels = [value.to(device, non_blocking=True) for value in batch]
                count = labels.ne(-100).sum(); total_count = sum_all(count.detach().clone(), world)
                tiger.require(int(total_count) > 0, 'All-padding TIGER global batch')
                next_update = progress['update'] + 1
                schedule = min(next_update / 1000., math.sqrt(1000. / next_update))
                for group in optimizer.param_groups:
                    group['lr'] = args.lr * schedule
                optimizer.zero_grad(set_to_none=True)
                loss_sum, checked_count = wrapped(inputs, labels)
                tiger.require(int(checked_count) == int(count) and bool(torch.isfinite(loss_sum)), 'Nonfinite/invalid TIGER loss')
                (loss_sum * (world / total_count)).backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                tiger.require(bool(torch.isfinite(norm)), 'Nonfinite TIGER gradients')
                optimizer.step()
                stats = sum_all(torch.tensor([float(loss_sum.detach()), int(labels.ne(-100).any(1).sum())], device=device), world)
                progress.update(update=next_update, next_batch=batch_index + 1,
                    queries_seen=progress['queries_seen'] + int(stats[1]), tokens_seen=progress['tokens_seen'] + int(total_count))
                if next_update % args.log_every == 0 or batch_index + 1 == len(loader):
                    log('train_progress', epoch=epoch + 1, update=next_update, next_batch=batch_index + 1,
                        loss=float(stats[0] / total_count), gradient_norm=float(norm), lr=optimizer.param_groups[0]['lr'],
                        max_encoder_tokens=int(inputs.shape[1]), global_queries=int(stats[1]))
                if args.max_updates and next_update >= args.max_updates and batch_index + 1 < len(loader):
                    path = checkpoint(out, model, optimizer, config, progress, rank, world, device)
                    if rank == 0:
                        tiger.atomic_json(out / 'STOPPED.json', {'status': 'SMOKE_UPDATE_LIMIT', 'checkpoint': str(path), 'progress': progress})
                    return
                if args.save_every_updates and next_update % args.save_every_updates == 0 and batch_index + 1 < len(loader):
                    checkpoint(out, model, optimizer, config, progress, rank, world, device)
            progress.update(epoch=epoch + 1, next_batch=0)
            tiger.require(progress['queries_seen'] == progress['epoch'] * len(dataset), 'TIGER complete-epoch query coverage differs')
            due = progress['epoch'] % args.eval_every_epochs == 0 or progress['epoch'] == args.max_epochs
            improved = False
            if due:
                metrics = validation_metrics(model, semantic, trie, corpus, corpus['validation'], fit_seen,
                    rank, world, device, args.validation_batch_size, args.beam_size)
                improved = metrics['ndcg_at_10'] > progress['best_ndcg_at_10'] + 1e-12
                progress['last_validation'] = metrics
                if improved:
                    progress.update(best_ndcg_at_10=metrics['ndcg_at_10'], best_epoch=progress['epoch'],
                                    best_validation=metrics, bad_validation_checks=0)
                else:
                    progress['bad_validation_checks'] += 1
                if rank == 0:
                    tiger.atomic_json(out / f"validation.epoch{progress['epoch']:03d}.json", {'status': 'PASS',
                        'epoch': progress['epoch'], 'improved': improved, 'metrics': metrics,
                        'selection_metric': 'all_cohort_ndcg_at_10', 'test_used_for_selection': False})
                log('validation_complete', epoch=progress['epoch'], improved=improved, **metrics)
            if due or args.stop_after_epoch == progress['epoch']:
                path = checkpoint(out, model, optimizer, config, progress, rank, world, device)
                if rank == 0 and improved:
                    identity = tiger.checkpoint_identity(path, config)
                    (out / 'best_checkpoint.txt').write_text(str(path) + '\n')
                    tiger.atomic_json(out / 'best_checkpoint.json', {'path': str(path), 'validation': progress['best_validation'],
                        'epoch': progress['epoch'], 'complete_sha256': identity['complete_sha256']})
                if rank == 0 and not args.smoke:
                    keep = [path]
                    if (out / 'best_checkpoint.txt').exists():
                        keep.append((out / 'best_checkpoint.txt').read_text().strip())
                    prune(out, keep)
                barrier(world)
            if args.stop_after_epoch and progress['epoch'] >= args.stop_after_epoch:
                break
            if args.max_updates and progress['update'] >= args.max_updates:
                break
        if progress['epoch'] >= args.max_epochs or early_stop(progress, args):
            if rank == 0:
                best = (out / 'best_checkpoint.txt').read_text().strip()
                latest = (out / 'latest_checkpoint.txt').read_text().strip()
                best_identity, latest_identity = tiger.checkpoint_identity(best, config), tiger.checkpoint_identity(latest, config)
                tiger.atomic_json(out / 'FINISHED.json', {'schema': 'amazon_tiger_finished_v1', 'status': 'PASS',
                    'finished_at': now(), 'best_checkpoint': best, 'best_checkpoint_complete_sha256': best_identity['complete_sha256'],
                    'latest_checkpoint': latest, 'latest_checkpoint_complete_sha256': latest_identity['complete_sha256'],
                    'best_validation': progress['best_validation'], 'n_questions': len(dataset), 'progress': progress,
                    'config_sha256': tiger.digest(out / 'run_config.json'), 'source_sha256': config['source_sha256'],
                    'data_identity': corpus['identity'], 'semantic_identity': semantic['identity'],
                    'selection_metric': 'all_cohort_ndcg_at_10', 'early_stopped': early_stop(progress, args),
                    'test_used_for_selection': False})
        barrier(world)
    finally:
        if lock is not None:
            lock.close()
        if world > 1:
            dist.destroy_process_group()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'semantic', 'out'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--world-size', type=int, default=3); parser.add_argument('--global-batch', type=int, default=256)
    parser.add_argument('--max-history', type=int, default=200); parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--num-heads', type=int, default=6); parser.add_argument('--head-dim', type=int, default=64)
    parser.add_argument('--num-encoder-layers', type=int, default=4)
    parser.add_argument('--num-decoder-layers', type=int, default=4); parser.add_argument('--feedforward-dim', type=int, default=1024)
    parser.add_argument('--dropout', type=float, default=.1); parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--min-epochs', type=int, default=10); parser.add_argument('--max-epochs', type=int, default=40)
    parser.add_argument('--eval-every-epochs', type=int, default=2); parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--beam-size', type=int, default=64); parser.add_argument('--validation-batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=0); parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--seed', type=int, default=20261014); parser.add_argument('--resume')
    parser.add_argument('--migration-source-checkpoint'); parser.add_argument('--migration-best-checkpoint')
    parser.add_argument('--devices', default='3,6,7')
    parser.add_argument('--prepare-only', action='store_true'); parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--smoke', action='store_true'); parser.add_argument('--train-limit', type=int, default=0)
    parser.add_argument('--validation-limit', type=int, default=0); parser.add_argument('--max-updates', type=int, default=0)
    parser.add_argument('--stop-after-epoch', type=int, default=0); parser.add_argument('--save-every-updates', type=int, default=0)
    args = parser.parse_args(argv)
    tiger.require(args.world_size in (1, 2, 3, 4) and args.global_batch > 0 ,
                  'Invalid TIGER batch/world size')
    tiger.require(args.cpu or (args.devices in ('3,6,7', '0,3,6,7') and args.world_size == len(args.devices.split(','))), 'Production TIGER requires the authorized three/four GPU topology')
    tiger.require(bool(args.migration_source_checkpoint) == bool(args.migration_best_checkpoint),
                  'Migration requires both original latest and validation-best checkpoints')
    if args.migration_source_checkpoint:
        tiger.require(args.world_size in (3, 4), 'World-size migration target must be three/four ranks')
    tiger.require(0 < args.min_epochs <= args.max_epochs and args.eval_every_epochs > 0 and args.patience > 0
        and args.max_history > 0 and args.beam_size >= 10 and args.validation_batch_size > 0
        and math.isfinite(args.lr) and args.lr > 0 and args.workers >= 0 and args.log_every > 0,
        'Invalid TIGER recipe')
    if args.smoke:
        tiger.require(args.train_limit > 0 and args.validation_limit > 0, 'Smoke requires explicit training/validation limits')
    else:
        tiger.require(not args.train_limit and not args.validation_limit and not args.max_updates,
                      'Production TIGER cannot subset training queries')
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.prepare_only:
        _, _, dataset, config = prepare(args)
        print(json.dumps({'status': 'PREFLIGHT_PASS', 'n_questions': len(dataset), 'config_sha256': tiger.digest(Path(config['out']) / 'run_config.json')}))
        return
    def stop(signum, frame):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    train(args)


if __name__ == '__main__':
    main()
