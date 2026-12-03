#!/usr/bin/env python3
"""Two-GPU SASRec fitting on past-only prefixes and target-blind retrieval.

CPU preflight (no CUDA initialization):
  python scripts/train_amazon_sasrec.py train --data PRIOR --out RUN --prepare-only
After the current Decider evaluation releases GPUs, the parent launches:
  CUDA_VISIBLE_DEVICES=6,7 torchrun --standalone --nproc_per_node=2 \
    scripts/train_amazon_sasrec.py train --data PRIOR --out RUN
  CUDA_VISIBLE_DEVICES=6,7 torchrun --standalone --nproc_per_node=2 \
    scripts/train_amazon_sasrec.py rank --data PRIOR --checkpoint BEST_CHECKPOINT \
    --selection targets.jsonl --out RANKED_DIRECTORY

Repeat independently for each of the three domains. The parent owns GPU locks.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from decider_usersim import amazon_sasrec as sas
import amazon_candidate_resources as resources

STOP = False


def now():
    return datetime.now().astimezone().isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def atomic_text(path, text):
    path = Path(path)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def json_rows(path):
    with Path(path).open() as stream:
        for line in stream:
            sas.require(bool(line.strip()), 'Blank JSONL row')
            yield json.loads(line)


def source_identity():
    return {str(path): sas.digest(path) for path in (Path(__file__).resolve(), Path(sas.__file__).resolve(),
                                                    Path(resources.__file__).resolve())}


def training_config(args, corpus):
    return {'schema': 'amazon_sasrec_training_v1', 'smoke': False,
            'model': {'num_items': corpus['manifest']['item_count'], 'hidden_dim': 64,
                      'num_layers': 2, 'num_heads': 2, 'max_length': 200, 'dropout': .2, 'layer_norm_eps': 1e-8},
            'prior': corpus['identity'], 'prior_source_evidence_sha256': corpus['manifest'].get('source_evidence_sha256', {}),
            'optimizer': {'name': 'Adam', 'learning_rate': args.lr, 'betas': [.9, .98],
                          'weight_decay': 0., 'gradient_clip_norm': 5.},
            'loss': 'positive BCE plus sampled-negative BCE; sum divided by global valid query count',
            'negative_sampling': 'rank/epoch/index-seeded; pool is fit-prefix items only; exclude observed query past and fit-prefix positive',
            'max_epochs': args.max_epochs, 'early_stopping_patience': args.patience,
            'selection_metric': 'prior validation eligible-item NDCG@10; complete final timestamp group excluded from fit',
            'batch_size_per_rank': args.batch_size, 'validation_batch_size': args.validation_batch_size,
            'dtype': 'float32', 'seed': args.seed,
            'rank_seeds': [args.seed + 100003 * rank for rank in range(resources.WORLD_SIZE)],
            'world_size': resources.WORLD_SIZE, 'physical_devices': list(resources.PHYSICAL_DEVICES),
            'source_sha256': source_identity(), 'primary_sources': sas.SOURCES,
            'packages': {'torch': torch.__version__, 'numpy': np.__version__, 'python': sys.version.split()[0]}}


def verify_config_sources(config):
    for field in ('source_sha256', 'prior_source_evidence_sha256'):
        for path, expected in config[field].items():
            sas.require(sas.digest(path) == expected, 'Frozen SASRec source changed: ' + path)


def prepare(args):
    out = Path(args.out).resolve()
    data = Path(args.data).resolve()
    sas.require(out != data and data not in out.parents, 'Training output overlaps immutable prior data')
    corpus = sas.read_prior_corpus(data)
    config = training_config(args, corpus)
    sas.require(1 <= args.max_epochs <= 20 and 1 <= args.patience <= args.max_epochs
                and args.batch_size > 0 and args.validation_batch_size > 0 and args.lr > 0,
                'Invalid SASRec training settings')
    verify_config_sources(config)
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'run_config.json'
    if path.exists():
        sas.require(read(path) == config, 'Existing SASRec run has different frozen config/data/source')
    else:
        atomic_json(path, config)
    return out, corpus, config


def distributed_setup():
    import torch.distributed as dist
    rank, world, local = (int(os.environ.get(key, fallback)) for key, fallback in
                           (('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')))
    resources.validate_runtime_devices(world, os.environ.get('CUDA_VISIBLE_DEVICES'), rank=rank, local_rank=local)
    sas.require(torch.cuda.is_available(), 'Production SASRec requires CUDA')
    torch.cuda.set_device(local)
    dist.init_process_group('nccl', timeout=timedelta(minutes=30))
    return dist, rank, world, torch.device('cuda', local)


def cpu_state(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_state(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return tuple(cpu_state(child) for child in value)
    if isinstance(value, list):
        return [cpu_state(child) for child in value]
    return value


def capture_rng(device):
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state(device).cpu() if device.type == 'cuda' else None}


def restore_rng(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if device.type == 'cuda':
        sas.require(state['cuda'] is not None, 'Missing saved rank CUDA RNG')
        torch.cuda.set_rng_state(state['cuda'], device)


def state_equal(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(state_equal(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(state_equal(x, y) for x, y in zip(a, b))
    return a == b


def write_checkpoint(out, model, optimizer, config, progress, item_pool, rng_states):
    """Rank-zero atomic sealing; unit tests call this with CPU models."""
    sas.require(type(config['world_size']) is int and config['world_size'] > 0
                and len(rng_states) == config['world_size'] and all(state is not None for state in rng_states),
                'Checkpoint requires complete RNG states for every frozen rank')
    out = Path(out)
    checkpoints = out / 'checkpoints'
    checkpoints.mkdir(parents=True, exist_ok=True)
    name = f"step_{progress['update']:08d}_e{progress['epoch']:03d}_b{progress['next_batch']:08d}"
    destination = checkpoints / name
    payload = {'model': cpu_state(model.state_dict()), 'optimizer': cpu_state(optimizer.state_dict()),
               'train_item_ids': list(item_pool), 'rng_states': rng_states,
               'config_sha256': hashlib.sha256(sas.canonical(config)).hexdigest(), 'progress': progress}
    if destination.exists():
        marker = read(destination / 'COMPLETE')
        for filename, expected in marker['files_sha256'].items():
            sas.require(sas.digest(destination / filename) == expected, 'Existing checkpoint changed')
        saved = torch.load(destination / 'model.pt', map_location='cpu', weights_only=False)
        sas.require(read(destination / 'config.json') == config and read(destination / 'progress.json') == progress
                    and state_equal(saved, payload), 'Refusing to replace a different immutable checkpoint')
    else:
        temporary = checkpoints / ('.' + name + f'.{os.getpid()}.tmp')
        temporary.mkdir(exist_ok=False)
        atomic_json(temporary / 'config.json', config)
        atomic_json(temporary / 'progress.json', progress)
        torch.save(payload, temporary / 'model.pt')
        with (temporary / 'model.pt').open('rb') as stream:
            os.fsync(stream.fileno())
        atomic_json(temporary / 'COMPLETE', {'status': 'PASS', 'files_sha256': {
            name: sas.digest(temporary / name) for name in ('model.pt', 'config.json', 'progress.json')}})
        temporary.rename(destination)
    atomic_text(out / 'latest_checkpoint.txt', str(destination.resolve()) + '\n')
    return destination.resolve()


def save_distributed(out, model, optimizer, config, progress, item_pool, dist, rank, world, device):
    states = [None] * world
    dist.all_gather_object(states, capture_rng(device))
    result = [str(write_checkpoint(out, model, optimizer, config, progress, item_pool, states)) if rank == 0 else None]
    dist.broadcast_object_list(result, src=0)
    dist.barrier()
    return Path(result[0])


def restore_checkpoint(path, model, optimizer, config, rank, device):
    sas.require(type(rank) is int and 0 <= rank < config['world_size'], 'Invalid checkpoint resume rank')
    loaded, identity = sas.load_checkpoint(path, device='cpu')
    sas.require(read(Path(path) / 'config.json') == config, 'Resume config differs from immutable checkpoint')
    payload = torch.load(Path(path) / 'model.pt', map_location='cpu', weights_only=False)
    sas.require(payload['config_sha256'] == hashlib.sha256(sas.canonical(config)).hexdigest()
                and payload['progress'] == identity['progress']
                and len(payload['rng_states']) == config['world_size'], 'Incomplete exact-resume state')
    model.load_state_dict(loaded.state_dict(), strict=True)
    optimizer.load_state_dict(payload['optimizer'])
    restore_rng(payload['rng_states'][rank], device)
    return identity['progress']


@torch.inference_mode()
def validation_metrics(model, records, item_pool, rank, world, device, batch_size=128):
    """Full fitted-catalog prior validation; no future Decider labels involved."""
    model.eval()
    pool = set(item_pool)
    totals = [0., 0., 0., 0., 0., 0., 0.]  # total, eligible, hits, ndcg, cold, repeat, short-pool
    eligible = []
    for record in records[rank::world]:
        totals[0] += 1
        seen = set(record['history'])
        if record['target'] not in pool:
            totals[4] += 1
        elif record['target'] in seen:
            totals[5] += 1
        elif len(pool) - sum(item in pool for item in seen) < 10:
            totals[6] += 1
        else:
            eligible.append(record)
    for start in range(0, len(eligible), batch_size):
        batch = eligible[start:start + batch_size]
        tops = model.batch_topk([record['history'] for record in batch], 10, item_pool=item_pool)
        for record, top in zip(batch, tops):
            totals[1] += 1
            if record['target'] in top['item_ids']:
                position = top['item_ids'].index(record['target'])
                totals[2] += 1
                totals[3] += 1 / math.log2(position + 2)
    value = torch.tensor(totals, dtype=torch.float64, device=device)
    if world > 1:
        import torch.distributed as dist
        dist.all_reduce(value)
    total, eligible_n, hits, ndcg, cold, repeat, short = value.cpu().tolist()
    sas.require(eligible_n > 0, 'No warm, unseen prior validation items; cannot select a baseline')
    return {'n_total': int(total), 'n_eligible': int(eligible_n), 'n_cold_target': int(cold),
            'n_repeat_target': int(repeat), 'n_insufficient_candidate_pool': int(short),
            'hit_at_10': hits / eligible_n, 'ndcg_at_10': ndcg / eligible_n,
            'hit_at_10_all': hits / total, 'ndcg_at_10_all': ndcg / total,
            'eligible_coverage': eligible_n / total,
            'scope': 'pre-cutoff held-out next item; full fit-prefix catalog filtered by complete prior user history'}


def train(args):
    global STOP
    out, corpus, config = prepare(args)
    if args.prepare_only:
        print(json.dumps({'status': 'PREFLIGHT_PASS', 'domain': corpus['identity']['domain'], 'out': str(out),
                          'fit_max_timestamp': corpus['identity']['generator_fit_event_max_timestamp'],
                          'cutoff': corpus['identity']['cutoff']}), flush=True)
        return
    dist, rank, world, device = distributed_setup()
    lock = None
    try:
        if rank == 0:
            lock = (out / '.train.lock').open('a')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dist.barrier()
        log_path = out / f'events.rank{rank}.jsonl'
        def log(event, **values):
            record = {'time': now(), 'rank': rank, 'pid': os.getpid(), 'event': event, **values}
            print(json.dumps(record), flush=True)
            with log_path.open('a') as stream:
                stream.write(json.dumps(record, allow_nan=False) + '\n')
        if (out / 'FINISHED.json').exists():
            sas.require(args.resume, 'Completed SASRec output requires --resume to verify/reuse')
            marker = read(out / 'FINISHED.json')
            sas.require(marker['config_sha256'] == sas.digest(out / 'run_config.json')
                        and marker['prior'] == corpus['identity']
                        and marker['best_checkpoint_complete_sha256'] == sas.digest(Path(marker['best_checkpoint']) / 'COMPLETE'),
                        'Finished run config/prior/checkpoint changed')
            sas.load_checkpoint(marker['best_checkpoint'])
            log('previously_finished', best_checkpoint=marker['best_checkpoint'])
            return
        sas.seed_rank(args.seed, rank)
        model = sas.SASRec(sas.SASRecConfig(**config['model'])).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(.9, .98))
        wrapped = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index])
        progress = {'epoch': 0, 'next_batch': 0, 'update': 0, 'best_ndcg_at_10': -1., 'best_epoch': None,
                    'bad_epochs': 0, 'questions_seen': 0, 'valid_queries_seen': 0}
        if (out / 'latest_checkpoint.txt').exists():
            sas.require(args.resume, 'Existing checkpoint requires exact --resume')
            checkpoint = Path((out / 'latest_checkpoint.txt').read_text().strip())
            progress = restore_checkpoint(checkpoint, model, optimizer, config, rank, device)
            log('resume_state_exactly_verified', checkpoint=str(checkpoint), progress=progress,
                complete_sha256=sas.digest(checkpoint / 'COMPLETE'))
        else:
            sas.require(not args.resume, 'There is no SASRec checkpoint to resume')
        dataset = sas.PriorSequenceDataset(corpus['train'], corpus['train_item_ids'], 200, args.seed, rank)
        sampler = sas.DistributedPriorSampler(len(dataset), rank, world, args.seed)
        while progress['epoch'] < args.max_epochs and progress['bad_epochs'] < args.patience:
            epoch = progress['epoch']
            sampler.set_epoch(epoch)
            dataset.set_epoch(epoch)
            loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, num_workers=0,
                                generator=torch.Generator().manual_seed(args.seed + epoch))
            model.train()
            for batch_index, batch in enumerate(loader):
                if batch_index < progress['next_batch']:
                    continue
                halt = torch.tensor(int(STOP), device=device)
                dist.all_reduce(halt, op=dist.ReduceOp.MAX)
                if halt.item():
                    checkpoint = save_distributed(out, model, optimizer, config, progress, corpus['train_item_ids'],
                                                  dist, rank, world, device)
                    if rank == 0:
                        atomic_json(out / 'STOPPED.json', {'time': now(), 'checkpoint': str(checkpoint), 'progress': progress})
                    log('stopped_at_complete_checkpoint', checkpoint=str(checkpoint))
                    return
                sequence, positives, negatives = (t.to(device) for t in batch)
                count = (sequence.ne(0) & positives.ne(0)).sum()
                global_count = count.detach().clone()
                dist.all_reduce(global_count)
                if global_count.item() == 0:
                    progress['next_batch'] = batch_index + 1
                    continue
                optimizer.zero_grad(set_to_none=True)
                zp, zn = wrapped(sequence, positives, negatives)
                loss_sum, computed_count = sas.sasrec_bce_loss(zp, zn, sequence, positives, negatives, reduction='sum')
                sas.require(computed_count == count and bool(torch.isfinite(loss_sum)), 'Invalid SASRec loss/count')
                (loss_sum * (world / global_count)).backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                sas.require(bool(torch.isfinite(norm)), 'Nonfinite SASRec gradient')
                optimizer.step()
                model.enforce_padding_zero_()
                stats = torch.tensor([loss_sum.detach().item(), int(sequence.ne(0).any(dim=1).sum())], device=device)
                dist.all_reduce(stats)
                progress['update'] += 1
                progress['next_batch'] = batch_index + 1
                progress['questions_seen'] += int(stats[1].item())
                progress['valid_queries_seen'] += int(global_count.item())
                if progress['update'] % 20 == 0 or batch_index + 1 == len(loader):
                    log('train_progress', epoch=epoch + 1, update=progress['update'], next_batch=progress['next_batch'],
                        loss=stats[0].item() / global_count.item(), valid_queries=int(global_count.item()),
                        gradient_norm=float(norm))
                    if rank == 0:
                        atomic_json(out / 'status.json', {'state': 'training', 'time': now(), 'progress': progress})
            log('prior_validation_start', epoch=epoch + 1)
            metrics = validation_metrics(model, corpus['validation'], corpus['train_item_ids'], rank, world,
                                         device, args.validation_batch_size)
            improved = metrics['ndcg_at_10'] > progress['best_ndcg_at_10'] + 1e-12
            if improved:
                progress['best_ndcg_at_10'], progress['best_epoch'], progress['bad_epochs'] = metrics['ndcg_at_10'], epoch + 1, 0
            else:
                progress['bad_epochs'] += 1
            progress['epoch'], progress['next_batch'], progress['last_validation'] = epoch + 1, 0, metrics
            checkpoint = save_distributed(out, model, optimizer, config, progress, corpus['train_item_ids'],
                                          dist, rank, world, device)
            if rank == 0:
                atomic_json(out / f'validation.epoch{epoch+1:03d}.json', {'checkpoint': str(checkpoint), **metrics})
                if improved:
                    atomic_text(out / 'best_checkpoint.txt', str(checkpoint) + '\n')
            log('prior_validation_complete', epoch=epoch + 1, checkpoint=str(checkpoint), improved=improved, **metrics)
        if rank == 0:
            best = (out / 'best_checkpoint.txt').read_text().strip()
            atomic_json(out / 'FINISHED.json', {'status': 'PASS', 'time': now(), 'progress': progress,
                'best_checkpoint': best, 'config_sha256': sas.digest(out / 'run_config.json'),
                'best_checkpoint_complete_sha256': sas.digest(Path(best) / 'COMPLETE'),
                'early_stopped': progress['bad_epochs'] >= args.patience,
                'prior': corpus['identity'], 'no_future_decider_target': True})
            atomic_json(out / 'status.json', {'state': 'complete', 'time': now(), 'progress': progress, 'best_checkpoint': best})
        dist.barrier()
        log('training_finished')
    finally:
        if lock is not None:
            lock.close()
        dist.destroy_process_group()


def ranking_inputs(selection, domain):
    """Deliberately access only domain, sample_id and supplied historical IDs."""
    selected = []
    seen_ids = set()
    for index, record in enumerate(json_rows(selection)):
        if record['domain'] != domain:
            continue
        sample_id = record['sample_id']
        history = record['history_item_indices']
        sas.require(sample_id not in seen_ids and isinstance(sample_id, str), 'Duplicate/invalid ranking sample ID')
        seen_ids.add(sample_id)
        sas.require(isinstance(history, list) and bool(history) and all(type(item) is int and item > 0 for item in history),
                    'Invalid target-blind ranking history')
        selected.append({'index': index, 'sample_id': sample_id, 'history': history})
    sas.require(bool(selected), 'No selected examples for this prior domain')
    return selected


def validate_ranking(record, source, item_pool, k):
    sas.require(record['sample_id'] == source['sample_id'] and record['selection_index'] == source['index'],
                'Ranking ID differs from frozen selection')
    ids, scores = record['top_item_indices'], record['scores']
    sas.require(len(ids) == len(scores) == k and len(set(ids)) == k and all(item in item_pool for item in ids)
                and not set(ids) & set(source['history']) and all(math.isfinite(score) for score in scores),
                'Ranking includes duplicate, seen, unknown or nonfinite candidates')
    sas.require(scores == sorted(scores, reverse=True), 'Candidate scores are not descending')


def recover_rank_journal(path, expected, pool, k, resume):
    path = Path(path)
    restored = {}
    if not path.exists():
        return restored
    sas.require(resume, 'Existing ranking journal requires --resume')
    with path.open('r+b') as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                stream.truncate(offset)
                break
            record = json.loads(line)
            index = record['selection_index']
            sas.require(index in expected and index not in restored, 'Duplicated/unassigned ranking journal index')
            validate_ranking(record, expected[index], pool, k)
            restored[index] = record
    return restored


def merge_rank_shards(out, domain, selected, pool, k, world, fingerprint):
    """Verify exactly the frozen number of rank journals and merge by selection index."""
    sas.require(type(world) is int and world > 0, 'Invalid ranking world size')
    selected_indices = {record['index'] for record in selected}
    sas.require(len(selected_indices) == len(selected), 'Repeated selected ranking index')
    merged = {}
    for peer in range(world):
        shard = Path(out) / f'ranked.{domain}.rank{peer}.jsonl'
        seal = read(shard.with_suffix('.COMPLETE.json'))
        local_expected = {record['index']: record for record in selected if record['index'] % world == peer}
        sas.require(seal['config_sha256'] == fingerprint and seal['sha256'] == sas.digest(shard),
                    'Rank ranking seal changed')
        local = list(json_rows(shard))
        sas.require(len(local) == seal['n_selected'] == len(local_expected), 'Rank ranking coverage differs')
        for record in local:
            index = record['selection_index']
            sas.require(index in local_expected and index not in merged, 'Ranking rank repeated/wrong index')
            validate_ranking(record, local_expected[index], pool, k)
            merged[index] = record
    sas.require(set(merged) == selected_indices, 'Incomplete combined ranking coverage')
    return merged


def rank_candidates(args):
    out = Path(args.out).resolve()
    data, checkpoint = Path(args.data).resolve(), Path(args.checkpoint).resolve()
    sas.require(out != data and data not in out.parents and out != checkpoint and checkpoint not in out.parents,
                'Ranking output overlaps immutable prior/checkpoint data')
    sas.require(args.k >= 10 and args.batch_size > 0, 'Candidate ranking requires at least ten options and a positive batch size')
    out.mkdir(parents=True, exist_ok=True)
    corpus = sas.read_prior_corpus(args.data)
    domain = corpus['identity']['domain']
    if args.domain:
        sas.require(args.domain == domain, 'Requested ranking domain differs from fitted prior')
    model, identity = sas.load_checkpoint(args.checkpoint)
    sas.require(identity['prior'] == corpus['identity'] and identity['train_item_ids'] == corpus['train_item_ids'],
                'Ranking checkpoint differs from frozen prior corpus')
    for path, expected in identity['source_sha256'].items():
        sas.require(sas.digest(path) == expected, 'Frozen SASRec model source changed')
    selected = ranking_inputs(args.selection, domain)
    cfg = {'schema': 'amazon_sasrec_target_blind_ranking_v1', 'domain': domain,
           'prior': corpus['identity'], 'checkpoint': {key: value for key, value in identity.items() if key != 'train_item_ids'},
           'selection': str(Path(args.selection).resolve()), 'selection_sha256': sas.digest(args.selection),
           'n_selected': len(selected), 'k': args.k, 'batch_size': args.batch_size,
           'world_size': resources.WORLD_SIZE, 'physical_devices': list(resources.PHYSICAL_DEVICES),
           'source_sha256': source_identity(),
           'retrieval_policy': 'full fitted catalog; full supplied history filtered; encoder newest 200; score descending/item-ID ascending ties; no future target argument'}
    fingerprint = hashlib.sha256(sas.canonical(cfg)).hexdigest()
    dist, rank, world, device = distributed_setup()
    lock = None
    try:
        lock = (out / f'.ranked.{domain}.rank{rank}.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = out / f'ranked.{domain}.run_config.json'
        if rank == 0:
            if config_path.exists():
                sas.require(args.resume and read(config_path) == cfg, 'Ranking resume requires exact frozen config')
            else:
                sas.require(not args.resume, 'No ranking configuration to resume')
                atomic_json(config_path, cfg)
        dist.barrier()
        sas.require(read(config_path) == cfg, 'Rank configuration differs')
        manifest_path = out / f'ranked.{domain}.manifest.json'
        if manifest_path.exists():
            manifest = read(manifest_path)
            sas.require(args.resume and manifest['config_sha256'] == fingerprint
                        and manifest['ranked_sha256'] == sas.digest(out / f'ranked.{domain}.jsonl'),
                        'Previously completed ranking changed')
            return
        model.to(device).eval()
        pool = set(corpus['train_item_ids'])
        expected = {record['index']: record for record in selected if record['index'] % world == rank}
        journal = out / f'ranked.{domain}.rank{rank}.jsonl'
        restored = recover_rank_journal(journal, expected, pool, args.k, args.resume)
        todo = [record for index, record in expected.items() if index not in restored]
        with journal.open('a') as stream:
            for start in range(0, len(todo), args.batch_size):
                halt = torch.tensor(int(STOP), device=device)
                # Ranks may have unequal batch counts, so avoid per-batch collectives.
                if halt.item():
                    raise KeyboardInterrupt('Stop after completed target-blind ranking batch; resume the same config')
                batch = todo[start:start + args.batch_size]
                tops = model.batch_topk([record['history'] for record in batch], args.k, item_pool=corpus['train_item_ids'])
                for source, top in zip(batch, tops):
                    record = {'selection_index': source['index'], 'sample_id': source['sample_id'],
                              'top_item_indices': top['item_ids'], 'scores': top['scores']}
                    validate_ranking(record, source, pool, args.k)
                    stream.write(json.dumps(record, allow_nan=False) + '\n')
                    restored[source['index']] = record
                stream.flush()
                os.fsync(stream.fileno())
                print(json.dumps({'time': now(), 'event': 'ranking_progress', 'domain': domain, 'rank': rank,
                                  'completed': len(restored), 'total': len(expected)}), flush=True)
        sas.require(set(restored) == set(expected), 'Incomplete ranking rank coverage')
        atomic_json(journal.with_suffix('.COMPLETE.json'), {'config_sha256': fingerprint,
                    'n_selected': len(restored), 'sha256': sas.digest(journal)})
        dist.barrier()
        if rank == 0:
            merged = merge_rank_shards(out, domain, selected, pool, args.k, world, fingerprint)
            target = out / f'ranked.{domain}.jsonl'
            temporary = target.with_name(target.name + f'.{os.getpid()}.tmp')
            with temporary.open('w') as stream:
                for source in selected:
                    record = merged[source['index']]
                    exported = {key: record[key] for key in ('sample_id', 'top_item_indices', 'scores')}
                    stream.write(json.dumps(exported, allow_nan=False) + '\n')
            temporary.replace(target)
            atomic_json(manifest_path, {'status': 'PASS', 'domain': domain, 'n_selected': len(selected),
                'selection_sha256': cfg['selection_sha256'], 'vocab_sha256': corpus['identity']['vocab_sha256'],
                'fit_max_timestamp': corpus['identity']['generator_fit_event_max_timestamp'],
                'cutoff': corpus['identity']['cutoff'], 'no_future_decider_target': True,
                'ranked_sha256': sas.digest(target), 'train_item_ids': corpus['train_item_ids'],
                'checkpoint_path': str(Path(args.checkpoint).resolve() / 'model.pt'),
                'checkpoint_sha256': identity['files_sha256']['model.pt'],
                'checkpoint_directory': str(Path(args.checkpoint).resolve()),
                'checkpoint_complete_sha256': identity['checkpoint_complete_sha256'],
                'checkpoint_files_sha256': identity['files_sha256'], 'prior_identity': corpus['identity'],
                'source_sha256': cfg['source_sha256'], 'config_sha256': fingerprint,
                'ranking_policy': cfg['retrieval_policy'], 'completed_at': now()})
        dist.barrier()
    finally:
        if lock is not None:
            lock.close()
        dist.destroy_process_group()


def main(argv=None):
    global STOP
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    p = subs.add_parser('train')
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--max-epochs', type=int, default=20)
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--validation-batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--seed', type=int, default=20261011)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--prepare-only', action='store_true')
    p = subs.add_parser('rank')
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--selection', required=True)
    p.add_argument('--domain')
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    def request_stop(*_):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        train(args) if args.command == 'train' else rank_candidates(args)
    except BaseException as error:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        label = 'STOPPED' if isinstance(error, KeyboardInterrupt) else 'FAILED'
        atomic_json(out / f'{label}.{args.command}.rank{os.environ.get("RANK", "0")}.json',
                    {'time': now(), 'error': repr(error), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
