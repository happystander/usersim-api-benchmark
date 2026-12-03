#!/usr/bin/env python3
"""Independent SASRec v2 training and target-free full-catalog ranking.

Production trials select only fixed validation NDCG@10, never test metrics.
All sources/config/data/optimizer/RNG are sealed; two-GPU launch belongs to the
parent campaign. --prepare-only is CPU-only and produces a reviewable config.
"""
from __future__ import annotations

import argparse
import fcntl
from dataclasses import asdict
from datetime import datetime, timedelta
import importlib.metadata
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from decider_usersim import amazon_sasrec_v2 as sas

SOURCES = ('scripts/train_amazon_sasrec_v2.py', 'src/decider_usersim/amazon_sasrec_v2.py')
DEVICES = (6, 7)
STOP = False
RUNTIME_FIELDS = {'resume', 'prepare_only', 'stop_after_epoch'}


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_text(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temporary.write_text(value)
    os.replace(temporary, path)


def source_identity():
    return {name: sas.digest(ROOT / name) for name in SOURCES}


def local_file(directory, name):
    require = sas.require
    require(isinstance(name, str) and bool(name) and not Path(name).is_absolute(),
            'V2 manifest file must be relative')
    path = (directory / name).resolve()
    require(path.is_relative_to(directory.resolve()), 'V2 manifest file escaped its dataset')
    return path


def load_data(directory, *, training=False, full_hashes=True):
    """Read train+validation only for training; test labels are never loaded."""
    directory = Path(directory).resolve()
    manifest = sas.read(directory / 'manifest.json')
    marker = sas.read(directory / 'COMPLETE')
    sas.require(manifest.get('schema') == 'amazon_sasrec_v2_data_v1'
                and manifest.get('status') == 'PASS' and marker.get('status') == 'PASS'
                and marker['manifest_sha256'] == sas.digest(directory / 'manifest.json'),
                'Unsealed/unknown v2 input dataset')
    sas.require(manifest.get('cutoff') == 1608823676788, 'Unexpected v2 strict training cutoff')
    for name, spec in manifest['files'].items():
        path = local_file(directory, name)
        sas.require(path.is_file() and path.stat().st_size == spec['bytes'], 'V2 dataset file size differs')
        if full_hashes:
            sas.require(sas.digest(path) == spec['sha256'] == marker['files_sha256'][name],
                        'V2 dataset file SHA differs: ' + name)
    if full_hashes:
        for name, expected in manifest.get('source_evidence_sha256', {}).items():
            sas.require(sas.digest(name) == expected, 'V2 source evidence changed: ' + name)
        for name, expected in manifest.get('source_builder_sha256', {}).items():
            sas.require(sas.digest(name) == expected, 'V2 frozen data builder changed: ' + name)
    vocab = sas.read(directory / 'vocab.json')
    items, mapping = vocab['items'], vocab['item_to_index']
    sas.require(items[0] is None and len(items) == manifest['item_count'] + 1
                and mapping == {item: index for index, item in enumerate(items) if index}
                and len(mapping) == manifest['item_count'], 'V2 raw item vocabulary differs')
    pool = manifest['train_item_ids']
    sas.require(pool == sorted(set(pool)) and all(type(i) is int and 0 < i < len(items) for i in pool),
                'Invalid v2 fitted catalog')
    counts = sas.read(directory / 'popularity.json')['item_counts']
    sas.require(len(counts) == len(items) and counts[0] == 0
                and all(type(n) is int and n >= 0 for n in counts)
                and {i for i, n in enumerate(counts) if n} == set(pool)
                and sum(counts) == manifest['counts']['train_events'], 'V2 popularity is not the fitted event catalog')
    result = {'directory': directory, 'manifest': manifest, 'vocab': vocab,
              'pool': pool, 'counts': counts, 'identity': {
                  'path': str(directory), 'manifest_sha256': sas.digest(directory / 'manifest.json'),
                  'complete_sha256': sas.digest(directory / 'COMPLETE'),
                  'vocab_sha256': manifest['files']['vocab.json']['sha256'],
                  'popularity_sha256': manifest['files']['popularity.json']['sha256'],
                  'files_sha256': {name: spec['sha256'] for name, spec in manifest['files'].items()}}}
    if not training:
        return result
    users, records, n_events = set(), [], 0
    for row in sas.json_rows(directory / 'train_sequences.jsonl'):
        user = str(row['user_id'])
        ids, times, source_ids = row['items'], row['timestamps'], row['source_ids']
        sas.require(user not in users and len(ids) == len(times) == len(source_ids) and len(ids) >= 2
                    and all(type(i) is int and 0 < i < len(items) for i in ids)
                    and all(type(t) is int and t < manifest['cutoff'] for t in times)
                    and times == sorted(times) and len(set(times)) >= 2
                    and len(source_ids) == len(set(source_ids)), 'Malformed/duplicate/future v2 fit prefix')
        users.add(user); n_events += len(ids)
        # Source IDs remain sealed on disk, not duplicated in every rank's RAM.
        records.append({'user_id': user, 'items': np.asarray(ids, dtype=np.int64),
                        'timestamps': np.asarray(times, dtype=np.int64)})
    sas.require(len(records) == manifest['counts']['train_users']
                and n_events == manifest['counts']['train_events'], 'V2 fit counts differ')
    validation, ids = [], set()
    pool_set = set(pool)
    for row in sas.json_rows(directory / 'validation.jsonl'):
        sas.require(row['sample_id'] not in ids and row['domain'] == manifest['domain']
                    and row['target_timestamp'] >= manifest['cutoff']
                    and all(type(i) is int and i in pool_set for i in row['history'])
                    and row['target'] == mapping.get(row['raw_target_item_id']),
                    'Invalid fixed v2 validation target/history')
        ids.add(row['sample_id']); validation.append(row)
    sas.require(len(validation) == manifest['counts']['validation'], 'V2 fixed validation coverage differs')
    result.update(train=records, validation=validation)
    return result


def smoke_subset(dataset, size):
    """Include long windows and timestamp ties; never select from model predictions."""
    if not size or len(dataset) <= size:
        return dataset
    # Keep a longest context, a shortest one, a tied-history example and stable fill.
    long = max(range(len(dataset)), key=lambda i: dataset.specs[i][2] - dataset.specs[i][1])
    short = min(range(len(dataset)), key=lambda i: dataset.specs[i][2] - dataset.specs[i][1])
    chosen = [long, short]
    for i, (u, start, end, _) in enumerate(dataset.specs):
        t = dataset.records[u]['timestamps']
        if bool(np.any(t[start:end] == t[start + 1:end + 1])):
            chosen.append(i); break
    chosen = list(dict.fromkeys(chosen))
    for i in range(len(dataset)):
        if i not in chosen:
            chosen.append(i)
            if len(chosen) >= size:
                break
    dataset.specs = [dataset.specs[i] for i in chosen[:size]]
    dataset.valid_queries = int(sum(sum(dataset.records[u]['timestamps'][q] < dataset.records[u]['timestamps'][q + 1]
        for q in range(loss_start, end)) for u, start, end, loss_start in dataset.specs))
    dataset.selected_source_indices = chosen[:size]
    return dataset


def validation_subset(rows, size):
    if not size or len(rows) <= size:
        return rows
    selected = []
    for predicate in (lambda row: not row['history'], lambda row: row['target'] is None,
                      lambda row: len(row['history']) >= 200):
        found = next((i for i, row in enumerate(rows) if predicate(row)), None)
        if found is not None and found not in selected:
            selected.append(found)
    selected += [i for i in range(len(rows)) if i not in selected]
    return [rows[i] for i in selected[:size]]


def prepare_train(args):
    corpus = load_data(args.data, training=True)
    dataset = sas.TrainingWindows(corpus['train'], corpus['pool'], args.max_length,
                                 args.n_negatives, args.seed, int(os.environ.get('RANK', 0)),
                                 mp.get_context('spawn').Value('q', 0) if args.workers else None)
    if args.smoke:
        dataset = smoke_subset(dataset, args.train_limit)
        corpus['validation'] = validation_subset(corpus['validation'], args.validation_limit)
    model_config = asdict(sas.SASRecV2Config(corpus['manifest']['item_count'], args.hidden_dim,
            args.num_layers, args.num_heads, args.max_length, args.dropout))
    config = {key: value for key, value in vars(args).items() if key not in RUNTIME_FIELDS}
    config.update(data=str(Path(args.data).resolve()), out=str(Path(args.out).resolve()),
            schema='amazon_sasrec_v2_training_v1', model=model_config, data_identity=corpus['identity'],
            domain=corpus['manifest']['domain'], physical_devices=list(DEVICES),
            source_sha256=source_identity(), world_size=args.world_size,
            packages={name: importlib.metadata.version(name) for name in ('torch', 'numpy')},
            training_windows=len(dataset), valid_queries_per_epoch=dataset.valid_queries,
            n_no_negative_users=dataset.no_negative_users,
            updates_per_epoch=math.ceil(len(dataset) / args.global_batch),
            validation_count=len(corpus['validation']),
            objective_definition='mean valid-query positive BCE plus mean sampled-negative BCE' if args.objective == 'bce'
                else 'mean valid-query logsumexp([positive, sampled negatives])-positive; no full-catalog softmax correction',
            negative_sampling='uniform fit catalog, with replacement; exclude entire user fit prefix; seeded rank/epoch/window, worker-independent',
            positions='fixed right end at max_length; crop only batch-global left PAD and retain absolute offset',
            training_query_coverage='all strict adjacent fit-prefix queries exactly once per epoch; first 200 then 100-new-query context windows',
            validation_selection='fixed validation all-cohort NDCG@10, cold=0 and empty-history fit-popularity fallback; test is not read',
            patience_unit='validation checks, not epochs; 10 checks with interval5 = 50 epochs',
            dtype='float32', optimizer={'name': 'Adam', 'lr': args.lr, 'betas': [.9, .98],
                    'weight_decay': 0., 'gradient_clip_norm': 5., 'scheduler': None},
            checkpoint_retention='production best+latest only; smoke all sealed checkpoints',
            worker_start_method='spawn; no forking initialized CUDA/NCCL', persistent_workers=bool(args.workers),
            worker_epoch='shared multiprocessing.Value; seed depends on rank/epoch/window, not worker execution order',
            smoke_source_indices=getattr(dataset, 'selected_source_indices', None))
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    path = out / 'run_config.json'
    if path.exists():
        sas.require(sas.read(path) == config, 'V2 existing output configuration differs')
        has_checkpoint = (out / 'latest_checkpoint.txt').exists() or (out / 'FINISHED.json').exists()
        if (out / 'checkpoints').exists():
            has_checkpoint |= any((p / 'COMPLETE').is_file() for p in (out / 'checkpoints').iterdir())
        sas.require(args.prepare_only or args.resume or not has_checkpoint,
                    'Existing trained v2 output requires --resume')
    else:
        sas.require(not args.resume, 'No v2 run configuration to resume')
        atomic_json(path, config)
    proof = {'status': 'PASS', 'time': now(), 'domain': config['domain'], 'config_sha256': sas.digest(path),
             'data_identity': corpus['identity'], 'source_sha256': config['source_sha256'],
             'train_users': len(corpus['train']), 'training_windows': len(dataset),
             'valid_queries_per_epoch': dataset.valid_queries, 'updates_per_epoch': config['updates_per_epoch'],
             'validation_count': len(corpus['validation']), 'test_labels_loaded': False}
    atomic_json(out / 'preflight.json', proof)
    return corpus, dataset, config, proof


def distributed_setup(args):
    sas.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '6,7', 'V2 GPU execution must use physical GPUs 6,7')
    rank, world, local = (int(os.environ.get(name, default)) for name, default in
                          (('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')))
    sas.require(world == args.world_size and world == 2 and torch.cuda.is_available(),
                'V2 training/ranking needs exactly two torchrun CUDA ranks')
    torch.cuda.set_device(local)
    dist.init_process_group('nccl', timeout=timedelta(hours=2))
    return rank, world, torch.device('cuda', local)


def prune_checkpoints(out, keep):
    """Delete only owned sealed v2 checkpoints that neither best nor latest uses."""
    out = Path(out).resolve(); directory = out / 'checkpoints'
    sas.require(directory.is_dir() and not directory.is_symlink()
                and directory.resolve().is_relative_to(out), 'V2 pruning requires an owned real checkpoint directory')
    retained = {Path(path).resolve() for path in keep}
    sas.require(retained and all(path.is_dir() and path.parent == directory.resolve() for path in retained),
                'V2 pruning keep list must contain owned existing checkpoints')
    removed = []
    for path in sorted(directory.iterdir()):
        if not path.is_dir() or path.is_symlink() or not path.name.startswith('step_') or path.resolve() in retained:
            continue
        sas.require(path.resolve().parent == directory.resolve(), 'V2 pruning path escaped owned checkpoints')
        identity = sas.checkpoint_identity(path)
        sas.require(identity['config']['schema'] == 'amazon_sasrec_v2_training_v1'
                    and Path(identity['config']['out']).resolve() == out, 'Refuse pruning another v2 run')
        receipt = {'path': str(path), 'complete_sha256': identity['complete_sha256'],
                   'files_sha256': identity['files_sha256'], 'progress': identity['progress'], 'removed_at': now()}
        with (out / 'checkpoint_cleanup_receipts.jsonl').open('a') as stream:
            stream.write(json.dumps(receipt, sort_keys=True) + '\n'); stream.flush(); os.fsync(stream.fileno())
        shutil.rmtree(path)
        removed.append(receipt)
    return removed


def save_distributed(out, model, optimizer, config, progress, rank, world, device):
    rng_states = [None] * world
    dist.all_gather_object(rng_states, sas.capture_rng(device))
    path = out / 'checkpoints' / f"step_{progress['update']:09d}_e{progress['epoch']:03d}_b{progress['next_batch']:06d}"
    if rank == 0:
        sas.write_checkpoint(path, model, optimizer, config, progress, rng_states)
        atomic_text(out / 'latest_checkpoint.txt', str(path) + '\n')
    dist.barrier()
    return path


def resolve_resume(out, requested, config):
    """Recover only an owned sealed checkpoint; auto may restart an untrained run."""
    out = Path(out).resolve()
    if requested not in ('latest', 'auto'):
        path = Path(requested).resolve()
        sas.require(path.parent == (out / 'checkpoints').resolve(), 'V2 resume checkpoint belongs to another run')
        sas.checkpoint_identity(path, config)
        return path
    candidates = []
    directory = out / 'checkpoints'
    if directory.exists():
        sas.require(not directory.is_symlink(), 'V2 resume checkpoint directory must be owned')
        for path in directory.iterdir():
            if path.is_dir() and not path.is_symlink() and (path / 'COMPLETE').is_file():
                identity = sas.checkpoint_identity(path, config)
                candidates.append((identity['progress']['update'], identity['progress']['epoch'],
                                   identity['progress']['next_batch'], path.resolve()))
    if candidates:
        return max(candidates, key=lambda value: value[:3])[-1]
    sas.require(requested == 'auto' and not (out / 'FINISHED.json').exists(),
                'No complete v2 checkpoint to resume')
    return None


@torch.inference_mode()
def validation_metrics(model, records, corpus, rank, world, device, batch_size, policy='sasrec'):
    model.eval()
    local = records[rank::world]
    total = np.zeros(10, dtype=np.float64)
    for start in range(0, len(local), batch_size):
        batch = local[start:start + batch_size]
        histories = [row['history'] for row in batch]
        if policy == 'popularity':
            tops = sas.popularity_topk(histories, corpus['pool'], corpus['counts'], 10)
        else:
            tops = model.batch_topk(histories, 10, item_pool=corpus['pool'], item_counts=corpus['counts'])
        total += sas.ranking_totals(batch, tops, corpus['pool'])
    value = torch.tensor(total, dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(value)
    return sas.metrics_from_totals(value.cpu().tolist())


def early_stop_due(progress, args):
    return progress['epoch'] >= args.min_epochs and progress['bad_validation_checks'] >= args.patience


def validate_progress(progress, config):
    for name in ('epoch', 'next_batch', 'update', 'windows_seen', 'valid_queries_seen', 'bad_validation_checks'):
        sas.require(type(progress.get(name)) is int and progress[name] >= 0, 'Invalid v2 resume progress counter')
    epochs, batch = progress['epoch'], progress['next_batch']
    per_epoch = config['updates_per_epoch']
    sas.require(epochs <= config['max_epochs'] and batch < per_epoch
                and (epochs < config['max_epochs'] or batch == 0)
                and progress['update'] == epochs * per_epoch + batch,
                'V2 resume epoch/update/batch alignment differs')
    expected_visits = epochs * config['training_windows'] + min(batch * config['global_batch'], config['training_windows'])
    sas.require(progress['windows_seen'] == expected_visits
                and progress['valid_queries_seen'] <= (epochs + bool(batch)) * config['valid_queries_per_epoch'],
                'V2 resume window/query accounting differs')
    if batch == 0:
        sas.require(progress['valid_queries_seen'] == epochs * config['valid_queries_per_epoch'],
                    'V2 epoch checkpoint missed or duplicated supervised queries')


def train(args):
    global STOP
    corpus, dataset, config, preflight = prepare_train(args)
    out = Path(args.out).resolve()
    if args.prepare_only:
        print(json.dumps({**preflight, 'status': 'PREFLIGHT_PASS', 'out': str(out)})); return
    rank, world, device = distributed_setup(args)
    lock = None
    try:
        if rank == 0:
            lock = (out / '.train.lock').open('a')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dist.barrier()
        rank_seed = args.seed + rank * 100003
        random.seed(rank_seed); np.random.seed(rank_seed); torch.manual_seed(rank_seed)
        model = sas.SASRecV2(sas.SASRecV2Config(**config['model'])).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(.9, .98))
        wrapped = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index])
        progress = {'epoch': 0, 'next_batch': 0, 'update': 0, 'windows_seen': 0, 'valid_queries_seen': 0,
                    'bad_validation_checks': 0, 'best_ndcg_at_10': -1., 'best_epoch': None,
                    'best_validation': None, 'last_validation': None}
        if args.resume:
            checkpoint = resolve_resume(out, args.resume, config)
            if checkpoint is not None:
                progress = sas.load_training_checkpoint(checkpoint, model, optimizer, config, rank, world, device)
                validate_progress(progress, config)
                atomic_json(out / f'resume_audit.rank{rank}.json', {'status': 'PASS', 'checkpoint': str(checkpoint),
                        'complete_sha256': sas.digest(checkpoint / 'COMPLETE'), 'progress': progress,
                        'optimizer_and_rank_rng_loaded': True})
            else:
                atomic_json(out / f'resume_audit.rank{rank}.json', {'status': 'PASS', 'checkpoint': None,
                    'progress': progress, 'optimizer_and_rank_rng_loaded': False,
                    'restart_reason': 'same frozen configuration; no complete checkpoint or training updates published; deterministic fresh initialization'})
        if (out / 'FINISHED.json').exists():
            finished = sas.read(out / 'FINISHED.json')
            sas.require(finished['progress'] == progress and finished['config_sha256'] == sas.digest(out / 'run_config.json'),
                        'V2 finished run differs from its exact resume')
            sas.checkpoint_identity(finished['best_checkpoint'], config)
            return
        sampler = sas.DistributedWindowSampler(len(dataset), rank, world, args.global_batch, args.seed)
        loader = DataLoader(dataset, batch_size=args.global_batch // world, sampler=sampler,
                num_workers=args.workers, pin_memory=True, collate_fn=sas.trim_collate,
                generator=torch.Generator().manual_seed(args.seed),
                persistent_workers=bool(args.workers), **({'prefetch_factor': 2,
                    'multiprocessing_context': 'spawn'} if args.workers else {}))
        events = out / f'events.rank{rank}.jsonl'
        def log(event, **values):
            row = {'time': now(), 'rank': rank, 'event': event, **values}
            with events.open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
            print(json.dumps(row), flush=True)
        if not (out / 'popularity_validation.json').exists():
            baseline = validation_metrics(model, corpus['validation'], corpus, rank, world, device,
                                          args.validation_batch_size, policy='popularity')
            if rank == 0:
                atomic_json(out / 'popularity_validation.json', {'status': 'PASS', 'metrics': baseline,
                        'data_identity': corpus['identity'], 'source_sha256': config['source_sha256']})
        dist.barrier()
        while progress['epoch'] < args.max_epochs and not early_stop_due(progress, args):
            epoch = progress['epoch']
            if args.stop_after_epoch and epoch >= args.stop_after_epoch:
                break
            sampler.set_epoch(epoch); dataset.set_epoch(epoch)
            model.train()
            for batch_index, batch in enumerate(loader):
                if batch_index < progress['next_batch']:
                    continue
                halt = torch.tensor(int(STOP), device=device)
                dist.all_reduce(halt, op=dist.ReduceOp.MAX)
                if halt.item():
                    checkpoint = save_distributed(out, model, optimizer, config, progress, rank, world, device)
                    if rank == 0:
                        atomic_json(out / 'STOPPED.json', {'status': 'STOPPED', 'checkpoint': str(checkpoint), 'progress': progress})
                    return
                sequence, positives, negatives = (value.to(device, non_blocking=True) for value in batch)
                count = (sequence.ne(0) & positives.ne(0)).sum()
                global_count = count.detach().clone(); dist.all_reduce(global_count)
                if int(global_count) == 0:
                    progress['next_batch'] = batch_index + 1; continue
                optimizer.zero_grad(set_to_none=True)
                positive, negative = wrapped(sequence, positives, negatives)
                loss_sum, checked_count = sas.query_loss(positive, negative, sequence, positives, negatives, args.objective)
                sas.require(int(checked_count) == int(count) and bool(torch.isfinite(loss_sum)), 'Nonfinite v2 loss or invalid query count')
                (loss_sum * (world / global_count)).backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                sas.require(bool(torch.isfinite(gradient_norm)), 'Nonfinite v2 gradients')
                optimizer.step(); model.enforce_padding_zero_()
                stats = torch.tensor([float(loss_sum.detach()), int(sequence.ne(0).any(1).sum())], device=device)
                dist.all_reduce(stats)
                progress.update(update=progress['update'] + 1, next_batch=batch_index + 1,
                        windows_seen=progress['windows_seen'] + int(stats[1]),
                        valid_queries_seen=progress['valid_queries_seen'] + int(global_count))
                if progress['update'] % args.log_every == 0 or batch_index + 1 == len(loader):
                    log('train_progress', epoch=epoch + 1, update=progress['update'],
                        next_batch=progress['next_batch'], loss=float(stats[0] / global_count),
                        global_valid_queries=int(global_count), max_batch_tokens=int(sequence.shape[1]),
                        gradient_norm=float(gradient_norm))
                if args.max_updates and progress['update'] >= args.max_updates and batch_index + 1 < len(loader):
                    checkpoint = save_distributed(out, model, optimizer, config, progress, rank, world, device)
                    if rank == 0:
                        atomic_json(out / 'STOPPED.json', {'status': 'SMOKE_UPDATE_LIMIT', 'checkpoint': str(checkpoint), 'progress': progress})
                    return
                if args.save_every_updates and progress['update'] % args.save_every_updates == 0 and batch_index + 1 < len(loader):
                    save_distributed(out, model, optimizer, config, progress, rank, world, device)
            progress.update(epoch=epoch + 1, next_batch=0)
            validate_progress(progress, config)
            due = progress['epoch'] % args.eval_every_epochs == 0 or progress['epoch'] == args.max_epochs
            improved = False
            if due:
                metrics = validation_metrics(model, corpus['validation'], corpus, rank, world, device,
                                             args.validation_batch_size)
                improved = metrics['ndcg_at_10'] > progress['best_ndcg_at_10'] + 1e-12
                if improved:
                    progress.update(best_ndcg_at_10=metrics['ndcg_at_10'], best_epoch=progress['epoch'],
                                    best_validation=metrics, bad_validation_checks=0)
                else:
                    progress['bad_validation_checks'] += 1
                progress['last_validation'] = metrics
                if rank == 0:
                    atomic_json(out / f"validation.epoch{progress['epoch']:03d}.json", {'status': 'PASS',
                        'epoch': progress['epoch'], 'improved': improved, 'metrics': metrics,
                        'selection_metric': 'all_cohort_ndcg_at_10', 'data_identity': corpus['identity']})
                log('validation_complete', epoch=progress['epoch'], improved=improved, **metrics)
            if due or args.stop_after_epoch == progress['epoch']:
                checkpoint = save_distributed(out, model, optimizer, config, progress, rank, world, device)
                if rank == 0 and improved:
                    atomic_text(out / 'best_checkpoint.txt', str(checkpoint) + '\n')
                if rank == 0 and not args.smoke:
                    keep = [checkpoint]
                    if (out / 'best_checkpoint.txt').exists():
                        keep.append(Path((out / 'best_checkpoint.txt').read_text().strip()))
                    prune_checkpoints(out, keep)
                dist.barrier()
            if args.stop_after_epoch and progress['epoch'] >= args.stop_after_epoch:
                break
            if args.max_updates and progress['update'] >= args.max_updates:
                break
        if progress['epoch'] >= args.max_epochs or early_stop_due(progress, args):
            if rank == 0:
                best = Path((out / 'best_checkpoint.txt').read_text().strip())
                latest = Path((out / 'latest_checkpoint.txt').read_text().strip())
                best_identity, latest_identity = sas.checkpoint_identity(best, config), sas.checkpoint_identity(latest, config)
                atomic_json(out / 'FINISHED.json', {'status': 'PASS', 'schema': 'amazon_sasrec_v2_finished_v1',
                    'finished_at': now(), 'best_checkpoint': str(best), 'best_checkpoint_complete_sha256': best_identity['complete_sha256'],
                    'latest_checkpoint': str(latest), 'latest_checkpoint_complete_sha256': latest_identity['complete_sha256'],
                    'best_validation': progress['best_validation'], 'selection_metric': 'all_cohort_ndcg_at_10',
                    'progress': progress, 'early_stopped': early_stop_due(progress, args),
                    'config_sha256': sas.digest(out / 'run_config.json'), 'data_identity': corpus['identity'],
                    'source_sha256': config['source_sha256'], 'test_used_for_selection': False})
        dist.barrier()
    finally:
        if lock is not None:
            lock.close()
        dist.destroy_process_group()


def rank(args):
    corpus = load_data(args.data, training=False)
    queries_path = Path(args.queries).resolve(); out = Path(args.out).resolve()
    sas.require(queries_path in {corpus['directory'] / 'queries_validation.jsonl',
                                corpus['directory'] / 'queries_test.jsonl'},
                'V2 ranking requires an audited GT-free validation/test query file')
    queries = list(sas.json_rows(queries_path)); ids = set()
    for row in queries:
        sas.require(set(row) <= {'sample_id', 'domain', 'user_id', 'history', 'history_item_ids'}
                    and row['sample_id'] not in ids and row['domain'] == corpus['manifest']['domain']
                    and isinstance(row['history_item_ids'], list), 'Ranking query must be unique and contain no GT fields')
        mapped = [corpus['vocab']['item_to_index'][item] for item in row['history_item_ids'] if item in corpus['vocab']['item_to_index']]
        sas.require('history' not in row or row['history'] == mapped, 'Raw/known history mapping differs')
        row['history'] = mapped; ids.add(row['sample_id'])
    checkpoint = sas.checkpoint_identity(args.checkpoint) if args.policy == 'sasrec' else None
    if checkpoint:
        sas.require(checkpoint['config']['data_identity'] == corpus['identity']
                    and checkpoint['config']['source_sha256'] == source_identity(), 'Ranking model belongs to another dataset/source')
    config = {'schema': 'amazon_sasrec_v2_rank_configuration_v1', 'domain': corpus['manifest']['domain'],
        'data_identity': corpus['identity'], 'queries_path': str(queries_path), 'queries_sha256': sas.digest(queries_path),
        'checkpoint': checkpoint, 'k': args.k, 'policy': args.policy, 'cpu': args.cpu,
        'source_sha256': source_identity(), 'world_size': 1 if args.cpu else 2,
        'batch_size': args.batch_size, 'physical_devices': [] if args.cpu else list(DEVICES)}
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'run_config.json').exists():
        sas.require(sas.read(out / 'run_config.json') == config, 'V2 ranking resume configuration differs')
    else:
        sas.require(not args.resume, 'No v2 ranking configuration to resume')
        atomic_json(out / 'run_config.json', config)
    if (out / 'COMPLETE').exists():
        seal = sas.read(out / 'COMPLETE')
        sas.require(seal.get('status') == 'PASS'
                    and seal['ranking_manifest_sha256'] == sas.digest(out / 'ranking_manifest.json'),
                    'Changed completed v2 ranking seal')
        for name, expected in seal['files_sha256'].items():
            sas.require(sas.digest(out / name) == expected, 'Changed completed v2 ranking')
        return
    if args.prepare_only:
        print(json.dumps({'status': 'PREFLIGHT_PASS', 'n_queries': len(queries), 'out': str(out)})); return
    if args.cpu:
        sas.require(args.policy == 'popularity', 'CPU mode is for the deterministic popularity baseline')
        rank_id, world, device = 0, 1, torch.device('cpu')
    else:
        rank_id, world, device = distributed_setup(args)
    try:
        model = None
        if checkpoint:
            model = sas.SASRecV2(sas.SASRecV2Config(**checkpoint['config']['model'])).to(device)
            model.load_state_dict(torch.load(Path(args.checkpoint) / 'model.pt', map_location='cpu', weights_only=True), strict=True)
            model.eval()
        local = queries[rank_id::world]; records = []
        for start in range(0, len(local), args.batch_size):
            batch = local[start:start + args.batch_size]
            histories = [row['history'] for row in batch]
            tops = sas.popularity_topk(histories, corpus['pool'], corpus['counts'], args.k) if model is None else model.batch_topk(
                    histories, args.k, item_pool=corpus['pool'], item_counts=corpus['counts'])
            for row, top in zip(batch, tops):
                records.append({'sample_id': row['sample_id'], 'domain': row['domain'],
                    'candidate_item_ids': [corpus['vocab']['items'][i] for i in top['item_ids']],
                    'candidate_scores': top['scores'], 'checkpoint_sha256': checkpoint['files_sha256']['model.pt'] if checkpoint else None,
                    'known_history_count': len(row['history']), 'ranking_source': top['ranking_source'],
                    'fitted_catalog_candidate_count': top['available_candidates']})
        shard = out / f'predictions.rank{rank_id}.jsonl'
        with shard.open('w') as stream:
            for row in records:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
        atomic_json(out / f'predictions.rank{rank_id}.COMPLETE.json', {'status': 'PASS',
            'config_sha256': sas.digest(out / 'run_config.json'), 'n_questions': len(records), 'sha256': sas.digest(shard)})
        if world > 1:
            dist.barrier()
        if rank_id == 0:
            combined = {}
            for r in range(world):
                seal = sas.read(out / f'predictions.rank{r}.COMPLETE.json')
                path = out / f'predictions.rank{r}.jsonl'
                sas.require(seal['config_sha256'] == sas.digest(out / 'run_config.json') and seal['sha256'] == sas.digest(path), 'V2 ranking peer shard changed')
                rows = list(sas.json_rows(path))
                sas.require(seal['n_questions'] == len(rows) and [row['sample_id'] for row in rows] == [row['sample_id'] for row in queries[r::world]], 'V2 rank query assignment differs')
                for row in rows:
                    sas.require(row['sample_id'] not in combined, 'Duplicate v2 ranked query')
                    combined[row['sample_id']] = row
            path = out / 'predictions.jsonl'
            with path.open('w') as stream:
                for query in queries:
                    stream.write(json.dumps(combined[query['sample_id']], allow_nan=False) + '\n')
            manifest = {'schema': 'amazon_sasrec_v2_rank_v1', 'status': 'PASS', 'domain': corpus['manifest']['domain'],
                'n_questions': len(queries), 'k': args.k, 'data_manifest_sha256': corpus['identity']['manifest_sha256'],
                'queries_sha256': config['queries_sha256'], 'vocab_sha256': corpus['identity']['vocab_sha256'],
                'checkpoint': checkpoint, 'popularity_sha256': corpus['identity']['popularity_sha256'],
                'policy': args.policy, 'source_sha256': config['source_sha256'], 'predictions_sha256': sas.digest(path),
                'retrieval_policy': 'full fit catalog; complete known seen items filtered; latest200 encoder; fixed right-end positions; empty-history fit-popularity fallback; no GT input'}
            atomic_json(out / 'ranking_manifest.json', manifest)
            atomic_json(out / 'COMPLETE', {'status': 'PASS', 'ranking_manifest_sha256': sas.digest(out / 'ranking_manifest.json'),
                'files_sha256': {name: sas.digest(out / name) for name in ('ranking_manifest.json', 'predictions.jsonl')}})
        if world > 1:
            dist.barrier()
    finally:
        if world > 1:
            dist.destroy_process_group()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    p = sub.add_parser('train')
    for name in ('data', 'out'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--hidden-dim', type=int, default=128); p.add_argument('--num-layers', type=int, default=2)
    p.add_argument('--num-heads', type=int, default=2); p.add_argument('--max-length', type=int, default=200)
    p.add_argument('--dropout', type=float, default=.2); p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--objective', choices=('bce', 'sampled_softmax'), default='bce')
    p.add_argument('--n-negatives', type=int, default=1); p.add_argument('--global-batch', type=int, default=256)
    p.add_argument('--min-epochs', type=int, default=20); p.add_argument('--max-epochs', type=int, default=200)
    p.add_argument('--eval-every-epochs', type=int, default=5); p.add_argument('--patience', type=int, default=10)
    p.add_argument('--workers', type=int, default=4); p.add_argument('--validation-batch-size', type=int, default=64)
    p.add_argument('--log-every', type=int, default=50); p.add_argument('--save-every-updates', type=int, default=0)
    p.add_argument('--seed', type=int, default=20261013); p.add_argument('--world-size', type=int, default=2)
    p.add_argument('--prepare-only', action='store_true'); p.add_argument('--resume')
    p.add_argument('--stop-after-epoch', type=int, default=0)
    p.add_argument('--smoke', action='store_true'); p.add_argument('--train-limit', type=int, default=0)
    p.add_argument('--validation-limit', type=int, default=0); p.add_argument('--max-updates', type=int, default=0)
    p = sub.add_parser('rank')
    for name in ('data', 'queries', 'out'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--checkpoint'); p.add_argument('--policy', choices=('sasrec', 'popularity'), default='sasrec')
    p.add_argument('--k', type=int, default=10); p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--cpu', action='store_true'); p.add_argument('--world-size', type=int, default=2)
    p.add_argument('--prepare-only', action='store_true'); p.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.mode == 'train':
        sas.require(args.global_batch > 0 and args.global_batch % args.world_size == 0 and args.world_size == 2,
                    'V2 needs a positive two-rank global batch')
        sas.require(0 < args.min_epochs <= args.max_epochs and args.eval_every_epochs > 0 and args.patience > 0
                    and args.workers >= 0 and args.validation_batch_size > 0 and args.n_negatives > 0
                    and math.isfinite(args.lr) and args.lr > 0 and args.log_every > 0,
                    'Invalid v2 training recipe')
        sas.require(args.max_length >= 2 and 0 <= args.dropout < 1 and args.stop_after_epoch >= 0
                    and args.save_every_updates >= 0, 'Invalid v2 context/interval recipe')
        if not args.smoke:
            sas.require(not args.train_limit and not args.validation_limit and not args.max_updates,
                        'Production v2 must not use a subset or update limit')
        else:
            sas.require(args.train_limit > 0 and args.validation_limit > 0,
                        'V2 smoke requires explicit independent train/validation limits')
    else:
        sas.require(args.k > 0 and args.batch_size > 0 and (args.policy != 'sasrec' or args.checkpoint),
                    'Invalid v2 ranking limits/checkpoint')
        sas.require(not args.cpu or args.policy == 'popularity', 'CPU baseline must be popularity')
    return args


def main(argv=None):
    global STOP
    def stop(signum, frame):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    args = parse_args(argv)
    train(args) if args.mode == 'train' else rank(args)


if __name__ == '__main__':
    main()
