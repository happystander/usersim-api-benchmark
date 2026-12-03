#!/usr/bin/env python3
"""Train an independent per-domain TIGER on the exact SIDReasoner released rows."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime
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
from decider_usersim import sidreasoner_tiger as t

SOURCES = ('src/decider_usersim/sidreasoner_tiger.py', 'scripts/train_tiger_sidreasoner.py',
           'scripts/rank_tiger_sidreasoner.py', 'scripts/prepare_tiger_sidreasoner.py')
STOP = False


def sources(): return {name: t.digest(ROOT / name) for name in SOURCES}
def guard(config): t.require(sources() == config['source_sha256'], 'Frozen TIGER runtime source changed')


def prepare(args):
    names = ('train.jsonl', 'validation.jsonl', 'queries_validation.jsonl')
    manifest, cat, identity = t.load_data(args.data, names)
    rows = {name: list(t.json_rows(Path(args.data) / name)) for name in names}
    for name, records in rows.items():
        for row in records: t.validate_row(row, cat, labeled=not name.startswith('queries'))
    for split in ('train', 'validation'):
        t.require(len(rows[split + '.jsonl']) == manifest['counts'][split], 'Released row count changed')
    labels, queries = rows['validation.jsonl'], rows['queries_validation.jsonl']
    t.require([{key: value for key, value in row.items() if not key.startswith('target_')} for row in labels] == queries,
              'Validation ranking queries differ from the independently stored labels')
    train = rows['train.jsonl']
    if args.smoke:
        if args.train_limit: train = train[:args.train_limit]
        if args.validation_limit: labels, queries = labels[:args.validation_limit], queries[:args.validation_limit]
    config = {key: value for key, value in vars(args).items() if key not in
              {'resume', 'prepare_only', 'stop_after_epoch', 'stop_after_update'}}
    model = t.ModelConfig(cat['vocab_size'], args.hidden_dim, args.head_dim, args.num_heads,
        args.num_encoder_layers, args.num_decoder_layers, args.feedforward_dim, args.dropout)
    config.update(schema='sidreasoner_tiger_training_v1', data=str(Path(args.data).resolve()), out=str(Path(args.out).resolve()),
        data_identity=identity, domain=manifest['domain'], model=asdict(model), source_sha256=sources(),
        packages={name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'numpy')},
        n_questions=len(train), validation_count=len(labels), max_history=10, sid_unit='unchanged author SID strings including collisions',
        objective='Mean full-vocabulary teacher-forced cross entropy over SID tokens and EOS; variable SID length supported',
        protocol='Independent TIGER baseline implementation; original Rajput architecture; SIDReasoner author data/evaluation protocol; not the unpublished authors TIGER implementation',
        optimizer={'name': 'AdamW', 'betas': [.9, .98], 'weight_decay': .01, 'clip_norm': 1.,
            'lr_schedule': 'lr * min(update/1000, sqrt(1000/update))'},
        selection_metric='validation_sid_ndcg_at_10', test_used_for_selection=False,
        decode={'beam_size': args.beam_size, 'length_penalty': 0., 'full_catalog': True,
                'seen_filter': False, 'gt_injection': False, 'sid_collisions': 'retained'})
    out = Path(args.out).resolve()
    t.require(out != Path(args.data).resolve() and not out.is_relative_to(Path(args.data).resolve()), 'Training output overlaps immutable data')
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'run_config.json'
    if path.exists(): t.require(t.read(path) == config, 'Frozen per-domain TIGER configuration differs')
    else: t.atomic(path, config)
    return train, labels, queries, cat, config


def validation(model, labels, queries, cat, args, device):
    model.eval(); predictions = []
    for start in range(0, len(queries), args.eval_batch_size):
        predictions.extend(t.predict(model, queries[start:start + args.eval_batch_size], cat, beam_size=args.beam_size, k=10))
    return t.metrics(labels, predictions)


def train(args):
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    with (out / 'training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows, labels, queries, cat, config = prepare(args)
        if args.cpu:
            t.require(args.smoke, 'CPU training requires an explicit smoke experiment'); torch.set_num_threads(2); device = torch.device('cpu')
        else:
            t.require(args.device in (3, 6, 7) and os.environ.get('CUDA_VISIBLE_DEVICES') == str(args.device),
                      'Each domain uses one of the reserved physical GPUs 3,6,7')
            torch.cuda.set_device(0); device = torch.device('cuda', 0)
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        if device.type == 'cuda': torch.cuda.manual_seed(args.seed)
        model = t.TIGER(t.ModelConfig(**config['model'])).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(.9, .98), weight_decay=.01)
        progress = {'epoch': 0, 'next_batch': 0, 'update': 0, 'queries_seen': 0, 'tokens_seen': 0,
            'best_ndcg_at_10': -1., 'best_epoch': None, 'best_validation': None, 'bad_validation_checks': 0}
        resume = args.resume
        if resume == 'latest': resume = t.read(out / 'latest_checkpoint.json')['path'] if (out / 'latest_checkpoint.json').exists() else None
        if resume:
            progress, audit = t.restore_checkpoint(resume, model, optimizer, config, device); t.atomic(out / 'resume_audit.json', audit)
        if (out / 'FINISHED.json').exists():
            done = t.read(out / 'FINISHED.json'); t.require(done['config_sha256'] == t.digest(out / 'run_config.json'), 'Finished configuration changed')
            t.checkpoint_identity(done['best_checkpoint'], config); return
        def log(event, **fields):
            entry = {'time': datetime.now().astimezone().isoformat(timespec='seconds'), 'event': event, **fields}
            with (out / 'events.jsonl').open('a') as stream: stream.write(json.dumps(entry, allow_nan=False) + '\n')
            t.atomic(out / 'status.json', entry); print(json.dumps(entry), flush=True)
        def save():
            guard(config); return t.save_checkpoint(out, model, optimizer, config, progress, device)
        log('training_started', n_parameters=sum(parameter.numel() for parameter in model.parameters()), **progress)
        while progress['epoch'] < args.max_epochs and not (
                progress['epoch'] >= args.min_epochs and progress['bad_validation_checks'] >= args.patience):
            epoch = progress['epoch']; order = np.random.default_rng(args.seed + epoch).permutation(len(rows)).tolist()
            model.train(); n_batches = math.ceil(len(order) / args.global_batch)
            for batch_index in range(progress['next_batch'], n_batches):
                if STOP:
                    checkpoint = save(); t.atomic(out / 'STOPPED.json', {'status': 'STOPPED', 'checkpoint': checkpoint['path'], 'progress': progress}); return
                batch = [rows[index] for index in order[batch_index * args.global_batch:(batch_index + 1) * args.global_batch]]
                token_count = sum(len(cat['sid_ids'][row['target_sid']]) + 1 for row in batch)
                update = progress['update'] + 1
                for group in optimizer.param_groups: group['lr'] = args.lr * min(update / 1000., math.sqrt(1000. / update))
                optimizer.zero_grad(set_to_none=True); total_loss, maximum = 0., 0
                for start in range(0, len(batch), args.micro_batch):
                    inputs, target = t.collate(batch[start:start + args.micro_batch], cat)
                    inputs, target = inputs.to(device), target.to(device); maximum = max(maximum, inputs.shape[1])
                    loss = model(inputs, target); t.require(bool(torch.isfinite(loss)), 'Nonfinite TIGER cross entropy')
                    (loss / token_count).backward(); total_loss += float(loss.detach())
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                t.require(bool(torch.isfinite(norm)), 'Nonfinite TIGER gradients'); optimizer.step()
                progress.update(update=update, next_batch=batch_index + 1,
                    queries_seen=progress['queries_seen'] + len(batch), tokens_seen=progress['tokens_seen'] + token_count)
                if update % args.log_every == 0 or batch_index + 1 == n_batches:
                    log('train_progress', epoch=epoch + 1, update=update, next_batch=batch_index + 1,
                        loss=total_loss / token_count, gradient_norm=float(norm), lr=optimizer.param_groups[0]['lr'],
                        global_questions=len(batch), max_encoder_tokens=maximum)
                if args.stop_after_update and update >= args.stop_after_update and batch_index + 1 < n_batches:
                    checkpoint = save(); t.atomic(out / 'STOPPED.json', {'status': 'UPDATE_PAUSE', 'checkpoint': checkpoint['path'], 'progress': progress}); return
            progress.update(epoch=epoch + 1, next_batch=0)
            t.require(progress['queries_seen'] == progress['epoch'] * len(rows), 'An epoch omitted or duplicated author train rows')
            guard(config); metric = validation(model, labels, queries, cat, args, device)
            improved = metric['ndcg_at_10'] > progress['best_ndcg_at_10'] + 1e-12
            if improved:
                progress.update(best_ndcg_at_10=metric['ndcg_at_10'], best_epoch=progress['epoch'],
                    best_validation=metric, bad_validation_checks=0)
            else: progress['bad_validation_checks'] += 1
            t.atomic(out / f"validation.epoch{progress['epoch']:03d}.json", {'status': 'PASS', 'epoch': progress['epoch'],
                'metrics': metric, 'improved': improved, 'test_used_for_selection': False})
            checkpoint = save()
            if improved: t.atomic(out / 'best_checkpoint.json', {'path': checkpoint['path'], 'identity': checkpoint,
                'epoch': progress['epoch'], 'validation': metric})
            protected = {checkpoint['path'], t.read(out / 'best_checkpoint.json')['path']}
            for old in (out / 'checkpoints').glob('epoch_*_step_*'):
                if str(old.resolve()) not in protected:
                    t.require(t.checkpoint_identity(old)['config']['out'] == str(out), 'Refusing to prune another run'); shutil.rmtree(old)
            log('validation_complete', epoch=progress['epoch'], improved=improved, **metric)
            if args.stop_after_epoch and progress['epoch'] >= args.stop_after_epoch: return
        best = t.read(out / 'best_checkpoint.json'); identity = t.checkpoint_identity(best['path'], config)
        t.atomic(out / 'FINISHED.json', {'status': 'PASS', 'schema': 'sidreasoner_tiger_finished_v1',
            'best_checkpoint': identity['path'], 'best_checkpoint_complete_sha256': identity['complete_sha256'],
            'best_validation': progress['best_validation'], 'progress': progress, 'data_identity': config['data_identity'],
            'config_sha256': t.digest(out / 'run_config.json'), 'source_sha256': config['source_sha256'],
            'selection_metric': 'validation_sid_ndcg_at_10', 'test_used_for_selection': False})
        log('finished', **progress)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True); parser.add_argument('--out', required=True)
    parser.add_argument('--device', type=int, default=3); parser.add_argument('--cpu', action='store_true'); parser.add_argument('--smoke', action='store_true')
    for name, default in (('global-batch', 256), ('micro-batch', 256), ('min-epochs', 20), ('max-epochs', 200),
            ('patience', 10), ('beam-size', 10), ('eval-batch-size', 128), ('seed', 20261015), ('log-every', 50),
            ('hidden-dim', 128), ('head-dim', 64), ('num-heads', 6), ('num-encoder-layers', 4),
            ('num-decoder-layers', 4), ('feedforward-dim', 1024), ('train-limit', 0), ('validation-limit', 0),
            ('stop-after-epoch', 0), ('stop-after-update', 0)):
        parser.add_argument('--' + name, type=int, default=default)
    parser.add_argument('--dropout', type=float, default=.1); parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--resume'); parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    t.require(args.global_batch > 0 and args.micro_batch > 0 and args.min_epochs > 0
        and args.max_epochs >= args.min_epochs and args.patience > 0 and args.beam_size >= 10
        and args.eval_batch_size > 0 and args.log_every > 0 and math.isfinite(args.lr) and args.lr > 0, 'Invalid TIGER recipe')
    t.require(args.smoke or (args.train_limit == args.validation_limit == 0 and args.global_batch == 256
        and (args.hidden_dim, args.head_dim, args.num_heads, args.num_encoder_layers, args.num_decoder_layers,
             args.feedforward_dim, args.dropout) == (128, 64, 6, 4, 4, 1024, .1)), 'Production cannot subset rows or change the declared baseline architecture')
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.prepare_only:
        rows, labels, _, cat, _ = prepare(args)
        print(json.dumps({'status': 'PASS', 'train_rows': len(rows), 'validation_rows': len(labels), 'n_sids': cat['n_sids'], 'gpu_started': False})); return
    def stopped(*_):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, stopped); signal.signal(signal.SIGINT, stopped)
    train(args)


if __name__ == '__main__': main()
