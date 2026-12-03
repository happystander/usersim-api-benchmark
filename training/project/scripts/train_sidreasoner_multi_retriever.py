#!/usr/bin/env python3
"""Train two validation-selected multi-retriever recipes on the unchanged author split.

Modes are independent: prepare is CPU-only; train fits exactly one fixed trial;
select-export seals the winner across completed trials before reading test GT.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import torch
from torch.nn import functional as F
from decider_usersim import sidreasoner_multi_retriever as s
from decider_usersim import sidreasoner_tiger as t

TRIALS = {'lr1e3': .001, 'lr3e4': .0003}


def recipe_for(args):
    return s.Recipe(model=args.model, learning_rate=TRIALS[args.trial], max_epochs=args.max_epochs,
        min_epochs=args.min_epochs, patience=args.patience,
        batch_size=args.batch_size, seed=args.seed)


def _checkpoint_paths(out):
    root = Path(out) / 'checkpoints'
    return sorted(path for path in root.glob('epoch_*')
                  if re.fullmatch(r'epoch_\d{3}', path.name) and (path / 'COMPLETE').exists())


def prune_checkpoints(out, *, keep):
    """Only sealed, identity-bound redundant checkpoints owned by this trial."""
    for path in _checkpoint_paths(out):
        if path.name not in keep:
            identity = s.checkpoint_identity(path)
            t.require(identity['config']['out'] == str(Path(out).resolve()),
                      'Refuse cleanup of another multi-retriever trial')
            shutil.rmtree(path)


def train(args):
    out = Path(args.out).resolve(); recipe = recipe_for(args)
    prepared = s.prepare(args.data_dir, out, recipe, ROOT)
    manifest, cat, identity, items, item_to_id, rows = s.load_author_data(args.data_dir)
    config = {'schema': s.SCHEMA, 'trial': args.trial, 'out': str(out),
        'model': args.model, 'retriever_model': args.model,
        'user_ids': s.train_user_mapping(rows['train']),
        'recipe': asdict(recipe), 'source_sha256': s.source_identity(ROOT),
        'data_identity': identity, 'item_ids': items, 'selection_metric': 'validation_ndcg_at_10'}
    config_path = out / 'config.json'
    if config_path.exists():
        t.require(t.read(config_path) == config, 'multi-retriever trial configuration changed')
    else:
        t.atomic(config_path, config)
    if (out / 'COMPLETE').exists():
        completed = verify_trial(out)
        return completed
    device = torch.device(args.device)
    if device.type == 'cuda':
        t.require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
                  'multi-retriever trial must own exactly one visible CUDA device')
    torch.set_num_threads(args.cpu_threads)
    s.seed_all(recipe.seed)
    model = s.build_model(len(items), recipe, len(config['user_ids'])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.learning_rate,
                                 weight_decay=recipe.weight_decay)
    x_np, y_np = s.row_arrays(rows['train'], item_to_id)
    t.require(bool((y_np > 0).all()), 'Missing explicit train labels')
    x_train = torch.from_numpy(x_np).to(device)
    u_train = torch.from_numpy(s.user_array(rows['train'], config['user_ids'])).to(device)
    y_train = torch.from_numpy(y_np).to(device) - 1
    history = []; start_epoch = 1; best = -1.; best_epoch = 0; bad_epochs = 0
    paths = _checkpoint_paths(out)
    if paths:
        restored = s.load_checkpoint(paths[-1], model, optimizer, config, device)
        progress = restored['progress']
        history = progress['history']; start_epoch = progress['epoch'] + 1
        best = progress['best_validation_ndcg_at_10']; best_epoch = progress['best_epoch']
        bad_epochs = progress['bad_epochs']
        print(json.dumps({'status': 'RESUMED', 'epoch': start_epoch - 1,
                          'best_epoch': best_epoch}), flush=True)
    # Evaluation receives only a separately blinded query object.
    validation_queries = s.blind(rows['validation'])
    stopped_early = False
    for epoch in range(start_epoch, recipe.max_epochs + 1):
        if history and epoch > recipe.min_epochs and bad_epochs >= recipe.patience:
            stopped_early = True; break
        started = time.monotonic(); model.train(); loss_sum = 0.; n_examples = 0
        order = np.random.default_rng(np.random.SeedSequence([recipe.seed, epoch])).permutation(len(x_train))
        for start in range(0, len(order), recipe.batch_size):
            indices = torch.as_tensor(order[start:start + recipe.batch_size], device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = s.next_logits(model, x_train[indices], u_train[indices])
            loss = F.cross_entropy(logits.float(), y_train[indices])
            t.require(bool(torch.isfinite(loss)), 'Nonfinite multi-retriever train CE')
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.clip_grad,
                                                         error_if_nonfinite=True)
            optimizer.step(); model.enforce_padding_zero_()
            loss_sum += float(loss.detach()) * len(indices); n_examples += len(indices)
        t.require(n_examples == manifest['counts']['train'], 'Train row coverage differs')
        model.eval()
        rankings = s.retrieve(model, validation_queries, item_to_id, items,
                              batch_size=args.eval_batch_size, user_to_id=config['user_ids'],
                              retriever_model=args.model)
        metrics = s.exact_metrics(rows['validation'], rankings)
        current = metrics['ndcg_at_10']
        improved = current > best
        if improved:
            best, best_epoch, bad_epochs = current, epoch, 0
        else:
            bad_epochs += 1
        entry = {'epoch': epoch, 'n_train_examples': n_examples,
                 'train_loss': loss_sum / n_examples, 'validation': metrics,
                 'best_epoch': best_epoch, 'best_validation_ndcg_at_10': best,
                 'bad_epochs': bad_epochs, 'seconds': time.monotonic() - started,
                 'gradient_norm_last': float(gradient_norm)}
        history.append(entry)
        progress = {'epoch': epoch, 'best_epoch': best_epoch,
                    'best_validation_ndcg_at_10': best, 'bad_epochs': bad_epochs,
                    'history': history}
        checkpoint = out / 'checkpoints' / f'epoch_{epoch:03d}'
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        s.write_checkpoint(checkpoint, model, optimizer, config, progress, device)
        t.atomic(out / 'progress.json', progress)
        t.atomic(out / 'status.json', {'status': 'RUNNING', 'epoch': epoch,
                                     'best_epoch': best_epoch, 'best_validation_ndcg_at_10': best})
        print(json.dumps(entry, sort_keys=True, allow_nan=False), flush=True)
        prune_checkpoints(out, keep={f'epoch_{epoch:03d}', f'epoch_{best_epoch:03d}'})
        # This option is only for interruption/replay validation; it never seals a trial.
        if args.stop_after_epoch is not None and epoch >= args.stop_after_epoch:
            return {'status': 'INTERRUPTED_FOR_TEST', 'epoch': epoch}
    t.require(history and best_epoch > 0, 'No completed multi-retriever epochs')
    best_checkpoint = s.checkpoint_identity(out / 'checkpoints' / f'epoch_{best_epoch:03d}', config)
    result = {'schema': s.SCHEMA + '_trial', 'status': 'PASS', 'trial': args.trial,
              'model': args.model, 'retriever_model': args.model,
              'config_sha256': t.digest(config_path), 'prepared_sha256': t.digest(out / 'prepared.json'),
              'best_checkpoint': best_checkpoint, 'best_epoch': best_epoch,
              'best_validation_ndcg_at_10': best,
              'completed_epochs': history[-1]['epoch'], 'stopped_early': stopped_early,
              'test_labels_consumed': False, 'selection_metric': 'validation_ndcg_at_10',
              'history': history}
    t.atomic(out / 'trial_result.json', result)
    t.atomic(out / 'COMPLETE', {'schema': s.SCHEMA + '_trial_seal', 'status': 'PASS',
        'files_sha256': {name: t.digest(out / name) for name in
                        ('config.json', 'prepared.json', 'trial_result.json')}})
    t.atomic(out / 'status.json', {'status': 'COMPLETE', 'best_epoch': best_epoch,
                                  'best_validation_ndcg_at_10': best})
    return result


def verify_trial(directory):
    return s.verify_trial(directory)


def select_export(args):
    """Freeze validation-only winner before loading any test labels."""
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    t.require(len(args.trial_dirs) == 2 and len(set(map(str, args.trial_dirs))) == 2,
              'Both predeclared fixed trials must complete before export')
    results = [verify_trial(path) for path in args.trial_dirs]
    configs = [t.read(Path(path) / 'config.json') for path in args.trial_dirs]
    t.require({result['trial'] for result in results} == set(TRIALS), 'Unexpected multi-retriever search trials')
    t.require(configs[0]['data_identity'] == configs[1]['data_identity']
              and configs[0]['item_ids'] == configs[1]['item_ids']
              and configs[0]['model'] == configs[1]['model'] == args.model
              and configs[0]['user_ids'] == configs[1]['user_ids']
              and configs[0]['source_sha256'] == configs[1]['source_sha256'] == s.source_identity(ROOT),
              'Trials bind different author data or source')
    # Search order is fixed for exact validation ties, independent of CLI order.
    index = min(range(len(results)), key=lambda i: (-results[i]['best_validation_ndcg_at_10'],
                                                   list(TRIALS).index(results[i]['trial'])))
    result, config = results[index], configs[index]
    selected = {'schema': s.SCHEMA + '_selection', 'status': 'PASS',
        'criterion': 'highest full validation exact-item NDCG@10, fixed trial order ties',
        'trial_results': {str(Path(path).resolve()): t.digest(Path(path) / 'trial_result.json')
                          for path in args.trial_dirs},
        'retriever_model': args.model, 'model': args.model,
        'selected_trial': result['trial'], 'selected_epoch': result['best_epoch'],
        'selected_checkpoint': result['best_checkpoint'], 'test_labels_used_for_selection': False}
    selection_path = out / 'selection.json'
    if selection_path.exists():
        t.require(t.read(selection_path) == selected, 'Frozen multi-retriever selection differs')
    else:
        t.atomic(selection_path, selected)
    # Test labels can first be opened here, after the winner has been published.
    manifest, cat, identity, items, item_to_id, rows = s.load_author_data(
        args.data_dir, labeled_splits=('train', 'validation', 'test'))
    t.require(identity == config['data_identity'] and items == config['item_ids'],
              'Post-selection data differs from fit identity')
    recipe = s.Recipe(**config['recipe']); device = torch.device(args.device)
    torch.set_num_threads(args.cpu_threads)
    model = s.build_model(len(items), recipe, len(config['user_ids'])).to(device)
    s.load_checkpoint(result['best_checkpoint']['path'], model, config=config)
    model.eval()
    for split in ('validation', 'test'):
        split_out = out / split
        rankings = s.retrieve(model, s.blind(rows[split]), item_to_id, items,
                              batch_size=args.eval_batch_size, user_to_id=config['user_ids'],
                              retriever_model=args.model)
        metrics = s.exact_metrics(rows[split], rankings)
        split_out.mkdir(parents=True, exist_ok=True)
        if (split_out / 'COMPLETE').exists():
            old = t.read(split_out / 'manifest.json')
            t.require(old['selection_sha256'] == t.digest(selection_path)
                      and old['data_identity'] == identity, 'Existing retrieval export binds another run')
            for name, digest in t.read(split_out / 'COMPLETE')['files_sha256'].items():
                t.require(t.digest(split_out / name) == digest, 'Changed completed retrieval export')
            continue
        s.write_jsonl(split_out / 'rankings.jsonl', rankings)
        t.atomic(split_out / 'metrics.json', metrics)
        data_dir = Path(args.data_dir).resolve()
        export_manifest = {'schema': s.SCHEMA + '_ranking', 'status': 'PASS',
            'domain': manifest['domain'], 'split': split,
            'model': args.model, 'retriever_model': args.model, 'n_questions': len(rows[split]),
            'data_identity': identity, 'source_sha256': s.source_identity(ROOT),
            'selection_sha256': t.digest(selection_path), 'selected_checkpoint': result['best_checkpoint'],
            'queries_path': str(data_dir / f'queries_{split}.jsonl'),
            'queries_sha256': t.digest(data_dir / f'queries_{split}.jsonl'),
            'labels_path': str(data_dir / f'{split}.jsonl'),
            'labels_sha256': t.digest(data_dir / f'{split}.jsonl'),
            'catalog_path': str(data_dir / 'catalog.json'),
            'catalog_sha256': t.digest(data_dir / 'catalog.json'),
            'ranking_unit': 'exact author item ID', 'full_catalog': True,
            'seen_filter': False, 'gt_injection': False, 'k': 10,
            'files_sha256': {name: t.digest(split_out / name) for name in
                             ('rankings.jsonl', 'metrics.json')}}
        t.atomic(split_out / 'manifest.json', export_manifest)
        t.atomic(split_out / 'COMPLETE', {'status': 'PASS', 'schema': s.SCHEMA + '_ranking_seal',
            'files_sha256': {name: t.digest(split_out / name) for name in
                             ('rankings.jsonl', 'metrics.json', 'manifest.json')}})
    t.atomic(out / 'COMPLETE', {'schema': s.SCHEMA + '_export', 'status': 'PASS',
        'selection_sha256': t.digest(selection_path),
        'split_complete_sha256': {split: t.digest(out / split / 'COMPLETE')
                                 for split in ('validation', 'test')}})
    s.verify_export(out)
    return selected


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=s.MODELS, required=True)
    p.add_argument('--mode', choices=('prepare', 'train', 'select-export'), required=True)
    p.add_argument('--data-dir', required=True); p.add_argument('--out', required=True)
    p.add_argument('--trial', choices=tuple(TRIALS), default='lr1e3')
    p.add_argument('--trial-dirs', nargs='*', default=[])
    p.add_argument('--device', default='cuda:0'); p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--eval-batch-size', type=int, default=512)
    p.add_argument('--max-epochs', type=int, default=100)
    p.add_argument('--min-epochs', type=int, default=20)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--seed', type=int, default=20261020)
    p.add_argument('--stop-after-epoch', type=int)
    return p


def main():
    args = parser().parse_args()
    t.require(args.cpu_threads > 0 and args.eval_batch_size > 0, 'Invalid CPU/eval batching')
    if args.mode == 'prepare':
        result = s.prepare(args.data_dir, args.out, recipe_for(args), ROOT)
    elif args.mode == 'train':
        result = train(args)
    else:
        result = select_export(args)
    print(json.dumps({'status': result['status'], 'mode': args.mode,
                      'out': str(Path(args.out).resolve())}), flush=True)


if __name__ == '__main__':
    main()
