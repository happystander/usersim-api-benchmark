#!/usr/bin/env python3
"""LETTER tokenizer + validation-selected generator + sealed full-test export.

Run prepare, tokenize once per domain, two train trials, then select-export.
All stages may be rerun; completed products are validated and reused. Only epoch
boundaries are resumable. Test labels first open after final selection.json exists.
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
from decider_usersim import sidreasoner_letter as l
from decider_usersim import sidreasoner_sasrec as s
from decider_usersim import sidreasoner_tiger as t

source_identity = l.source_identity
verify_trial = l.verify_trial
verify_export = l.verify_export


def normalize(value): return json.loads(json.dumps(value))
def recipe(args):
    return l.Recipe(learning_rate=l.TRIALS[args.trial], max_epochs=args.max_epochs,
        min_epochs=args.min_epochs, patience=args.patience, batch_size=args.batch_size,
        seed=args.seed, temperature=args.temperature)
def tokenizer_recipe(args):
    return l.TokenizerRecipe(max_epochs=args.tokenizer_epochs, min_epochs=args.tokenizer_min_epochs,
        patience=args.tokenizer_patience, batch_size=args.tokenizer_batch_size, seed=args.seed)
def tokenizer_dir(args):
    return Path(args.tokenizer_dir).resolve() if args.tokenizer_dir else Path(args.out).resolve().parent.parent / 'tokenizer'
def checkpoints(out):
    return sorted(path for path in (Path(out) / 'checkpoints').glob('epoch_*')
                  if re.fullmatch(r'epoch_\d{3,}', path.name) and (path / 'COMPLETE').exists())
def prune(out, keep):
    for path in checkpoints(out):
        if path.name not in keep:
            identity = l.checkpoint_identity(path)
            t.require(identity['config']['out'] == str(Path(out).resolve()), 'Refuse cleanup of unowned checkpoint')
            shutil.rmtree(path)
def setup(args):
    torch.set_num_threads(args.cpu_threads); device = torch.device(args.device)
    if device.type == 'cuda':
        t.require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
                  'LETTER job must own exactly one visible GPU')
    s.seed_all(args.seed)
    return device

def prepare(args):
    return l.prepare(args.data_dir, args.out, recipe(args), tokenizer_recipe(args), ROOT,
                     cf_selection=args.cf_selection, semantic_model=args.semantic_model)


def tokenize(args):
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out / 'COMPLETE').exists(): return l.verify_tokenizer(out)
    t.require(args.cf_selection, 'LETTER tokenize requires --cf-selection')
    tr = tokenizer_recipe(args)
    manifest, cat, data_identity, items, item_to_id, rows = s.load_author_data(args.data_dir)
    cf = l.cf_identity(args.cf_selection, data_identity, items)
    config = normalize({'schema': l.SCHEMA + '_letter_tokenizer_config', 'retriever_model': l.MODEL,
        'out': str(out), 'data_identity': data_identity, 'item_ids': items, 'recipe': asdict(tr),
        'semantic_model': l.semantic_identity(args.semantic_model), 'collaborative_source': cf,
        'source_sha256': l.source_identity(ROOT), 'tokenizer_selection': 'minimum catalog objective, no heldout labels'})
    path = out / 'config.json'
    if path.exists(): t.require(t.read(path) == config, 'LETTER tokenizer configuration changed')
    else: t.atomic(path, config)
    device = setup(args)
    cache = out / 'semantic_cache'
    embeddings_path = cache / 'embeddings.npy'
    embeddings_seal = cache / 'COMPLETE'
    if cache.exists():
        seal = t.read(embeddings_seal)
        t.require(seal['config_sha256'] == t.digest(path) and seal['sha256'] == t.digest(embeddings_path),
                  'LETTER semantic cache changed')
        semantic = np.load(embeddings_path, allow_pickle=False)
    else:
        semantic = l.title_embeddings(cat, items, model_path=args.semantic_model, device=device,
                                      batch_size=args.semantic_batch_size)
        temporary = cache.with_name(cache.name + f'.tmp.{os.getpid()}.{time.time_ns()}')
        temporary.mkdir()
        np.save(temporary / 'embeddings.npy', semantic, allow_pickle=False)
        with (temporary / 'embeddings.npy').open('rb') as stream: os.fsync(stream.fileno())
        t.atomic(temporary / 'COMPLETE', {'sha256': t.digest(temporary / 'embeddings.npy'),
                                        'config_sha256': t.digest(path)})
        os.rename(temporary, cache)
    state = torch.load(Path(cf['selected_checkpoint']['path']) / 'model.pt', map_location='cpu', weights_only=True)
    cf_embeddings = state['item_embedding.weight'][1:].float()
    t.require(cf_embeddings.shape == (len(items), tr.latent_dim), 'SASRec CF embedding dimension/item order differs')
    semantic = torch.from_numpy(semantic).to(device); cf_embeddings = cf_embeddings.to(device)
    model = l.LETTERTokenizer(semantic.size(1), tr).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tr.learning_rate, weight_decay=tr.weight_decay)
    history = []; start_epoch = 1; best = float('inf'); best_epoch = 0; bad_epochs = 0
    paths = checkpoints(out)
    if paths:
        restored = l.load_checkpoint(paths[-1], model, optimizer, config, device)['progress']
        history = restored['history']; start_epoch = restored['epoch'] + 1
        best = restored['best_objective']; best_epoch = restored['best_epoch']; bad_epochs = restored['bad_epochs']
        print(json.dumps({'stage': 'tokenizer', 'status': 'RESUMED', 'epoch': start_epoch - 1}), flush=True)
    else:
        model.initialize(semantic)
    for epoch in range(start_epoch, tr.max_epochs + 1):
        if history and epoch > tr.min_epochs and bad_epochs >= tr.patience: break
        began = time.monotonic(); model.train()
        clusters = [torch.from_numpy(l.balanced_clusters(codebook.detach().cpu().numpy(), tr.n_clusters,
                    tr.seed + epoch * tr.codebooks + level)).to(device)
                    for level, codebook in enumerate(model.codebooks)]
        order = np.random.default_rng(np.random.SeedSequence([tr.seed, epoch])).permutation(len(items))
        totals = {'total': 0., 'reconstruction': 0., 'rq': 0., 'cf': 0., 'diversity': 0.}
        seen = 0
        for start in range(0, len(order), tr.batch_size):
            ids = torch.as_tensor(order[start:start + tr.batch_size], device=device)
            optimizer.zero_grad(set_to_none=True)
            loss, pieces, _ = model.objective(semantic[ids], cf_embeddings[ids], clusters)
            t.require(bool(torch.isfinite(loss)), 'Nonfinite LETTER tokenizer objective')
            loss.backward(); grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step(); seen += len(ids); totals['total'] += float(loss.detach()) * len(ids)
            for name, value in pieces.items(): totals[name] += float(value.detach()) * len(ids)
        t.require(seen == len(items), 'Tokenizer metadata coverage differs')
        observed = totals['total'] / seen
        if observed < best: best, best_epoch, bad_epochs = observed, epoch, 0
        else: bad_epochs += 1
        entry = {'epoch': epoch, 'stage': 'letter_tokenizer', 'n_catalog_items': seen,
            'objective': {key: value / seen for key, value in totals.items()},
            'best_epoch': best_epoch, 'best_objective': best, 'bad_epochs': bad_epochs,
            'gradient_norm_last': float(grad), 'seconds': time.monotonic() - began}
        history.append(entry)
        progress = {'epoch': epoch, 'best_epoch': best_epoch, 'best_objective': best,
                    'bad_epochs': bad_epochs, 'history': history}
        cp = out / 'checkpoints' / f'epoch_{epoch:03d}'
        l.save_checkpoint(cp, model, optimizer, config, progress, device)
        t.atomic(out / 'progress.json', progress); print(json.dumps(entry), flush=True)
        prune(out, {f'epoch_{epoch:03d}', f'epoch_{best_epoch:03d}'})
        if args.stop_after_epoch and epoch >= args.stop_after_epoch:
            return {'status': 'INTERRUPTED_FOR_TEST', 'epoch': epoch}
    t.require(history and best_epoch > 0, 'No tokenizer training epochs')
    best_cp = out / 'checkpoints' / f'epoch_{best_epoch:03d}'
    cp_identity = l.load_checkpoint(best_cp, model, config=config); model.eval()
    codes, collisions = l.code_catalog(model, semantic, items)
    t.require(collisions['n_generated_sids'] >= 10, 'Tokenizer collapsed below ten generated SIDs')
    t.atomic(out / 'codes.json', codes)
    result = {'schema': l.SCHEMA + '_letter_tokenizer_result', 'status': 'PASS', 'retriever_model': l.MODEL,
        'source_sha256': l.source_identity(ROOT), 'config_sha256': t.digest(path),
        'best_epoch': best_epoch, 'best_objective': best, 'best_checkpoint': cp_identity,
        'completed_epochs': history[-1]['epoch'], 'collisions': collisions,
        'collaborative_source': cf, 'test_labels_consumed': False,
        'code_assignment': 'deterministic nearest residual code; collisions retained, no GT-based repair'}
    t.atomic(out / 'tokenizer_result.json', result)
    names = ('config.json', 'codes.json', 'tokenizer_result.json', 'semantic_cache/embeddings.npy', 'semantic_cache/COMPLETE')
    t.atomic(out / 'COMPLETE', {'schema': l.SCHEMA + '_letter_tokenizer', 'status': 'PASS',
        'files_sha256': {name: t.digest(out / name) for name in names}})
    return l.verify_tokenizer(out)


def train(args):
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out / 'COMPLETE').exists(): return l.verify_trial(out)
    tok = tokenizer_dir(args); tok_result = l.verify_tokenizer(tok)
    manifest, author_cat, identity, items, item_to_id, rows = s.load_author_data(args.data_dir)
    tok_config = t.read(tok / 'config.json')
    t.require(tok_config['data_identity'] == identity and tok_config['item_ids'] == items,
              'LETTER tokenizer and generator author data differ')
    rec = recipe(args); tr = l.TokenizerRecipe(**tok_config['recipe'])
    cat = l.encode_catalog(t.read(tok / 'codes.json'), tr)
    config = normalize({'schema': l.SCHEMA + '_config', 'retriever_model': l.MODEL, 'trial': args.trial,
        'out': str(out), 'data_identity': identity, 'item_ids': items, 'recipe': asdict(rec),
        'tokenizer_dir': str(tok), 'tokenizer_complete_sha256': t.digest(tok / 'COMPLETE'),
        'source_sha256': l.source_identity(ROOT), 'selection_metric': 'validation_ndcg_at_10'})
    if (out / 'config.json').exists(): t.require(t.read(out / 'config.json') == config, 'LETTER trial config changed')
    else: t.atomic(out / 'config.json', config)
    device = setup(args); model = l.LETTERGenerator(cat['vocab_size'], rec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rec.learning_rate, weight_decay=rec.weight_decay)
    history = []; start_epoch = 1; best = -1.; best_epoch = 0; bad_epochs = 0
    paths = checkpoints(out)
    if paths:
        restored = l.load_checkpoint(paths[-1], model, optimizer, config, device)['progress']
        history = restored['history']; start_epoch = restored['epoch'] + 1
        best = restored['best_validation_ndcg_at_10']; best_epoch = restored['best_epoch']; bad_epochs = restored['bad_epochs']
        print(json.dumps({'status': 'RESUMED', 'epoch': start_epoch - 1}), flush=True)
    stopped_early = False; validation_queries = s.blind(rows['validation'])
    for epoch in range(start_epoch, rec.max_epochs + 1):
        if history and epoch > rec.min_epochs and bad_epochs >= rec.patience:
            stopped_early = True; break
        began = time.monotonic(); model.train(); total = 0.; seen = 0
        order = np.random.default_rng(np.random.SeedSequence([rec.seed, epoch])).permutation(len(rows['train']))
        for start in range(0, len(order), rec.batch_size):
            batch = [rows['train'][i] for i in order[start:start + rec.batch_size]]
            inputs, labels = l.collate(batch, cat); optimizer.zero_grad(set_to_none=True)
            loss = model(inputs.to(device), labels.to(device))
            t.require(bool(torch.isfinite(loss)), 'Nonfinite LETTER ranking CE')
            loss.backward(); grad = torch.nn.utils.clip_grad_norm_(model.parameters(), rec.clip_grad, error_if_nonfinite=True)
            optimizer.step(); total += float(loss.detach()) * len(batch); seen += len(batch)
        t.require(seen == manifest['counts']['train'], 'LETTER train-row coverage differs')
        model.eval(); rankings = l.retrieve(model, validation_queries, cat, batch_size=args.eval_batch_size)
        metrics = s.exact_metrics(rows['validation'], rankings); current = metrics['ndcg_at_10']
        if current > best: best, best_epoch, bad_epochs = current, epoch, 0
        else: bad_epochs += 1
        entry = {'epoch': epoch, 'n_train_examples': seen, 'train_loss': total / seen,
            'ranking_temperature': rec.temperature, 'validation': metrics, 'best_epoch': best_epoch,
            'best_validation_ndcg_at_10': best, 'bad_epochs': bad_epochs,
            'gradient_norm_last': float(grad), 'seconds': time.monotonic() - began}
        history.append(entry); progress = {'epoch': epoch, 'best_epoch': best_epoch,
            'best_validation_ndcg_at_10': best, 'bad_epochs': bad_epochs, 'history': history}
        l.save_checkpoint(out / 'checkpoints' / f'epoch_{epoch:03d}', model, optimizer, config, progress, device)
        t.atomic(out / 'progress.json', progress); print(json.dumps(entry), flush=True)
        prune(out, {f'epoch_{epoch:03d}', f'epoch_{best_epoch:03d}'})
        if args.stop_after_epoch and epoch >= args.stop_after_epoch:
            return {'status': 'INTERRUPTED_FOR_TEST', 'epoch': epoch}
    t.require(history and best_epoch > 0, 'No LETTER generator epochs')
    result = {'schema': l.SCHEMA + '_trial', 'status': 'PASS', 'retriever_model': l.MODEL,
        'trial': args.trial, 'config_sha256': t.digest(out / 'config.json'),
        'best_checkpoint': l.checkpoint_identity(out / 'checkpoints' / f'epoch_{best_epoch:03d}', config),
        'best_epoch': best_epoch, 'best_validation_ndcg_at_10': best,
        'completed_epochs': history[-1]['epoch'], 'stopped_early': stopped_early,
        'test_labels_consumed': False, 'selection_metric': 'validation_ndcg_at_10', 'history': history}
    t.atomic(out / 'trial_result.json', result)
    t.atomic(out / 'COMPLETE', {'schema': l.SCHEMA + '_trial_seal', 'status': 'PASS',
        'files_sha256': {name: t.digest(out / name) for name in ('config.json', 'trial_result.json')}})
    return l.verify_trial(out)


def select_export(args):
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out / 'COMPLETE').exists(): return l.verify_export(out)
    t.require(len(args.trial_dirs) == 2 and len(set(map(str, args.trial_dirs))) == 2,
              'Both predeclared LETTER trials must complete')
    results = [l.verify_trial(path) for path in args.trial_dirs]
    configs = [t.read(Path(path) / 'config.json') for path in args.trial_dirs]
    t.require({result['trial'] for result in results} == set(l.TRIALS) and
              configs[0]['data_identity'] == configs[1]['data_identity'] and
              configs[0]['tokenizer_complete_sha256'] == configs[1]['tokenizer_complete_sha256'] and
              configs[0]['item_ids'] == configs[1]['item_ids'] and
              configs[0]['source_sha256'] == configs[1]['source_sha256'] == l.source_identity(ROOT),
              'LETTER search trials have incompatible provenance')
    winner = min(range(2), key=lambda i: (-results[i]['best_validation_ndcg_at_10'],
                                         list(l.TRIALS).index(results[i]['trial'])))
    result, config = results[winner], configs[winner]
    selected = {'schema': l.SCHEMA + '_selection', 'status': 'PASS', 'retriever_model': l.MODEL,
        'criterion': 'highest full validation exact-item NDCG@10, fixed trial order ties',
        'trial_results': {str(Path(path).resolve()): t.digest(Path(path) / 'trial_result.json') for path in args.trial_dirs},
        'selected_trial': result['trial'], 'selected_epoch': result['best_epoch'],
        'selected_checkpoint': result['best_checkpoint'], 'test_labels_used_for_selection': False}
    if (out / 'selection.json').exists(): t.require(t.read(out / 'selection.json') == selected, 'Frozen LETTER selection differs')
    else: t.atomic(out / 'selection.json', selected)
    # FIRST opening of test labels, after the immutable validation winner exists.
    manifest, author_cat, identity, items, _, rows = s.load_author_data(args.data_dir,
        labeled_splits=('train', 'validation', 'test'))
    t.require(identity == config['data_identity'] and items == config['item_ids'], 'Export author data differs')
    tok = Path(config['tokenizer_dir']); tok_result = l.verify_tokenizer(tok)
    tr = l.TokenizerRecipe(**t.read(tok / 'config.json')['recipe'])
    cat = l.encode_catalog(t.read(tok / 'codes.json'), tr)
    rec = l.Recipe(**config['recipe']); device = setup(args)
    model = l.LETTERGenerator(cat['vocab_size'], rec).to(device)
    l.load_checkpoint(result['best_checkpoint']['path'], model, config=config); model.eval()
    for split in ('validation', 'test'):
        split_out = out / split; split_out.mkdir(parents=True, exist_ok=True)
        if (split_out / 'COMPLETE').exists():
            old = t.read(split_out / 'manifest.json')
            t.require(old['selection_sha256'] == t.digest(out / 'selection.json') and old['data_identity'] == identity,
                      'Existing LETTER export belongs to another selection')
            for name, sha in t.read(split_out / 'COMPLETE')['files_sha256'].items():
                t.require(t.digest(split_out / name) == sha, 'Completed LETTER split changed')
            continue
        rankings = l.retrieve(model, s.blind(rows[split]), cat, batch_size=args.eval_batch_size)
        metrics = s.exact_metrics(rows[split], rankings)
        metrics['generated_code_collisions'] = tok_result['collisions']
        s.write_jsonl(split_out / 'rankings.jsonl', rankings); t.atomic(split_out / 'metrics.json', metrics)
        data = Path(args.data_dir).resolve()
        metadata = {'schema': l.SCHEMA + '_ranking', 'status': 'PASS', 'retriever_model': l.MODEL,
            'domain': manifest['domain'], 'split': split, 'n_questions': len(rows[split]),
            'data_identity': identity, 'source_sha256': l.source_identity(ROOT),
            'selection_sha256': t.digest(out / 'selection.json'), 'selected_checkpoint': result['best_checkpoint'],
            'queries_path': str(data / f'queries_{split}.jsonl'), 'queries_sha256': t.digest(data / f'queries_{split}.jsonl'),
            'labels_path': str(data / f'{split}.jsonl'), 'labels_sha256': t.digest(data / f'{split}.jsonl'),
            'catalog_path': str(data / 'catalog.json'), 'catalog_sha256': t.digest(data / 'catalog.json'),
            'ranking_unit': 'exact author item ID', 'full_catalog': True, 'seen_filter': False,
            'gt_injection': False, 'k': 10, 'tokenizer_dir': str(tok),
            'tokenizer_complete_sha256': t.digest(tok / 'COMPLETE'), 'generated_code_collisions': tok_result['collisions'],
            'files_sha256': {name: t.digest(split_out / name) for name in ('rankings.jsonl', 'metrics.json')}}
        t.atomic(split_out / 'manifest.json', metadata)
        t.atomic(split_out / 'COMPLETE', {'schema': l.SCHEMA + '_ranking_seal', 'status': 'PASS',
            'files_sha256': {name: t.digest(split_out / name) for name in ('rankings.jsonl', 'metrics.json', 'manifest.json')}})
    t.atomic(out / 'COMPLETE', {'schema': l.SCHEMA + '_export', 'status': 'PASS',
        'selection_sha256': t.digest(out / 'selection.json'),
        'split_complete_sha256': {split: t.digest(out / split / 'COMPLETE') for split in ('validation', 'test')}})
    return l.verify_export(out)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', required=True, choices=('prepare', 'tokenize', 'train', 'select-export'))
    p.add_argument('--data-dir', required=True); p.add_argument('--out', required=True)
    p.add_argument('--trial', choices=tuple(l.TRIALS), default='lr1e3'); p.add_argument('--trial-dirs', nargs='*', default=[])
    p.add_argument('--tokenizer-dir'); p.add_argument('--cf-selection'); p.add_argument('--semantic-model', default=l.SEMANTIC_MODEL)
    p.add_argument('--device', default='cuda:0'); p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=20261020); p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--eval-batch-size', type=int, default=64); p.add_argument('--max-epochs', type=int, default=100)
    p.add_argument('--min-epochs', type=int, default=20); p.add_argument('--patience', type=int, default=15)
    p.add_argument('--temperature', type=float, default=.7)
    p.add_argument('--tokenizer-epochs', type=int, default=500); p.add_argument('--tokenizer-min-epochs', type=int, default=100)
    p.add_argument('--tokenizer-patience', type=int, default=50); p.add_argument('--tokenizer-batch-size', type=int, default=256)
    p.add_argument('--semantic-batch-size', type=int, default=128); p.add_argument('--stop-after-epoch', type=int)
    return p

if __name__ == '__main__':
    args = parser().parse_args()
    result = {'prepare': prepare, 'tokenize': tokenize, 'train': train, 'select-export': select_export}[args.mode](args)
    print(json.dumps({'status': result.get('status', 'PASS'), 'mode': args.mode,
                      'retriever_model': l.MODEL, 'out': str(Path(args.out).resolve())}), flush=True)
