#!/usr/bin/env python3
"""Metadata-selected collision repair + new independent LETTER generator trials."""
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
from decider_usersim import sidreasoner_letter_collision_v2 as l
from decider_usersim import sidreasoner_letter as original
from decider_usersim import sidreasoner_sasrec as s
from decider_usersim import sidreasoner_tiger as t

source_identity = l.source_identity
verify_tokenizer = l.verify_tokenizer
verify_trial = l.verify_trial
verify_export = l.verify_export
IMPLEMENTATION_REVISION = l.IMPLEMENTATION_REVISION


def normalize(value): return json.loads(json.dumps(value))
def recipe(args):
    return l.Recipe(learning_rate=l.TRIALS[args.trial], max_epochs=args.max_epochs,
        min_epochs=args.min_epochs, patience=args.patience, batch_size=args.batch_size,
        seed=args.seed, temperature=args.temperature)
def tokenizer_dir(args):
    t.require(args.tokenizer_dir, 'Collision-v2 generator needs --tokenizer-dir')
    return Path(args.tokenizer_dir).resolve()
def checkpoints(out):
    return sorted(path for path in (Path(out) / 'checkpoints').glob('epoch_*')
                  if re.fullmatch(r'epoch_\d{3,}', path.name) and (path / 'COMPLETE').exists())
def prune(out, keep):
    for path in checkpoints(out):
        if path.name not in keep:
            identity = l.checkpoint_identity(path)
            t.require(identity['config']['out'] == str(Path(out).resolve()), 'Refuse cleanup of unowned v2 checkpoint')
            shutil.rmtree(path)
def setup(args):
    torch.set_num_threads(args.cpu_threads); device = torch.device(args.device)
    if device.type == 'cuda':
        t.require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
                  'LETTER collision-v2 job must own exactly one visible GPU')
    s.seed_all(args.seed)
    return device


def prepare(args):
    t.require(args.source_tokenizer, 'Collision-v2 prepare requires --source-tokenizer')
    data = Path(args.data_dir).resolve(); source = Path(args.source_tokenizer).resolve()
    manifest, cat, identity = t.load_data(data, {'catalog.json'})
    result = {'schema': l.SCHEMA + '_letter_collision_v2_prepare', 'status': 'PASS',
        'retriever_model': l.MODEL, 'implementation_revision': IMPLEMENTATION_REVISION,
        'domain': manifest['domain'], 'data_identity': identity, 'counts': manifest['counts'],
        'source_sha256': l.source_identity(ROOT), 'source_tokenizer_path': str(source),
        'source_tokenizer_ready': (source / 'COMPLETE').is_file(),
        'seed': args.seed, 'recipe': asdict(recipe(args)),
        'tokenizer_selection': 'minimum nearest catalog collision rate among sealed retained source checkpoints; earlier epoch ties',
        'selection_scope': 'retained checkpoints only; not all historic epochs',
        'repair': 'official metadata-only last RQ-level duplicate-group Sinkhorn, at most 20 iterations',
        'generator_reused': False, 'tokenizer_retrained': False, 'test_labels_consumed': False}
    if result['source_tokenizer_ready']:
        info = l.source_tokenizer_identity(source)
        config = t.read(source / 'config.json')
        t.require(config['data_identity'] == identity and config['item_ids'] == sorted(cat['items']),
                  'Collision-v2 source tokenizer belongs to another data domain')
        result['source_tokenizer'] = info
    result = normalize(result); out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out / 'prepared.json').exists(): t.require(t.read(out / 'prepared.json') == result, 'Collision-v2 preparation changed')
    else: t.atomic(out / 'prepared.json', result)
    return result


def repair_tokenizer(args):
    t.require(args.source_tokenizer, 'Collision-v2 repair requires --source-tokenizer')
    source = Path(args.source_tokenizer).resolve(); out = Path(args.out).resolve()
    t.require(out != source and not out.is_relative_to(source) and not source.is_relative_to(out),
              'Collision-v2 repair output must be disjoint from source tokenizer')
    if (out / 'COMPLETE').exists(): return l.verify_tokenizer(out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data_dir).resolve(); manifest, author_cat, data_identity = t.load_data(data, {'catalog.json'})
    source_config = t.read(source / 'config.json')
    t.require(source_config['data_identity'] == data_identity and source_config['item_ids'] == sorted(author_cat['items']),
              'Collision-v2 source tokenizer and author data differ')
    device = setup(args)
    identity, candidates, selected = l.evaluate_retained_checkpoints(source, device=device)
    config = normalize({'schema': l.SCHEMA + '_letter_collision_v2_tokenizer_config', 'retriever_model': l.MODEL,
        'implementation_revision': IMPLEMENTATION_REVISION, 'out': str(out), 'source_sha256': l.source_identity(ROOT),
        **{key: source_config[key] for key in ('data_identity', 'item_ids', 'recipe', 'semantic_model', 'collaborative_source')},
        'source_tokenizer': identity, 'selected_source_checkpoint': selected['checkpoint'],
        'checkpoint_selection': 'minimum nearest catalog collision rate across retained checkpoints only; earlier epoch ties',
        'repair_max_iterations': args.repair_max_iterations, 'new_generator_required': True})
    if (out / 'config.json').exists(): t.require(t.read(out / 'config.json') == config, 'Collision-v2 immutable import config differs')
    else: t.atomic(out / 'config.json', config)
    cache = out / 'semantic_cache'
    if not cache.exists():
        temporary = cache.with_name(cache.name + f'.tmp.{os.getpid()}.{time.time_ns()}'); temporary.mkdir()
        # Link sealed immutable feature bytes; never write to this inode.
        os.link(identity['semantic_embeddings_path'], temporary / 'embeddings.npy')
        t.atomic(temporary / 'COMPLETE', {'sha256': identity['semantic_embeddings_sha256'],
                                        'config_sha256': t.digest(out / 'config.json')})
        os.rename(temporary, cache)
    cache_seal = t.read(cache / 'COMPLETE')
    t.require(t.digest(cache / 'embeddings.npy') == cache_seal['sha256'] == identity['semantic_embeddings_sha256'] and
              cache_seal['config_sha256'] == t.digest(out / 'config.json'), 'Collision-v2 cached semantics changed')
    semantic = torch.from_numpy(np.load(cache / 'embeddings.npy', allow_pickle=False)).to(device)
    model = l.LETTERTokenizer(semantic.size(1), l.TokenizerRecipe(**source_config['recipe'])).to(device)
    l.load_checkpoint(selected['checkpoint']['path'], model, config=source_config)
    baseline, repaired, details = l.repair_codes(model, semantic, max_iterations=args.repair_max_iterations)
    items = config['item_ids']
    t.require(l.code_statistics(baseline) == selected['nearest_statistics'], 'Retained selection nearest codes changed')
    t.atomic(out / 'baseline_codes.json', {item: code for item, code in zip(items, baseline.tolist())})
    t.atomic(out / 'codes.json', {item: code for item, code in zip(items, repaired.tolist())})
    audit = {'schema': l.SCHEMA + '_letter_collision_v2_repair_audit', 'implementation_revision': IMPLEMENTATION_REVISION,
        'status': 'PASS', 'retained_checkpoint_evaluation': candidates,
        'selected_source_checkpoint': selected['checkpoint'],
        'selection_scope': 'retained source checkpoints only; historic pruned checkpoints are not evaluated',
        'metadata_only': True, 'test_labels_consumed': False, 'repair': details}
    t.atomic(out / 'repair_audit.json', audit)
    result = {'schema': l.SCHEMA + '_letter_tokenizer_result', 'status': 'PASS', 'retriever_model': l.MODEL,
        'implementation_revision': IMPLEMENTATION_REVISION, 'source_sha256': l.source_identity(ROOT),
        'config_sha256': t.digest(out / 'config.json'), 'codes_sha256': t.digest(out / 'codes.json'),
        'selected_source_checkpoint': selected['checkpoint'], 'best_epoch': selected['epoch'],
        'source_tokenizer': identity, 'tokenizer_retrained': False, 'generator_reused': False,
        'collisions': l.code_statistics(repaired), 'test_labels_consumed': False,
        'selection_scope': 'retained checkpoints only; no claim to all-epoch optimum',
        'code_assignment': 'nearest selected retained checkpoint followed by metadata-only last-level collision repair'}
    t.atomic(out / 'tokenizer_result.json', result)
    names = ('config.json', 'codes.json', 'tokenizer_result.json', 'repair_audit.json', 'baseline_codes.json',
             'semantic_cache/embeddings.npy', 'semantic_cache/COMPLETE')
    t.atomic(out / 'COMPLETE', {'schema': l.SCHEMA + '_letter_collision_v2_tokenizer', 'status': 'PASS',
                              'files_sha256': {name: t.digest(out / name) for name in names}})
    return l.verify_tokenizer(out)


def train(args):
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out / 'COMPLETE').exists(): return l.verify_trial(out)
    tok = tokenizer_dir(args); tok_result = l.verify_tokenizer(tok)
    tok_config = t.read(tok / 'config.json')
    if args.source_tokenizer:
        t.require(Path(args.source_tokenizer).resolve() == Path(tok_config['source_tokenizer']['path']),
                  'Collision-v2 source-tokenizer argument differs from sealed import')
    manifest, author_cat, identity, items, item_to_id, rows = s.load_author_data(args.data_dir)
    t.require(tok_config['data_identity'] == identity and tok_config['item_ids'] == items, 'Collision-v2 generator data differ')
    rec = recipe(args); tr = l.TokenizerRecipe(**tok_config['recipe']); cat = l.encode_catalog(t.read(tok / 'codes.json'), tr)
    config = normalize({'schema': l.SCHEMA + '_config', 'retriever_model': l.MODEL, 'implementation_revision': IMPLEMENTATION_REVISION,
        'trial': args.trial, 'out': str(out), 'data_identity': identity, 'item_ids': items, 'recipe': asdict(rec),
        'tokenizer_dir': str(tok), 'tokenizer_complete_sha256': t.digest(tok / 'COMPLETE'),
        'tokenizer_codes_sha256': tok_result['codes_sha256'],
        'selected_source_tokenizer_checkpoint': tok_result['selected_source_checkpoint'],
        'source_sha256': l.source_identity(ROOT), 'selection_metric': 'validation_ndcg_at_10', 'generator_reused': False})
    if (out / 'config.json').exists(): t.require(t.read(out / 'config.json') == config, 'Collision-v2 trial config changed')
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
            loss = model(inputs.to(device), labels.to(device)); t.require(bool(torch.isfinite(loss)), 'Nonfinite collision-v2 ranking CE')
            loss.backward(); grad = torch.nn.utils.clip_grad_norm_(model.parameters(), rec.clip_grad, error_if_nonfinite=True)
            optimizer.step(); total += float(loss.detach()) * len(batch); seen += len(batch)
        t.require(seen == manifest['counts']['train'], 'Collision-v2 training rows omitted')
        model.eval(); rankings = l.retrieve(model, validation_queries, cat, batch_size=args.eval_batch_size)
        metrics = s.exact_metrics(rows['validation'], rankings); current = metrics['ndcg_at_10']
        if current > best: best, best_epoch, bad_epochs = current, epoch, 0
        else: bad_epochs += 1
        entry = {'epoch': epoch, 'n_train_examples': seen, 'train_loss': total / seen,
            'ranking_temperature': rec.temperature, 'validation': metrics, 'best_epoch': best_epoch,
            'best_validation_ndcg_at_10': best, 'bad_epochs': bad_epochs, 'gradient_norm_last': float(grad),
            'seconds': time.monotonic() - began, 'implementation_revision': IMPLEMENTATION_REVISION}
        history.append(entry); progress = {'epoch': epoch, 'best_epoch': best_epoch,
            'best_validation_ndcg_at_10': best, 'bad_epochs': bad_epochs, 'history': history}
        l.save_checkpoint(out / 'checkpoints' / f'epoch_{epoch:03d}', model, optimizer, config, progress, device)
        t.atomic(out / 'progress.json', progress); print(json.dumps(entry), flush=True)
        prune(out, {f'epoch_{epoch:03d}', f'epoch_{best_epoch:03d}'})
        if args.stop_after_epoch and epoch >= args.stop_after_epoch: return {'status': 'INTERRUPTED_FOR_TEST', 'epoch': epoch}
    t.require(history and best_epoch > 0, 'No collision-v2 generator epochs')
    result = {'schema': l.SCHEMA + '_trial', 'status': 'PASS', 'retriever_model': l.MODEL,
        'implementation_revision': IMPLEMENTATION_REVISION, 'trial': args.trial,
        'config_sha256': t.digest(out / 'config.json'),
        'best_checkpoint': l.checkpoint_identity(out / 'checkpoints' / f'epoch_{best_epoch:03d}', config),
        'best_epoch': best_epoch, 'best_validation_ndcg_at_10': best, 'completed_epochs': history[-1]['epoch'],
        'stopped_early': stopped_early, 'test_labels_consumed': False, 'selection_metric': 'validation_ndcg_at_10', 'history': history}
    t.atomic(out / 'trial_result.json', result)
    t.atomic(out / 'COMPLETE', {'schema': l.SCHEMA + '_trial_seal', 'status': 'PASS',
        'files_sha256': {name: t.digest(out / name) for name in ('config.json', 'trial_result.json')}})
    return l.verify_trial(out)


def select_export(args):
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out / 'COMPLETE').exists(): return l.verify_export(out)
    t.require(len(args.trial_dirs) == 2 and len(set(map(str, args.trial_dirs))) == 2, 'Both collision-v2 trials must complete')
    results = [l.verify_trial(path) for path in args.trial_dirs]; configs = [t.read(Path(path) / 'config.json') for path in args.trial_dirs]
    t.require({result['trial'] for result in results} == set(l.TRIALS) and all(configs[0][key] == configs[1][key] for key in
              ('data_identity', 'tokenizer_complete_sha256', 'tokenizer_codes_sha256', 'item_ids', 'source_sha256')) and
              configs[0]['source_sha256'] == l.source_identity(ROOT), 'Collision-v2 search trials have incompatible provenance')
    winner = min(range(2), key=lambda i: (-results[i]['best_validation_ndcg_at_10'], list(l.TRIALS).index(results[i]['trial'])))
    result, config = results[winner], configs[winner]
    selected = {'schema': l.SCHEMA + '_selection', 'status': 'PASS', 'retriever_model': l.MODEL,
        'implementation_revision': IMPLEMENTATION_REVISION,
        'criterion': 'highest full validation exact-item NDCG@10, fixed trial order ties',
        'trial_results': {str(Path(path).resolve()): t.digest(Path(path) / 'trial_result.json') for path in args.trial_dirs},
        'selected_trial': result['trial'], 'selected_epoch': result['best_epoch'], 'selected_checkpoint': result['best_checkpoint'],
        'selected_source_tokenizer_checkpoint': config['selected_source_tokenizer_checkpoint'],
        'tokenizer_codes_sha256': config['tokenizer_codes_sha256'], 'test_labels_used_for_selection': False}
    if (out / 'selection.json').exists(): t.require(t.read(out / 'selection.json') == selected, 'Frozen collision-v2 selection differs')
    else: t.atomic(out / 'selection.json', selected)
    # Test labels are first opened only after the independent generator winner is sealed.
    manifest, author_cat, identity, items, _, rows = s.load_author_data(args.data_dir, labeled_splits=('train', 'validation', 'test'))
    t.require(identity == config['data_identity'] and items == config['item_ids'], 'Collision-v2 export data differ')
    tok = Path(config['tokenizer_dir']); tok_result = l.verify_tokenizer(tok)
    cat = l.encode_catalog(t.read(tok / 'codes.json'), l.TokenizerRecipe(**t.read(tok / 'config.json')['recipe']))
    rec = l.Recipe(**config['recipe']); device = setup(args); model = l.LETTERGenerator(cat['vocab_size'], rec).to(device)
    l.load_checkpoint(result['best_checkpoint']['path'], model, config=config); model.eval()
    for split in ('validation', 'test'):
        directory = out / split; directory.mkdir(parents=True, exist_ok=True)
        if (directory / 'COMPLETE').exists():
            old = t.read(directory / 'manifest.json')
            t.require(old['selection_sha256'] == t.digest(out / 'selection.json') and old['data_identity'] == identity,
                      'Existing collision-v2 export belongs to another selection')
            for name, sha in t.read(directory / 'COMPLETE')['files_sha256'].items():
                t.require(t.digest(directory / name) == sha, 'Completed collision-v2 split changed')
            continue
        rankings = l.retrieve(model, s.blind(rows[split]), cat, batch_size=args.eval_batch_size)
        metrics = s.exact_metrics(rows[split], rankings); metrics['generated_code_collisions'] = tok_result['collisions']
        s.write_jsonl(directory / 'rankings.jsonl', rankings); t.atomic(directory / 'metrics.json', metrics)
        data = Path(args.data_dir).resolve()
        metadata = {'schema': l.SCHEMA + '_ranking', 'status': 'PASS', 'retriever_model': l.MODEL,
            'implementation_revision': IMPLEMENTATION_REVISION, 'domain': manifest['domain'], 'split': split,
            'n_questions': len(rows[split]), 'data_identity': identity, 'source_sha256': l.source_identity(ROOT),
            'selection_sha256': t.digest(out / 'selection.json'), 'selected_checkpoint': result['best_checkpoint'],
            'selected_source_tokenizer_checkpoint': config['selected_source_tokenizer_checkpoint'],
            'tokenizer_codes_sha256': config['tokenizer_codes_sha256'],
            'queries_path': str(data / f'queries_{split}.jsonl'), 'queries_sha256': t.digest(data / f'queries_{split}.jsonl'),
            'labels_path': str(data / f'{split}.jsonl'), 'labels_sha256': t.digest(data / f'{split}.jsonl'),
            'catalog_path': str(data / 'catalog.json'), 'catalog_sha256': t.digest(data / 'catalog.json'),
            'ranking_unit': 'exact author item ID', 'full_catalog': True, 'seen_filter': False, 'gt_injection': False,
            'k': 10, 'tokenizer_dir': str(tok), 'tokenizer_complete_sha256': t.digest(tok / 'COMPLETE'),
            'generated_code_collisions': tok_result['collisions'],
            'files_sha256': {name: t.digest(directory / name) for name in ('rankings.jsonl', 'metrics.json')}}
        t.atomic(directory / 'manifest.json', metadata)
        t.atomic(directory / 'COMPLETE', {'schema': l.SCHEMA + '_ranking_seal', 'status': 'PASS',
            'files_sha256': {name: t.digest(directory / name) for name in ('rankings.jsonl', 'metrics.json', 'manifest.json')}})
    t.atomic(out / 'COMPLETE', {'schema': l.SCHEMA + '_export', 'status': 'PASS',
        'selection_sha256': t.digest(out / 'selection.json'),
        'split_complete_sha256': {split: t.digest(out / split / 'COMPLETE') for split in ('validation', 'test')}})
    return l.verify_export(out)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', required=True, choices=('prepare', 'repair-tokenizer', 'train', 'select-export'))
    p.add_argument('--data-dir', required=True); p.add_argument('--out', required=True)
    p.add_argument('--source-tokenizer'); p.add_argument('--tokenizer-dir')
    p.add_argument('--trial', choices=tuple(l.TRIALS), default='lr1e3'); p.add_argument('--trial-dirs', nargs='*', default=[])
    p.add_argument('--device', default='cuda:0'); p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=20261020); p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--eval-batch-size', type=int, default=64); p.add_argument('--max-epochs', type=int, default=100)
    p.add_argument('--min-epochs', type=int, default=20); p.add_argument('--patience', type=int, default=15)
    p.add_argument('--temperature', type=float, default=.7); p.add_argument('--repair-max-iterations', type=int, default=20)
    p.add_argument('--stop-after-epoch', type=int)
    return p

if __name__ == '__main__':
    args = parser().parse_args()
    result = {'prepare': prepare, 'repair-tokenizer': repair_tokenizer, 'train': train, 'select-export': select_export}[args.mode](args)
    print(json.dumps({'status': result.get('status', 'PASS'), 'mode': args.mode, 'retriever_model': l.MODEL,
                      'implementation_revision': IMPLEMENTATION_REVISION, 'out': str(Path(args.out).resolve())}), flush=True)
