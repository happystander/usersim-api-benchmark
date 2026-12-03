"""Independent LETTER revision: select retained tokenizer by metadata collisions.

The sealed v1 campaign and its training are not changed. This revision imports a
completed tokenizer, chooses among its retained checkpoints without labels, and
runs the author's last-level duplicate-code Sinkhorn repair. New T5 generators
must be trained because the vocabulary assignment changes.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import asdict
import math
from pathlib import Path
import re
import numpy as np
import torch

from . import sidreasoner_letter as original
from . import sidreasoner_tiger as t

SCHEMA = original.SCHEMA
MODEL = original.MODEL
IMPLEMENTATION_REVISION = 'letter_collision_v2'
TRIALS = original.TRIALS
Recipe = original.Recipe
TokenizerRecipe = original.TokenizerRecipe
LETTERTokenizer = original.LETTERTokenizer
LETTERGenerator = original.LETTERGenerator
encode_catalog = original.encode_catalog
collate = original.collate
retrieve = original.retrieve
save_checkpoint = original.save_checkpoint
load_checkpoint = original.load_checkpoint
checkpoint_identity = original.checkpoint_identity
SEMANTIC_MODEL = original.SEMANTIC_MODEL


def source_identity(root):
    root = Path(root); result = original.source_identity(root)
    for name in ('src/decider_usersim/sidreasoner_letter_collision_v2.py',
                 'scripts/train_sidreasoner_letter_collision_v2.py',
                 'docs/sidreasoner_letter_collision_v2_20261020.md'):
        result[name] = t.digest(root / name)
    return result


def code_statistics(codes):
    values = np.asarray(codes, dtype=np.int64)
    t.require(values.ndim == 2 and len(values) > 0, 'Empty or invalid LETTER codes')
    counts = Counter(map(tuple, values.tolist())); sizes = list(counts.values())
    return {'n_items': len(values), 'n_generated_sids': len(counts),
        'collision_rate': (len(values) - len(counts)) / len(values),
        'collision_items': sum(n for n in sizes if n > 1),
        'excess_alias_items': len(values) - len(counts),
        'max_collision_group_size': max(sizes),
        'codebook_utilization': [len(set(values[:, level].tolist())) for level in range(values.shape[1])],
        'alias_policy': 'equal generated-code score; deterministic author item-ID tie order; exact-item credit only'}


def retained_checkpoint_identities(source_tokenizer):
    source = Path(source_tokenizer).resolve()
    original.verify_tokenizer(source)
    config = t.read(source / 'config.json')
    paths = sorted(path for path in (source / 'checkpoints').glob('epoch_*')
                   if re.fullmatch(r'epoch_\d{3,}', path.name) and (path / 'COMPLETE').is_file())
    t.require(paths, 'Completed source tokenizer has no retained checkpoints')
    return [original.checkpoint_identity(path, config) for path in paths]


def source_tokenizer_identity(source_tokenizer):
    source = Path(source_tokenizer).resolve(); original.verify_tokenizer(source)
    config = t.read(source / 'config.json')
    return {'path': str(source), 'complete_sha256': t.digest(source / 'COMPLETE'),
        'config_sha256': t.digest(source / 'config.json'),
        'tokenizer_result_sha256': t.digest(source / 'tokenizer_result.json'),
        'source_sha256': config['source_sha256'],
        'semantic_embeddings_path': str(source / 'semantic_cache/embeddings.npy'),
        'semantic_embeddings_sha256': t.digest(source / 'semantic_cache/embeddings.npy'),
        'retained_checkpoints': retained_checkpoint_identities(source)}


def official_sinkhorn_indices(distances, epsilon=.003, iterations=50):
    """Log-space equivalent of upstream center_distance + sinkhorn_algorithm.

    Preserve the author's row -> column normalization order, explicit B/K
    marginal constants, centered distance scale and float64 arithmetic. The
    final column normalization affects finite-iteration argmax assignments.
    """
    t.require(distances.ndim == 2 and distances.numel() > 0 and epsilon > 0 and iterations > 0,
              'Invalid official LETTER Sinkhorn input')
    # Upstream centers distances in their original dtype, then casts to double.
    middle = (distances.max() + distances.min()) / 2
    amplitude = distances.max() - middle + 1e-5
    values = ((distances - middle) / amplitude).double()
    log_q = -values / epsilon
    log_q = log_q - torch.logsumexp(log_q.reshape(-1), 0)
    log_b, log_k = math.log(values.shape[0]), math.log(values.shape[1])
    for _ in range(iterations):
        log_q = log_q - torch.logsumexp(log_q, dim=1, keepdim=True) - log_b
        log_q = log_q - torch.logsumexp(log_q, dim=0, keepdim=True) - log_k
    return log_q.argmax(-1)


@torch.inference_mode()
def nearest_codes(model, semantic):
    model.eval()
    return model.quantize(semantic)[1].cpu().numpy().astype(np.int64)


@torch.inference_mode()
def evaluate_retained_checkpoints(source_tokenizer, *, device='cpu'):
    source = Path(source_tokenizer).resolve(); identity = source_tokenizer_identity(source)
    config = t.read(source / 'config.json'); recipe = TokenizerRecipe(**config['recipe'])
    semantic = torch.from_numpy(np.load(identity['semantic_embeddings_path'], allow_pickle=False)).to(device)
    rows = []
    for cp in identity['retained_checkpoints']:
        model = LETTERTokenizer(semantic.size(1), recipe).to(device)
        load_checkpoint(cp['path'], model, config=config)
        codes = nearest_codes(model, semantic); stats = code_statistics(codes)
        rows.append({'checkpoint': cp, 'epoch': cp['progress']['epoch'], 'nearest_statistics': stats})
    selected = min(rows, key=lambda row: (row['nearest_statistics']['collision_rate'], row['epoch']))
    return identity, rows, selected


@torch.inference_mode()
def repair_codes(model, semantic, *, max_iterations=20):
    """Only duplicate full-code groups may change their final residual token.

    This follows the upstream duplicate-group loop, preserving every earlier
    token. Unlike an unchecked final iteration, retain the best catalog collision
    result among baseline and at most 20 repair iterations; ties retain the first.
    This is metadata-only and cannot guarantee uniqueness when prefixes overflow.
    """
    t.require(0 <= max_iterations <= 20, 'LETTER repair supports at most twenty iterations')
    model.eval(); baseline = nearest_codes(model, semantic)
    work = baseline.copy(); best = baseline.copy(); stats = code_statistics(best)
    history = [{'iteration': 0, **stats}]; best_iteration = 0
    recipe = model.recipe
    latent = model.encoder(semantic)
    residual = latent.clone()
    for level, codebook in enumerate(model.codebooks[:-1]):
        indices = torch.as_tensor(baseline[:, level], device=semantic.device)
        residual -= codebook[indices]
    last = model.codebooks[-1]
    # Fixed residuals and first tokens ensure metadata prefix identity is exact.
    distances = residual.square().sum(-1, keepdim=True) + last.square().sum(-1)[None] - 2 * residual @ last.T
    for iteration in range(1, max_iterations + 1):
        groups = {}
        for index, code in enumerate(work.tolist()): groups.setdefault(tuple(code), []).append(index)
        duplicates = [indices for indices in groups.values() if len(indices) > 1]
        if not duplicates: break
        for indices in duplicates:
            ix = torch.as_tensor(indices, device=semantic.device)
            assigned = official_sinkhorn_indices(distances[ix], epsilon=recipe.sinkhorn_epsilon or .003,
                                                 iterations=recipe.sinkhorn_iterations)
            work[np.asarray(indices), -1] = assigned.cpu().numpy()
        t.require(np.array_equal(work[:, :-1], baseline[:, :-1]), 'Repair changed a semantic prefix')
        current = code_statistics(work); history.append({'iteration': iteration, **current})
        if current['collision_rate'] < stats['collision_rate']:
            best, stats, best_iteration = work.copy(), current, iteration
    prefixes = Counter(map(tuple, baseline[:, :-1].tolist()))
    details = {'algorithm': 'official metadata-only complete-duplicate-code groups; final RQ level Sinkhorn',
        'max_iterations': max_iterations, 'executed_iterations': len(history) - 1,
        'selected_iteration': best_iteration, 'selection': 'lowest catalog collision rate; first iteration on ties',
        'semantic_prefixes_unchanged': True, 'test_labels_consumed': False,
        'uniqueness_guaranteed': False,
        'last_level_capacity_unique_sid_upper_bound': sum(min(n, recipe.codes) for n in prefixes.values()),
        'baseline_statistics': history[0], 'selected_statistics': stats, 'history': history}
    return baseline, best, details


def verify_tokenizer(out):
    out = Path(out).resolve(); marker = t.read(out / 'COMPLETE')
    names = {'config.json', 'codes.json', 'tokenizer_result.json', 'repair_audit.json',
             'baseline_codes.json', 'semantic_cache/embeddings.npy', 'semantic_cache/COMPLETE'}
    t.require(marker['schema'] == SCHEMA + '_letter_collision_v2_tokenizer' and marker['status'] == 'PASS' and
              set(marker['files_sha256']) == names, 'Unsealed collision-v2 tokenizer')
    for name, sha in marker['files_sha256'].items():
        t.require(t.digest(out / name) == sha, 'Collision-v2 tokenizer artifact changed: ' + name)
    config = t.read(out / 'config.json'); result = t.read(out / 'tokenizer_result.json')
    t.require(config['implementation_revision'] == result['implementation_revision'] == IMPLEMENTATION_REVISION and
              config['retriever_model'] == result['retriever_model'] == MODEL and
              config['source_sha256'] == result['source_sha256'] == source_identity(Path(__file__).resolve().parents[2]) and
              result['config_sha256'] == t.digest(out / 'config.json'), 'Collision-v2 tokenizer revision/source changed')
    identity = source_tokenizer_identity(config['source_tokenizer']['path'])
    t.require(identity == config['source_tokenizer'], 'Source v1 tokenizer changed')
    original_config = t.read(Path(identity['path']) / 'config.json')
    t.require(all(config[key] == original_config[key] for key in
                  ('data_identity', 'item_ids', 'recipe', 'semantic_model', 'collaborative_source')),
              'Collision-v2 changed semantic, CF, recipe or author data identity')
    cp = original.checkpoint_identity(result['selected_source_checkpoint']['path'], original_config)
    t.require(cp == result['selected_source_checkpoint'] == config['selected_source_checkpoint'] and
              cp in identity['retained_checkpoints'], 'Collision-v2 weight provenance changed')
    candidates = t.read(out / 'repair_audit.json')['retained_checkpoint_evaluation']
    t.require([row['checkpoint'] for row in candidates] == identity['retained_checkpoints'],
              'Collision-v2 did not evaluate exactly the retained checkpoints')
    winner = min(candidates, key=lambda row: (row['nearest_statistics']['collision_rate'], row['epoch']))
    t.require(winner['checkpoint'] == cp, 'Collision-v2 checkpoint is not minimum-collision retained weight')
    codes, baseline = t.read(out / 'codes.json'), t.read(out / 'baseline_codes.json')
    recipe = TokenizerRecipe(**config['recipe']); items = config['item_ids']
    t.require(sorted(codes) == sorted(baseline) == items and all(len(codes[item]) == recipe.codebooks and
              all(type(value) is int and 0 <= value < recipe.codes for value in codes[item]) and
              codes[item][:-1] == baseline[item][:-1] for item in items), 'Collision-v2 prefix/item alignment changed')
    statistics = code_statistics([codes[item] for item in items])
    t.require(result['collisions'] == statistics and result['test_labels_consumed'] is False and
              result['codes_sha256'] == t.digest(out / 'codes.json') and
              statistics['collision_rate'] <= winner['nearest_statistics']['collision_rate'],
              'Collision-v2 metadata quality or code hash differs')
    t.require(t.digest(out / 'semantic_cache/embeddings.npy') == identity['semantic_embeddings_sha256'],
              'Collision-v2 semantic feature bytes changed')
    cache = t.read(out / 'semantic_cache/COMPLETE')
    t.require(cache['sha256'] == identity['semantic_embeddings_sha256'] and
              cache['config_sha256'] == t.digest(out / 'config.json'), 'Collision-v2 semantic cache seal changed')
    return result


def verify_trial(out):
    out = Path(out).resolve(); marker = t.read(out / 'COMPLETE')
    t.require(marker['schema'] == SCHEMA + '_trial_seal' and marker['status'] == 'PASS',
              'Unsealed collision-v2 generator trial')
    for name, sha in marker['files_sha256'].items():
        t.require(t.digest(out / name) == sha, 'Collision-v2 generator trial changed')
    result = t.read(out / 'trial_result.json'); config = t.read(out / 'config.json')
    t.require(config['implementation_revision'] == result['implementation_revision'] == IMPLEMENTATION_REVISION and
              result['retriever_model'] == MODEL and result['test_labels_consumed'] is False and
              config['source_sha256'] == source_identity(Path(__file__).resolve().parents[2]) and
              result['config_sha256'] == t.digest(out / 'config.json'), 'Invalid collision-v2 trial revision/source')
    cp = checkpoint_identity(result['best_checkpoint']['path'], config)
    t.require(cp == result['best_checkpoint'] and result['trial'] == config['trial'] and config['trial'] in TRIALS and
              config['recipe']['learning_rate'] == TRIALS[config['trial']] and
              result['best_epoch'] == cp['progress']['epoch'] == cp['progress']['best_epoch'] and
              result['best_validation_ndcg_at_10'] == cp['progress']['best_validation_ndcg_at_10'],
              'Collision-v2 generator checkpoint is not selected epoch')
    winner = min(result['history'], key=lambda row: (-row['validation']['ndcg_at_10'], row['epoch']))
    t.require(result['best_epoch'] == winner['epoch'] and result['best_validation_ndcg_at_10'] == winner['validation']['ndcg_at_10'],
              'Collision-v2 generator was not validation-selected')
    tok = Path(config['tokenizer_dir']); tok_result = verify_tokenizer(tok)
    t.require(config['tokenizer_complete_sha256'] == t.digest(tok / 'COMPLETE') and
              config['tokenizer_codes_sha256'] == tok_result['codes_sha256'] and
              config['selected_source_tokenizer_checkpoint'] == tok_result['selected_source_checkpoint'],
              'Collision-v2 generator tokenizer provenance changed')
    return result


def verify_export(out):
    # Reuse the original audit algorithm with an explicit independent verifier
    # implementation, avoiding monkeypatches to frozen runtime module globals.
    out = Path(out).resolve(); marker = t.read(out / 'COMPLETE'); selection = t.read(out / 'selection.json')
    t.require(marker['schema'] == SCHEMA + '_export' and marker['status'] == 'PASS' and
              set(marker['split_complete_sha256']) == {'validation', 'test'} and
              marker['selection_sha256'] == t.digest(out / 'selection.json') and
              selection['schema'] == SCHEMA + '_selection' and selection['status'] == 'PASS' and
              selection['implementation_revision'] == IMPLEMENTATION_REVISION and
              selection['retriever_model'] == MODEL and selection['test_labels_used_for_selection'] is False,
              'Invalid collision-v2 export seal')
    t.require(len(selection['trial_results']) == 2, 'Collision-v2 needs both learning-rate trials')
    trials = []
    for path, sha in selection['trial_results'].items():
        t.require(t.digest(Path(path) / 'trial_result.json') == sha, 'Collision-v2 selection trial changed')
        trials.append(verify_trial(path))
    t.require({row['trial'] for row in trials} == set(TRIALS), 'Collision-v2 fixed trials differ')
    winner = min(trials, key=lambda row: (-row['best_validation_ndcg_at_10'], list(TRIALS).index(row['trial'])))
    t.require(selection['selected_trial'] == winner['trial'] and selection['selected_epoch'] == winner['best_epoch'] and
              selection['selected_checkpoint'] == winner['best_checkpoint'], 'Collision-v2 selection is not validation winner')
    config = winner['best_checkpoint']['config']; data = Path(config['data_identity']['path'])
    t.require(selection['selected_source_tokenizer_checkpoint'] == config['selected_source_tokenizer_checkpoint'] and
              selection['tokenizer_codes_sha256'] == config['tokenizer_codes_sha256'],
              'Collision-v2 selection tokenizer evidence differs')
    for trial in trials:
        candidate = trial['best_checkpoint']['config']
        t.require(all(candidate[key] == config[key] for key in
                  ('data_identity', 'item_ids', 'tokenizer_complete_sha256', 'tokenizer_codes_sha256')),
                  'Collision-v2 trials mix data or tokenizer')
    author_manifest = t.read(data / 'manifest.json'); items = set(config['item_ids'])
    t.require(t.digest(data / 'manifest.json') == config['data_identity']['manifest_sha256'] and
              t.digest(data / 'COMPLETE') == config['data_identity']['complete_sha256'], 'Collision-v2 author data seal changed')
    for split, sha in marker['split_complete_sha256'].items():
        directory = out / split
        t.require(t.digest(directory / 'COMPLETE') == sha, 'Collision-v2 split seal changed')
        seal = t.read(directory / 'COMPLETE')
        t.require(seal['schema'] == SCHEMA + '_ranking_seal' and seal['status'] == 'PASS' and
                  set(seal['files_sha256']) == {'rankings.jsonl', 'metrics.json', 'manifest.json'},
                  'Invalid collision-v2 ranking seal')
        for name, expected in seal['files_sha256'].items():
            t.require(t.digest(directory / name) == expected, 'Collision-v2 export artifact changed')
        manifest = t.read(directory / 'manifest.json')
        t.require(manifest['schema'] == SCHEMA + '_ranking' and manifest['status'] == 'PASS' and
                  manifest['implementation_revision'] == IMPLEMENTATION_REVISION and manifest['retriever_model'] == MODEL and
                  manifest['split'] == split and manifest['domain'] == author_manifest['domain'] and
                  manifest['n_questions'] == author_manifest['counts'][split] and manifest['full_catalog'] is True and
                  manifest['seen_filter'] is False and manifest['gt_injection'] is False and manifest['k'] == 10 and
                  manifest['source_sha256'] == source_identity(Path(__file__).resolve().parents[2]) and
                  manifest['data_identity'] == config['data_identity'] and
                  manifest['selection_sha256'] == marker['selection_sha256'] and
                  manifest['selected_checkpoint'] == winner['best_checkpoint'] and
                  manifest['selected_source_tokenizer_checkpoint'] == config['selected_source_tokenizer_checkpoint'] and
                  manifest['tokenizer_codes_sha256'] == config['tokenizer_codes_sha256'],
                  'Collision-v2 ranking source/revision evidence differs')
        for kind in ('queries', 'labels', 'catalog'):
            path = data / ('catalog.json' if kind == 'catalog' else f'queries_{split}.jsonl' if kind == 'queries' else f'{split}.jsonl')
            t.require(Path(manifest[kind + '_path']).resolve() == path and t.digest(path) == manifest[kind + '_sha256'] ==
                      config['data_identity']['files_sha256'][path.name], 'Collision-v2 author source changed')
        queries, rankings = list(t.json_rows(data / f'queries_{split}.jsonl')), list(t.json_rows(directory / 'rankings.jsonl'))
        t.require(len(queries) == len(rankings) == manifest['n_questions'] and
                  len({row['sample_id'] for row in rankings}) == len(rankings), 'Incomplete collision-v2 query coverage')
        for query, row in zip(queries, rankings):
            t.require(set(row) == {'sample_id', 'domain', 'user_id', 'split', 'candidate_item_ids', 'candidate_scores', 'retriever_model'} and
                      all(row[key] == query[key] for key in ('sample_id', 'domain', 'user_id', 'split')) and row['retriever_model'] == MODEL and
                      len(row['candidate_item_ids']) == len(set(row['candidate_item_ids'])) == 10 and
                      set(row['candidate_item_ids']) <= items and len(row['candidate_scores']) == 10 and
                      np.isfinite(row['candidate_scores']).all(), 'Collision-v2 ranking row/query pool differs')
    return selection
