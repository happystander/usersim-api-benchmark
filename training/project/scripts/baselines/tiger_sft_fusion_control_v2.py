#!/usr/bin/env python3
"""Validation-only convex TIGER/SFT fusion on unchanged natural SID pools.

V2 recovery: normalize the registered label directory before containment checks.
The V1 failed run and source remain unchanged; mixture and supervision do not change.

CPU-only postprocessor: prepare pins metadata, fit reads validation supervision,
predict forbids all supervision, score joins test labels after sealed prediction
validation. Historical test results were previously inspected; this is not a
fresh, never-viewed benchmark. No original experiment or file is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/data3/lyq/usersim_baselines_20261022')
OUT = BASE / 'runs/tiger_sft_fusion_control_20261023_v2'
sys.path[:0] = [str(ROOT / 'scripts/baselines'), str(ROOT / 'src')]
import numpy as np
import score_fixed_tiger_controls as scoring
from decider_usersim.amazon_natural_rerank import validate_prediction

core = scoring.core
read, sha, require, atomic = core.read, core.sha, core.require, core.atomic
SCHEMA = 'validation_only_tiger_sft_convex_fusion_v2_resolved_label_root'
GRID = [j / 10 for j in range(11)]
ANCHOR = 'tiger-sft-validation-fusion-20261023'
SFT_SHA = '74e66777775fc1b3c811a7564dc46b6481170b6c3075392576d78d5e473051be'


def source_identity():
    names = ['scripts/baselines/tiger_sft_fusion_control.py',
             'scripts/baselines/tiger_sft_fusion_control_v2.py',
             'scripts/baselines/score_fixed_tiger_controls.py',
             'scripts/baselines/rerank_fixed_tiger.py',
             'src/decider_usersim/amazon_natural_rerank.py',
             'scripts/baselines/run_campaign_v2.py',
             'scripts/baselines/append_external_report.py',
             'scripts/append_mixed_experiment_report.py']
    return {str(ROOT / n): sha(ROOT / n) for n in names}


def stable(path, value):
    path = Path(path)
    if path.exists():
        require(read(path) == value, 'Immutable fusion artifact differs: ' + str(path))
    else:
        atomic(path, value)


def specifications():
    result = []
    for domain in core.DOMAINS:
        for variant in ('A', 'C'):
            for split in ('validation', 'test'):
                inputs = BASE / 'runs/reranker_controls/inputs' / domain / split / variant
                manifest = read(inputs / 'manifest.json')
                native = Path(manifest['source_evidence']['native/COMPLETE']['path']).parent
                result.append(dict(key=f'{domain}/{variant}/{split}', domain=domain,
                    variant=variant, split=split, n=core.COUNTS[domain][split],
                    inputs=str(inputs), native=str(native),
                    sft=str(ROOT / 'runs/sidreasoner_tiger_prior_soft_20261018/eval' /
                            domain / 'sft' / variant / 'epoch0' / split),
                    rl=str(ROOT / 'runs/sidreasoner_joint_rl4_20261021_v2/eval/epoch4/tiger_sid' /
                           domain / variant / split) if split == 'test' else None,
                    labels=str((ROOT / 'data/processed/sidreasoner_domain_rl_var_k_20261016/labels'
                                if split == 'validation' else
                                ROOT / 'runs/sidreasoner_tiger_decider_20261015/labels') /
                               split / domain)))
    return result


def released_base(evidence):
    path = BASE / 'runs/native_decider_cpu_validation/CPU_READY.json'
    receipt = read(path)
    proof = receipt['real_data_and_weights_probe']
    require(sha(proof['path']) == proof['sha256'], 'Changed released-model identity proof')
    evidence[str(path)] = sha(path)
    evidence[proof['path']] = proof['sha256']
    return read(proof['path'])['models']['sft4375']['base']['files_sha256']


def prepare(out=OUT):
    out = Path(out).resolve()
    require(out.is_relative_to(BASE), 'Fusion artifacts must be on data3')
    specs, evidence = specifications(), {}
    require(len(specs) == 12, 'Need all domains, A/C and validation/test')
    for spec in specs:
        for role in ('inputs', 'native', 'sft', 'rl', 'labels'):
            if not spec.get(role):
                continue
            directory = Path(spec[role])
            names = ('run_config.json', 'COMPLETE') if role in ('sft', 'rl') else ('manifest.json', 'COMPLETE')
            for name in names:
                path = directory / name
                evidence[str(path)] = sha(path)
    base = released_base(evidence)
    recipe = dict(schema=SCHEMA + '_recipe', specifications=specs,
        source_sha256=source_identity(), evidence_sha256=evidence,
        base_files_sha256=base, coefficient_grid=GRID, temperature=1.,
        selection='Per domain and rank variant; full validation NDCG@10; exact ties keep earlier alpha.',
        mixture='alpha * SFT option probability + (1-alpha) * softmax(TIGER beam score at T=1)',
        tie_policy='Original TIGER order', resamples=2000, seed=42,
        candidate_unit='author_semantic_id_group', labels_for_selection='validation only',
        historical_test_results_previously_inspected=True, test_labels_for_fitting=False,
        cohort_selection='All twelve fixed full cohorts; no GT injection, seen filtering, or dropped misses.',
        rank_visibility='A/C describes the SFT prompt only. Both fusion variants explicitly use the TIGER score prior.',
        interpretation='Ranking control, not calibrated absolute user-response probabilities.')
    out.mkdir(parents=True, exist_ok=True)
    stable(out / 'recipe.json', recipe)
    stable(out / 'PREPARED.json', dict(schema=SCHEMA + '_prepared', status='PASS',
        recipe_sha256=sha(out / 'recipe.json'), source_sha256=source_identity()))
    return recipe


def verify_recipe(out):
    out = Path(out)
    recipe, seal = read(out / 'recipe.json'), read(out / 'PREPARED.json')
    require(recipe['schema'] == SCHEMA + '_recipe' and seal['status'] == 'PASS' and
            seal['recipe_sha256'] == sha(out / 'recipe.json') and
            recipe['source_sha256'] == seal['source_sha256'] == source_identity(), 'Changed fusion recipe/source')
    require(recipe['coefficient_grid'] == GRID and recipe['temperature'] == 1. and
            recipe['resamples'] == 2000 and recipe['seed'] == 42 and
            recipe['test_labels_for_fitting'] is False and
            len(recipe['specifications']) == 12, 'Changed fixed fusion protocol')
    for name, expected in recipe['evidence_sha256'].items():
        require(sha(name) == expected, 'Changed registered source: ' + name)
    return recipe


def install_guard(paths):
    blocked = tuple(str(Path(p).resolve()) for p in paths)
    def hook(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            value = str(Path(os.fsdecode(args[0])).resolve())
            if any(value == root or value.startswith(root + os.sep) for root in blocked):
                raise PermissionError('Fusion phase forbids supervision/test access: ' + value)
    sys.addaudithook(hook)
    return list(blocked)


def load_cohort(spec, recipe, *, include_rl=False):
    directory = Path(spec['inputs'])
    manifest, marker = core.sealed(directory)
    require(marker['inputs_sha256'] == sha(directory / 'inputs.jsonl') and
            manifest['production_result_eligible'] is True and
            all(manifest[k] == spec[k] for k in ('domain', 'variant', 'split')) and
            manifest['n_questions'] == spec['n'], 'Wrong full fusion input cohort')
    inputs = list(core.rows(directory / 'inputs.jsonl'))
    native_dir = Path(spec['native'])
    nm, _ = core.sealed(native_dir)
    require(manifest['source_evidence']['native/COMPLETE']['path'] == str(native_dir / 'COMPLETE') and
            sha(native_dir / 'COMPLETE') == manifest['source_evidence']['native/COMPLETE']['sha256'] and
            sha(native_dir / 'records.jsonl') == manifest['source_evidence']['native/records.jsonl']['sha256'],
            'Fusion native context/pool provenance changed')
    native = list(core.rows(native_dir / 'records.jsonl'))
    require(len(inputs) == len(native) == spec['n'] and
            len({r['sample_id'] for r in inputs}) == spec['n'], 'Fusion denominator or UID uniqueness differs')
    references = {}
    for role, name in [('sft', 'decider_sft4375')] + ([('rl', 'decider_joint_rl4')] if include_rl else []):
        path = Path(spec[role])
        records, _ = scoring.verify_reference(path, name, inputs, native)
        cfg = read(path / 'run_config.json')
        require(cfg['data'] == spec['native'] and cfg['candidate_unit'] == 'author_semantic_id_group' and
                cfg['metric_supervision_not_read'] is True and cfg['temperature'] == 1. and
                cfg['base']['files_sha256'] == recipe['base_files_sha256'] and
                cfg['data_manifest_sha256'] == sha(native_dir / 'manifest.json') and
                cfg['data_complete_sha256'] == sha(native_dir / 'COMPLETE') and
                cfg['baseline_native_manifest_sha256'] == nm['baseline_native_manifest_sha256'],
                'Reference model/data identity differs')
        require(bool(cfg['source_sha256']), 'Missing historical inference source identity')
        for name, expected in cfg['source_sha256'].items():
            require(sha(ROOT / name) == expected, 'Historical inference source changed: ' + name)
        for row, source in zip(records, native):
            validate_prediction(row, source)
        references[role] = records
    for row in inputs:
        core.gt_free(row)
    for row, source in zip(inputs, native):
        audit = row['audit']
        require(audit['native_record_sha256'] == core.digest(source) and
                audit['candidate_unit'] == source['candidate_unit'] == 'author_semantic_id_group' and
                audit['original_candidate_sids'] == source['candidate_item_ids'] and
                audit['prompt_candidate_sids'] == source['prompt_candidate_item_ids'] and
                audit['original_candidate_scores'] == source['candidate_scores'] and
                audit['prompt_original_ranks'] == source['prompt_original_ranks'] and
                audit['history_kept_count'] == source['history_kept_count'] and
                all(row[k] == source[k] for k in ('sample_id', 'domain', 'user_id', 'split')),
                'Input/native UID, pool, prompt or history differs')
    return inputs, native, references, nm


def load_labels(spec, native_manifest, inputs):
    directory = Path(spec['labels']).resolve()
    manifest, _ = core.sealed(directory)
    require(manifest['schema'] == 'sidreasoner_rerank_labels_v1' and
            manifest['n_questions'] == spec['n'] and
            manifest['native_manifest_sha256'] == native_manifest['baseline_native_manifest_sha256'],
            'Labels belong to another cohort')
    path = (directory / manifest['labels_file']).resolve()
    require(path.is_relative_to(directory) and sha(path) == manifest['labels_sha256'], 'Changed labels')
    labels = list(core.rows(path))
    require(len(labels) == len(inputs), 'Label denominator differs')
    for row, label in zip(inputs, labels):
        require(all(row[k] == label[k] for k in ('sample_id', 'domain', 'user_id', 'split')), 'Label UID/order differs')
    return labels


def fused_record(row, prediction, alpha, coefficient_sha):
    require(alpha in GRID, 'Unregistered fusion coefficient')
    audit = row['audit']
    ids, prompt = audit['original_candidate_sids'], audit['prompt_candidate_sids']
    require(len(ids) == len(set(ids)) == len(prompt) == 10 and set(ids) == set(prompt), 'Invalid fixed SID pool')
    raw = np.asarray(audit['original_candidate_scores'], dtype=np.float64)
    require(raw.shape == (10,) and np.isfinite(raw).all() and
            np.all(raw[:-1] >= raw[1:]), 'Nonfinite or unsorted TIGER scores')
    prior = np.exp(raw - raw.max()); prior /= prior.sum()
    require(prediction['sample_id'] == row['sample_id'] and prediction['prompt_candidate_item_ids'] == prompt,
            'SFT probability/UID/prompt permutation mismatch')
    by_id = dict(zip(prompt, prediction['probabilities']))
    p = np.asarray([by_id[key] for key in ids], dtype=np.float64)
    require(len(prediction['probabilities']) == 10 and np.isfinite(p).all() and
            np.all(p >= 0) and np.all(p <= 1) and abs(float(p.sum()) - 1) < 1e-5, 'Invalid SFT probabilities')
    scores = alpha * p + (1 - alpha) * prior
    order = sorted(range(10), key=lambda j: (-float(scores[j]), j))
    result = dict(schema=SCHEMA + '_prediction', **{k: row[k] for k in ('sample_id', 'domain', 'user_id', 'split', 'variant')},
        alpha=alpha, coefficient_sha256=coefficient_sha,
        input_record_sha256=core.digest(row), sft_record_sha256=core.digest(prediction),
        candidate_sids=ids, sft_probabilities_original_order=p.tolist(),
        tiger_probabilities_original_order=prior.tolist(), fusion_scores_original_order=scores.tolist(),
        reranked_item_ids=[ids[j] for j in order], test_labels_read=False)
    result['record_sha256'] = core.digest(result)
    core.gt_free(result)
    return result


def select_alpha(inputs, predictions, labels):
    require(len(inputs) == len(predictions) == len(labels) > 0, 'Validation denominator differs')
    scores = []
    for alpha in GRID:
        values = [scoring.rank_values(fused_record(row, pred, alpha, 'validation') ['reranked_item_ids'], gold['target_sid'])[4]
                  for row, pred, gold in zip(inputs, predictions, labels)]
        scores.append(float(np.mean(values)))
    best = max(range(len(GRID)), key=lambda j: (scores[j], -j))
    return dict(alpha=GRID[best], validation_ndcg10=scores[best],
                all_validation_scores=[dict(alpha=a, ndcg10=v) for a, v in zip(GRID, scores)],
                n_questions=len(inputs), selection='complete validation NDCG10, earlier grid alpha on exact ties')


def verify_coefficients(out):
    out = Path(out)
    marker = read(out / 'fit/COMPLETE.json')
    require(marker['status'] == 'PASS' and marker['recipe_sha256'] == sha(out / 'recipe.json'), 'Unsealed coefficient fit')
    require(marker['files_sha256']['coefficients.json'] == sha(out / 'fit/coefficients.json'), 'Changed coefficients')
    result = read(out / 'fit/coefficients.json')
    recipe = read(out / 'recipe.json')
    expected = {s['domain'] + '/' + s['variant']: s['n'] for s in recipe['specifications'] if s['split'] == 'validation'}
    require(result['schema'] == SCHEMA + '_coefficients' and
            result['recipe_sha256'] == sha(out / 'recipe.json') and
            result['test_labels_used'] is False and result['validation_only'] is True and
            set(result['coefficients']) == set(expected), 'Coefficient selection used another scope')
    for key, item in result['coefficients'].items():
        scores = item['all_validation_scores']
        require(item['n_questions'] == expected[key] and [v['alpha'] for v in scores] == GRID and
                all(math.isfinite(v['ndcg10']) and 0 <= v['ndcg10'] <= 1 for v in scores),
                'Invalid validation coefficient grid/denominator')
        best = max(range(len(GRID)), key=lambda j: (scores[j]['ndcg10'], -j))
        require(item['alpha'] == GRID[best] and item['validation_ndcg10'] == scores[best]['ndcg10'],
                'Coefficient is not the validation-only optimum/tie rule')
    return result


def fit(out=OUT):
    out = Path(out); recipe = verify_recipe(out)
    if (out / 'fit/COMPLETE.json').exists():
        return verify_coefficients(out)
    test = [s for s in recipe['specifications'] if s['split'] == 'test']
    forbidden = [s[k] for s in test for k in ('inputs', 'native', 'sft', 'rl', 'labels')]
    install_guard(forbidden)
    selected = {}
    for spec in recipe['specifications']:
        if spec['split'] != 'validation':
            continue
        inputs, _, refs, nm = load_cohort(spec, recipe)
        labels = load_labels(spec, nm, inputs)
        selected[spec['domain'] + '/' + spec['variant']] = select_alpha(inputs, refs['sft'], labels)
    value = dict(schema=SCHEMA + '_coefficients', coefficients=selected,
        recipe_sha256=sha(out / 'recipe.json'), test_labels_used=False,
        validation_only=True, historical_test_results_previously_inspected=True)
    stable(out / 'fit/coefficients.json', value)
    stable(out / 'fit/COMPLETE.json', dict(schema=SCHEMA + '_fit_complete', status='PASS',
        recipe_sha256=sha(out / 'recipe.json'), files_sha256={'coefficients.json': sha(out / 'fit/coefficients.json')}))
    return value


def test_spec(recipe, domain, variant):
    found = [s for s in recipe['specifications'] if s['domain'] == domain and s['variant'] == variant and s['split'] == 'test']
    require(len(found) == 1, 'Unregistered fusion test cohort')
    return found[0]


def predict(out=OUT, domain=None, variant=None):
    out = Path(out); recipe = verify_recipe(out); coefs = verify_coefficients(out)
    spec = test_spec(recipe, domain, variant)
    install_guard([s['labels'] for s in recipe['specifications']])
    inputs, _, refs, _ = load_cohort(spec, recipe)
    alpha = coefs['coefficients'][domain + '/' + variant]['alpha']
    coefficient_sha = sha(out / 'fit/coefficients.json')
    destination = out / 'predictions' / domain / variant
    if destination.exists():
        require((destination / 'COMPLETE.json').exists(), 'Partial fusion output requires explicit recovery')
        return verify_predictions(out, recipe, spec, inputs, refs['sft'])
    destination.mkdir(parents=True)
    with (destination / 'predictions.jsonl').open('x') as f:
        for row, pred in zip(inputs, refs['sft']):
            f.write(json.dumps(fused_record(row, pred, alpha, coefficient_sha), ensure_ascii=False, allow_nan=False) + '\n')
        f.flush(); os.fsync(f.fileno())
    stable(destination / 'COMPLETE.json', dict(schema=SCHEMA + '_prediction_complete', status='PASS',
        n_questions=spec['n'], recipe_sha256=sha(out / 'recipe.json'), coefficient_sha256=coefficient_sha,
        test_labels_read=False, files_sha256={'predictions.jsonl': sha(destination / 'predictions.jsonl')}))
    return verify_predictions(out, recipe, spec, inputs, refs['sft'])


def verify_predictions(out, recipe, spec, inputs, sft):
    destination = Path(out) / 'predictions' / spec['domain'] / spec['variant']
    seal = read(destination / 'COMPLETE.json')
    coefs = verify_coefficients(out); coefficient_sha = sha(Path(out) / 'fit/coefficients.json')
    require(seal['status'] == 'PASS' and seal['n_questions'] == spec['n'] and
            seal['recipe_sha256'] == sha(Path(out) / 'recipe.json') and
            seal['coefficient_sha256'] == coefficient_sha and seal['test_labels_read'] is False and
            seal['files_sha256']['predictions.jsonl'] == sha(destination / 'predictions.jsonl'), 'Changed sealed fusion prediction')
    values = list(core.rows(destination / 'predictions.jsonl'))
    require(len(values) == len(inputs) == spec['n'], 'Fusion omitted test rows')
    alpha = coefs['coefficients'][spec['domain'] + '/' + spec['variant']]['alpha']
    for actual, row, pred in zip(values, inputs, sft):
        require(actual == fused_record(row, pred, alpha, coefficient_sha), 'Fusion recipe/UID/pool/score differs')
    return values


def score(out=OUT, domain=None, variant=None):
    out = Path(out); recipe = verify_recipe(out); verify_coefficients(out)
    spec = test_spec(recipe, domain, variant)
    destination = out / 'metrics' / domain / variant
    require(not destination.exists(), 'Fusion scoring outputs are immutable')
    inputs, _, refs, nm = load_cohort(spec, recipe, include_rl=True)
    predictions = verify_predictions(out, recipe, spec, inputs, refs['sft'])
    # Only now may the test supervision be opened in this separate process.
    labels = load_labels(spec, nm, inputs)
    orders = {'tiger': [r['audit']['original_candidate_sids'] for r in inputs],
        'decider_sft4375': [r['reranked_item_ids'] for r in refs['sft']],
        'decider_joint_rl4': [r['reranked_item_ids'] for r in refs['rl']],
        'validation_fusion': [r['reranked_item_ids'] for r in predictions]}
    result, matrices = scoring.metrics_for_orders(orders, labels, recipe['resamples'])
    users = [r['user_id'] for r in labels]
    result.update(schema=SCHEMA + '_metrics', status='PASS', domain=domain, variant=variant,
        alpha=verify_coefficients(out)['coefficients'][domain + '/' + variant]['alpha'],
        recipe_sha256=sha(out / 'recipe.json'), coefficient_sha256=sha(out / 'fit/coefficients.json'),
        prediction_complete_sha256=sha(out / 'predictions' / domain / variant / 'COMPLETE.json'),
        labels_manifest_sha256=sha(Path(spec['labels']) / 'manifest.json'),
        rank_visibility='A/C describes only the SFT prompt; both fused variants use the TIGER score prior.',
        test_labels_opened_after_prediction_verification=True,
        historical_test_results_previously_inspected=True)
    result['fusion_minus_reference'] = {}
    for name in ('decider_sft4375', 'decider_joint_rl4'):
        delta = matrices['validation_fusion'] - matrices[name]
        result['fusion_minus_reference'][name] = dict(
            point={k: float(delta[:, j].mean()) for j, k in enumerate(scoring.KEYS)},
            bootstrap95=scoring.bootstrap_delta(delta, users, recipe['resamples'], recipe['seed']))
    destination.mkdir(parents=True)
    stable(destination / 'metrics.json', result)
    stable(destination / 'COMPLETE.json', dict(schema=SCHEMA + '_score_complete', status='PASS',
        files_sha256={'metrics.json': sha(destination / 'metrics.json')}))
    return result


def report(out=OUT):
    out = Path(out); recipe = verify_recipe(out); coefs = verify_coefficients(out)
    evidence = {str(out / name): sha(out / name) for name in
                ('recipe.json', 'PREPARED.json', 'fit/coefficients.json', 'fit/COMPLETE.json')}
    evidence.update(recipe['source_sha256']); evidence.update(recipe['evidence_sha256'])
    results = {}
    lines = ['# Validation-tuned TIGER / SFT convex fusion', '',
        'All six complete test cohorts retain their natural beam-10 semantic-ID pools, including retrieval misses. '
        'Alpha is selected separately on each complete validation domain and A/C variant, using NDCG@10 and '
        'the fixed grid 0,0.1,...,1. Exact ties keep the earlier grid coefficient. TIGER beam scores use softmax '
        'at temperature 1; SFT option probabilities are mapped back to original candidates before mixing.', '',
        'Historical test results were already inspected before this additional control was designed. '
        'Test supervision is excluded from fitting and inference. This is a post-hoc ranking comparison, '
        'not a fresh unseen benchmark, absolute probability calibration, or causal simulator evaluation.', '',
        '| Domain | Variant | Alpha (SFT) | Model | N | R@1 | R@5 | R@10 | N@5 | N@10 | MRR@10 |',
        '|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for spec in recipe['specifications']:
        if spec['split'] != 'test':
            continue
        key = spec['domain'] + '/' + spec['variant']
        directory = out / 'metrics' / spec['domain'] / spec['variant']
        marker = read(directory / 'COMPLETE.json')
        path = directory / 'metrics.json'
        require(marker['status'] == 'PASS' and marker['files_sha256'] == {'metrics.json': sha(path)}, 'Unsealed fusion metric')
        value = read(path)
        require(value['status'] == 'PASS' and value['n_questions'] == spec['n'] and
                value['domain'] == spec['domain'] and value['variant'] == spec['variant'] and
                value['recipe_sha256'] == sha(out / 'recipe.json') and
                value['coefficient_sha256'] == sha(out / 'fit/coefficients.json') and
                value['alpha'] == coefs['coefficients'][key]['alpha'] and
                value['pool_recall_invariant'] is True, 'Wrong fusion metric cohort/protocol')
        pred_dir = out / 'predictions' / spec['domain'] / spec['variant']
        seal = read(pred_dir / 'COMPLETE.json')
        require(value['prediction_complete_sha256'] == sha(pred_dir / 'COMPLETE.json') and
                seal['files_sha256']['predictions.jsonl'] == sha(pred_dir / 'predictions.jsonl') and
                value['labels_manifest_sha256'] == sha(Path(spec['labels']) / 'manifest.json'), 'Changed prediction or GT evidence')
        for p in (path, directory / 'COMPLETE.json', pred_dir / 'predictions.jsonl', pred_dir / 'COMPLETE.json'):
            evidence[str(p)] = sha(p)
        results[key] = value
        for model, metrics in value['models'].items():
            numbers = ' | '.join(f'{metrics[k]:.6f}' for k in scoring.KEYS)
            lines.append(f"| {spec['domain']} | {spec['variant']} | {value['alpha']:.1f} | {model} | {spec['n']} | {numbers} |")
    require(len(results) == 6, 'Incomplete fusion comparison')
    lines += ['', 'All R@10 values are invariant within each cohort because reranking never changes candidate membership. '
        'A exposes original retrieval ranks in the SFT prompt; C hides them in that prompt. Both fused variants '
        'still explicitly use the TIGER score prior, so neither fused condition is rank-blind. '
        'The same users appear in A and C, so their sample counts '
        'must not be summed as independent observations. SID aliases remain grouped; these are not item-level hits.', '',
        'Paired query-weighted user-cluster 95% bootstrap intervals (2,000 replicates, seed 42) for fusion minus '
        'TIGER, SFT, and joint RL4 are retained in [results.json](results.json). Point gains alone do not establish significance.', '']
    directory = out / 'report'
    stable(directory / 'results.json', dict(schema=SCHEMA + '_report', status='PASS', results=results,
        coefficients=coefs, evidence_sha256=evidence, n_cohorts=6,
        n_unique_test_queries=sum(s['n'] for s in recipe['specifications'] if s['split'] == 'test' and s['variant'] == 'A')))
    path = directory / 'report.md'; rendered = '\n'.join(lines)
    if path.exists():
        require(path.read_text() == rendered, 'Immutable fusion report changed')
    else:
        path.write_text(rendered)
    marker = dict(schema=SCHEMA + '_report_complete', status='PASS', evidence_sha256=evidence,
        files_sha256={n: sha(directory / n) for n in ('results.json', 'report.md')})
    stable(directory / 'COMPLETE.json', marker)
    return marker


def append(out=OUT):
    from append_external_report import append_report
    out = Path(out); verify_recipe(out)
    marker = read(out / 'report/COMPLETE.json')
    require(marker['status'] == 'PASS', 'Fusion report incomplete')
    evidence = dict(marker['evidence_sha256'])
    for name, expected in marker['files_sha256'].items():
        p = (out / 'report' / name).resolve()
        require(p.is_relative_to(out / 'report') and sha(p) == expected, 'Changed fusion report')
        evidence[str(p)] = expected
    evidence[str(out / 'report/COMPLETE.json')] = sha(out / 'report/COMPLETE.json')
    result = append_report(out / 'report/report.md', ANCHOR,
        'TIGER / SFT validation-tuned fusion control', evidence, out / 'append_transaction',
        root=ROOT, allowed_base=BASE)
    stable(out / 'APPENDED.json', dict(status='PASS', anchor=ANCHOR,
        report_complete_sha256=sha(out / 'report/COMPLETE.json'),
        append_audit_sha256=sha(out / 'append_transaction/audit.json')))
    return result


def build_campaign(out, recipe):
    import run_campaign_v2 as scheduler
    out = Path(out)
    python = BASE / 'envs/response/bin/python'
    common = dict(resource='cpu', workdir=str(ROOT), ready_files=[], env={
        'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'PYTHONDONTWRITEBYTECODE': '1'}, max_retries=0)
    stages = []
    def add(key, phase, deps, complete, extra=()):
        stages.append(dict(common, key=key, dependencies=deps, complete_files=[str(complete)],
            argv=list(map(str, [python, '-B', Path(__file__).resolve(), phase, '--out', out, *extra]))))
    add('fit_validation_only', 'fit', [], out / 'fit/COMPLETE.json')
    scores = []
    for spec in recipe['specifications']:
        if spec['split'] != 'test':
            continue
        suffix = spec['domain'] + '_' + spec['variant']
        extra = ('--domain', spec['domain'], '--variant', spec['variant'])
        add('predict_' + suffix, 'predict', ['fit_validation_only'],
            out / 'predictions' / spec['domain'] / spec['variant'] / 'COMPLETE.json', extra)
        add('score_' + suffix, 'score', ['predict_' + suffix],
            out / 'metrics' / spec['domain'] / spec['variant'] / 'COMPLETE.json', extra)
        scores.append('score_' + suffix)
    add('report', 'report', scores, out / 'report/COMPLETE.json')
    add('append_canonical', 'append', ['report'], out / 'APPENDED.json')
    plan = dict(schema=scheduler.SCHEMA, source_root=str(ROOT), gpu_ids=[0, 3, 6, 7],
        source_sha256=source_identity(), stages=stages,
        protocol=dict(schema=SCHEMA, recipe_sha256=sha(out / 'recipe.json'),
            gpu_work=False, original_experiments_modified=False, tuning_supervision='validation only'))
    scheduler.validate_plan(plan)
    return plan


def register(out=OUT):
    out = Path(out); recipe = verify_recipe(out)
    plan = build_campaign(out, recipe)
    stable(out / 'plan.json', plan)
    marker = dict(status='PASS', plan_sha256=sha(out / 'plan.json'), n_stages=len(plan['stages']))
    stable(out / 'REGISTERED.json', marker)
    return marker


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'register', 'fit', 'predict', 'score', 'report', 'append'))
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--domain', choices=core.DOMAINS)
    parser.add_argument('--variant', choices=('A', 'C'))
    args = parser.parse_args(argv)
    if args.phase in ('prepare', 'register', 'fit', 'report', 'append'):
        value = globals()[args.phase](args.out)
    else:
        require(args.domain is not None and args.variant is not None, 'Need one fixed domain/A/C cohort')
        value = globals()[args.phase](args.out, args.domain, args.variant)
    print(json.dumps({'phase': args.phase, 'status': 'PASS',
        'n_questions': value.get('n_questions') if isinstance(value, dict) else len(value)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
