#!/usr/bin/env python3
"""Paired complete-cohort comparisons, with no test-based checkpoint selection."""
from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
from report_sidreasoner_domain_rl_rank_curriculum import (
    DOMAINS, TEST_COUNTS, VAL_COUNTS, Evidence, METRICS, paired, rank_values, read, rows,
)

ARMS = ('tiltsoft', 'tilt01', 'uniform', 'current')
OOD_METRICS = ('accuracy', 'macro_f1', 'expected_pearson', 'expected_spearman',
               'top_label_ece_15bins', 'nll')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _sealed(directory, evidence):
    marker = evidence.seal(directory)
    require({'metrics.json'} <= set(marker['files_sha256']), 'Unbound metric artifact')
    metadata = read(directory / 'metrics.json')
    require(metadata.get('status') == 'PASS', 'Metric artifact did not pass')
    return metadata


def _ranking(directory, domain, arm, epoch, split, evidence):
    metadata = _sealed(directory, evidence)
    expected_arm = metadata.get('arm') in ('sft', 'tiltsoft') if epoch == 0 else metadata.get('arm') == arm
    require(metadata.get('domain') == domain and expected_arm
            and metadata.get('epoch') == epoch and metadata.get('split') == split
            and metadata.get('rank_hint_variant') == 'C'
            and metadata.get('inference_variant') == 'rank_hint_curriculum_v1'
            and metadata.get('policy') == ('sft4375' if epoch == 0 else 'independent_domain_tiger_prior'),
            'Metric stage identity differs')
    require('per_query.jsonl' in read(directory / 'COMPLETE')['files_sha256'], 'Unbound per-query metrics')
    inference = directory.parent / 'COMPLETE'
    require(inference.is_file(), 'Missing sealed inference stage')
    require(isinstance(metadata.get('evaluation_complete_sha256'), str)
            and len(metadata['evaluation_complete_sha256']) == 64, 'Missing inference seal identity')
    evidence.bind(inference, metadata.get('evaluation_complete_sha256'))
    records = list(rows(directory / 'per_query.jsonl'))
    count = (TEST_COUNTS if split == 'test' else VAL_COUNTS)[domain]
    indexed = {r['sample_id']: r for r in records}
    expected_ids = {f'{domain}:{split}:{i:08d}' for i in range(count)}
    require(len(records) == len(indexed) == count == metadata.get('n_questions')
            and set(indexed) == expected_ids, 'Incomplete, duplicate or extra domain cohort')
    for row in records:
        require(row.get('domain') == domain and row.get('split') == split
                and isinstance(row.get('user_id'), str) and isinstance(row.get('target_sid'), str),
                'Per-query domain/user/GT identity differs')
        natural, reranked = row['candidate_sids'], row['reranked_sids']
        require(len(natural) == len(set(natural)) == len(reranked) == 10
                and set(natural) == set(reranked), 'Natural candidate pool changed')
        for method, candidates in (('tiger', natural), ('decider', reranked)):
            rank = candidates.index(row['target_sid']) + 1 if row['target_sid'] in candidates else None
            truth = rank_values(rank)
            require(row[method].get('gt_rank') == rank and all(
                math.isclose(row[method].get(key, math.nan), truth[key], abs_tol=1e-12, rel_tol=0.)
                for key in METRICS if key != 'pool_recall'), 'Per-query metric differs from actual GT rank')
    return indexed


def _join_rankings(data, domain, split):
    anchor = data['sft']
    identity = ('sample_id', 'domain', 'user_id', 'split', 'target_sid',
                'target_group_size', 'candidate_sids')
    require(all(set(value) == set(anchor) for value in data.values()), 'Compared sample IDs differ')
    result = []
    for sample_id in sorted(anchor):
        first = anchor[sample_id]
        combined = {key: first[key] for key in ('sample_id', 'domain', 'user_id')}
        combined['models'] = {}
        for arm, records in data.items():
            row = records[sample_id]
            require(all(row.get(key) == first.get(key) for key in identity),
                    f'Paired {domain}/{split} user, GT or candidate pool differs')
            require(row['tiger'] == first['tiger'], 'Compared TIGER recall differs')
            combined['models'][arm] = {**row['decider'], 'pool_recall': row['decider']['recall_at_10']}
        combined['models']['tiger'] = {**first['tiger'], 'pool_recall': first['tiger']['recall_at_10']}
        result.append(combined)
    return result


def _ood_comparison(stages, baseline, domain, epoch, kind, evidence):
    from evaluate_sidreasoner_tiger_prior_ood import validate_completion
    results = {}
    for arm, directory in {**stages, 'sft': baseline}.items():
        metadata = _sealed(directory, evidence)
        config = metadata['config']
        validate_completion(directory, config)
        require(config.get('kind') == kind and config.get('epoch') == (0 if arm == 'sft' else epoch),
                'OOD kind/epoch differs')
        if arm != 'sft':
            require(config.get('domain_trained') == domain and config.get('arm') == arm,
                    'OOD training domain/arm differs')
        results[arm] = metadata
    reference = results['sft']
    cohort_fields = ('cache_manifest_sha256', 'n_questions', 'temperature', 'base_files_sha256')
    for result in results.values():
        require(all(result['config'].get(key) == reference['config'].get(key) for key in cohort_fields)
                and set(result['tasks']) == set(reference['tasks']), 'OOD compared cohort/base/task identities differ')
    tasks = {}
    for task, anchor in reference['tasks'].items():
        require(all(result['tasks'][task]['n_questions'] == anchor['n_questions']
                    and result['tasks'][task].get('domain') == anchor.get('domain')
                    and result['tasks'][task].get('task') == anchor.get('task')
                    and [(r['option'], r['value'], r['support']) for r in result['tasks'][task]['per_class']]
                    == [(r['option'], r['value'], r['support']) for r in anchor['per_class']]
                    for result in results.values()), 'OOD class/task supports differ')
        comparisons = {}
        for arm in ('uniform', 'tilt01', 'current', 'sft'):
            left, right = results[arm]['tasks'][task], results['tiltsoft']['tasks'][task]
            comparisons['tiltsoft_minus_' + arm] = {
                key: None if left.get(key) is None or right.get(key) is None else right[key] - left[key]
                for key in OOD_METRICS}
        tasks[task] = {'n_questions': anchor['n_questions'], 'comparisons': comparisons}
    return {'status': 'PASS', 'tasks': tasks, 'uncertainty': 'Point differences only; no significance claim.'}


def build_comparisons(out, resamples=1000, seed=20261018):
    """Read immutable stages and return comparisons/evidence; do not write files."""
    require(type(resamples) is int and resamples >= 20, 'Bootstrap requires >=20 resamples')
    out = Path(out).resolve()
    evidence = Evidence()
    result = {'schema': 'sidreasoner_tiger_prior_comparisons_v1', 'status': 'interim',
              'in_domain': {}, 'ood': {}, 'pending': [], 'evidence_sha256': evidence.files,
              'bootstrap': {'resamples': resamples, 'seed': seed, 'unit': '(domain,user_id)'},
              'caveats': ['Fixed epochs; no OOD/test model selection.',
                          'Exploratory intervals are not corrected for multiple comparisons.',
                          'OOD differences are descriptive and have no significance claim.']}
    for epoch in (1, 2, 3):
        for split in ('validation', 'test'):
            paths = {(domain, arm): out / 'eval' / domain / arm / 'C' / f'epoch{0 if arm == "sft" else epoch}' / split / 'metrics'
                     for domain in DOMAINS for arm in (*ARMS, 'sft')}
            missing = [str(path.relative_to(out)) for path in paths.values() if not (path / 'COMPLETE').is_file()]
            if missing:
                result['pending'].append({'scope': f'in_domain/epoch{epoch}/{split}', 'missing': missing})
                continue
            combined = []
            for domain in DOMAINS:
                data = {arm: _ranking(paths[domain, arm], domain, arm, 0 if arm == 'sft' else epoch, split, evidence)
                        for arm in (*ARMS, 'sft')}
                combined.extend(_join_rankings(data, domain, split))
            comparisons = {'tiltsoft_minus_' + arm: paired(combined, arm, 'tiltsoft', resamples=resamples, seed=seed)
                           for arm in ('current', 'uniform', 'tilt01', 'sft', 'tiger')}
            result['in_domain'].setdefault(f'epoch{epoch}', {})[split] = {
                'status': 'PASS', 'n_questions': len(combined), 'variant': 'C', 'comparisons': comparisons}
        for domain in DOMAINS:
            for kind in ('rating', 'usersim'):
                baseline = out / 'ood_baseline' / kind
                stages = {arm: out / 'ood' / domain / arm / f'epoch{epoch}' / kind for arm in ARMS}
                missing = [str(path.relative_to(out)) for path in (*stages.values(), baseline)
                           if not (path / 'COMPLETE').is_file()]
                if missing:
                    result['pending'].append({'scope': f'ood/{domain}/epoch{epoch}/{kind}', 'missing': missing})
                    continue
                result['ood'].setdefault(domain, {}).setdefault(f'epoch{epoch}', {})[kind] = _ood_comparison(
                    stages, baseline, domain, epoch, kind, evidence)
    if not result['pending']:
        result['status'] = 'PASS'
    return result
