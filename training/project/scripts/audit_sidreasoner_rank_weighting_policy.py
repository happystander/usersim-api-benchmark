#!/usr/bin/env python3
"""Seal sample weighting and CPU-audit six immutable natural rank-hint cohorts."""
from __future__ import annotations
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'vendor/decider')]
from decider_usersim.amazon_natural_rerank import NaturalRerankDataset, canonical, digest, require
from decider_usersim.sidreasoner_domain_rl_rank_data import TrainingDataset, TRAIN_COUNTS, FILES
from decider_usersim.sidreasoner_rank_hint import RankHintDataset, validate_paired_cache, SOURCE_FILES as HINT_SOURCES
from decider_usersim.sidreasoner_domain_rl_var_k_data import rows

OUT = ROOT / 'runs/sidreasoner_domain_rl_rank_3ep_20261016'
TRAIN = ROOT / 'data/processed/sidreasoner_domain_rl_rank_3ep_20261016/train'
HINT = ROOT / 'data/processed/sidreasoner_rank_hint_20261016'
ORIGINAL = ROOT / 'runs/sidreasoner_tiger_decider_20261015'
COUNTS = {'amazon_industrial': {'validation': 4532, 'test': 4533},
          'amazon_games': {'validation': 6142, 'test': 6142},
          'amazon_office': {'validation': 4866, 'test': 4866}}


def atomic_new(path, value):
    content = canonical(value) + b'\n'
    require(not path.exists() or path.read_bytes() == content, 'Refuse changing sealed audit: ' + str(path))
    if not path.exists():
        temp = path.with_suffix(path.suffix + '.tmp'); temp.write_bytes(content); temp.replace(path)


def file_proof(path):
    path = Path(path)
    return {'file': str(path.relative_to(ROOT)), 'bytes': path.stat().st_size, 'sha256': digest(path)}


def main():
    prepared = json.loads((OUT / 'TRAIN_PREPARED.json').read_text())
    require(prepared['status'] == 'PASS' and prepared['n_questions'] == sum(TRAIN_COUNTS.values()),
            'Training data incomplete')
    audits = json.loads((OUT / 'candidate_rank_label_audit_detailed.json').read_text())
    source_names = set(prepared['source_sha256']) | set(HINT_SOURCES) | {
        'scripts/audit_sidreasoner_rank_weighting_policy.py'}
    sources = {name: digest(ROOT / name) for name in sorted(source_names)}
    for name, expected in prepared['source_sha256'].items():
        require(sources[name] == expected, 'Frozen training preparation source changed')
    domains = {}; runtime = []; provenance = []
    for domain, count in TRAIN_COUNTS.items():
        directory = TRAIN / domain; dataset = TrainingDataset(directory)
        require(len(dataset) == count, 'Incomplete domain cache')
        records = list(rows(directory / 'records.jsonl'))
        groups = {'natural': Counter(), 'injected': Counter()}
        for label, record in zip(dataset.rows, records):
            require(type(label.get('gt_injected')) is bool, 'Missing audited injection boolean')
            group = groups['injected' if label['gt_injected'] else 'natural']
            group['n'] += 1
            rank = record['candidate_tiger_ranks'][record['candidate_item_ids'].index(label['target_sid'])]
            require(rank == label['target_tiger_rank'], 'Separate label-rank diagnostic changed')
            group['last_rank_n'] += rank == label['n_options']
        natural, injected = groups['natural'], groups['injected']
        old = audits['domains'][domain]
        require(natural['n'] == old['natural_gt_in_pool']['n']
                and injected['n'] == old['injected_gt']['n']
                and natural['last_rank_n'] == old['natural_gt_in_pool']['last_rank_n']
                and injected['last_rank_n'] == old['injected_gt']['last_rank_n'],
                'Weighted statistics differ from separately sealed rank diagnostic')
        effective = natural['n'] + .1 * injected['n']
        domains[domain] = {'n_questions': count, 'n_natural': natural['n'], 'n_injected': injected['n'],
            'n_natural_last_rank': natural['last_rank_n'], 'n_injected_last_rank': injected['last_rank_n'],
            'sum_weights_full_epoch': effective,
            'effective_injection_mass': .1 * injected['n'] / effective,
            'effective_last_rank_label_fraction': (natural['last_rank_n'] + .1 * injected['last_rank_n']) / effective,
            'unweighted_last_rank_label_fraction': (natural['last_rank_n'] + injected['last_rank_n']) / count,
            'train_manifest_sha256': digest(directory / 'manifest.json'),
            'train_complete_sha256': digest(directory / 'COMPLETE'),
            'labels_sha256': digest(directory / 'labels.jsonl'),
            'rank_source_sha256': dataset.manifest['rank_source_sha256']}
        for name in (*FILES.values(), 'manifest.json', 'COMPLETE'):
            runtime.append(file_proof(directory / name))
        for name in ('score_manifest.json', 'COMPLETE', 'predictions.jsonl'):
            provenance.append(file_proof(OUT / 'candidate_scores/train' / domain / name))
    policy = {'schema': 'sidreasoner_domain_rl_rank_weighting_policy_v1', 'status': 'PASS',
        'n_questions': sum(TRAIN_COUNTS.values()), 'natural_weight': 1.0, 'injected_weight': .1,
        'weight_source': 'sealed_training_labels.gt_injected_boolean',
        'weight_formula': '0.1 if label.gt_injected is True else 1.0',
        'normalization': 'sum_weights_per_global_optimizer_batch',
        'objective_revision': 'rank_full_train_natural1_injected0p1_v1',
        'sample_weighting': {'natural': 1.0, 'injected': .1,
            'normalization': 'sum_weights_per_global_optimizer_batch',
            'applies_to': ['expected_reward_loss', 'ce', 'kl'],
            'assignment': 'sealed_training_label_gt_injected'},
        'loss_formula': 'sum_i w_i*(0.8*(1-p_gt_i)+0.2*(-log(p_gt_i))+0.001*KL_i)/sum_i(w_i)',
        'weighted_terms': ['expected_reward_loss', 'cross_entropy_loss', 'forward_kl_loss'],
        'training_cache_unchanged': True, 'all_official_train_rows_preserved': True,
        'rendered_in_prompt': False, 'native_token_ids_unchanged': True,
        'injection_flag_allowed_use': 'loss_sample_weight_only_never_prompt_or_inference',
        'not_derived_from': ['tiger_rank', 'gold_option_position', 'tiger_score', 'model_probability'],
        'validation_test_weighting': 'unweighted_all_official_natural_rows_no_gt_insertion',
        'prepare_marker_sha256': digest(OUT / 'TRAIN_PREPARED.json'),
        'separate_rank_label_audit_sha256': digest(OUT / 'candidate_rank_label_audit_detailed.json'),
        'domains': domains, 'source_sha256': sources}
    atomic_new(OUT / 'weighting_policy.json', policy)
    evals = {}
    for split in ('validation', 'test'):
        for domain in TRAIN_COUNTS:
            directory = HINT / split / domain
            baseline_dir = (ROOT / 'data/processed/sidreasoner_domain_rl_var_k_20261016/validation' / domain
                            if split == 'validation' else ORIGINAL / 'native/test' / domain)
            baseline = NaturalRerankDataset(baseline_dir); hinted = RankHintDataset(directory)
            paired = validate_paired_cache(baseline, hinted)
            require(len(hinted) == COUNTS[domain][split] and paired['status'] == 'PASS', 'Incomplete eval cohort')
            label_dir = (ROOT / 'data/processed/sidreasoner_domain_rl_var_k_20261016/labels/validation' / domain
                         if split == 'validation' else ORIGINAL / 'labels/test' / domain)
            label_manifest = json.loads((label_dir / 'manifest.json').read_text())
            label_seal = json.loads((label_dir / 'COMPLETE').read_text())
            require(label_seal['status'] == 'PASS'
                    and label_seal['manifest_sha256'] == digest(label_dir / 'manifest.json')
                    and label_manifest['labels_sha256'] == digest(label_dir / 'labels.jsonl')
                    and label_manifest['native_manifest_sha256'] == digest(baseline_dir / 'manifest.json'),
                    'Independent eval labels do not bind unchanged natural cohort')
            labels = list(rows(label_dir / 'labels.jsonl'))
            require(len(labels) == len(hinted), 'Missing independent eval labels')
            target_in_pool = 0
            for index, (record, label) in enumerate(zip(hinted.rows, labels)):
                require(record['sample_id'] == label['sample_id'] == f'{domain}:{split}:{index:08d}'
                        and record['n_options'] == 10 and record['requested_k'] == 10
                        and record['candidate_scores'] == sorted(record['candidate_scores'], reverse=True)
                        and record['prompt_original_ranks'] == [record['candidate_item_ids'].index(sid) + 1
                            for sid in record['prompt_candidate_item_ids']], 'Natural cohort/rank/shuffle identity changed')
                require(hinted[index]['nopts'] == [10], 'Invalid native evaluation tokens')
                target_in_pool += label['target_sid'] in record['candidate_item_ids']
            evals[f'{domain}/{split}'] = {'status': 'PASS', 'n_questions': len(hinted),
                'manifest_sha256': digest(directory / 'manifest.json'), 'complete_sha256': digest(directory / 'COMPLETE'),
                'native_files_sha256': {key: spec['sha256'] for key, spec in hinted.manifest['files'].items()},
                'baseline_manifest_sha256': digest(baseline_dir / 'manifest.json'),
                'baseline_complete_sha256': digest(baseline_dir / 'COMPLETE'),
                'unchanged_fields_sha256': paired['unchanged_fields_sha256'],
                'independent_labels_manifest_sha256': digest(label_dir / 'manifest.json'),
                'independent_labels_sha256': digest(label_dir / 'labels.jsonl'),
                'natural_target_in_pool': target_in_pool, 'gt_insertion': False,
                'sample_weighting': False, 'full_official_rows_preserved': True}
            for spec in hinted.manifest['files'].values(): runtime.append(file_proof(directory / spec['file']))
            for name in ('manifest.json', 'COMPLETE'): runtime.append(file_proof(directory / name))
            for name in ('manifest.json', 'COMPLETE', 'labels.jsonl'): runtime.append(file_proof(label_dir / name))
    audit = {'schema': 'sidreasoner_rank_natural_eval_cpu_audit_v1', 'status': 'PASS',
        'n_cohorts': 6, 'n_questions': sum(value['n_questions'] for value in evals.values()),
        'cohorts': evals, 'source_sha256': sources, 'gpu_started': False}
    atomic_new(OUT / 'natural_rank_hint_eval_audit.json', audit)
    for name in ('TRAIN_PREPARED.json', 'weighting_policy.json', 'candidate_rank_label_audit_detailed.json',
                 'natural_rank_hint_eval_audit.json'):
        runtime.append(file_proof(OUT / name))
    dependencies = {'schema': 'sidreasoner_rank_frozen_data_dependencies_v1', 'status': 'PASS',
        'path_semantics': 'ROOT-relative proof identifiers; relocate root on deployment',
        'runtime_required_files': runtime,
        'build_provenance_only_files': provenance,
        'source_sha256': sources,
        'note': 'Old varK cache and author/TIGER corpus are already sealed build inputs, not required again by GPU training; keep local evidence. Model/SFT/runtime source closure is supplied by trainer and deployer.'}
    atomic_new(OUT / 'deployment_data_dependencies.json', dependencies)
    print(json.dumps({'status': 'PASS', 'weighting_policy_sha256': digest(OUT / 'weighting_policy.json'),
        'natural_eval_audit_sha256': digest(OUT / 'natural_rank_hint_eval_audit.json'),
        'deployment_dependencies_sha256': digest(OUT / 'deployment_data_dependencies.json'),
        'domains': {domain: {key: value[key] for key in ('n_natural', 'n_injected', 'effective_injection_mass',
            'effective_last_rank_label_fraction')} for domain, value in domains.items()},
        'n_eval_questions': audit['n_questions']}), flush=True)


if __name__ == '__main__': main()
