#!/usr/bin/env python3
"""Fixed A/B/C natural Top-10 evaluation of three-epoch rank-hint curriculum RL."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
from decider_usersim.amazon_natural_rerank import canonical, digest, require

SCHEMA = 'sidreasoner_domain_rl_rank_curriculum_report_v6'
CONFIG_SCHEMA = 'sidreasoner_domain_rl_rank_curriculum_report_config_v6'
OBJECTIVE_REVISION = 'rank_full_train_natural1_injected0p1_v1'
SAMPLE_WEIGHTING = {
    'natural': 1.0, 'injected': 0.1,
    'normalization': 'sum_weights_per_global_optimizer_batch',
    'applies_to': ['expected_reward_loss', 'ce', 'kl'],
    'assignment': 'sealed_training_label_gt_injected',
}
DOMAINS = ('amazon_industrial', 'amazon_games', 'amazon_office')
TRAIN_COUNTS = dict(zip(DOMAINS, (36259, 49133, 38924)))
TEST_COUNTS = dict(zip(DOMAINS, (4533, 6142, 4866)))
VAL_COUNTS = dict(zip(DOMAINS, (4532, 6142, 4866)))
VARIANTS = ('A', 'B', 'C')
CURRICULUM_REVISION = 'rank_hint_abc_curriculum_v1'
CURRICULUM = {'1': {'A': .8, 'B': .1, 'C': .1}, '2': {'A': .4, 'B': .3, 'C': .3}, '3': {'A': 0., 'B': .3, 'C': .7}}
EPOCHS = (1, 2, 3)
EVALUATED_EPOCHS = (0, *EPOCHS)
BASE_METHODS = ('tiger', 'sft4375')
NEW_METHODS = tuple('domain_rl_rank_epoch' + str(epoch) for epoch in EPOCHS)
EVALUATED_METHODS = ('sft4375', *NEW_METHODS)
METHODS = ('tiger', *EVALUATED_METHODS)
METRICS = ('recall_at_1', 'recall_at_5', 'recall_at_10', 'ndcg_at_5', 'ndcg_at_10', 'mrr_at_10', 'pool_recall')
SOURCES = ('scripts/report_sidreasoner_domain_rl_rank_curriculum.py', 'scripts/evaluate_sidreasoner_domain_rl_rank_curriculum.py',
           'scripts/train_sidreasoner_domain_rl_rank_curriculum.py', 'src/decider_usersim/sidreasoner_domain_rl_rank_curriculum.py',
           'src/decider_usersim/sidreasoner_domain_rl.py',
           'src/decider_usersim/sidreasoner_domain_rl_kl.py',
           'src/decider_usersim/sidreasoner_rank_curriculum_data.py')
K_VALUES = tuple(range(8, 15))


RANK_PROVENANCE = {
    'rank_hint_gt_blind': True,
    'rendered_retrieval_scores': False,
    'rank_hint_template': ' | TIGER retrieval rank: {rank} of {k}',
    'rank_signal_source': 'selected_tiger_full_vocab_sid_plus_eos_teacher_forcing_within_current_candidate_pool',
    'rank_signal_gt_blind': True,
    'candidate_pool_shuffle_unchanged': True,
}


def verify_rank_provenance(value):
    require(all(value.get(key) == expected for key, expected in RANK_PROVENANCE.items()),
            'Real GT-blind TIGER rank signal provenance changed')


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            require(bool(line.strip()), 'Blank JSONL row')
            yield json.loads(line)


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_bytes(canonical(value) + b'\n'); temp.replace(path)


class Evidence:
    def __init__(self):
        self.files = {}

    def bind(self, path, expected=None):
        path = Path(path).resolve(); key = str(path)
        if key not in self.files:
            self.files[key] = digest(path)
        actual = self.files[key]
        require(expected is None or actual == expected, 'Changed report evidence: ' + key)
        return actual

    def seal(self, directory):
        directory = Path(directory).resolve(); complete = read(directory / 'COMPLETE')
        self.bind(directory / 'COMPLETE')
        require(complete.get('status') == 'PASS' and complete.get('files_sha256'), 'Incomplete report input')
        for name, expected in complete['files_sha256'].items():
            path = (directory / name).resolve()
            require(not Path(name).is_absolute() and path.is_relative_to(directory), 'Completion file escaped artifact')
            self.bind(path, expected)
        return complete


def rank_values(rank):
    require(rank is None or type(rank) is int and 1 <= rank <= 10, 'Invalid GT SID rank')
    hit = rank is not None
    return {'gt_sid_rank': rank, 'recall_at_1': int(hit and rank <= 1),
            'recall_at_5': int(hit and rank <= 5), 'recall_at_10': int(hit),
            'ndcg_at_5': 1 / math.log2(rank + 1) if hit and rank <= 5 else 0.,
            'ndcg_at_10': 1 / math.log2(rank + 1) if hit else 0.,
            'mrr_at_10': 1 / rank if hit else 0., 'pool_recall': int(hit)}


def verify_metrics(values):
    computed = rank_values(values['gt_sid_rank'])
    for name in METRICS:
        require(name in values and math.isclose(values[name], computed[name], rel_tol=0., abs_tol=1e-12),
                'Published metric differs from the actual GT SID rank: ' + name)
    return computed


def index_unique(records, label):
    indexed = {}
    for row in records:
        require(row['sample_id'] not in indexed, 'Duplicate sample_id in ' + label)
        indexed[row['sample_id']] = row
    return indexed


def normalize_k_counts(value):
    require(isinstance(value, dict) and set(value) <= {str(k) for k in K_VALUES}
            and all(type(n) is int and n >= 0 for n in value.values()), 'Invalid candidate-K distribution')
    return {str(k): value.get(str(k), 0) for k in K_VALUES}


def training_k_audit(train):
    """Recompute option-count and injection distributions from native arrays.

    This operates on the independently validated native loader, then additionally
    checks the top-14 -> top-K prefix and the label-dependent replacement event.
    It does not infer K or injection frequency from a declared manifest alone.
    """
    manifest = train.manifest
    require(manifest.get('schema') == 'sidreasoner_domain_rl_rank_curriculum_train_v1'
            and manifest.get('candidate_k_range') == [8, 14]
            and manifest.get('source_natural_pool_size') == 14
            and manifest.get('candidate_k_policy')
            == 'sample_id_seeded_uniform_integer_gt_independent_draw_once_before_truncation',
            'Training did not use GT-independent random K in the requested 8..14 range')
    verify_rank_provenance(manifest)
    nopts, golds = np.asarray(train.nopts), np.asarray(train.golds)
    require(nopts.ndim == golds.ndim == 1 and len(nopts) == len(golds) == len(train.rows) == len(train)
            and np.issubdtype(nopts.dtype, np.integer) and np.issubdtype(golds.dtype, np.integer)
            and np.all((8 <= nopts) & (nopts <= 14)) and np.all((0 <= golds) & (golds < nopts)),
            'Native K/gold arrays violate the requested candidate range')
    counts, injected, natural, positions, all_positions = Counter(), Counter(), Counter(), {}, Counter()
    for index, label in enumerate(train.rows):
        k, gold = int(nopts[index]), int(golds[index]); key = str(k)
        source = label.get('source_top14_sids'); prefix = label.get('natural_candidate_sids')
        target = label.get('target_sid'); missing = target not in prefix if isinstance(prefix, list) else None
        require(label.get('n_options') == k and label.get('correct_index') == gold
                and isinstance(source, list) and len(source) == len(set(source)) == 14
                and isinstance(prefix, list) and prefix == source[:k]
                and isinstance(target, str) and type(label.get('gt_injected')) is bool
                and label['gt_injected'] is missing and label.get('natural_target_in_pool') is (not missing),
                'Per-row K, natural prefix, native gold or GT insertion audit differs')
        counts[key] += 1; injected[key] += int(missing); natural[key] += int(not missing)
        positions.setdefault(key, Counter())[str(gold)] += 1; all_positions[str(gold)] += 1
    computed = normalize_k_counts(dict(counts))
    require(len(train) < len(K_VALUES) or all(computed.values()),
            'Production training must contain every requested K, not fixed ten options')
    inserted = normalize_k_counts(dict(injected)); hits = normalize_k_counts(dict(natural))
    declared_positions = manifest.get('gold_positions_by_k', {})
    require(normalize_k_counts(manifest.get('k_counts')) == computed
            and normalize_k_counts(manifest.get('injected_counts_by_k')) == inserted
            and set(declared_positions) <= set(computed)
            and {str(k): dict(positions.get(str(k), {})) for k in K_VALUES}
                == {str(k): declared_positions.get(str(k), {}) for k in K_VALUES}
            and manifest.get('gt_injected_count') == sum(inserted.values())
            and manifest.get('natural_gt_in_pool_count') == sum(hits.values())
            and manifest.get('gold_position_counts') == dict(all_positions),
            'Manifest K/injection/gold-position statistics differ from actual native arrays and labels')
    return {'candidate_k_range': [8, 14], 'source_natural_pool_size': 14,
            'candidate_k_policy': manifest['candidate_k_policy'], 'k_counts': computed,
            'k_fractions': {key: n / len(train) for key, n in computed.items()},
            'injected_counts_by_k': inserted, 'natural_gt_in_pool_counts_by_k': hits,
            'injected_fractions_by_k': {key: inserted[key] / n if n else None for key, n in computed.items()},
            'gold_positions_by_k': {str(k): dict(positions.get(str(k), {})) for k in K_VALUES},
            'verified_against_native_nopts': True}


def verify_training_recipe(config, domain, epoch):
    """Reject mixed-domain, old-RL, stale-loss and incomplete-epoch identities."""
    from train_sidreasoner_domain_rl_rank_curriculum import INIT_PINS, STAGE
    n = TRAIN_COUNTS[domain]; steps = math.ceil(n / 48)
    require(config.get('stage') == STAGE and config.get('schema') == 'sidreasoner_domain_rl_rank_curriculum_run_v6'
            and config.get('domain') == domain and config.get('n_train') == n
            and config.get('epochs') == 3 and config.get('global_batch') == 48
            and config.get('updates_per_epoch') == steps and config.get('total_updates') == 3 * steps,
            'Compared RL did not fit this entire author train domain independently')
    require(config.get('objective') == '0.8*(1-p_GT) + 0.2*CE + 0.001*KL(policy||SFT4375)'
            and config.get('reward_weight') == .8 and config.get('ce_weight') == .2
            and config.get('kl_weight') == .001 and config.get('reference_policy') == 'sft4375'
            and config.get('reference_identity') == {'files_sha256': INIT_PINS, 'frozen': True,
                'temperature': 1., 'mode': 'separate_frozen_gpu_model'}
            and config.get('reward_range') == [0, 1] and config.get('advantage_whitening') is False,
            'Compared RL used a different reward/CE/KL recipe')
    require(config.get('init_adapter_identity', {}).get('files_sha256') == INIT_PINS
            and config.get('init_adapter_identity', {}).get('transfer') == 'weights_only'
            and config.get('lora_r') == 16 and config.get('lora_alpha') == 32,
            'Compared RL did not independently initialize from the clean SFT4375 adapter')
    require(config.get('candidate_k_range') == [8, 14]
            and config.get('candidate_k_policy') == 'per_example_K_seeded_uniform'
            and config.get('source_natural_pool_size') == 14 and 'candidate_count' not in config
            and sum(normalize_k_counts(config.get('k_counts')).values()) == n,
            'Compared RL did not train with the complete variable-K 8..14 dataset')
    require(epoch in EPOCHS, 'Expected completed epoch 1, 2 or 3')
    verify_rank_provenance(config)
    require(config.get('curriculum_schedule') == CURRICULUM and config.get('rank_hint_gt_blind') is True
            and config.get('curriculum_revision') == CURRICULUM_REVISION
            and config.get('partial_rank_keep_probability') == .5
            and config.get('primary_evaluation_variant') == 'C'
            and config.get('reference_prompt') == 'exact_same_sealed_rank_mask_as_policy',
            'Compared RL did not use the frozen rank curriculum')
    require(config.get('objective_revision') == OBJECTIVE_REVISION
            and config.get('sample_weighting') == SAMPLE_WEIGHTING
            and config.get('reduction') == 'sample_weighted_question_mean',
            'Compared RL did not use the full-data weighted objective revision')
    return config


def candidate_orders(row):
    natural = row.get('candidate_sids', row.get('candidate_item_ids'))
    reranked = row.get('reranked_sids', row.get('reranked_item_ids'))
    require(isinstance(natural, list) and isinstance(reranked, list)
            and len(natural) == len(set(natural)) == len(reranked) == 10
            and set(natural) == set(reranked), 'Inference changed its natural Top-10 candidate pool')
    return natural, reranked


def validate_inference_row(row, *, domain, split, index):
    require(row.get('domain') == domain and row.get('split') == split
            and row.get('sample_id') == f'{domain}:{split}:{index:08d}'
            and isinstance(row.get('user_id'), str) and isinstance(row.get('target_sid'), str),
            'Evaluation row has wrong domain, split, identity or order')
    natural, reranked = candidate_orders(row)
    target = row['target_sid']
    rank = reranked.index(target) + 1 if target in reranked else None
    require(row.get('gt_sid_rank') == rank, 'Evaluation rank differs from the actual sorted SID list')
    require(not row.get('gt_injected', False), 'Metric input injected a test/validation GT')
    return rank_values(rank), rank_values(natural.index(target) + 1 if target in natural else None)


def method_for_epoch(epoch):
    require(epoch in EVALUATED_EPOCHS, 'Unknown compared epoch')
    return 'sft4375' if epoch == 0 else f'domain_rl_rank_epoch{epoch}'


def join_domain(domain, split, epoch_rows):
    """Require the exact same author rows, natural pool and order for all four policies."""
    expected = TEST_COUNTS[domain] if split == 'test' else VAL_COUNTS[domain]
    require(set(epoch_rows) == set(EVALUATED_METHODS)
            and all(len(records) == expected for records in epoch_rows.values()),
            'Need SFT4375 plus three full rank-conditioned RL epochs without dropping pool misses')
    result = []
    for index in range(expected):
        first = epoch_rows[EVALUATED_METHODS[0]][index]
        record = {key: first[key] for key in ('sample_id', 'domain', 'user_id', 'split', 'target_sid')}
        record['target_group_size'] = first.get('target_group_size')
        record['models'] = {}; first_pool = None
        for method in EVALUATED_METHODS:
            row = epoch_rows[method][index]
            values, tiger = validate_inference_row(row, domain=domain, split=split, index=index)
            require(all(row.get(key) == record[key] for key in ('sample_id', 'domain', 'user_id', 'split', 'target_sid'))
                    and row.get('target_group_size') == record['target_group_size'],
                    'Compared policies changed a physical author target, user or SID collision group')
            natural, _ = candidate_orders(row)
            require(first_pool is None or natural == first_pool, 'Compared policies changed natural TIGER pool/order')
            first_pool = natural
            if 'tiger' in record['models']:
                require(record['models']['tiger'] == tiger, 'Compared policies changed TIGER baseline rank')
            record['models']['tiger'] = tiger; record['models'][method] = values
        require(len({value['recall_at_10'] for value in record['models'].values()}) == 1,
                'Natural fixed-pool Recall@10 invariant failed')
        result.append(record)
    return result


def summary(records):
    methods = tuple(records[0]['models']) if records else ()
    require(all(set(row['models']) == set(methods) for row in records), 'Methods differ within one metric cohort')
    return {method: {'n_questions': len(records),
        'gt_absent_count': sum(not row['models'][method]['pool_recall'] for row in records),
        **{name: math.fsum(row['models'][method][name] for row in records) / len(records) for name in METRICS}}
        for method in methods}


def paired(records, left, right, *, resamples, seed):
    groups = {}
    for row in records:
        key = (row['domain'], row['user_id'])
        value = groups.setdefault(key, np.zeros(1 + len(METRICS), dtype=np.float64))
        value[0] += 1
        value[1:] += [row['models'][right][name] - row['models'][left][name] for name in METRICS]
    require(groups and resamples >= 20, 'Paired CI requires nonempty data and >=20 resamples')
    values = np.stack([groups[key] for key in sorted(groups)])
    rng = np.random.default_rng(seed); draws = np.empty((resamples, len(METRICS)))
    for index in range(resamples):
        draw = values[rng.integers(0, len(values), len(values))].sum(axis=0)
        draws[index] = draw[1:] / draw[0]
    low, high = np.quantile(draws, [.025, .975], axis=0); total = values.sum(axis=0)
    return {'n_questions': len(records), 'same_candidate_pool': True,
        'delta_right_minus_left': dict(zip(METRICS, map(float, total[1:] / total[0]))),
        'paired_ci95': {'unit': '(domain, author_user_id) clustered paired query-weighted bootstrap',
            'n_users': len(groups), 'resamples': resamples, 'seed': seed,
            'intervals': {name: {'low': float(a), 'high': float(b)} for name, a, b in zip(METRICS, low, high)}}}


def scopes(records):
    return {'overall': records, **{domain: [row for row in records if row['domain'] == domain] for domain in DOMAINS}}


def summarize(records, *, resamples, seed):
    groups = scopes(records)
    metrics = {scope: summary(group) for scope, group in groups.items()}
    comparisons = {}
    for right in NEW_METHODS:
        for left in ('tiger', 'sft4375'):
            comparisons[right + '_minus_' + left] = {
                scope: paired(group, left, right, resamples=resamples, seed=seed)
                for scope, group in groups.items()}
    for previous, current in zip(NEW_METHODS, NEW_METHODS[1:]):
        comparisons[current + '_minus_' + previous] = {
            scope: paired(group, previous, current, resamples=resamples, seed=seed)
            for scope, group in groups.items()}
    return metrics, comparisons


def load_evaluation(directory, evidence, labels_directory):
    # The new evaluator performs all base/adapter/train/cache/prediction checks
    # without allocating a GPU. This import is intentionally lazy for CPU tests.
    from evaluate_sidreasoner_domain_rl_rank_curriculum import audit_evaluation, sid_metrics
    directory = Path(directory).resolve(); labels_directory = Path(labels_directory).resolve()
    config, predictions = audit_evaluation(directory)
    evidence.seal(directory); evidence.seal(directory / 'metrics')
    metadata = read(directory / 'metrics/metrics.json')
    label_seal = read(labels_directory / 'COMPLETE'); label_manifest = read(labels_directory / 'manifest.json')
    evidence.bind(labels_directory / 'COMPLETE')
    evidence.bind(labels_directory / 'manifest.json', label_seal['manifest_sha256'])
    require(label_seal.get('status') == 'PASS'
            and label_manifest.get('schema') == 'sidreasoner_rerank_labels_v1'
            and label_manifest['native_manifest_sha256'] == config['baseline_native_manifest_sha256']
            and label_manifest['n_questions'] == config['n_questions'],
            'Metric labels do not bind the unchanged natural inference cache')
    label_path = (labels_directory / label_manifest['labels_file']).resolve()
    require(label_path.is_relative_to(labels_directory), 'Label path escaped its sealed directory')
    evidence.bind(label_path, label_manifest['labels_sha256'])
    recomputed = sid_metrics(predictions, list(rows(label_path)))
    records = list(rows(directory / 'metrics/per_query.jsonl'))
    require(records == recomputed.pop('per_query'), 'Published per-query metrics differ from independent GT and probabilities')
    for key, value in recomputed.items():
        require(metadata.get(key) == value, 'Published metric summary differs from independent full-cohort recomputation')
    require(metadata.get('status') == 'PASS' and all(metadata.get(key) == config.get(key)
            for key in ('domain', 'epoch', 'split', 'policy', 'n_questions', 'rank_hint_variant'))
            and metadata.get('evaluation_complete_sha256') == digest(directory / 'COMPLETE')
            and metadata.get('labels_manifest_sha256') == digest(labels_directory / 'manifest.json'),
            'Completed metric result binds a different policy or cohort')
    for key in ('base', 'adapter'):
        identity = config[key]
        for name, expected in identity['files_sha256'].items():
            evidence.bind(Path(identity['path']) / name, expected)
    adapter_path = Path(config['adapter']['path'])
    for name, expected in read(adapter_path / 'COMPLETE').get('files_sha256', {}).items():
        evidence.bind(adapter_path / name, expected)
    return config, records


def training_config_from_evaluation(config):
    """The evaluator supplies its validated checkpoint's embedded run config."""
    if 'training_config' in config:
        return config['training_config']
    adapter = config.get('adapter', {})
    if isinstance(adapter, dict) and 'run_config' in adapter:
        return adapter['run_config']
    checkpoint = config.get('checkpoint', config.get('adapter_path', adapter.get('path')))
    require(isinstance(checkpoint, str), 'Evaluation omitted its verified training checkpoint')
    return read(Path(checkpoint) / 'run_config.json')


def verify_grouped_training_event(event):
    """Check weighted/unweighted diagnostics without treating sparse logs as epoch means."""
    require(event.get('event') == 'train'
            and event.get('statistics_scope') == 'single_update_sample_weighted_question_mean'
            and event.get('objective_revision') == OBJECTIVE_REVISION
            and event.get('sample_weighting') == SAMPLE_WEIGHTING
            and set(event.get('groups', {})) == {'natural', 'injected'}, 'Missing grouped weighted training diagnostics')
    groups = event['groups']; mass = 0.; questions = 0
    for name in ('natural', 'injected'):
        group = groups[name]; n = group['questions']; weight = SAMPLE_WEIGHTING[name]
        require(type(n) is int and n >= 0 and group.get('sample_weight', weight) == weight
                and math.isclose(group.get('weight_sum', -1), n * weight, abs_tol=1e-9),
                'Training group weights or counts changed')
        mass += n * weight; questions += n
    require(questions > 0 and event.get('questions') == questions
            and math.isclose(event.get('weight_sum', -1), mass, abs_tol=1e-9),
            'Weighted update must normalize against the complete optimizer batch')
    weighted, unweighted = event['weighted_mean'], event['unweighted_mean']
    require(set(weighted) == set(unweighted) and {'loss','accuracy','expected_reward','ce','kl'} <= set(weighted),
            'Weighted and unweighted training statistics differ')
    for key in weighted:
        weighted_sum, unweighted_sum = 0., 0.
        for name, group in groups.items():
            n = group['questions']; group_value = group['unweighted_mean'][key]
            require((n == 0 and group_value is None) or (n > 0 and isinstance(group_value, (int, float))
                    and math.isfinite(group_value)), 'Invalid natural/injected diagnostic mean')
            value = (group_value or 0.) * n
            contribution = SAMPLE_WEIGHTING[name] * value / mass
            require(math.isclose(group['weighted_contribution'][key] or 0., contribution, rel_tol=1e-7, abs_tol=1e-8),
                    'Group weighted contribution differs from its sample weights')
            weighted_sum += contribution; unweighted_sum += value
        require(math.isclose(weighted[key], weighted_sum, rel_tol=1e-7, abs_tol=1e-8)
                and math.isclose(unweighted[key], unweighted_sum/questions, rel_tol=1e-7, abs_tol=1e-8)
                and math.isclose(event[key], weighted_sum, rel_tol=1e-7, abs_tol=1e-8),
                'Published weighted/unweighted training means do not match groups')
    for group in groups.values():
        require(math.isclose(group['effective_contribution'], group['weight_sum']/mass, abs_tol=1e-9),
                'Training group contribution is not normalized within the full optimizer batch')
    expected_ess = mass**2 / sum(group['questions'] * SAMPLE_WEIGHTING[name]**2 for name, group in groups.items())
    require(math.isclose(event['effective_sample_size'], expected_ess, rel_tol=1e-7, abs_tol=1e-8),
            'Effective sample size differs from actual batch weights')
    return event


def verify_mode_training_event(event):
    require(set(event.get('mode_groups', {})) == set(VARIANTS)
            and set(event.get('mode_source_groups', {})) == set(VARIANTS)
            and event.get('source_groups') == event.get('groups'), 'Missing independent mode/source diagnostics')
    epoch = event.get('curriculum_epoch')
    require(epoch in EPOCHS and event.get('curriculum_ratios') == CURRICULUM[str(epoch)], 'Logged curriculum changed')
    mass = event['weight_sum']; n = event['questions']; keys = event['weighted_mean']
    def check_group(group, count, weight_sum):
        require(group.get('questions') == count and math.isclose(group.get('weight_sum', -1), weight_sum, abs_tol=1e-8)
                and math.isclose(group.get('effective_contribution', -1), weight_sum/mass, abs_tol=1e-9),
                'Mode/source group counts or batch denominator changed')
        for key in keys:
            if count == 0:
                require(group['unweighted_mean'][key] is None and group['weighted_mean'][key] is None
                        and group['weighted_contribution'][key] is None, 'Empty group must retain null means')
            else:
                require(math.isclose(group['weighted_contribution'][key], group['weighted_mean'][key]*weight_sum/mass,
                                     rel_tol=1e-7, abs_tol=1e-8), 'Mode contribution differs from weighted group mean')
    counts = {}; total_q = 0
    for mode in VARIANTS:
        cross = event['mode_source_groups'][mode]
        require(set(cross) == {'natural', 'injected'}, 'Incomplete cross-group diagnostics')
        q = sum(g['questions'] for g in cross.values())
        weight_sum = sum(cross[src]['questions']*SAMPLE_WEIGHTING[src] for src in cross)
        for src, group in cross.items():
            check_group(group, group['questions'], group['questions']*SAMPLE_WEIGHTING[src])
        group = event['mode_groups'][mode]; check_group(group, q, weight_sum)
        for key in keys:
            raw = sum((g['unweighted_mean'][key] or 0.)*g['questions'] for g in cross.values())
            weighted = sum(g['weighted_contribution'][key] or 0. for g in cross.values())
            require((q == 0 or math.isclose(group['unweighted_mean'][key], raw/q, rel_tol=1e-7,abs_tol=1e-8))
                    and math.isclose(group['weighted_contribution'][key] or 0., weighted, rel_tol=1e-7,abs_tol=1e-8),
                    'Mode mean differs from source subgroups')
        counts[mode] = q; total_q += q
    require(total_q == n and event.get('rank_hint_mode_counts') == counts
            and (epoch != 3 or counts['A'] == 0), 'Mode counts do not partition this optimizer batch')
    for src in ('natural','injected'):
        parts = [event['mode_source_groups'][mode][src] for mode in VARIANTS]
        source = event['source_groups'][src]
        require(sum(g['questions'] for g in parts) == source['questions'], 'Cross groups changed source counts')
        for key in keys:
            require(math.isclose(sum(g['weighted_contribution'][key] or 0. for g in parts),
                                 source['weighted_contribution'][key] or 0., rel_tol=1e-7, abs_tol=1e-8),
                    'Cross group contributions changed source mean')
    for key in keys:
        require(math.isclose(sum(g['weighted_contribution'][key] or 0. for g in event['mode_groups'].values()),
                             event['weighted_mean'][key], rel_tol=1e-7, abs_tol=1e-8),
                'Prompt mode means do not reconstruct global weighted metrics')
    return event


def load_training_diagnostics(run, domain, evidence):
    path = Path(run)/'metrics.jsonl'; evidence.bind(path)
    events = [event for event in rows(path) if event.get('event') == 'train']
    require(events and all(event.get('domain') == domain for event in events), 'Training log domain changed')
    steps = math.ceil(TRAIN_COUNTS[domain]/48); last = {}; counts = Counter()
    for event in events:
        verify_grouped_training_event(event)
        verify_mode_training_event(event)
        update = event['update']
        require(type(update) is int and 1 <= update <= 3*steps and event.get('total_updates') == 3*steps,
                'Training trajectory is not the requested exact three-epoch recipe')
        last[update] = event; counts[update] += 1
    endpoints = {}
    for epoch in EPOCHS:
        event = last.get(epoch*steps)
        require(event is not None and event.get('epoch') == epoch-1
                and math.isclose(event.get('fraction_epochs', -1), epoch, abs_tol=1e-12),
                'Training log omitted a completed epoch endpoint')
        endpoints[f'epoch{epoch}'] = event
    return {'log_sha256': digest(path), 'logged_update_events':len(events),
        'distinct_logged_updates':len(last), 'duplicate_update_events':sum(n-1 for n in counts.values()),
        'statistics_scope':'each entry is one optimizer update; logging is sparse, never an epoch mean',
        'epoch_final_update':endpoints,
        'mode_diagnostics': 'A/B/C plus natural/injected cross groups, same optimizer-batch denominator'}, events


def markdown(payload):
    lines = ['# TIGER 划分：逐步移除排名信息的三域独立 RL', '',
        '三个域分别从干净 SFT4375 初始化，各训练3个完整 epoch；每轮保留全量 train 行，每行恰好出现一次。',
        'A：每个候选均显示真实 TIGER 排名；B：每个候选独立以50%概率显示其真实排名；C：不显示任何排名。',
        '第1轮 A/B/C=80%/10%/10%；第2轮=40%/30%/30%；第3轮=0%/30%/70%。',
        '样本模式用固定种子和最大余数法分配；B 的候选遮罩与 GT 无关，允许某行全部显示或全部隐藏。', '',
        '`L_batch = Σ w_i [0.8(1−p_i(GT)) + 0.2 CE_i + 0.001 KL(p_i || q_i)] / Σw_i`。',
        '自然命中权重1.0、人工补入GT权重0.1；q 为冻结 SFT4375。只显示对应模式允许的真实排名；补入标记和原始分数不进入提示词。',
        '主评测为无排名 C；A/B 为辅助。每个提示变体使用固定全量自然 Top-10，SFT和每轮RL共享同一输入，测试不补GT。',
        '验证 C 的 NDCG@5 用于选轮次；测试仅完整报告预定轮次，不能用于选 checkpoint。', '',
        '| 数据域 | 轮次 | A | B | C | 全部训练行 |', '|---|---:|---:|---:|---:|---:|']
    for domain, data in payload['training_data'].items():
        for epoch, cache in data['epochs'].items():
            n = cache['mode_counts']
            lines.append(f"| {domain} | {epoch} | {n['A']} | {n['B']} | {n['C']} | {data['n_questions']} |")
    for variant in VARIANTS:
        lines += ['', '## 提示变体 ' + variant + ('（主评测，无排名）' if variant == 'C' else '（辅助）')]
        for title, key in (('全量自然测试', 'metrics'), ('全量自然验证', 'validation_metrics')):
            lines += ['', '### ' + title, '',
                '| 范围 | 方法 | N | R@1 | R@5 | R@10 | NDCG@5 | NDCG@10 | MRR@10 | GT未召回 |',
                '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
            for scope, methods in payload['variants'][variant][key].items():
                for method, value in methods.items():
                    values = ' | '.join(f"{value[name]:.6f}" for name in METRICS[:-1])
                    lines.append(f"| {scope} | {method} | {value['n_questions']} | {values} | {value['gt_absent_count']} |")
        lines += ['', '### 测试集配对变化', '',
            '| 比较（右减左） | 范围 | 指标 | Δ | 95%区间 |', '|---|---|---|---:|---|']
        for comparison, groups in payload['variants'][variant]['comparisons'].items():
            for scope, result in groups.items():
                for name in METRICS[:-1]:
                    ci = result['paired_ci95']['intervals'][name]
                    lines.append(f"| {comparison} | {scope} | {name} | {result['delta_right_minus_left'][name]:.6f} | [{ci['low']:.6f}, {ci['high']:.6f}] |")
    lines += ['', '## 训练诊断与边界', '',
        'training_trajectory.jsonl 保留全部已记录训练事件；每条代表单次 optimizer update，日志稀疏，不能称为整轮平均值。',
        '置信区间按 (数据域, 作者用户ID) 成组配对 bootstrap；区间没有多重比较校正。不同提示变体分别汇总，禁止把三倍查询当作独立样本。',
        '固定候选池使 Recall@10 保持不变。SID碰撞组保留全部标题，SID命中不等价于唯一物理商品命中。',
        '作者发布 CSV 没有原始时间戳，原样使用作者 train/validation/test，不额外声称逐用户时间划分。', '']
    return '\n'.join(lines)


def training_domain_audit(directory, domain, evidence):
    from decider_usersim.sidreasoner_rank_curriculum_data import TrainingDataset
    result = {'n_questions': TRAIN_COUNTS[domain], 'epochs': {}}
    prior = None
    for epoch in EPOCHS:
        path = Path(directory) / f'epoch{epoch}'; train = TrainingDataset(path, full_hashes=True)
        manifest = train.manifest
        require(len(train) == TRAIN_COUNTS[domain] and manifest.get('domain') == domain
                and manifest.get('validation_test_rows_used') is False
                and manifest.get('curriculum_epoch') == epoch
                and manifest.get('curriculum_ratios') == CURRICULUM[str(epoch)], 'Wrong full epoch curriculum cache')
        evidence.bind(path/'COMPLETE'); evidence.bind(path/'manifest.json')
        for item in manifest['files'].values(): evidence.bind(path/item['file'], item['sha256'])
        audited = training_k_audit(train)
        mode_counts = Counter(row['rank_hint_mode'] for row in train.rows)
        require({v: mode_counts[v] for v in VARIANTS} == manifest.get('mode_counts'), 'Actual mode counts changed')
        identities = [(r['sample_id'], r['correct_index'], r['gt_injected']) for r in train.rows]
        require(prior is None or identities == prior, 'Curriculum changed original target rows')
        prior = identities
        result['epochs'][str(epoch)] = {**audited, 'mode_counts': manifest['mode_counts'],
            'manifest_sha256': digest(path/'manifest.json'), 'complete_sha256': digest(path/'COMPLETE')}
    return result


def build_report(config_path, out):
    config_path = Path(config_path).resolve(); out = Path(out).resolve(); config = read(config_path)
    require(config.get('schema') == CONFIG_SCHEMA and set(config.get('domains', {})) == set(DOMAINS),
            'Need explicit curriculum report config for each domain')
    allowed = {'schema', 'domains', 'bootstrap', 'objective_revision', 'sample_weighting',
               'curriculum_revision', 'curriculum_schedule', 'partial_rank_keep_probability', 'primary_evaluation_variant'}
    require(set(config) <= allowed and config.get('objective_revision') == OBJECTIVE_REVISION
            and config.get('sample_weighting') == SAMPLE_WEIGHTING
            and config.get('curriculum_revision') == CURRICULUM_REVISION
            and config.get('curriculum_schedule') == CURRICULUM
            and config.get('partial_rank_keep_probability') == .5
            and config.get('primary_evaluation_variant') == 'C', 'Report objective or curriculum policy changed')
    bootstrap = config.get('bootstrap', {'resamples': 2000, 'seed': 42})
    require(set(bootstrap) == {'resamples','seed'} and type(bootstrap['resamples']) is int
            and bootstrap['resamples'] >= 20 and type(bootstrap['seed']) is int, 'Invalid bootstrap')
    if (out/'COMPLETE').exists():
        marker = read(out/'COMPLETE'); require(marker['config_sha256'] == digest(config_path), 'Completed config changed')
        for name, sha in marker['files_sha256'].items(): require(digest(out/name) == sha, 'Completed report changed')
        for name, sha in marker['evidence_sha256'].items(): require(digest(name) == sha, 'Completed evidence changed')
        return read(out/'comparison.json')
    permitted = {'comparison.json', 'comparison.json.tmp', 'report.md','training_trajectory.jsonl',
                 *(f'{v}_{s}_per_query.jsonl' for v in VARIANTS for s in ('test','validation'))}
    require(not out.exists() or all(p.name in permitted for p in out.iterdir()), 'Refuse overwriting unrelated output')
    out.mkdir(parents=True,exist_ok=True); evidence=Evidence(); evidence.bind(config_path)
    cohorts = {v:{s:[] for s in ('test','validation')} for v in VARIANTS}
    train_data, identities, diagnostics, trajectory = {}, {}, {}, []
    baseline_inputs, variant_inputs = {}, {}
    for domain in DOMAINS:
        spec=config['domains'][domain]
        require(set(spec)=={'train_data','labels','evaluations'} and set(spec['labels'])=={'test','validation'}
                and set(spec['evaluations'])==set(VARIANTS), 'Need explicit fixed A/B/C full-cohort evaluations')
        train_data[domain]=training_domain_audit(spec['train_data'],domain,evidence)
        identities[domain]={}; run=None
        for variant in VARIANTS:
            by_split={'test':{},'validation':{}}; variant_identities={}
            require(set(spec['evaluations'][variant])=={f'epoch{e}' for e in EVALUATED_EPOCHS}, 'Missing SFT or full RL epoch')
            for epoch in EVALUATED_EPOCHS:
                identity=None
                require(set(spec['evaluations'][variant][f'epoch{epoch}'])=={'test','validation'}, 'Missing split')
                for split in ('test','validation'):
                    cfg, records=load_evaluation(spec['evaluations'][variant][f'epoch{epoch}'][split],evidence,spec['labels'][split])
                    basekey=(domain,split);vkey=(domain,variant,split)
                    baseidentity=(cfg.get('baseline_native_manifest_sha256'),
                        [(row['sample_id'],tuple(candidate_orders(row)[0])) for row in records])
                    require(basekey not in baseline_inputs or baseline_inputs[basekey]==baseidentity,
                            'Prompt variants changed original rows or natural candidate pools')
                    baseline_inputs[basekey]=baseidentity
                    datasha=cfg.get('data_manifest_sha256')
                    require(isinstance(datasha,str) and len(datasha)==64
                            and (vkey not in variant_inputs or variant_inputs[vkey]==datasha),
                            'Evaluation masks or input cache changed between checkpoints')
                    variant_inputs[vkey]=datasha
                    require(cfg.get('epoch')==epoch and cfg.get('domain')==domain and cfg.get('split')==split
                            and cfg.get('rank_hint_variant')==variant, 'Evaluation swapped variant, epoch, domain or split')
                    if epoch==0:
                        from train_sidreasoner_domain_rl_rank_curriculum import INIT_PINS
                        require(cfg.get('policy')=='sft4375' and cfg['adapter']['files_sha256']==INIT_PINS, 'Not clean SFT4375')
                        fingerprint={'domain':domain,'epoch':epoch,'adapter':cfg['adapter'],'policy':'sft4375'}
                    else:
                        training=verify_training_recipe(training_config_from_evaluation(cfg),domain,epoch)
                        for e in EPOCHS:
                            actual=training['data_by_epoch'][str(e)]
                            expected=train_data[domain]['epochs'][str(e)]
                            require(actual['manifest_sha256']==expected['manifest_sha256']
                                    and actual['complete_sha256']==expected['complete_sha256']
                                    and actual['mode_counts']==expected['mode_counts'], 'Policy used another curriculum dataset')
                        fingerprint={'domain':domain,'epoch':epoch,'adapter':cfg['adapter'],
                            'training_config_sha256':hashlib.sha256(canonical(training)).hexdigest(),
                            'reference_identity':training['reference_identity']}
                        if epoch==3: run=Path(cfg['adapter']['path']).parent.parent
                    require(identity is None or identity==fingerprint, 'Val and test policy identity differs')
                    identity=fingerprint;by_split[split][method_for_epoch(epoch)]=records
                variant_identities[f'epoch{epoch}']=identity
            # A/B/C must use the exact same model checkpoint, never separately selected weights.
            require(not identities[domain] or identities[domain]['A']==variant_identities, 'Variant model checkpoints differ')
            identities[domain][variant]=variant_identities
            for split in ('test','validation'):
                cohorts[variant][split].extend(join_domain(domain,split,by_split[split]))
        diagnostics[domain],events=load_training_diagnostics(run,domain,evidence)
        require(all(event.get('epoch_manifest_sha256') == train_data[domain]['epochs'][str(event['curriculum_epoch'])]['manifest_sha256']
                    for event in events), 'Training log changed the current epoch cache')
        trajectory.extend(events)
    variants={}
    for variant in VARIANTS:
        metrics,comparisons=summarize(cohorts[variant]['test'],**bootstrap)
        validation={scope:summary(group) for scope,group in scopes(cohorts[variant]['validation']).items()}
        variants[variant]={'metrics':metrics,'comparisons':comparisons,'validation_metrics':validation,
                           'n_questions':len(cohorts[variant]['test']),'n_validation':len(cohorts[variant]['validation'])}
    # Selection is per-domain, solely on completed validation C NDCG@5, ties prefer earlier epoch.
    selected={d:min(EPOCHS,key=lambda e:(-variants['C']['validation_metrics'][d][method_for_epoch(e)]['ndcg_at_5'],e)) for d in DOMAINS}
    for name in SOURCES:evidence.bind(ROOT/name)
    payload={'schema':SCHEMA,'status':'PASS','variants':variants,'training_data':train_data,
        'training_diagnostics':diagnostics,'domain_policy_identities':identities,'n_questions':sum(TEST_COUNTS.values()),
        'n_validation':sum(VAL_COUNTS.values()),'epochs':3,'objective_revision':OBJECTIVE_REVISION,
        'sample_weighting':SAMPLE_WEIGHTING,'curriculum_revision':CURRICULUM_REVISION,'curriculum_schedule':CURRICULUM,
        'partial_rank_keep_probability':.5,'primary_evaluation_variant':'C','test_used_for_selection':False,
        'selected_epoch_by_validation_C_ndcg_at_5':selected,'confidence_intervals':bootstrap,
        'fixed_pool_recall_at_10_invariant':True,'validation_test_gt_injection':False,
        'unit':'author_semantic_id_group','variants_aggregated_as_independent_queries':False,'evidence_sha256':evidence.files}
    atomic(out/'comparison.json',payload)
    for variant in VARIANTS:
        for split in ('test','validation'):
            with (out/f'{variant}_{split}_per_query.jsonl').open('wb') as f:
                for row in cohorts[variant][split]:f.write(canonical(row)+b'\n')
    with (out/'training_trajectory.jsonl').open('wb') as f:
        for row in trajectory:f.write(canonical(row)+b'\n')
    (out/'report.md').write_text(markdown(payload))
    files=['comparison.json','report.md','training_trajectory.jsonl',
           *(f'{v}_{s}_per_query.jsonl' for v in VARIANTS for s in ('test','validation'))]
    atomic(out/'COMPLETE',{'schema':SCHEMA,'status':'PASS','config_sha256':digest(config_path),
        'evidence_sha256':evidence.files,'files_sha256':{n:digest(out/n) for n in files}})
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True); parser.add_argument('--out', required=True)
    args = parser.parse_args(argv); result = build_report(args.config, args.out)
    print(json.dumps({'status': result['status'], 'n_questions': result['n_questions'],
                      'report': str(Path(args.out) / 'report.md')}))


if __name__ == '__main__':
    main()


