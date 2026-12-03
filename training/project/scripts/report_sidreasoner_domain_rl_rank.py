#!/usr/bin/env python3
"""Same-rank-hint SFT4375 versus three independent-domain RL epochs on natural Top-10."""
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

SCHEMA = 'sidreasoner_domain_rl_rank_report_v5'
CONFIG_SCHEMA = 'sidreasoner_domain_rl_rank_report_config_v5'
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
EPOCHS = (1, 2, 3)
EVALUATED_EPOCHS = (0, *EPOCHS)
BASE_METHODS = ('tiger', 'sft4375_rank_hint')
NEW_METHODS = tuple('domain_rl_rank_epoch' + str(epoch) for epoch in EPOCHS)
EVALUATED_METHODS = ('sft4375_rank_hint', *NEW_METHODS)
METHODS = ('tiger', *EVALUATED_METHODS)
METRICS = ('recall_at_1', 'recall_at_5', 'recall_at_10', 'ndcg_at_5', 'ndcg_at_10', 'mrr_at_10', 'pool_recall')
SOURCES = ('scripts/report_sidreasoner_domain_rl_rank.py', 'scripts/evaluate_sidreasoner_domain_rl_rank.py',
           'scripts/train_sidreasoner_domain_rl_rank.py', 'src/decider_usersim/sidreasoner_domain_rl_rank.py',
           'src/decider_usersim/sidreasoner_domain_rl.py',
           'src/decider_usersim/sidreasoner_domain_rl_kl.py',
           'src/decider_usersim/sidreasoner_domain_rl_rank_data.py')
K_VALUES = tuple(range(8, 15))


RANK_PROVENANCE = {
    'rendered_retrieval_ranks': True,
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
    require(manifest.get('schema') == 'sidreasoner_domain_rl_rank_native_v5'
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
    from train_sidreasoner_domain_rl_rank import INIT_PINS, STAGE
    n = TRAIN_COUNTS[domain]; steps = math.ceil(n / 48)
    require(config.get('stage') == STAGE and config.get('schema') == 'sidreasoner_domain_rl_rank_run_v5'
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
    return 'sft4375_rank_hint' if epoch == 0 else f'domain_rl_rank_epoch{epoch}'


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
        for left in ('tiger', 'sft4375_rank_hint'):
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
    from evaluate_sidreasoner_domain_rl_rank import audit_evaluation, sid_metrics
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
            for key in ('domain', 'epoch', 'split', 'policy', 'n_questions'))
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
        require(type(n) is int and n >= 0 and group.get('sample_weight') == weight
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
            require(math.isclose(group['weighted_contribution'][key], contribution, rel_tol=1e-7, abs_tol=1e-8),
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


def load_training_diagnostics(run, domain, evidence):
    path = Path(run)/'metrics.jsonl'; evidence.bind(path)
    events = [event for event in rows(path) if event.get('event') == 'train']
    require(events and all(event.get('domain') == domain for event in events), 'Training log domain changed')
    steps = math.ceil(TRAIN_COUNTS[domain]/48); last = {}; counts = Counter()
    for event in events:
        verify_grouped_training_event(event)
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
        'epoch_final_update':endpoints}, events


def markdown(payload):
    lines = ['# 作者 TIGER 划分：三域分别进行带排名信号的 Decider RL', '',
        '三个域分别从完全相同的干净 SFT 第 1 epoch（step4375）初始化 LoRA；每域独立训练 3 个完整 epoch。',
        '训练采用全部作者 train 行；每条样例从 TIGER Top-14 中取固定种子随机 K∈[8,14]，缺 GT 时随机替换一个位置。',
        '模型输入保留候选内容，并在每个候选后附加真实 TIGER 排名；候选本身独立打乱。',
        '训练时对人工补入的 GT 重新计算真实 TIGER 序列分数，再对当前候选集合排序，不能继承被替换候选的分数或排名。',
        '输入只显示排名；GT 注入标记、原始分数、替换位置都不进入提示词。', '',
        '`ℓ_i = 0.8 × (1 − p_i(GT)) + 0.2 × [−log p_i(GT)] + 0.001 × KL(p_i || q_i)`。',
        '`L_batch = Σ_i w_i ℓ_i / Σ_i w_i`，分母取一个完整 global optimizer batch 的权重和。',
        '自然 Top-K 已含 GT 的样例权重为 1.0；人工补入 GT 的样例权重为 0.1。三个 loss 分量均乘同一个样例权重。',
        '保留全部训练行和三个完整 epoch，降低补入样例对更新的影响；验证/测试不加权。',
        '`q` 是独立且冻结的 SFT4375 参考模型，温度为 1；精确优化期望奖励，不采样、不做优势归一化。',
        'LoRA r16/alpha32，LR1e-6，warmup50，global batch48。新实验不继承旧 RL 权重或优化器状态。', '',
        '**验证和测试使用同一自然 Top-10，不补 GT，不删除未召回样例；所有四个 Decider 权重均使用排名提示。**',
        f"保留作者全部测试 {payload['n_questions']:,} 行与验证 {payload['n_validation']:,} 行；指标单位是 SID 组。", '',
        '| 数据域 | 全部训练行 | 自然命中行 | GT注入行 | 注入率 | 全域权重和 | 注入权重占比 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for domain, data in payload['training_data'].items():
        lines.append(f"| {domain} | {data['n_questions']} | {data['natural_gt_in_pool_count']} | "
                     f"{data['gt_injected_count']} | {data['gt_injected_fraction']:.2%} | "
                     f"{data['effective_weight_sum']:.1f} | {data['injected_weight_fraction']:.2%} |")
    lines += ['', '“全域权重和/占比”仅描述数据构成；优化器按每个 global batch 单独归一化，不能把全域加权均值当作训练 loss。']
    lines += ['', '## 自然命中与人工注入的训练诊断', '',
        '下表取每轮最后一次 optimizer update；日志默认每10步记录，**不是整轮平均值**。完整日志事件保存在 training_trajectory.jsonl。', '',
        '| 域 | epoch | step | 分组 | 此步样本数 | 此步权重占比 | 组内准确率 | 组内期望奖励 | 组内CE | 组内KL |',
        '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    for domain, diagnostics in payload['training_diagnostics'].items():
        for epoch, event in diagnostics['epoch_final_update'].items():
            for name, group in event['groups'].items():
                values = group['unweighted_mean']
                texts = ['—' if values[key] is None else f'{values[key]:.6f}'
                         for key in ('accuracy','expected_reward','ce','kl')]
                lines.append(f"| {domain} | {epoch} | {event['update']} | {name} | {group['questions']} | "
                    f"{group['effective_contribution']:.2%} | " + ' | '.join(texts) + ' |')
    lines += ['', '## 训练候选分布', '', '| 数据域 | K | 行数 | 占比 | GT注入数 | 注入率 |',
              '|---|---:|---:|---:|---:|---:|']
    for domain, data in payload['training_data'].items():
        for k in K_VALUES:
            key = str(k); rate = data['injected_fractions_by_k'][key]
            text = f'{rate:.2%}' if rate is not None else '—'
            lines.append(f"| {domain} | {k} | {data['k_counts'][key]} | {data['k_fractions'][key]:.2%} | "
                         f"{data['injected_counts_by_k'][key]} | {text} |")
    for title, key in (('完整自然测试集', 'metrics'), ('完整自然验证集', 'validation_metrics')):
        lines += ['', '## ' + title, '',
                  '| 范围 | 方法 | N | R@1 | R@5 | R@10 | NDCG@5 | NDCG@10 | MRR@10 | GT未召回 |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for scope, methods in payload[key].items():
            for method, value in methods.items():
                values = ' | '.join(f"{value[name]:.6f}" for name in METRICS[:-1])
                lines.append(f"| {scope} | {method} | {value['n_questions']} | {values} | {value['gt_absent_count']} |")
    lines += ['', '## 测试集成组配对变化', '',
              '| 比较（右减左） | 范围 | 指标 | Δ | 95%区间 |', '|---|---|---|---:|---|']
    for comparison, groups in payload['comparisons'].items():
        for scope, result in groups.items():
            for name in METRICS[:-1]:
                ci = result['paired_ci95']['intervals'][name]
                lines.append(f"| {comparison} | {scope} | {name} | {result['delta_right_minus_left'][name]:.6f} | "
                             f"[{ci['low']:.6f}, {ci['high']:.6f}] |")
    lines += ['', '按 (数据域, 作者用户 ID) 成组配对 bootstrap，保留组内全部查询；区间未作多重比较校正。',
        '三个 epoch 预先固定，全部报告，不根据测试分数挑选模型或调参。固定 Top-10 池的 R@10 必须相同。', '',
        '## 对照范围与限制', '',
        'SFT4375 和 RL 的输入均包含同样的 TIGER 排名，适合衡量本次 RL 的增量。',
        '此前无排名提示的 SFT/RL 与本次的信息预算不同，不能把差值全部归因于训练；本报告不混入这些旧结果。',
        'TIGER 使用同一自然候选池和原始排名。各域 adapter 只训练本域作者 train，整体结果为查询数加权汇总。',
        'SID 碰撞组保留全部商品标题；命中 SID 组不能称为唯一物理商品 ID 命中。',
        '作者发布 CSV 缺少原始时间戳，本实验原样使用官方 train/validation/test 文件，不额外声称逐用户时间划分。',
        '基础模型预训练数据暴露未知。本次结论限于指定候选池内的下一交互重排。', '']
    return '\n'.join(lines)


def build_report(config_path, out):
    config_path = Path(config_path).resolve(); out = Path(out).resolve(); config = read(config_path)
    require(config.get('schema') == CONFIG_SCHEMA and set(config.get('domains', {})) == set(DOMAINS),
            'Need explicit rank-conditioned report config for every independent domain')
    require(set(config) <= {'schema', 'domains', 'bootstrap', 'objective_revision', 'sample_weighting'},
            'Unknown rank report configuration fields')
    require(config.get('objective_revision') == OBJECTIVE_REVISION
            and config.get('sample_weighting') == SAMPLE_WEIGHTING,
            'Report configuration must explicitly bind the full-data weighted objective')
    bootstrap = config.get('bootstrap', {'resamples': 2000, 'seed': 42})
    require(set(bootstrap) == {'resamples', 'seed'} and type(bootstrap['resamples']) is int
            and bootstrap['resamples'] >= 20 and type(bootstrap['seed']) is int, 'Invalid bootstrap parameters')
    if (out / 'COMPLETE').is_file():
        marker = read(out / 'COMPLETE')
        require(marker['config_sha256'] == digest(config_path), 'Completed report config changed')
        for name, expected in marker['files_sha256'].items():
            require(digest(out / name) == expected, 'Completed report output changed')
        for name, expected in marker['evidence_sha256'].items():
            require(digest(name) == expected, 'Completed report evidence changed')
        return read(out / 'comparison.json')
    permitted = {'comparison.json', 'comparison.json.tmp', 'report.md', 'per_query.jsonl',
                 'validation_per_query.jsonl', 'training_trajectory.jsonl'}
    require(not out.exists() or all(path.name in permitted for path in out.iterdir()), 'Refuse overwriting unrelated output')
    out.mkdir(parents=True, exist_ok=True); evidence = Evidence(); evidence.bind(config_path)
    all_test, all_val, train_data, identities, diagnostics, trajectory = [], [], {}, {}, {}, []
    for domain in DOMAINS:
        spec = config['domains'][domain]
        require(set(spec) == {'train_data', 'labels', 'evaluations'}
                and set(spec['labels']) == {'test', 'validation'}, 'Explicit train data and independent labels required')
        from decider_usersim.sidreasoner_domain_rl_rank_data import TrainingDataset
        train = TrainingDataset(spec['train_data']); manifest = train.manifest
        require(len(train) == TRAIN_COUNTS[domain] and manifest['domain'] == domain
                and manifest.get('author_rows_unchanged') is True and manifest.get('source_split') == 'train'
                and manifest.get('validation_test_rows_used') is False, 'RL train dataset protocol changed')
        evidence.bind(Path(spec['train_data']) / 'COMPLETE'); evidence.bind(Path(spec['train_data']) / 'manifest.json')
        for item in manifest['files'].values():
            evidence.bind(Path(spec['train_data']) / item['file'], item['sha256'])
        train_data[domain] = {**training_k_audit(train), **RANK_PROVENANCE,
            'n_questions': len(train), 'gt_injected_count': manifest['gt_injected_count'],
            'gt_injected_fraction': manifest['gt_injected_count'] / len(train),
            'natural_gt_in_pool_count': manifest['natural_gt_in_pool_count'],
            'gold_position_counts': manifest['gold_position_counts'],
            'manifest_sha256': digest(Path(spec['train_data']) / 'manifest.json')}
        natural = manifest['natural_gt_in_pool_count']; injected = manifest['gt_injected_count']
        effective = natural * SAMPLE_WEIGHTING['natural'] + injected * SAMPLE_WEIGHTING['injected']
        train_data[domain].update(effective_weight_sum=effective,
            natural_sample_weight=1.0, injected_sample_weight=0.1,
            injected_weight_fraction=injected * SAMPLE_WEIGHTING['injected'] / effective,
            natural_weight_fraction=natural * SAMPLE_WEIGHTING['natural'] / effective,
            counts_are_full_unweighted_rows=True)
        require(set(spec['evaluations']) == {f'epoch{epoch}' for epoch in EVALUATED_EPOCHS},
                'SFT epoch0 and all three completed RL epochs must be reported')
        by_split = {'test': {}, 'validation': {}}; identities[domain] = {}
        for epoch in EVALUATED_EPOCHS:
            identity = None
            require(set(spec['evaluations'][f'epoch{epoch}']) == {'test', 'validation'},
                    'Need full natural validation and test for SFT and every RL epoch')
            for split in ('test', 'validation'):
                evaluated, records = load_evaluation(spec['evaluations'][f'epoch{epoch}'][split], evidence, spec['labels'][split])
                require(evaluated.get('epoch') == epoch and evaluated.get('domain') == domain
                        and evaluated.get('split') == split and evaluated.get('inference_variant') == 'rank_hint_v1',
                        'Evaluation swapped epoch/domain/split or omitted TIGER rank hints')
                if epoch == 0:
                    from train_sidreasoner_domain_rl_rank import INIT_PINS
                    require(evaluated.get('policy') == 'sft4375'
                            and evaluated['adapter']['files_sha256'] == INIT_PINS,
                            'Epoch0 control is not the exact clean SFT4375')
                    fingerprint = {'domain': domain, 'epoch': 0, 'adapter': evaluated['adapter'], 'policy': 'sft4375'}
                else:
                    training = verify_training_recipe(training_config_from_evaluation(evaluated), domain, epoch)
                    require(training['data_sha256'] == train_data[domain]['manifest_sha256']
                            and normalize_k_counts(training['k_counts']) == train_data[domain]['k_counts'],
                            'Compared model trained on a different native dataset or K distribution')
                    fingerprint = {'domain': domain, 'epoch': epoch, 'adapter': evaluated['adapter'],
                        'training_config_sha256': hashlib.sha256(canonical(training)).hexdigest(),
                        'data_sha256': training['data_sha256'], 'objective': training['objective'],
                        'reference_identity': training['reference_identity'], 'rank_provenance': RANK_PROVENANCE}
                require(identity is None or identity == fingerprint, 'Test and validation used different policies')
                identity = fingerprint; by_split[split][method_for_epoch(epoch)] = records
            identities[domain][f'epoch{epoch}'] = identity
        run = Path(identities[domain]['epoch3']['adapter']['path']).parent.parent
        diagnostics[domain], events = load_training_diagnostics(run, domain, evidence)
        trajectory.extend(events)
        all_test.extend(join_domain(domain, 'test', by_split['test']))
        all_val.extend(join_domain(domain, 'validation', by_split['validation']))
    metrics, comparisons = summarize(all_test, **bootstrap)
    validation = {scope: summary(group) for scope, group in scopes(all_val).items()}
    for name in SOURCES:
        evidence.bind(ROOT / name)
    payload = {'schema': SCHEMA, 'status': 'PASS', 'n_questions': len(all_test), 'n_validation': len(all_val),
        'unit': 'author_semantic_id_group', 'metrics': metrics, 'comparisons': comparisons,
        'validation_metrics': validation, 'training_data': train_data, 'domain_policy_identities': identities,
        'training_diagnostics':diagnostics,
        'model_scope': 'one independently fitted adapter per domain; overall is query-weighted aggregation',
        'epochs': 3, 'objective': '0.8*(1-p_GT) + 0.2*CE + 0.001*KL(policy||SFT4375)',
        'objective_revision': OBJECTIVE_REVISION, 'sample_weighting': SAMPLE_WEIGHTING,
        'objective_reduction': 'sample_weighted_question_mean', 'validation_test_weighting': 'none',
        'optimizer_batch_loss_formula': 'sum_i w_i*(0.8*(1-p_GT_i)+0.2*CE_i+0.001*KL_i)/sum_i(w_i)',
        'reward_weight': .8, 'ce_weight': .2, 'kl_weight': .001, 'training_candidate_k_range': [8, 14],
        'training_source_natural_pool_size': 14, 'validation_test_natural_candidate_count': 10,
        'rank_provenance': RANK_PROVENANCE, 'evaluation_prompt_variant': 'rank_hint_v1',
        'reference_policy': 'sft4375', 'reference_frozen': True, 'reference_temperature': 1.,
        'reference_identity': identities[DOMAINS[0]]['epoch1']['reference_identity'],
        'train_gt_injection': True, 'test_gt_injection': False, 'validation_gt_injection': False,
        'all_official_test_rows_preserved': True, 'duplicate_rows_preserved': True,
        'fixed_pool_recall_at_10_invariant': True, 'test_used_for_selection': False,
        'primary_metrics': list(METRICS[:-1]), 'confidence_intervals': bootstrap,
        'all_decider_methods_share_rank_hints': True, 'historical_unhinted_methods_excluded': True,
        'sft4375_amazon_finetuning_exposure': False, 'foundation_pretraining_exposure': 'unknown',
        'evidence_sha256': evidence.files}
    atomic(out / 'comparison.json', payload)
    for filename, records in (('per_query.jsonl', all_test), ('validation_per_query.jsonl', all_val),
                              ('training_trajectory.jsonl', trajectory)):
        with (out / filename).open('wb') as stream:
            for row in records:
                stream.write(canonical(row) + b'\n')
    (out / 'report.md').write_text(markdown(payload))
    atomic(out / 'COMPLETE', {'schema': SCHEMA, 'status': 'PASS', 'config_sha256': digest(config_path),
        'evidence_sha256': evidence.files, 'files_sha256': {name: digest(out / name)
            for name in ('comparison.json', 'report.md', 'per_query.jsonl', 'validation_per_query.jsonl',
                         'training_trajectory.jsonl')}})
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True); parser.add_argument('--out', required=True)
    args = parser.parse_args(argv); result = build_report(args.config, args.out)
    print(json.dumps({'status': result['status'], 'n_questions': result['n_questions'],
                      'report': str(Path(args.out) / 'report.md')}))


if __name__ == '__main__':
    main()


