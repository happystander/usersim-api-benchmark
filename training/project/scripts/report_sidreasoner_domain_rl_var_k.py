#!/usr/bin/env python3
"""Natural Top-10 author-test comparison after RL with randomized training K=8..14."""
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

SCHEMA = 'sidreasoner_domain_rl_var_k_report_v4'
CONFIG_SCHEMA = 'sidreasoner_domain_rl_var_k_report_config_v4'
DOMAINS = ('amazon_industrial', 'amazon_games', 'amazon_office')
TRAIN_COUNTS = dict(zip(DOMAINS, (36259, 49133, 38924)))
TEST_COUNTS = dict(zip(DOMAINS, (4533, 6142, 4866)))
VAL_COUNTS = dict(zip(DOMAINS, (4532, 6142, 4866)))
BASE_METHODS = ('tiger', 'sft4375', 'rl2084')
NEW_METHODS = ('domain_rl_epoch1', 'domain_rl_epoch2')
METHODS = BASE_METHODS + NEW_METHODS
METRICS = ('recall_at_1', 'recall_at_5', 'recall_at_10', 'ndcg_at_5', 'ndcg_at_10', 'mrr_at_10', 'pool_recall')
BASE_FILES = ('comparison.json', 'report.md', 'per_query.jsonl')
RL_WARNING = ('旧 RL2084 使用过另一套 Amazon 划分，无法证明与作者测试集隔离；'
              '仅保留为描述性参考，不用于认定本轮 RL 的无泄漏收益。')
SOURCES = ('scripts/report_sidreasoner_domain_rl_var_k.py', 'scripts/evaluate_sidreasoner_domain_rl_var_k.py',
           'scripts/train_sidreasoner_domain_rl_var_k.py', 'src/decider_usersim/sidreasoner_domain_rl_var_k.py',
           'src/decider_usersim/sidreasoner_domain_rl.py',
           'src/decider_usersim/sidreasoner_domain_rl_kl.py',
           'src/decider_usersim/sidreasoner_domain_rl_var_k_data.py')
K_VALUES = tuple(range(8, 15))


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
    require(manifest.get('schema') == 'sidreasoner_domain_rl_var_k_native_v4'
            and manifest.get('candidate_k_range') == [8, 14]
            and manifest.get('source_natural_pool_size') == 14
            and manifest.get('candidate_k_policy')
            == 'sample_id_seeded_uniform_integer_gt_independent_draw_once_before_truncation',
            'Training did not use GT-independent random K in the requested 8..14 range')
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
    from train_sidreasoner_domain_rl_var_k import INIT_PINS, STAGE
    n = TRAIN_COUNTS[domain]; steps = math.ceil(n / 48)
    require(config.get('stage') == STAGE and config.get('schema') == 'sidreasoner_domain_rl_var_k_run_v4'
            and config.get('domain') == domain and config.get('n_train') == n
            and config.get('epochs') == 2 and config.get('global_batch') == 48
            and config.get('updates_per_epoch') == steps and config.get('total_updates') == 2 * steps,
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
    require(epoch in (1, 2), 'Expected completed epoch 1 or 2')
    return config


def load_baseline(directory, evidence, expected_complete=None):
    """Verify copied sealed files, without dereferencing original host paths."""
    directory = Path(directory).resolve()
    marker = read(directory / 'COMPLETE'); evidence.bind(directory / 'COMPLETE', expected_complete)
    require(marker.get('schema') == 'sidreasoner_tiger_decider_report_v1'
            and marker.get('status') == 'PASS' and set(marker.get('files_sha256', {})) == set(BASE_FILES),
            'Baseline must be the completed author-split three-policy report')
    for name in BASE_FILES:
        evidence.bind(directory / name, marker['files_sha256'][name])
    comparison = read(directory / 'comparison.json')
    require(comparison.get('status') == 'PASS' and comparison.get('n_questions') == sum(TEST_COUNTS.values())
            and comparison.get('unit') == 'author_semantic_id_group'
            and comparison.get('all_official_test_rows_preserved') is True
            and comparison.get('gt_injection') is False and comparison.get('seen_filter') is False
            and comparison.get('fixed_pool_recall_at_10_invariant') is True,
            'Baseline changed the natural full author test protocol')
    records = list(rows(directory / 'per_query.jsonl'))
    indexed = index_unique(records, 'baseline')
    require(len(records) == sum(TEST_COUNTS.values()), 'Baseline dropped author rows')
    require(Counter(row['domain'] for row in records) == Counter(TEST_COUNTS), 'Baseline domain count changed')
    counters = Counter()
    for row in records:
        domain = row['domain']; index = counters[domain]; counters[domain] += 1
        require(row['sample_id'] == f'{domain}:test:{index:08d}' and set(row['models']) == set(BASE_METHODS),
                'Baseline reordered, deduplicated or relabeled physical author rows')
        for name in BASE_METHODS:
            row['models'][name] = verify_metrics(row['models'][name])
        require(len({row['models'][name]['pool_recall'] for name in BASE_METHODS}) == 1,
                'Baseline methods changed Top-10 candidate membership')
    return indexed, comparison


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


def join_test_domain(domain, baseline, epoch_rows):
    """Keep misses and duplicated physical author rows in the complete denominator."""
    expected = TEST_COUNTS[domain]
    require(set(epoch_rows) == set(NEW_METHODS), 'Need both completed domain RL epochs')
    require(all(len(records) == expected for records in epoch_rows.values()), 'RL test denominator changed')
    output = []
    for index in range(expected):
        sample = f'{domain}:test:{index:08d}'; source = baseline[sample]
        result = {key: source[key] for key in ('sample_id', 'domain', 'user_id', 'target_sid',
                                               'target_group_size', 'collision_target')}
        result['split'] = 'test'; result['models'] = {key: dict(value) for key, value in source['models'].items()}
        first_pool = None
        for method in NEW_METHODS:
            row = epoch_rows[method][index]
            metrics, tiger = validate_inference_row(row, domain=domain, split='test', index=index)
            require(all(row[key] == source[key] for key in ('sample_id', 'domain', 'user_id', 'target_sid')),
                    'RL predictions were joined against a different author target or user')
            require(row.get('target_group_size', source['target_group_size']) == source['target_group_size'],
                    'RL evaluation changed the target SID collision group')
            natural, _ = candidate_orders(row)
            require(first_pool is None or natural == first_pool, 'Epochs used different natural TIGER pools')
            first_pool = natural
            require(tiger == result['models']['tiger'], 'RL inference changed its baseline TIGER SID ranking')
            result['models'][method] = metrics
        require(len({value['recall_at_10'] for value in result['models'].values()}) == 1,
                'Natural fixed-pool Recall@10 invariant failed')
        output.append(result)
    return output


def join_validation_domain(domain, epoch_rows):
    expected = VAL_COUNTS[domain]
    require(set(epoch_rows) == set(NEW_METHODS)
            and all(len(records) == expected for records in epoch_rows.values()), 'Validation denominator changed')
    output = []
    for index in range(expected):
        first = epoch_rows[NEW_METHODS[0]][index]
        record = {key: first[key] for key in ('sample_id', 'domain', 'user_id', 'split', 'target_sid')}
        record['models'] = {}; original = None
        for method in NEW_METHODS:
            row = epoch_rows[method][index]
            metrics, tiger = validate_inference_row(row, domain=domain, split='validation', index=index)
            require(all(row[key] == record[key] for key in record if key != 'models'),
                    'Validation epochs changed the physical target or user')
            natural, _ = candidate_orders(row)
            require(original is None or natural == original, 'Validation epochs changed natural SID candidates')
            original = natural; record['models'][method] = metrics; record['models']['tiger'] = tiger
        output.append(record)
    return output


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
            comparisons[right + '_minus_' + left] = {scope: paired(group, left, right, resamples=resamples, seed=seed)
                                                    for scope, group in groups.items()}
    comparisons['domain_rl_epoch2_minus_domain_rl_epoch1'] = {
        scope: paired(group, NEW_METHODS[0], NEW_METHODS[1], resamples=resamples, seed=seed)
        for scope, group in groups.items()}
    return metrics, comparisons


def load_evaluation(directory, evidence, labels_directory):
    # The new evaluator performs all base/adapter/train/cache/prediction checks
    # without allocating a GPU. This import is intentionally lazy for CPU tests.
    from evaluate_sidreasoner_domain_rl_var_k import audit_evaluation, sid_metrics
    directory = Path(directory).resolve(); labels_directory = Path(labels_directory).resolve()
    config, predictions = audit_evaluation(directory)
    evidence.seal(directory); evidence.seal(directory / 'metrics')
    metadata = read(directory / 'metrics/metrics.json')
    label_seal = read(labels_directory / 'COMPLETE'); label_manifest = read(labels_directory / 'manifest.json')
    evidence.bind(labels_directory / 'COMPLETE')
    evidence.bind(labels_directory / 'manifest.json', label_seal['manifest_sha256'])
    require(label_seal.get('status') == 'PASS'
            and label_manifest.get('schema') == 'sidreasoner_rerank_labels_v1'
            and label_manifest['native_manifest_sha256'] == config['data_manifest_sha256']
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


def markdown(payload):
    lines = ['# 作者 TIGER 划分：三域独立 Decider RL（训练 K＝8～14，KL＝0.001）', '',
        '三个域分别训练一个 LoRA adapter，各自从同一 SFT4375 权重开始；不是混合三域训练的单一模型。',
        '每域使用作者 TIGER 的全部训练行，独立 shuffle，训练 2 个完整 epoch。',
        '训练先取各域 TIGER 自然 Top-14，再按每条样例独立抽取的整数 K∈[8,14] 保留 Top-K。',
        'K 的种子只依赖样例 ID 和固定 seed，与 GT 无关；同一缓存样例的 K 在两个 epoch 中保持一致。',
        'GT 不在 Top-K 池时，均匀随机选择其中一个位置，用 GT 的完整 SID 组替换。',
        '候选顺序另外打乱；分数、替换位置和插入标记都不会出现在模型输入中。', '',
        '`L = 0.8 × (1 − p(GT)) + 0.2 × [−log p(GT)] + 0.001 × KL(p || q)`。',
        '奖励为正确 1、错误 0；精确求期望，不采样。`KL(p || q) = Σ p(a) log[p(a)/q(a)]`，按当前样例全部 K 个有效候选计算。',
        '`q` 来自独立、完全冻结的 SFT4375 GPU 参考模型，温度为 1；每个域均使用同一已校验 SHA 的参考权重。',
        '不使用 PPO 或优势归一化。LoRA r16/alpha32、LR1e-6、batch48。', '',
        '**测试和验证一律使用自然 Top-10，不插入 GT，也不删除未召回样本。**',
        'SID 碰撞组保留全部商品标题；主指标是 SID 组命中，不能称为唯一商品 ID 命中。',
        f"测试保留作者全部 {payload['n_questions']:,} 行；验证保留全部 {payload['n_validation']:,} 行。", '',
        '| 数据域 | 训练行数 | GT需注入数 | 注入率 |', '|---|---:|---:|---:|']
    for domain, data in payload['training_data'].items():
        lines.append(f"| {domain} | {data['n_questions']} | {data['gt_injected_count']} | {data['gt_injected_fraction']:.2%} |")
    lines += ['', '## 训练候选数量与 GT 注入分布', '',
        '以下统计从实际 native nopts、golds 和逐行标签重新计算，并核对缓存 manifest。', '',
        '| 数据域 | K | 训练行数 | 占本域训练集 | GT注入数 | 此K注入率 |',
        '|---|---:|---:|---:|---:|---:|']
    for domain, data in payload['training_data'].items():
        for k in K_VALUES:
            key = str(k); rate = data['injected_fractions_by_k'][key]
            rate_text = f'{rate:.2%}' if rate is not None else '—'
            lines.append(f"| {domain} | {k} | {data['k_counts'][key]} | {data['k_fractions'][key]:.2%} | "
                         f"{data['injected_counts_by_k'][key]} | {rate_text} |")
    lines += ['', '## 完整测试集', '',
              '| 范围 | 方法 | N | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 | MRR@10 | GT未召回 |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for scope, methods in payload['metrics'].items():
        for method, value in methods.items():
            lines.append(f"| {scope} | {method} | {value['n_questions']} | {value['recall_at_5']:.6f} | "
                         f"{value['ndcg_at_5']:.6f} | {value['recall_at_10']:.6f} | {value['ndcg_at_10']:.6f} | "
                         f"{value['mrr_at_10']:.6f} | {value['gt_absent_count']} |")
    lines += ['', '固定 Top-10 候选内重排的 Recall@10 保持不变，排序改善看 Recall@5 和 NDCG@5/@10。',
        'epoch1/epoch2 的测试结果均按预定训练日程报告，不用测试分数选择模型或调参。', '',
        '## 相对 TIGER 与 SFT 的配对变化', '',
        '| 比较（右减左） | 范围 | 指标 | Δ | 95%区间 |', '|---|---|---|---:|---|']
    for comparison, groups in payload['comparisons'].items():
        for scope, result in groups.items():
            for name in ('recall_at_5', 'ndcg_at_5', 'ndcg_at_10'):
                ci = result['paired_ci95']['intervals'][name]
                lines.append(f"| {comparison} | {scope} | {name} | {result['delta_right_minus_left'][name]:.6f} | "
                             f"[{ci['low']:.6f}, {ci['high']:.6f}] |")
    lines += ['', '按 (数据域, 作者用户 ID) 成组配对 bootstrap，保留每组全部查询；区间未作多重比较校正。',
              '', '## 验证集诊断', '',
              '| 范围 | 方法 | N | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 |',
              '|---|---|---:|---:|---:|---:|---:|']
    for scope, methods in payload['validation_metrics'].items():
        for method, value in methods.items():
            lines.append(f"| {scope} | {method} | {value['n_questions']} | {value['recall_at_5']:.6f} | "
                         f"{value['ndcg_at_5']:.6f} | {value['recall_at_10']:.6f} | {value['ndcg_at_10']:.6f} |")
    lines += ['', '## 适用范围', '', RL_WARNING,
        '新 RL 的训练行仅来自本域作者 train 文件；作者 CSV 缺少原始事件时间戳，仍沿用此前发布文件审计的限制。',
        '基础模型预训练数据暴露未知。本次结果反映指定 TIGER 候选池内重排能力。',
        '[论文与协议](https://arxiv.org/html/2603.23183v2#S4.SS1.SSS1)、'
        '[作者仓库](https://github.com/HappyPointer/SIDReasoner/tree/2575927501d3412100c02cd8921867ec1f60a4d4)。', '']
    return '\n'.join(lines)


def build_report(config_path, out):
    config_path = Path(config_path).resolve(); out = Path(out).resolve(); config = read(config_path)
    require(config.get('schema') == CONFIG_SCHEMA and set(config.get('domains', {})) == set(DOMAINS),
            'Need explicit report config for all three independent domains')
    bootstrap = config.get('bootstrap', {'resamples': 2000, 'seed': 42})
    require(set(bootstrap) == {'resamples', 'seed'} and type(bootstrap['resamples']) is int
            and bootstrap['resamples'] >= 20, 'Invalid explicit bootstrap parameters')
    if (out / 'COMPLETE').is_file():
        marker = read(out / 'COMPLETE')
        require(marker['config_sha256'] == digest(config_path), 'Completed report config changed')
        for name, expected in marker['files_sha256'].items():
            require(digest(out / name) == expected, 'Completed report output changed')
        for name, expected in marker['evidence_sha256'].items():
            require(digest(name) == expected, 'Completed report evidence changed')
        return read(out / 'comparison.json')
    permitted = {'comparison.json', 'comparison.json.tmp', 'report.md', 'per_query.jsonl', 'validation_per_query.jsonl'}
    require(not out.exists() or all(path.name in permitted for path in out.iterdir()), 'Refuse overwriting unrelated output')
    out.mkdir(parents=True, exist_ok=True); evidence = Evidence(); evidence.bind(config_path)
    baseline, baseline_comparison = load_baseline(config['baseline'], evidence, config.get('baseline_complete_sha256'))
    all_test, all_val, train_data, identities = [], [], {}, {}
    for domain in DOMAINS:
        spec = config['domains'][domain]
        require(set(spec.get('labels', {})) == {'test', 'validation'}, 'Need explicit independent labels for test and validation')
        from decider_usersim.sidreasoner_domain_rl_var_k_data import TrainingDataset
        train = TrainingDataset(spec['train_data']); manifest = train.manifest
        require(len(train) == TRAIN_COUNTS[domain] and manifest['domain'] == domain
                and manifest.get('author_rows_unchanged') is True and manifest.get('source_split') == 'train'
                and manifest.get('validation_test_rows_used') is False, 'RL train dataset protocol changed')
        evidence.bind(Path(spec['train_data']) / 'COMPLETE'); evidence.bind(Path(spec['train_data']) / 'manifest.json')
        for item in manifest['files'].values():
            evidence.bind(Path(spec['train_data']) / item['file'], item['sha256'])
        train_data[domain] = {**training_k_audit(train),
            'n_questions': len(train), 'gt_injected_count': manifest['gt_injected_count'],
            'gt_injected_fraction': manifest['gt_injected_count'] / len(train),
            'natural_gt_in_pool_count': manifest['natural_gt_in_pool_count'],
            'gold_position_counts': manifest['gold_position_counts'],
            'manifest_sha256': digest(Path(spec['train_data']) / 'manifest.json')}
        require(set(spec['evaluations']) == {'epoch1', 'epoch2'}, 'Both completed RL epochs must be reported')
        by_split = {'test': {}, 'validation': {}}; identities[domain] = {}
        for epoch in (1, 2):
            identity = None
            require(set(spec['evaluations'][f'epoch{epoch}']) == {'test', 'validation'}, 'Need natural validation and test per epoch')
            for split in ('test', 'validation'):
                directory = spec['evaluations'][f'epoch{epoch}'][split]
                evaluated, records = load_evaluation(directory, evidence, spec['labels'][split])
                require(evaluated.get('epoch') == epoch and evaluated.get('domain') == domain
                        and evaluated.get('split') == split, 'Evaluation swapped epoch, domain or split')
                training = verify_training_recipe(training_config_from_evaluation(evaluated), domain, epoch)
                require(training['data_sha256'] == train_data[domain]['manifest_sha256'], 'Compared model trained on a different native dataset')
                require(normalize_k_counts(training['k_counts']) == train_data[domain]['k_counts'],
                        'Trained option-count distribution differs from actual native data')
                fingerprint = {'domain': domain, 'epoch': epoch, 'adapter': evaluated['adapter'],
                    'training_config_sha256': hashlib.sha256(canonical(training)).hexdigest(),
                    'data_sha256': training['data_sha256'], 'objective': training['objective'],
                    'reference_identity': training['reference_identity']}
                require(identity is None or identity == fingerprint, 'Test and validation used different policies')
                identity = fingerprint
                by_split[split][f'domain_rl_epoch{epoch}'] = records
            identities[domain][f'epoch{epoch}'] = identity
        all_test.extend(join_test_domain(domain, baseline, by_split['test']))
        all_val.extend(join_validation_domain(domain, by_split['validation']))
    metrics, comparisons = summarize(all_test, **bootstrap)
    validation = {scope: summary(group) for scope, group in scopes(all_val).items()}
    for name in SOURCES:
        evidence.bind(ROOT / name)
    payload = {'schema': SCHEMA, 'status': 'PASS', 'n_questions': len(all_test), 'n_validation': len(all_val),
        'unit': 'author_semantic_id_group', 'metrics': metrics, 'comparisons': comparisons,
        'validation_metrics': validation, 'training_data': train_data, 'domain_policy_identities': identities,
        'model_scope': 'one independently fitted adapter per domain; overall is query-weighted aggregation',
        'objective': '0.8*(1-p_GT) + 0.2*CE + 0.001*KL(policy||SFT4375)',
        'reward_weight': .8, 'ce_weight': .2, 'kl_weight': .001,
        'training_candidate_k_range': [8, 14], 'training_source_natural_pool_size': 14,
        'validation_test_natural_candidate_count': 10,
        'reference_policy': 'sft4375', 'reference_frozen': True, 'reference_temperature': 1.,
        'reference_identity': identities[DOMAINS[0]]['epoch1']['reference_identity'],
        'train_gt_injection': True, 'test_gt_injection': False, 'validation_gt_injection': False,
        'all_official_test_rows_preserved': True, 'duplicate_rows_preserved': True,
        'fixed_pool_recall_at_10_invariant': True, 'test_used_for_selection': False,
        'primary_metrics': ['recall_at_5', 'ndcg_at_5', 'recall_at_10', 'ndcg_at_10'],
        'confidence_intervals': bootstrap, 'old_rl2084_reference_only': True, 'old_rl2084_warning': RL_WARNING,
        'sft4375_amazon_finetuning_exposure': False, 'foundation_pretraining_exposure': 'unknown',
        'baseline_schema': baseline_comparison['schema'], 'evidence_sha256': evidence.files}
    atomic(out / 'comparison.json', payload)
    for filename, records in (('per_query.jsonl', all_test), ('validation_per_query.jsonl', all_val)):
        with (out / filename).open('wb') as stream:
            for row in records:
                stream.write(canonical(row) + b'\n')
    (out / 'report.md').write_text(markdown(payload))
    atomic(out / 'COMPLETE', {'schema': SCHEMA, 'status': 'PASS', 'config_sha256': digest(config_path),
        'evidence_sha256': evidence.files, 'files_sha256': {name: digest(out / name)
            for name in ('comparison.json', 'report.md', 'per_query.jsonl', 'validation_per_query.jsonl')}})
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True); parser.add_argument('--out', required=True)
    args = parser.parse_args(argv); result = build_report(args.config, args.out)
    print(json.dumps({'status': result['status'], 'n_questions': result['n_questions'], 'report': str(Path(args.out) / 'report.md')}))


if __name__ == '__main__':
    main()
