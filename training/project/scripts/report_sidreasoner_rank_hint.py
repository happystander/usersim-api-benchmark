#!/usr/bin/env python3
"""Paired, full-split audit of a TIGER-rank hint added only at inference.

Config shape: domains -> domain -> {labels: {split: label_dir}, evaluations:
{model: {split: {no_hint: eval_dir, rank_hint: eval_dir}}}}. Models are the
clean sft4375 control or the exact completed domain RL epoch1/epoch2. A config
may cover a subset, but every reported comparison requires both variants.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
from decider_usersim.amazon_natural_rerank import canonical, digest, require
from report_sidreasoner_domain_rl_var_k import Evidence, METRICS, paired, rank_values

SCHEMA = 'sidreasoner_rank_hint_report_v1'
CONFIG_SCHEMA = 'sidreasoner_rank_hint_report_config_v1'
LEGACY_SCHEMA = 'decider_sidreasoner_probability_rerank_v1'
PLAIN_SCHEMA = 'sidreasoner_independent_domain_probability_rerank_var_k_v4'
HINT_SCHEMA = 'sidreasoner_independent_domain_probability_rerank_rank_hint_v1'
COUNTS = {'amazon_industrial': {'validation': 4532, 'test': 4533},
          'amazon_games': {'validation': 6142, 'test': 6142},
          'amazon_office': {'validation': 4866, 'test': 4866}}
EPOCHS = {'sft4375': 0, 'epoch1': 1, 'epoch2': 2}
IDENTICAL_PREDICTION_FIELDS = (
    'sample_id', 'domain', 'split', 'user_id', 'index', 'candidate_item_ids',
    'candidate_scores', 'candidate_sid_item_groups', 'candidate_unit',
    'history_available_count', 'history_kept_count', 'history_start_index',
    'n_options', 'permutation_seed', 'prompt_candidate_item_ids',
    'prompt_original_ranks', 'requested_k',
)
OUTPUT_FILES = ('comparison.json', 'per_query.jsonl', 'report.md')
SOURCES = ('scripts/report_sidreasoner_rank_hint.py',
           'scripts/report_sidreasoner_domain_rl_var_k.py')


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            require(bool(line.strip()), 'Blank JSONL record')
            yield json.loads(line)


def atomic(path, value):
    path = Path(path); temp = path.with_name(path.name + '.tmp')
    temp.write_bytes(canonical(value) + b'\n'); temp.replace(path)


def bind_config_evidence(config, evidence):
    """Pin the files actually audited, not stale paths embedded in old reports."""
    for name, expected in config['source_sha256'].items():
        evidence.bind(ROOT / name if not Path(name).is_absolute() else name, expected)
    for key in ('base', 'adapter'):
        identity = config[key]
        for name, expected in identity['files_sha256'].items():
            evidence.bind(Path(identity['path']) / name, expected)
    directory = Path(config['data']).resolve()
    evidence.bind(directory / 'manifest.json', config['data_manifest_sha256'])
    evidence.bind(directory / 'COMPLETE', config.get('data_complete_sha256'))
    manifest = read(directory / 'manifest.json')
    for key, value in manifest.get('files', {}).items():
        name = value.get('file', key); path = (directory / name).resolve()
        require(path.is_relative_to(directory), 'Native evidence path escaped directory')
        evidence.bind(path, value['sha256'])


def load_labels(directory, expected_native, n_questions, evidence):
    directory = Path(directory).resolve(); marker = read(directory / 'COMPLETE')
    evidence.bind(directory / 'COMPLETE')
    evidence.bind(directory / 'manifest.json', marker.get('manifest_sha256'))
    manifest = read(directory / 'manifest.json')
    require(marker.get('status') == 'PASS' and marker.get('manifest_sha256')
            and manifest.get('schema') == 'sidreasoner_rerank_labels_v1'
            and manifest.get('native_manifest_sha256') == expected_native
            and manifest.get('n_questions') == n_questions,
            'Independent labels bind another complete natural cohort')
    path = (directory / manifest['labels_file']).resolve()
    require(path.is_relative_to(directory), 'Label path escaped directory')
    evidence.bind(path, manifest['labels_sha256'])
    labels = list(rows(path))
    require(len(labels) == n_questions and len({row['sample_id'] for row in labels}) == n_questions,
            'Independent labels omitted or duplicated author rows')
    return labels


def load_evaluation(directory, labels_directory, variant, evidence):
    """Full CPU evaluator audits plus independent-GT metric recomputation."""
    from evaluate_sidreasoner_domain_rl_var_k import sid_metrics
    directory = Path(directory).resolve(); declared = read(directory / 'run_config.json')
    schema = declared.get('schema')
    if variant == 'rank_hint':
        require(schema == HINT_SCHEMA, 'Rank-hint source has wrong evaluator schema')
        from evaluate_sidreasoner_rank_hint import audit_evaluation
    elif schema == LEGACY_SCHEMA:
        from evaluate_decider_sidreasoner_rerank import audit_evaluation
    else:
        require(variant == 'no_hint' and schema == PLAIN_SCHEMA, 'No-hint source has wrong evaluator schema')
        from evaluate_sidreasoner_domain_rl_var_k import audit_evaluation
    config, predictions = audit_evaluation(directory)
    evidence.seal(directory); bind_config_evidence(config, evidence)
    native = (config.get('baseline_native_manifest_sha256') if variant == 'rank_hint'
              else config['data_manifest_sha256'])
    labels = load_labels(labels_directory, native, config['n_questions'], evidence)
    recomputed = sid_metrics(predictions, labels); per_query = recomputed.pop('per_query')
    if schema != LEGACY_SCHEMA:
        evidence.seal(directory / 'metrics')
        metadata = read(directory / 'metrics/metrics.json')
        require(list(rows(directory / 'metrics/per_query.jsonl')) == per_query,
                'Published per-query metrics differ from independent GT and probabilities')
        require(all(metadata.get(key) == value for key, value in recomputed.items()),
                'Published summary differs from complete-cohort recomputation')
        require(metadata.get('status') == 'PASS'
                and metadata.get('evaluation_complete_sha256') == digest(directory / 'COMPLETE')
                and metadata.get('labels_manifest_sha256') == digest(Path(labels_directory) / 'manifest.json')
                and all(metadata.get(key) == config.get(key)
                        for key in ('domain', 'split', 'policy', 'epoch', 'n_questions')),
                'Metrics bound another policy/cohort/evaluation')
    return config, predictions, per_query


def metric_summary(records):
    require(bool(records), 'Cannot summarize empty paired cohort')
    methods = tuple(records[0]['models'])
    return {method: {'n_questions': len(records),
        'gt_absent_count': sum(not row['models'][method]['recall_at_10'] for row in records),
        **{name: math.fsum(row['models'][method][name] for row in records) / len(records) for name in METRICS}}
        for method in methods}


def paired_cohort(domain, split, model, plain, hint):
    """Permit changed tokens, never changed histories, options, GT or policies."""
    cfg0, predictions0, metrics0 = plain; cfg1, predictions1, metrics1 = hint
    expected = COUNTS[domain][split]
    require(len(predictions0) == len(predictions1) == len(metrics0) == len(metrics1) == expected,
            'Paired cohort must preserve every physical author row')
    require(cfg1.get('inference_variant') == 'rank_hint_v1'
            and cfg1.get('baseline_native_manifest_sha256') == cfg0.get('data_manifest_sha256'),
            'Rank hint does not derive from the paired unchanged natural cache')
    if cfg0.get('data_complete_sha256'):
        require(cfg1.get('baseline_complete_sha256') == cfg0['data_complete_sha256'],
                'Rank-hint baseline completion seal differs from no-hint evaluation')
    for key in ('base', 'adapter'):
        require(cfg0[key]['files_sha256'] == cfg1[key]['files_sha256'],
                'Hint comparison used different model tensors or adapter metadata')
    expected_epoch = EPOCHS[model]
    require(cfg0.get('epoch', 0) == cfg1.get('epoch') == expected_epoch,
            'Compared policy is not the declared completed epoch')
    if model == 'sft4375':
        require(cfg0.get('policy') == cfg1.get('policy') == 'sft4375', 'Wrong clean SFT control')
    result = []
    for index, (p0, p1, m0, m1) in enumerate(zip(predictions0, predictions1, metrics0, metrics1)):
        sample = f'{domain}:{split}:{index:08d}'
        require(all(row.get('sample_id') == sample and row.get('domain') == domain
                    and row.get('split') == split for row in (p0, p1, m0, m1)),
                'Paired rows reordered or used another domain/split')
        require(all(key in p0 and key in p1 and p0[key] == p1[key]
                    for key in IDENTICAL_PREDICTION_FIELDS),
                'Rank hint changed candidate pool/order, user history or option permutation')
        identity = ('user_id', 'target_sid', 'target_group_size')
        require(all(m0.get(key) == m1.get(key) for key in identity)
                and m0['user_id'] == p0['user_id'], 'Hint comparison changed GT label metadata')
        pool = p0['candidate_item_ids']; target = m0['target_sid']
        require(len(pool) == len(set(pool)) == 10 and p0['n_options'] == 10,
                'Only natural Top-10 candidate pools may be compared')
        values = {'tiger': rank_values(pool.index(target) + 1 if target in pool else None)}
        for variant, prediction, metric in (('no_hint', p0, m0), ('rank_hint', p1, m1)):
            ranking = prediction['reranked_item_ids']
            require(len(ranking) == 10 and set(ranking) == set(pool)
                    and metric['candidate_sids'] == pool and metric['reranked_sids'] == ranking,
                    'Inference/metrics changed the natural SID pool')
            rank = ranking.index(target) + 1 if target in ranking else None
            require(metric['gt_sid_rank'] == rank, 'Published metric rank differs from actual SID order')
            values[variant] = rank_values(rank)
        require(len({value['recall_at_10'] for value in values.values()}) == 1,
                'Natural fixed-pool Recall@10 invariant failed')
        result.append({'sample_id': sample, 'domain': domain, 'split': split, 'model': model,
            **{key: m0.get(key) for key in identity}, 'candidate_sids': pool,
            'prompt_candidate_sids': p0['prompt_candidate_item_ids'],
            'no_hint_input_ids_sha256': p0.get('input_ids_sha256'),
            'rank_hint_input_ids_sha256': p1.get('input_ids_sha256'), 'models': values})
    return result


def audit_cache_pair(plain_config, hint_config):
    from decider_usersim.amazon_natural_rerank import NaturalRerankDataset
    from decider_usersim.sidreasoner_rank_hint import RankHintDataset, validate_paired_cache
    baseline, hinted = NaturalRerankDataset(plain_config['data']), RankHintDataset(hint_config['data'])
    validate_paired_cache(baseline, hinted)
    return {key: hinted.manifest[key] for key in ('rank_hint_template', 'rank_hint_source',
        'rendered_retrieval_ranks', 'rendered_retrieval_scores', 'paired_original_prompt_tokens_verified',
        'paired_pool_history_shuffle_verified', 'unchanged_fields_sha256')}


def compare(records, *, resamples, seed):
    if resamples:
        result = paired(records, 'no_hint', 'rank_hint', resamples=resamples, seed=seed)
    else:
        result = {'n_questions': len(records), 'same_candidate_pool': True,
            'delta_right_minus_left': {name: math.fsum(row['models']['rank_hint'][name]
                - row['models']['no_hint'][name] for row in records) / len(records) for name in METRICS}}
    result['delta_percentage_points'] = {name: 100 * value
        for name, value in result['delta_right_minus_left'].items()}
    return result


def markdown(payload):
    lines = ['# TIGER 原排名提示：推理输入配对重评', '',
        '仅在每个候选文本后追加其真实 TIGER 原排名；没有新增训练或改变模型权重。',
        '历史、候选 Top-10 集合及顺序、选项打乱、独立 GT 均保持一致；输入 token 哈希和长度允许变化。',
        '保留每个已配置作者验证/测试划分的全部物理行；未召回 GT 仍计入分母，测试不补 GT。',
        '指标单位为作者 SID 组命中，不能等同于唯一商品 ID 命中。', '',
        '| 域 | 划分 | 权重 | 输入 | N | R@1 | R@5 | R@10 | NDCG@5 | NDCG@10 | MRR@10 |',
        '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for cohort in payload['cohorts']:
        for variant, values in cohort['metrics'].items():
            lines.append(f"| {cohort['domain']} | {cohort['split']} | {cohort['model']} | {variant} | "
                         f"{values['n_questions']} | {values['recall_at_1']:.6f} | {values['recall_at_5']:.6f} | "
                         f"{values['recall_at_10']:.6f} | {values['ndcg_at_5']:.6f} | "
                         f"{values['ndcg_at_10']:.6f} | {values['mrr_at_10']:.6f} |")
    lines += ['', '## 提示前后的配对变化', '',
        '以下为 rank_hint 减 no_hint，统一显示为百分点（NDCG、MRR 同样乘以 100）；R@10 必须为零变化。', '',
        '| 域 | 划分 | 权重 | 指标 | Δ百分点 | 95%区间（百分点） |', '|---|---|---|---|---:|---|']
    for cohort in payload['cohorts']:
        delta = cohort['comparison']
        for name in METRICS:
            if name == 'pool_recall': continue
            ci = delta.get('paired_ci95', {}).get('intervals', {}).get(name)
            interval = f"[{100 * ci['low']:.3f}, {100 * ci['high']:.3f}]" if ci else '未计算'
            lines.append(f"| {cohort['domain']} | {cohort['split']} | {cohort['model']} | {name} | "
                         f"{delta['delta_percentage_points'][name]:+.3f} | {interval} |")
    lines += ['', '若计算区间，使用 (数据域, 作者用户 ID) 聚类配对 bootstrap，保留用户的全部查询；未作多重比较校正。',
        '本次是固定候选池内的推理输入敏感性实验；不能据此宣称新增训练收益或域外泛化提升。',
        '各权重、数据域与划分的覆盖范围以上表为准；没有将缺少对照的结果并入整体均值。',
        '验证集和测试集分别报告。本轮提示方案由用户指定，未在本轮测试上搜索模板、融合权重或选择训练 checkpoint。', '']
    return '\n'.join(lines)


def build_report(config_path, out):
    config_path = Path(config_path).resolve(); out = Path(out).resolve(); config = read(config_path)
    require(config.get('schema') == CONFIG_SCHEMA and bool(config.get('domains'))
            and set(config['domains']) <= set(COUNTS), 'Invalid explicit rank-hint report coverage')
    bootstrap = config.get('bootstrap', {'resamples': 1000, 'seed': 42})
    require(set(bootstrap) == {'resamples', 'seed'} and type(bootstrap['resamples']) is int
            and (bootstrap['resamples'] == 0 or bootstrap['resamples'] >= 20)
            and type(bootstrap['seed']) is int, 'Invalid paired-bootstrap configuration')
    if (out / 'COMPLETE').exists():
        marker = read(out / 'COMPLETE')
        require(marker.get('schema') == SCHEMA and marker.get('status') == 'PASS'
                and marker.get('config_sha256') == digest(config_path), 'Sealed report config changed')
        for name, expected in marker['files_sha256'].items():
            require(digest(out / name) == expected, 'Sealed report output changed')
        for name, expected in marker['evidence_sha256'].items():
            require(digest(name) == expected, 'Sealed report evidence changed')
        return read(out / 'comparison.json')
    allowed = set(OUTPUT_FILES) | {name + '.tmp' for name in OUTPUT_FILES}
    require(not out.exists() or all(path.name in allowed for path in out.iterdir()),
            'Refuse overwriting unrelated output')
    out.mkdir(parents=True, exist_ok=True); evidence = Evidence(); evidence.bind(config_path)
    cohorts, per_query = [], []
    for domain, spec in config['domains'].items():
        evaluations = spec.get('evaluations', {})
        require(bool(evaluations) and set(evaluations) <= set(EPOCHS), 'Unsupported policy coverage')
        for model, splits in evaluations.items():
            require(bool(splits) and set(splits) <= {'test', 'validation'}, 'Unsupported split coverage')
            for split, sources in splits.items():
                require(set(sources) == {'no_hint', 'rank_hint'}, 'Every result needs both inference variants')
                require(split in spec.get('labels', {}), 'Independent labels are required per split')
                plain = load_evaluation(sources['no_hint'], spec['labels'][split], 'no_hint', evidence)
                hint = load_evaluation(sources['rank_hint'], spec['labels'][split], 'rank_hint', evidence)
                hint_recipe = audit_cache_pair(plain[0], hint[0])
                records = paired_cohort(domain, split, model, plain, hint)
                per_query.extend(records)
                cohorts.append({'domain': domain, 'split': split, 'model': model,
                    'n_questions': len(records), 'metrics': metric_summary(records),
                    'comparison': compare(records, **bootstrap),
                    'no_hint_evaluation': str(Path(sources['no_hint']).resolve()),
                    'rank_hint_evaluation': str(Path(sources['rank_hint']).resolve()),
                    'adapter_files_sha256': plain[0]['adapter']['files_sha256'],
                    'baseline_native_manifest_sha256': plain[0]['data_manifest_sha256'],
                    'hint_recipe': hint_recipe})
    for source in SOURCES:
        evidence.bind(ROOT / source)
    payload = {'schema': SCHEMA, 'status': 'PASS', 'cohorts': cohorts,
        'n_cohorts': len(cohorts), 'n_paired_inferences': len(per_query),
        'unit': 'author_semantic_id_group', 'inference_only_change': True,
        'new_training': False, 'candidate_count': 10, 'gt_injection': False,
        'same_candidates_and_history_and_permutation': True,
        'fixed_pool_recall_at_10_invariant': True, 'all_configured_official_rows_preserved': True,
        'duplicate_rows_preserved': True, 'test_used_for_selection': False,
        'confidence_intervals': bootstrap, 'evidence_sha256': evidence.files}
    atomic(out / 'comparison.json', payload)
    with (out / 'per_query.jsonl').open('wb') as stream:
        for row in per_query:
            stream.write(canonical(row) + b'\n')
    (out / 'report.md').write_text(markdown(payload))
    atomic(out / 'COMPLETE', {'schema': SCHEMA, 'status': 'PASS',
        'config_sha256': digest(config_path), 'evidence_sha256': evidence.files,
        'files_sha256': {name: digest(out / name) for name in OUTPUT_FILES}})
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True); parser.add_argument('--out', required=True)
    args = parser.parse_args(argv); result = build_report(args.config, args.out)
    print(json.dumps({'status': result['status'], 'n_cohorts': result['n_cohorts'],
        'n_paired_inferences': result['n_paired_inferences'], 'report': str(Path(args.out) / 'report.md')}))


if __name__ == '__main__':
    main()
