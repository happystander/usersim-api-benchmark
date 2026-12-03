#!/usr/bin/env python3
"""Independently seal the paired SFT8750 -> RL2084 four-domain evaluation.

CPU only. Existing evaluation, checkpoints and source audits are read-only; this
script writes its own report artifacts and never appends the experiment log.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
import math
from pathlib import Path

from usersim_ood4_common import (
    ROOT, PROTOCOL, UserSimCache, common, require, rows, task_metrics, validate_prediction,
)
from audit_report_decider_usersim_ood import paired_user_bootstrap
from evaluate_decider_joint_epoch_ood import checkpoint_proof

OUT = ROOT / 'runs/decider_usersim_ood4_sft2_vs_rl2_20261011'
CACHE = ROOT / 'data/processed/decider_usersim_ood4_20261009/native/combined'
HISTORY = ROOT / 'runs/decider_usersim_ood4_sft_epoch1_20261009'
MODELS = ('sft_epoch2_step8750', 'rl_epoch2_step2084')
PAIR_KEYS = ('cache', 'cache_manifest_sha256', 'protocol', 'source_sha256', 'packages',
             'world_size', 'physical_devices', 'micro_max_rows', 'micro_max_tokens')
TASK_DELTA_KEYS = ('accuracy', 'macro_f1', 'nll', 'brier_multiclass_sum',
                   'hard_pearson', 'expected_pearson', 'hard_spearman', 'expected_spearman',
                   'hard_mae', 'expected_mae', 'expected_rmse', 'rps_normalized')


def read(path):
    return json.loads(Path(path).read_text())


def close(actual, expected):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            close(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            close(a, b) for a, b in zip(actual, expected))
    if isinstance(expected, float):
        return type(actual) in (int, float) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10)
    return actual == expected


def bind(path, evidence, expected=None):
    path = Path(path).resolve()
    actual = common.digest(path)
    require(expected is None or actual == expected, 'Changed evidence: ' + str(path))
    key = str(path)
    require(key not in evidence or evidence[key] == actual, 'Conflicting evidence: ' + key)
    evidence[key] = actual
    return actual


def verify_dataset_audit(cache, path, evidence):
    audit = read(path)
    require(audit.get('status') == 'PASS' and audit['cache_manifest_sha256'] == cache.manifest_sha256
            and audit['n_questions'] == len(cache), 'Source/input audit does not bind this cache')
    require(set(cache.manifest['domains']) == {'mind', 'tenrec', 'kuairec', 'kuairand'}, 'Expected four domains')
    require(bool(audit.get('evidence_sha256')), 'Source audit lacks evidence')
    bind(path, evidence)
    for source, expected in audit['evidence_sha256'].items():
        bind(source, evidence, expected)
    bind(cache.path / 'manifest.json', evidence, cache.manifest_sha256)
    bind(cache.path / 'COMPLETE', evidence)
    for i in range(len(cache)):
        cache.item(i)  # Recompute every native token sequence's input fingerprint.
    return audit


def verify_saved_evaluation(path, cache, evidence):
    """Audit immutable outputs, all rank shards, task/domain metrics and loading."""
    path = Path(path).resolve()
    cfg, done = read(path / 'run_config.json'), read(path / 'COMPLETE')
    fingerprint = common.json_hash(cfg)
    require(cfg['cache_manifest_sha256'] == cache.manifest_sha256 and cfg['protocol'] == PROTOCOL
            and Path(cfg['cache']).resolve() == cache.path and cfg['n_questions'] == len(cache),
            'Evaluation uses a different input cache/protocol')
    require(cfg['world_size'] == 4 and cfg['physical_devices'] == [0, 3, 6, 7], 'Expected four inference ranks on 0,3,6,7')
    require(done['config_sha256'] == fingerprint and done['n_questions'] == len(cache)
            and set(done['files_sha256']) == {'metrics.json', 'predictions.jsonl'}, 'Incomplete evaluation seal')
    for name, expected in done['files_sha256'].items():
        bind(path / name, evidence, expected)
    for name in ('run_config.json', 'COMPLETE'):
        bind(path / name, evidence)
    for source, expected in cfg['source_sha256'].items():
        bind(ROOT / source, evidence, expected)
    records = list(rows(path / 'predictions.jsonl'))
    require(len(records) == len(cache) and [r['index'] for r in records] == list(range(len(cache))),
            'Missing, duplicate or reordered question predictions')
    groups = defaultdict(list)
    for record in records:
        validate_prediction(record, cache.row(record['index']))
        groups[record['benchmark']].append(record)
    require(set(groups) == set(cache.manifest['tasks']), 'Missing/extra evaluated tasks')
    saved = read(path / 'metrics.json')
    for key, expected in {'base': cfg['base'], 'adapter': cfg['adapter'], 'config_sha256': fingerprint,
                          'cache_manifest_sha256': cache.manifest_sha256, 'n_questions': len(cache),
                          'protocol': PROTOCOL}.items():
        require(saved.get(key) == expected, 'Result identity differs from config: ' + key)
    require(set(saved['tasks']) == set(groups), 'Task metric coverage differs')
    for rank in range(4):
        loading_path = path / f'loading_info.rank{rank}.json'
        loading = read(loading_path)
        require(all(not loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
                and loading.get('adapter_tensors_exactly_verified') == 372
                and loading.get('released_base_without_adapter') is not True,
                'Each SFT/RL rank must completely verify all 372 adapter tensors')
        bind(loading_path, evidence)
    for task, group in groups.items():
        spec = cache.manifest['tasks'][task]
        expected_indices = list(range(spec['first_index'], spec['first_index'] + spec['n_questions']))
        require([r['index'] for r in group] == expected_indices, 'Task grouping differs from cache')
        rebuilt = {'domain': spec['domain'], 'task': spec['task'], **task_metrics(group)}
        require(close(saved['tasks'][task], rebuilt), 'Recomputed task metric differs: ' + task)
        task_metrics_path = path / 'tasks' / f'{task}.metrics.json'
        task_predictions_path = path / 'tasks' / f'{task}.predictions.jsonl'
        require(close(read(task_metrics_path), rebuilt) and list(rows(task_predictions_path)) == group,
                'Task files differ from suite predictions/metrics')
        bind(task_metrics_path, evidence)
        bind(task_predictions_path, evidence)
        merged = []
        for rank in range(4):
            shard = path / 'shards' / f'{task}.rank{rank}.jsonl'
            marker = shard.with_suffix('.COMPLETE.json')
            seal = read(marker)
            local = list(rows(shard))
            require(seal['config_sha256'] == fingerprint and seal['n_questions'] == len(local), 'Rank task seal differs')
            bind(shard, evidence, seal['sha256'])
            bind(marker, evidence)
            # Native microbatches sort by length. Journals are execution-ordered,
            # while task/suite exports are globally index-ordered.
            require(sorted(r['index'] for r in local) == [i for i in expected_indices if i % 4 == rank],
                    'Rank shard contains missing/extra/duplicate/unassigned indices')
            for record in local:
                validate_prediction(record, cache.row(record['index']))
            merged.extend(local)
        require(sorted(merged, key=lambda r: r['index']) == group, 'Rank shards differ from published suite')
    domains = {}
    for domain in cache.manifest['domains']:
        domain_rows = [r for r in records if r['domain'] == domain]
        domain_tasks = [v for v in saved['tasks'].values() if v['domain'] == domain]
        domains[domain] = {'n_questions': len(domain_rows),
                           'accuracy': sum(r['correct'] for r in domain_rows) / len(domain_rows),
                           'task_macro_f1': sum(v['macro_f1'] for v in domain_tasks) / len(domain_tasks),
                           'nll': sum(r['nll'] for r in domain_rows) / len(domain_rows)}
    require(close(saved['domains'], domains), 'Recomputed domain metrics differ')
    return cfg, saved, records


def verify_training_pair(sft, rl):
    require(sft['base'] == rl['base'], 'SFT/RL released bases differ')
    for cfg, step in ((sft, 8750), (rl, 2084)):
        adapter = cfg.get('adapter')
        require(adapter is not None and adapter['progress']['update'] == step
                and adapter['progress']['epoch'] == 2 and adapter['progress'].get('epoch_endpoint') is True,
                'Expected the completed SFT8750 and RL2084 epoch2 pair')
    for key in PAIR_KEYS:
        require(sft[key] == rl[key], 'Paired inference protocol/environment differs: ' + key)
    run = read(Path(rl['adapter']['path']) / 'run_config.json')
    for prefix in ('init', 'reference'):
        require(Path(run[prefix + '_adapter']).resolve() == Path(sft['adapter']['path']).resolve()
                and run[prefix + '_adapter_identity'] == sft['adapter']['files_sha256'],
                'RL initialization/reference is not the exact evaluated SFT8750 checkpoint')


def verify_preflight(path, configs, cache, evidence):
    path = Path(path)
    require(path.is_file(), 'New evaluation preflight identity is absent')
    frozen = read(path)
    require(frozen['base'] == configs[MODELS[0]]['base']
            and frozen['cache_manifest_sha256'] == cache.manifest_sha256
            and frozen['protocol'] == PROTOCOL, 'Report differs from frozen preflight base/cache/protocol')
    for name in MODELS:
        cfg = configs[name]
        require(frozen['models'][name] == cfg['adapter'], 'Checkpoint differs from frozen preflight: ' + name)
        for key in ('physical_devices', 'world_size', 'micro_max_rows', 'micro_max_tokens', 'packages'):
            require(frozen[key] == cfg[key], 'Inference differs from frozen preflight: ' + key)
    bind(path, evidence)
    for field in ('source_sha256', 'evidence_sha256'):
        require(bool(frozen[field]), 'Preflight lacks frozen source/evidence')
        for source, expected in frozen[field].items():
            bind(source, evidence, expected)


def paired_rl_bootstrap(sft, rl, repeats=1000, seed=42):
    require(len(sft) == len(rl) and bool(sft), 'Bootstrap pair is empty/incomplete')
    for a, b in zip(sft, rl):
        require(all(a[key] == b[key] for key in ('id', 'user_id', 'answer_index', 'options')),
                'Bootstrap users, IDs, labels or options are not paired')
    result = paired_user_bootstrap(sft, rl, repeats=repeats, seed=seed)
    result['delta_rl_minus_sft_95pct'] = result.pop('delta_sft_minus_zero_shot_95pct')
    return result


def ovr_accuracy(metrics, option_index):
    matrix = metrics['confusion_matrix']
    c = option_index
    tp, n = matrix[c][c], metrics['n_questions']
    fn = sum(matrix[c]) - tp
    fp = sum(row[c] for row in matrix) - tp
    return (n - fn - fp) / n


def historical_reference(path, cache, released_base, evidence):
    if path is None:
        return None
    path = Path(path).resolve()
    marker, data = read(path / 'COMPLETE'), read(path / 'comparison.json')
    require(marker['status'] == 'PASS' and data['status'] == 'PASS'
            and data['cache_manifest_sha256'] == cache.manifest_sha256 and data['n_questions'] == len(cache),
            'Historical comparison does not bind the same cohort')
    bind(path / 'COMPLETE', evidence)
    bind(path / 'comparison.json', evidence, marker['comparison_sha256'])
    bind(path / 'report.md', evidence, marker['report_sha256'])
    for source, expected in data['evidence_sha256'].items():
        bind(source, evidence, expected)
    result = data['metrics']
    require(set(result) == {'base_zero_shot', 'sft_epoch1_step4375'}
            and result['base_zero_shot']['base'] == released_base
            and result['base_zero_shot']['adapter'] is None
            and result['sft_epoch1_step4375']['base'] == released_base
            and result['sft_epoch1_step4375']['adapter']['progress']['update'] == 4375,
            'Unexpected historical model identities')
    return {'source': str(path), 'evaluation_status': 'previously completed; not rerun in this experiment',
            'metrics': result}


def write_report(out, cache, result, audit_path):
    metrics = result['metrics']
    a, b = (metrics[name] for name in MODELS)
    def num(value):
        return 'NA' if value is None else f'{value:.4f}'
    def delta(x, y):
        return 'NA' if x is None or y is None else f'{y-x:+.4f}'
    lines = ['# 四数据集域外评测：SFT 第2 epoch 与 RL 第2 epoch', '',
             '本次直接比较混合 SFT step 8750 与以它为初始化、参考策略的最终 RL step 2084。所有差值为 RL − SFT。', '',
             f'同一缓存共 {len(cache):,} 题；物理 GPU 0、3、6、7，每模型均为四 rank；T=1，无后处理校准。', '',
             '| 数据集 | N | SFT Acc | RL Acc | ΔAcc（百分点） | SFT 任务平均 Macro-F1 | RL 任务平均 Macro-F1 | ΔF1 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for domain in cache.manifest['domains']:
        x, y = a['domains'][domain], b['domains'][domain]
        lines.append(f"| {domain} | {x['n_questions']} | {x['accuracy']:.2%} | {y['accuracy']:.2%} | {100*(y['accuracy']-x['accuracy']):+.2f} | {x['task_macro_f1']:.4f} | {y['task_macro_f1']:.4f} | {y['task_macro_f1']-x['task_macro_f1']:+.4f} |")
    lines += ['', '域 Acc 按题数加权；域 F1 是任务 Macro-F1 等权平均，不合并不同动作的类别。', '',
              '| 数据集/任务 | N | SFT Acc | RL Acc | SFT Macro-F1 | RL Macro-F1 | SFT 期望 Pearson | RL 期望 Pearson | ΔPearson |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for task in cache.manifest['tasks']:
        x, y = a['tasks'][task], b['tasks'][task]
        lines.append(f"| {task} | {x['n_questions']} | {x['accuracy']:.2%} | {y['accuracy']:.2%} | {x['macro_f1']:.4f} | {y['macro_f1']:.4f} | {num(x.get('expected_pearson'))} | {num(y.get('expected_pearson'))} | {delta(x.get('expected_pearson'), y.get('expected_pearson'))} |")
    lines += ['', '| 数据集/任务 | 模型 | 硬 Pearson | 期望 Pearson | 硬 Spearman | 期望 Spearman |',
              '|---|---|---:|---:|---:|---:|']
    for task in cache.manifest['tasks']:
        for name in MODELS:
            x = metrics[name]['tasks'][task]
            lines.append(f"| {task} | {name} | {num(x.get('hard_pearson'))} | {num(x.get('expected_pearson'))} | {num(x.get('hard_spearman'))} | {num(x.get('expected_spearman'))} |")
    lines += ['', '| 数据集/任务 | SFT NLL | RL NLL | SFT Brier | RL Brier | SFT RPS | RL RPS |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for task in cache.manifest['tasks']:
        x, y = a['tasks'][task], b['tasks'][task]
        lines.append(f"| {task} | {x['nll']:.4f} | {y['nll']:.4f} | {x['brier_multiclass_sum']:.4f} | {y['brier_multiclass_sum']:.4f} | {num(x.get('rps_normalized'))} | {num(y.get('rps_normalized'))} |")
    lines += ['', 'Brier 为各类别概率平方误差之和的样本平均；NLL、Brier、RPS 越低越好。RPS 仅用于有序档位。', '',
              '| 数据集/任务 | ΔAcc 95% CI（百分点） | ΔMacro-F1 95% CI | ΔNLL 95% CI | ΔBrier 95% CI |',
              '|---|---:|---:|---:|---:|']
    for task, bootstrap in result['paired_user_bootstrap'].items():
        values = bootstrap['delta_rl_minus_sft_95pct']
        intervals = []
        for key in ('accuracy', 'macro_f1', 'nll', 'brier_multiclass_sum'):
            lo, hi = values[key]
            scale = 100 if key == 'accuracy' else 1
            intervals.append(f'[{scale*lo:+.4f}, {scale*hi:+.4f}]')
        lines.append('| ' + task + ' | ' + ' | '.join(intervals) + ' |')
    lines += ['', '按用户做 1,000 次配对 bootstrap，保留同一用户全部问题；区间仅反映当前测试人群的抽样不确定性。', '',
              '| 数据集/任务/选项 | GT数 | SFT OvR Acc | RL OvR Acc | SFT F1 | RL F1 | SFT Precision | RL Precision | SFT Recall | RL Recall | SFT 预测数 | RL 预测数 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for task in cache.manifest['tasks']:
        x, y = a['tasks'][task], b['tasks'][task]
        for c, (cx, cy) in enumerate(zip(x['per_class'], y['per_class'])):
            option = cx['option'].replace('|', '/').replace('\n', ' ')
            lines.append(f"| {task}/{option} | {cx['support']} | {ovr_accuracy(x,c):.2%} | {ovr_accuracy(y,c):.2%} | {cx['f1']:.4f} | {cy['f1']:.4f} | {cx['precision']:.4f} | {cy['precision']:.4f} | {cx['recall']:.4f} | {cy['recall']:.4f} | {cx['predicted_count']} | {cy['predicted_count']} |")
    lines += ['', '每选项 OvR Acc 把该选项视为正类、其余选项视为负类；多档任务该数值易受较多负类影响，应同时看 F1 和 Recall。', '']
    history = result.get('historical_reference')
    if history:
        old = history['metrics']
        lines += ['以下原始 v8 和 SFT 第1 epoch 为同一缓存上已完成的历史结果，本轮没有重跑。', '',
                  '| 数据集/任务 | 原始 v8 Acc | SFT1 Acc | 原始 v8 F1 | SFT1 F1 | 原始 v8 期望 Pearson | SFT1 期望 Pearson |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for task in cache.manifest['tasks']:
            x, y = (old[name]['tasks'][task] for name in ('base_zero_shot', 'sft_epoch1_step4375'))
            lines.append(f"| {task} | {x['accuracy']:.2%} | {y['accuracy']:.2%} | {x['macro_f1']:.4f} | {y['macro_f1']:.4f} | {num(x.get('expected_pearson'))} | {num(y.get('expected_pearson'))} |")
        lines += ['', f"[历史逐题结果及报告]({Path(history['source']) / 'report.md'})", '']
    lines += ['二元任务的期望值为 P(Yes)，与 GT 0/1 计算相关；观看比例六档使用档位编号 0–5，并非原始连续 watch_ratio。常量预测的相关系数记 NA，不将不同任务的数值混合计算 Pearson。', '',
              '均衡、长历史优先的测试人群不能代表平台自然曝光分布的概率校准。MIND 采用公开研究镜像；Tenrec 是部分 QB-video 研究镜像、匿名内容、无可复核时间戳，顺序依赖原发布声明。KuaiRec/KuaiRand 与训练数据同属快手，不能解释为全新平台泛化。', '',
              f"[数据审计]({Path(audit_path).resolve()})；完整类别指标、概率可靠性、预测频率、MAE/RMSE、差值及证据 SHA 见 comparison.json。", '',
              '报告封存前已逐题核对 ID、GT、选项、概率、logits、native 输入指纹，重算所有任务/域指标，验证四 rank 372 张量完整加载、所有 rank shard 与最终预测一致，以及 RL 初始化/参考策略与评测的 SFT8750 完全一致。', '']
    (out / 'report.md').write_text('\n'.join(lines) + '\n')


def report(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache = UserSimCache(args.cache)
    marker = out / 'REPORT_COMPLETE'
    if marker.exists():
        sealed = read(marker)
        require(sealed.get('status') == 'PASS', 'Previous report was not sealed successfully')
        for path, expected in sealed['evidence_sha256'].items():
            require(common.digest(Path(path)) == expected, 'Previously sealed report evidence changed: ' + path)
        for name, expected in sealed['files_sha256'].items():
            require(common.digest(out / name) == expected, 'Previously sealed report changed')
        result = read(out / 'comparison.json')
        require(result['cache'] == str(cache.path) and result['cache_manifest_sha256'] == cache.manifest_sha256
                and result['dataset_audit'] == str(Path(args.dataset_audit).resolve()),
                'Report reuse requested with different input/audit identities')
        return result
    evidence = {}
    verify_dataset_audit(cache, args.dataset_audit, evidence)
    models, configs, predictions = {}, {}, {}
    for name in MODELS:
        cfg, metrics, records = verify_saved_evaluation(out / name, cache, evidence)
        base, adapter = common.model_identity(cfg['base']['path'], cfg['adapter']['path'], cfg['base']['model_lock_path'])
        require(base == cfg['base'] and adapter == cfg['adapter'], 'Evaluated checkpoint differs from current immutable identity')
        checkpoint_proof(adapter, base['path'])
        for filename, expected in adapter['files_sha256'].items():
            bind(Path(adapter['path']) / filename, evidence, expected)
        if name == MODELS[0]:
            for filename, expected in base['files_sha256'].items():
                bind(Path(base['path']) / filename, evidence, expected)
        bind(base['model_lock_path'], evidence, base['model_lock_sha256'])
        configs[name], models[name], predictions[name] = cfg, metrics, records
    verify_training_pair(*(configs[name] for name in MODELS))
    verify_preflight(out / 'preflight.json', configs, cache, evidence)
    bootstrap, deltas = {}, {}
    for task in cache.manifest['tasks']:
        pairs = [[r for r in predictions[name] if r['benchmark'] == task] for name in MODELS]
        bootstrap[task] = paired_rl_bootstrap(*pairs)
        x, y = (models[name]['tasks'][task] for name in MODELS)
        deltas[task] = {key: y[key] - x[key] if x.get(key) is not None and y.get(key) is not None else None
                        for key in TASK_DELTA_KEYS}
    history = historical_reference(args.history, cache, configs[MODELS[0]]['base'], evidence)
    for source in (__file__, ROOT / 'scripts/audit_report_decider_usersim_ood.py',
                   ROOT / 'scripts/usersim_ood4_common.py', ROOT / 'scripts/evaluate_decider_joint_epoch_ood.py'):
        bind(source, evidence)
    result = {'schema_version': 1, 'status': 'PASS', 'n_questions': len(cache),
              'cache': str(cache.path), 'cache_manifest_sha256': cache.manifest_sha256,
              'dataset_audit': str(Path(args.dataset_audit).resolve()), 'protocol': PROTOCOL,
              'comparison_direction': 'RL2084 minus its exact SFT8750 initialization/reference',
              'metrics': models, 'task_deltas_rl_minus_sft': deltas, 'paired_user_bootstrap': bootstrap,
              'historical_reference': history, 'evidence_sha256': dict(evidence),
              'checks': 'cache native input hashes; source-audit evidence; full checkpoint identities; exact RL initialization/reference; four rank 372-tensor verification; complete rank shards; per-question GT/option/probability/logit validation; task/domain metrics independently recomputed',
              'completed_at': datetime.now().astimezone().isoformat()}
    common.atomic_json(out / 'comparison.json', result)
    write_report(out, cache, result, args.dataset_audit)
    common.atomic_json(marker, {'status': 'PASS', 'n_questions': len(cache),
                               'files_sha256': {name: common.digest(out / name) for name in ('comparison.json', 'report.md')},
                               'evidence_sha256': evidence, 'completed_at': result['completed_at']})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=str(OUT))
    parser.add_argument('--cache', default=str(CACHE))
    parser.add_argument('--dataset-audit', default=str(HISTORY / 'dataset_audit.json'))
    parser.add_argument('--history', default=str(HISTORY))
    parser.add_argument('--no-history', action='store_true')
    args = parser.parse_args(argv)
    if args.no_history:
        args.history = None
    result = report(args)
    print(json.dumps({'status': result['status'], 'n_questions': result['n_questions'], 'report': str(Path(args.out).resolve() / 'report.md')}))


if __name__ == '__main__':
    main()
