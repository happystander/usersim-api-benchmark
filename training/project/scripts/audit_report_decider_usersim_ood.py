#!/usr/bin/env python3
"""CPU source/input audit and paired probability report for the new four-domain suite."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from usersim_ood4_common import (ROOT, PROTOCOL, UserSimCache, common, require, rows,
                                task_metrics, validate_prediction)

TOKENIZER = None


def init_tokenizer(path):
    global TOKENIZER
    from transformers import AutoTokenizer
    TOKENIZER = AutoTokenizer.from_pretrained(path, local_files_only=True)


def check_render(job):
    from decider.prompt import build, MAX_OPTIONS
    original, record = job
    meta = record['metadata']
    start = meta['history_start_index']
    history = original['history_lines']
    require(meta['history_kept_count'] == len(history) - start >= 51, 'Insufficient or inconsistent visible history')
    question = SimpleNamespace(text=original['question'], options=original['options'], gold=original['label'])

    def encode(offset, gold):
        q = SimpleNamespace(text=question.text, options=question.options, gold=gold)
        context = original['context_prefix'] + '\nPrior interactions (oldest to newest):' + ''.join('\n' + line for line in history[offset:])
        return build(SimpleNamespace(context=context, qs=[q]), TOKENIZER, rng=common.CanonicalOptions(),
                     max_options=MAX_OPTIONS, max_ctx_tokens=2**31 - 1, layout='state_first', chat=None)

    native = encode(start, original['label'])
    require(common.json_hash(native['ids']) == meta['input_ids_sha256']
            and len(native['ids']) == meta['n_tokens'] <= 10000, 'Independent source-to-native reconstruction differs')
    require(native['golds'] == [record['answer_index']] and native['nopts'] == [len(record['options'])]
            and native['slots'] == [len(native['ids']) - 1], 'Incorrect native label/slot')
    if start:
        require(len(encode(start - 1, original['label'])['ids']) > 10000, 'Could retain another complete historical row')
    # Label-blindness checked for every selected question, not just a toy example.
    require(encode(start, (original['label'] + 1) % len(original['options']))['ids'] == native['ids'], 'Gold changes model input')
    return original['id']


def qstats(values):
    return {str(q): float(np.quantile(values, q)) for q in (0, .25, .5, .75, .9, 1)}


def paired_user_bootstrap(base, tuned, repeats=1000, seed=42):
    """Resample users, preserving all their paired questions and unequal cluster sizes."""
    require([r['id'] for r in base] == [r['id'] for r in tuned], 'Bootstrap inputs are not paired')
    users = sorted({str(r['user_id']) for r in base})
    ui = {user: i for i, user in enumerate(users)}
    k = len(base[0]['options'])
    per_model = []
    for records in (base, tuned):
        counts = np.zeros((len(users), k, k), dtype=float)
        losses = np.zeros((len(users), 2), dtype=float)
        for row in records:
            u, y = ui[str(row['user_id'])], row['answer_index']
            counts[u, y, row['prediction']] += 1
            losses[u, 0] += row['nll']
            losses[u, 1] += sum((p - float(c == y))**2 for c, p in enumerate(row['probabilities']))
        per_model.append((counts, losses))
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(users), np.full(len(users), 1 / len(users)), size=repeats)
    sample_metrics = []
    for counts, losses in per_model:
        matrix = (weights @ counts.reshape(len(users), -1)).reshape(repeats, k, k)
        totals = matrix.sum(axis=(1, 2))
        tp = np.diagonal(matrix, axis1=1, axis2=2)
        denominator = matrix.sum(axis=1) + matrix.sum(axis=2)
        f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator != 0).mean(axis=1)
        loss_means = (weights @ losses) / totals[:, None]
        sample_metrics.append(np.column_stack((tp.sum(axis=1) / totals, f1, loss_means)))
    delta = sample_metrics[1] - sample_metrics[0]
    return {'method': 'paired cluster bootstrap over users; all questions per sampled user retained',
            'n_users': len(users), 'repeats': repeats, 'seed': seed,
            'delta_sft_minus_zero_shot_95pct': {name: np.quantile(delta[:, i], [.025, .975]).tolist()
                for i, name in enumerate(('accuracy', 'macro_f1', 'nll', 'brier_multiclass_sum'))}}


def audit_cache(args):
    cache = UserSimCache(args.cache)
    require(set(cache.manifest.get('domains', {})) == {'mind', 'tenrec', 'kuairec', 'kuairand'}, 'Expected all four domains')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    evidence = {str(cache.path / 'manifest.json'): cache.manifest_sha256}
    counts, domains = {}, {}
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn'),
                             initializer=init_tokenizer, initargs=(str(args.tokenizer),)) as pool:
        for domain, spec in cache.manifest['domains'].items():
            part = UserSimCache(spec['path'])
            require(part.manifest_sha256 == spec['manifest_sha256'], 'Domain manifest changed')
            evidence[str(part.path / 'manifest.json')] = part.manifest_sha256
            originals = rows(part.path / 'selected_sources.jsonl')
            batch, checked = [], 0
            task_rows = defaultdict(list)
            for i, original in enumerate(originals):
                require(i < len(part), 'Too many selected sources')
                row = part.row(i)
                merged = cache.row(spec['first_index'] + i)
                require(row['id'] == original['id'] and row['answer_index'] == original['label'], 'Source labels differ')
                require({k: v for k, v in row.items() if k != 'index'} == {k: v for k, v in merged.items() if k != 'index'}, 'Merged metadata differs')
                require(part.item(i)['ids'] == cache.item(merged['index'])['ids'], 'Merged native input differs')
                task_rows[row['task']].append(row)
                batch.append((original, row))
                if len(batch) == 64:
                    checked += len(list(pool.map(check_render, batch, chunksize=4)))
                    batch = []
            if batch:
                checked += len(list(pool.map(check_render, batch, chunksize=4)))
            require(checked == len(part), 'Not all selected sources were audited')
            info = {}
            for task, records in task_rows.items():
                k = len(records[0]['options'])
                labels = Counter(r['answer_index'] for r in records)
                require(set(labels) == set(range(k)) and len(set(labels.values())) == 1, 'Task not exactly balanced')
                info[task] = {'n': len(records), 'class_counts': [labels[c] for c in range(k)],
                    'options': records[0]['options'], 'unique_users': len({str(r['user_id']) for r in records}),
                    'history_by_class': {str(c): qstats([r['metadata']['history_kept_count'] for r in records if r['answer_index'] == c]) for c in range(k)},
                    'tokens_by_class': {str(c): qstats([r['metadata']['n_tokens'] for r in records if r['answer_index'] == c]) for c in range(k)}}
            source_dir = Path(part.manifest['source']['path']).parent
            require(common.digest(part.manifest['source']['path']) == part.manifest['source']['sha256'], 'Source candidate file changed')
            source_proofs = {}
            validated_source_audits = []
            for path in source_dir.iterdir():
                if path.name in ('candidate_report.json', 'source_manifest.json', 'source_protocol.json', 'audit.json',
                                 'source_audit.json', 'candidate_audit.json', 'semantic_audit.json', 'PROTOCOL.md', 'protocol.md'):
                    source_proofs[str(path)] = common.digest(path)
                if path.name in ('audit.json', 'source_audit.json', 'candidate_audit.json', 'semantic_audit.json'):
                    source_audit = json.loads(path.read_text())
                    require(source_audit.get('status') in ('PASS', 'PASS_WITH_SOURCE_LIMITATION'), 'Source-level audit did not pass: ' + str(path))
                    sha = source_audit.get('candidate_sha256', source_audit.get('candidates_sha256', source_audit.get('compact_candidates_sha256')))
                    require(sha == part.manifest['source']['sha256'], 'Source audit belongs to different candidates: ' + str(path))
                    if source_audit.get('raw_source_audit_path'):
                        parent_path = Path(source_audit['raw_source_audit_path'])
                        require(common.digest(parent_path) == source_audit['raw_source_audit_sha256'], 'Raw-source audit chain changed')
                        parent = json.loads(parent_path.read_text())
                        require(parent.get('status') in ('PASS', 'PASS_WITH_SOURCE_LIMITATION'), 'Parent raw-source audit did not pass')
                        parent_candidates = parent_path.parent / 'candidates.jsonl'
                        parent_protocol_path = parent_path.parent / 'source_protocol.json'
                        parent_protocol = json.loads(parent_protocol_path.read_text())
                        expected_parent = source_audit.get('source_candidates_sha256', source_audit.get('parent_candidate_sha256'))
                        require(common.digest(parent_candidates) == expected_parent == parent_protocol['candidate_sha256'],
                                'Raw-source audit chain is not bound to the original candidates')
                        source_proofs[str(parent_path)] = common.digest(parent_path)
                        source_proofs[str(parent_candidates)] = expected_parent
                        source_proofs[str(parent_protocol_path)] = common.digest(parent_protocol_path)
                        for filename, expected in parent_protocol['source_files'].items():
                            raw_path = Path(filename)
                            if not raw_path.is_absolute():
                                raw_path = ROOT / raw_path
                            require(common.digest(raw_path) == expected, 'Parent raw source changed: ' + str(raw_path))
                            source_proofs[str(raw_path)] = expected
                    for filename, expected in source_audit.get('source_files', {}).items():
                        raw_path = Path(filename)
                        if not raw_path.is_absolute():
                            raw_path = ROOT / raw_path
                        require(raw_path.is_file(), 'Audited raw source is absent: ' + filename)
                        if isinstance(expected, dict):
                            expected = expected['sha256']
                        require(common.digest(raw_path) == expected, 'Audited raw source changed: ' + filename)
                        source_proofs[str(raw_path)] = expected
                    validated_source_audits.append(str(path))
            require(validated_source_audits, 'Missing successful candidate-bound source audit: ' + domain)
            evidence.update(source_proofs)
            domains[domain] = {'n': checked, 'tasks': info, 'source_proofs': source_proofs,
                               'validated_source_audits': validated_source_audits,
                               'unique_users': part.manifest['n_users'], 'unique_targets': part.manifest['n_unique_targets'],
                               'packing': part.manifest['packing']}
            counts[domain] = checked
            print(json.dumps({'event': 'native_audit_domain_complete', 'domain': domain, 'n': checked}), flush=True)
    result = {'status': 'PASS', 'n_questions': len(cache), 'counts': counts, 'domains': domains,
              'cache_manifest_sha256': cache.manifest_sha256, 'evidence_sha256': evidence,
              'checks': ['all source labels and selected-source identities match cache', 'all native inputs independently reconstructed',
                         'changing every GT leaves native input identical', 'strict 10000 token cap and >=51 complete visible rows',
                         'newest whole-row suffix maximal under token budget', 'exact class balance for each task',
                         'byte-identical per-domain and combined token inputs'],
              'scope': 'Native/selection audit. Historical chronology and raw labels use the separate per-dataset source audits.',
              'limitations': ['Balanced and deliberately long-history selection is not the natural user population.',
                  'MIND is from a fixed public research mirror; official archive byte equality is unavailable.',
                  'Tenrec is a truncated research mirror with anonymous content codes; chronology relies on declared original within-user order, not released timestamps.',
                  'KuaiRec and KuaiRand are held-out Kuaishou datasets, not cross-platform domains.']}
    common.atomic_json(out / 'dataset_audit.json', result)
    lines = ['# Decider 四数据集均衡长历史评测集', '',
             '每个数据集 2,000–5,000 条；每个任务内部所有选项严格等量。原始 v8 与 SFT 第 1 epoch 使用同一份 native 输入。', '',
             '| 数据集 | 问题数 | 用户数 | 唯一目标曝光数 | 可见历史中位数 | 输入 token 中位数 |',
             '|---|---:|---:|---:|---:|---:|']
    for domain, info in domains.items():
        lines.append(f"| {domain} | {info['n']} | {info['unique_users']} | {info['unique_targets']} | {info['packing']['history_kept']['0.5']:.0f} | {info['packing']['tokens']['0.5']:.0f} |")
    lines += ['', '| 数据集/任务 | 选项 | 每档样本数 |', '|---|---|---|']
    for domain, info in domains.items():
        for task, values in info['tasks'].items():
            lines.append(f"| {domain}/{task} | {' / '.join(values['options'])} | {' / '.join(map(str, values['class_counts']))} |")
    lines += ['', '原始评分/动作 GT 不进入输入；只保留最近的完整历史行。保留行数由完整 native prompt 重算，包含问题与选项开销，禁止补造历史或复制样本。', '',
              '各任务各标签的历史长度与 token 分位数见 `dataset_audit.json`，避免总体统计掩盖稀缺类别差异。', '', '来源与解释限制：', '']
    lines += ['- ' + value for value in result['limitations']]
    lines += ['', '来源级审计与全部最终输入复建通过。来源级时序证明的具体强度见各数据集协议，Tenrec 不声称拥有可独立复核的时间戳。', '']
    (out / 'dataset_report.md').write_text('\n'.join(lines))
    return result


def compare(args):
    cache = UserSimCache(args.cache)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    audit_path = out / 'dataset_audit.json'
    audit = json.loads(audit_path.read_text())
    require(audit['status'] == 'PASS' and audit['cache_manifest_sha256'] == cache.manifest_sha256, 'Dataset audit absent/different')
    evidence = {str(audit_path): common.digest(audit_path)}
    records_by_model, metrics_by_model, configs = {}, {}, {}
    def close(actual, expected):
        if isinstance(expected, dict):
            return isinstance(actual, dict) and actual.keys() == expected.keys() and all(close(actual[k], v) for k, v in expected.items())
        if isinstance(expected, list):
            return isinstance(actual, list) and len(actual) == len(expected) and all(close(a, b) for a, b in zip(actual, expected))
        if isinstance(expected, float):
            return isinstance(actual, (int, float)) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10)
        return actual == expected
    for name, path in [('base_zero_shot', Path(args.base)), ('sft_epoch1_step4375', Path(args.sft))]:
        config = json.loads((path / 'run_config.json').read_text())
        done = json.loads((path / 'COMPLETE').read_text())
        require(config['cache_manifest_sha256'] == cache.manifest_sha256 and config['protocol'] == PROTOCOL
                and done['config_sha256'] == common.json_hash(config), 'Inconsistent evaluation configuration')
        for filename, expected in done['files_sha256'].items():
            require(common.digest(path / filename) == expected, 'Changed completed evaluation result')
        predictions = list(rows(path / 'predictions.jsonl'))
        require(len(predictions) == len(cache) and [r['index'] for r in predictions] == list(range(len(cache))), 'Incomplete predictions')
        groups = defaultdict(list)
        for record in predictions:
            validate_prediction(record, cache.row(record['index']))
            groups[record['benchmark']].append(record)
        rebuilt = {key: task_metrics(group) for key, group in groups.items()}
        saved = json.loads((path / 'metrics.json').read_text())
        for key, value in rebuilt.items():
            require(close(value, {k: v for k, v in saved['tasks'][key].items() if k not in ('domain', 'task')}), 'Recomputed metric differs')
        for rank in range(4):
            loading_path = path / f'loading_info.rank{rank}.json'
            loading = json.loads(loading_path.read_text())
            require(all(not loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')), 'Incomplete model loading')
            require(loading.get('released_base_without_adapter') is True if name == 'base_zero_shot'
                    else loading.get('adapter_tensors_exactly_verified') == 372, 'Incorrect base/adapter load')
            evidence[str(loading_path)] = common.digest(loading_path)
        for filename in ('run_config.json', 'COMPLETE', 'metrics.json', 'predictions.jsonl'):
            evidence[str(path / filename)] = common.digest(path / filename)
        configs[name], records_by_model[name], metrics_by_model[name] = config, predictions, saved
    base, sft = configs.values()
    require(base['base'] == sft['base'] and base['adapter'] is None and sft['adapter']['progress']['update'] == 4375,
            'Not the requested original-v8 vs SFT epoch1 pair')
    for key in ('source_sha256', 'packages', 'world_size', 'physical_devices', 'micro_max_rows', 'micro_max_tokens'):
        require(base[key] == sft[key], 'Paired evaluator protocol/environment differs: ' + key)
    for filename, expected in base['source_sha256'].items():
        require(common.digest(ROOT / filename) == expected, 'Evaluated source changed before paired audit')
    preflight_path = out / 'preflight.json'
    if preflight_path.exists():
        frozen = json.loads(preflight_path.read_text())
        require(base['base'] == frozen['base'] and sft['adapter'] == frozen['adapter'], 'Evaluation model differs from preflight')
        evidence[str(preflight_path)] = common.digest(preflight_path)
    comparison = {'status': 'PASS', 'n_questions': len(cache), 'cache_manifest_sha256': cache.manifest_sha256,
                  'metrics': metrics_by_model, 'evidence_sha256': evidence,
                  'paired_checks': 'Every ID, GT, complete probability vector and native input fingerprint matches the fixed cache for both models.'}
    uncertainty = {}
    for task in cache.manifest['tasks']:
        paired = [[r for r in records_by_model[name] if r['benchmark'] == task]
                  for name in ('base_zero_shot', 'sft_epoch1_step4375')]
        uncertainty[task] = paired_user_bootstrap(*paired)
    comparison['paired_user_bootstrap'] = uncertainty
    common.atomic_json(out / 'comparison.json', comparison)
    table = ['# 原始 Decider v8 与混合 SFT 第 1 epoch：四数据集域外评测', '',
             '模型：原始未 RL、无 LoRA 的 v8；混合 SFT step 4375。两者均使用未经校准的 T=1 native 选项概率。', '',
             '| 数据集/任务 | N | zero-shot Acc | SFT Acc | zero-shot Macro-F1 | SFT Macro-F1 | zero-shot 期望 Pearson | SFT 期望 Pearson |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']

    def number(value):
        return 'NA' if value is None else f'{value:.4f}'

    for task in cache.manifest['tasks']:
        a, b = (metrics_by_model[key]['tasks'][task] for key in ('base_zero_shot', 'sft_epoch1_step4375'))
        table.append(f"| {task} | {a['n_questions']} | {a['accuracy']:.2%} | {b['accuracy']:.2%} | {a['macro_f1']:.4f} | {b['macro_f1']:.4f} | {number(a.get('expected_pearson'))} | {number(b.get('expected_pearson'))} |")
    table += ['', '| 数据集 | N | zero-shot Acc | SFT Acc | zero-shot 任务平均 Macro-F1 | SFT 任务平均 Macro-F1 |',
              '|---|---:|---:|---:|---:|---:|']
    for domain in cache.manifest['domains']:
        a, b = (metrics_by_model[key]['domains'][domain] for key in ('base_zero_shot', 'sft_epoch1_step4375'))
        table.append(f"| {domain} | {a['n_questions']} | {a['accuracy']:.2%} | {b['accuracy']:.2%} | {a['task_macro_f1']:.4f} | {b['task_macro_f1']:.4f} |")
    table += ['', '域汇总 Acc 按问题数加权；任务平均 Macro-F1 对该域各任务等权，不把不同动作的类别合并。', '',
              '| 数据集/任务 | 模型 | 硬预测 Pearson | 期望值 Pearson | 硬预测 Spearman | 期望值 Spearman |',
              '|---|---|---:|---:|---:|---:|']
    for task in cache.manifest['tasks']:
        for key in ('base_zero_shot', 'sft_epoch1_step4375'):
            value = metrics_by_model[key]['tasks'][task]
            table.append(f"| {task} | {key} | {number(value.get('hard_pearson'))} | {number(value.get('expected_pearson'))} | {number(value.get('hard_spearman'))} | {number(value.get('expected_spearman'))} |")
    table += ['', '| 数据集/任务 | zero-shot NLL | SFT NLL | zero-shot Brier | SFT Brier | zero-shot RPS | SFT RPS |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for task in cache.manifest['tasks']:
        a, b = (metrics_by_model[key]['tasks'][task] for key in ('base_zero_shot', 'sft_epoch1_step4375'))
        table.append(f"| {task} | {a['nll']:.4f} | {b['nll']:.4f} | {a['brier_multiclass_sum']:.4f} | {b['brier_multiclass_sum']:.4f} | {number(a.get('rps_normalized'))} | {number(b.get('rps_normalized'))} |")
    table += ['', 'Brier 为多类别平方误差求和后取样本平均；二元正类 Brier 另存 JSON，等于这里的二分之一。RPS 只对有序档位计算。', '',
              '硬预测及期望值的 Pearson/Spearman、MAE、分档 precision/recall/F1、可靠性分箱与预测频率全部保存在 comparison.json。Pearson 常量预测报告 NA；不把不同任务数值混合计算总体相关。', '',
              '观看比例六档的相关系数使用档位编号 0–5，不能解释为原始连续 watch_ratio 的相关系数。二元任务的期望值是正类概率，与真实 0/1 反馈计算相关。', '',
              f"[数据构建与来源限制]({out.resolve() / 'dataset_report.md'})", '',
              '这是选项均衡且长历史优先的测试人群。概率评分、可靠性分箱和行为率仅对该人群成立；不能解释为原平台自然曝光分布的校准。', '',
              'MIND 采用公开研究镜像；Tenrec 为部分 QB-video 研究镜像，匿名内容、无可复核时间戳，顺序依赖原发布声明。KuaiRec/KuaiRand 与训练数据同属快手，不能把它们当作全新平台。', '']
    table += ['| 数据集/任务 | Acc 变化 95% CI（百分点） | Macro-F1 变化 95% CI |', '|---|---:|---:|']
    for task, values in uncertainty.items():
        intervals = values['delta_sft_minus_zero_shot_95pct']
        a, b = intervals['accuracy'], intervals['macro_f1']
        table.append(f"| {task} | [{100*a[0]:+.2f}, {100*a[1]:+.2f}] | [{b[0]:+.4f}, {b[1]:+.4f}] |")
    table += ['', '差值为 SFT − zero-shot；以用户为抽样单元做 1,000 次配对 bootstrap，避免把同一用户多条问题误当作独立样本。区间只反映当前筛选人群的抽样不确定性，不修复来源或抽样偏差。', '']
    # Per-class results remain directly readable without opening JSON or HTML.
    table += ['| 数据集/任务/选项 | GT数 | zero-shot F1 | SFT F1 | zero-shot Recall | SFT Recall |', '|---|---:|---:|---:|---:|---:|']
    for task in cache.manifest['tasks']:
        a, b = (metrics_by_model[key]['tasks'][task] for key in ('base_zero_shot', 'sft_epoch1_step4375'))
        for ca, cb in zip(a['per_class'], b['per_class']):
            option = ca['option'].replace('|', '/')
            table.append(f"| {task}/{option} | {ca['support']} | {ca['f1']:.4f} | {cb['f1']:.4f} | {ca['recall']:.4f} | {cb['recall']:.4f} |")
    (out / 'report.md').write_text('\n'.join(table) + '\n')
    from append_mixed_experiment_report import append_immutable_report
    evidence[str(out / 'comparison.json')] = common.digest(out / 'comparison.json')
    evidence[str(out / 'dataset_report.md')] = common.digest(out / 'dataset_report.md')
    appended = append_immutable_report(out / 'report.md', 'decider-usersim-four-datasets-sft-epoch1-20261009',
        'Decider 用户模拟器：四数据集原始 v8 与 SFT epoch1 配对评测', evidence, out / 'report_append')
    common.atomic_json(out / 'report_append_result.json', appended)
    common.atomic_json(out / 'COMPLETE', {'status': 'PASS', 'comparison_sha256': common.digest(out / 'comparison.json'),
                                        'report_sha256': common.digest(out / 'report.md'), 'report_append': appended})
    return comparison


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('audit-cache', 'compare'))
    p.add_argument('--cache', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--sources', default=str(ROOT / 'data/processed/decider_usersim_ood4_20261009'))
    p.add_argument('--tokenizer', default=str(ROOT / 'data/models/decider_2b_v8'))
    p.add_argument('--base')
    p.add_argument('--sft')
    args = p.parse_args()
    audit_cache(args) if args.command == 'audit-cache' else compare(args)


if __name__ == '__main__':
    main()
