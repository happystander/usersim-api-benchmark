#!/usr/bin/env python3
"""CPU-only, paired Stage3 OOD audit of complete, campaign-sealed predictions."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import io
import itertools
import json
from pathlib import Path

from report_decider_hist50_ood import (
    DOMAINS, METRICS, NAMES, ROOT, atomic, audit_saved_model, digest, read,
    require, table, verify_cache,
)

ADAPTER_FILES = {'adapter_model.safetensors', 'adapter_config.json',
                 'run_config.json', 'progress.json', 'COMPLETE'}
SOURCE_FILES = {'scripts/evaluate_decider_rating_ood.py',
                'scripts/evaluate_decider_benchmarks.py',
                'src/decider_usersim/runtime.py',
                'vendor/decider/decider/model.py',
                'vendor/decider/decider/prompt.py'}
STEM = ROOT / 'results/decider_stage3_hist50_ood'


def absolute(value):
    path = Path(value)
    require(path.is_absolute(), 'Campaign paths must be absolute: ' + str(value))
    return path.resolve()


def contained(directory, name):
    path = (directory / name).resolve()
    require(not Path(name).is_absolute() and path.is_relative_to(directory),
            'Invalid relative sealed filename: ' + name)
    return path


def verify_files(directory, hashes, label):
    require(isinstance(hashes, dict) and hashes, label + ' hash coverage is empty')
    for name, expected in hashes.items():
        path = contained(directory, name)
        require(path.is_file() and digest(path) == expected, label + ' changed: ' + name)


def result_files(directory):
    return [directory / name for name in ('run_config.json', 'COMPLETE', 'metrics.json', 'predictions.jsonl')] + [
        directory / 'domains' / (domain + suffix)
        for domain in DOMAINS for suffix in ('.COMPLETE', '.metrics.json', '.predictions.jsonl')]


def verify_references(config):
    expected = {absolute(path): value for path, value in config.get('reference_files_sha256', {}).items()}
    for spec in config['references']:
        required = result_files(absolute(spec['directory']))
        require(set(required) <= set(expected), 'Reference seal lacks required artifacts: ' + spec['label'])
    for path, expected_sha in expected.items():
        require(path.is_file() and digest(path) == expected_sha, 'Frozen reference file changed: ' + str(path))
    return {str(path): value for path, value in expected.items()}


def verify_adapter(model, spec):
    adapter = model['adapter']
    if spec['adapter'] is None:
        require(adapter is None and spec['role'] == 'base_zero_shot' and spec['step'] == 0,
                'Only the original zero-shot can have no adapter')
        return
    archive = absolute(spec['adapter'])
    require(adapter is not None and absolute(adapter['path']) == archive,
            'Wrong evaluation adapter: ' + spec['label'])
    hashes = spec.get('adapter_files_sha256', {})
    require(ADAPTER_FILES <= set(hashes) and set(adapter['files_sha256']) == ADAPTER_FILES,
            'Adapter hash coverage is incomplete: ' + spec['label'])
    require(all(hashes[name] == sha for name, sha in adapter['files_sha256'].items()),
            'Adapter differs from campaign evidence: ' + spec['label'])
    verify_files(archive, hashes, 'Archived adapter')
    require(read(archive / 'progress.json') == adapter['progress']
            and adapter['progress']['update'] == spec['step'],
            'Adapter progress/step differs: ' + spec['label'])
    require(read(archive / 'adapter_config.json') == adapter['config'],
            'Adapter configuration differs: ' + spec['label'])
    training = read(archive / 'run_config.json')
    if spec.get('training_stage'):
        require(training.get('stage') == spec['training_stage'], 'Wrong adapter training stage')


def compare(left, right, left_decisions, right_decisions, cache):
    output = {}
    for domain in DOMAINS:
        spec = cache['domains'][domain]
        indices = range(spec['first_index'], spec['first_index'] + spec['n_questions'])
        require(all(left_decisions[i][0] == right_decisions[i][0] for i in indices),
                'Paired gold labels differ')
        output[domain] = {
            'n_questions': spec['n_questions'],
            'changed_predictions': sum(left_decisions[i][1] != right_decisions[i][1] for i in indices),
            'reference_wrong_candidate_correct': sum(left_decisions[i][0] != left_decisions[i][1]
                and right_decisions[i][0] == right_decisions[i][1] for i in indices),
            'reference_correct_candidate_wrong': sum(left_decisions[i][0] == left_decisions[i][1]
                and right_decisions[i][0] != right_decisions[i][1] for i in indices),
            'delta': {metric: (right['domains'][domain][metric] - left['domains'][domain][metric]
                              if left['domains'][domain][metric] is not None
                              and right['domains'][domain][metric] is not None else None)
                      for metric in METRICS},
        }
    return output


def verify_selection(selection):
    if not selection:
        return False
    require(selection.get('method') == 'heldout', 'Checkpoint selection must use heldout, never OOD')
    require(type(selection.get('selected_step')) is int, 'Missing heldout-selected checkpoint step')
    evidence = selection.get('validation_files_sha256')
    if evidence is None:
        return False
    require(isinstance(evidence, dict) and evidence, 'Heldout selection evidence is empty')
    validation = []
    for name, expected in evidence.items():
        path = absolute(name)
        require(path.is_file() and digest(path) == expected, 'Heldout selection evidence changed: ' + name)
        result = read(path)
        if result['update'] > 0:
            validation.append(result)
    require(validation and selection.get('criterion') == 'accuracy_and_macro_f1',
            'Unsupported heldout selection criterion')
    require(len({row['update'] for row in validation}) == len(validation), 'Duplicate heldout checkpoint updates')
    for metric in ('accuracy', 'macro_f1'):
        selected = max(validation, key=lambda row: (row['overall'][metric], -row['update']))
        require(selected['update'] == selection['selected_step'], 'Heldout selection differs from validation evidence')
    return True


def audit_campaign(campaign, partial=False):
    campaign = Path(campaign).resolve()
    config = read(campaign / 'campaign.json')
    require(isinstance(config.get('queue'), list) and config['queue'], 'Empty inference queue')
    require(isinstance(config.get('references'), list), 'Missing references list')
    specs = [*config['references'], *config['queue']]
    labels = [spec['label'] for spec in specs]
    require(len(labels) == len(set(labels)), 'Duplicate model labels')
    require(all(isinstance(label, str) and label and '/' not in label for label in labels),
            'Invalid model label')
    directories = [absolute(spec['directory']) for spec in specs]
    require(len(directories) == len(set(directories)), 'Duplicate model directories')
    require(all(type(spec['step']) is int and spec['step'] >= 0 for spec in specs), 'Invalid checkpoint step')
    require(sum(spec['role'] == 'base_zero_shot' for spec in specs) == 1,
            'Exactly one original zero-shot reference is required')
    require(any(spec['role'] == 'base_zero_shot' for spec in config['references']),
            'Original zero-shot must be a sealed reference')
    for spec in config['queue']:
        require(absolute(spec['directory']).parent == campaign,
                'New result directory is outside this campaign')
    reference_proof = verify_references(config)
    missing = [spec['label'] for spec in specs if not (absolute(spec['directory']) / 'COMPLETE').is_file()]
    require(partial or not missing, 'Evaluation is incomplete: ' + ', '.join(missing))
    cache_dir = absolute(config['cache']); cache_sha = config['cache_manifest_sha256']
    cache, cache_audit = verify_cache(cache_dir, cache_sha)
    if 'n_questions' in config:
        require(config['n_questions'] == cache['n_questions'], 'Campaign/cache size differs')
    model_path = absolute(config['model'])
    base_hashes = config.get('base_files_sha256', {})
    verify_files(model_path, base_hashes, 'Frozen base model')
    source_root = absolute(config.get('source_root', str(ROOT)))
    source_hashes = config.get('source_sha256', {})
    require(SOURCE_FILES <= set(source_hashes), 'Inference source hash coverage is incomplete')
    verify_files(source_root, source_hashes, 'Frozen inference source')
    selection = config.get('checkpoint_selection', {})
    selection_verified = verify_selection(selection)
    models, audits, decisions, included_specs = {}, {}, {}, []
    for spec in specs:
        label = spec['label']; directory = absolute(spec['directory'])
        if label in missing:
            continue
        models[label], audits[label], decisions[label] = audit_saved_model(directory, cache_dir, cache, cache_sha)
        verify_adapter(models[label], spec)
        base = models[label]['base']
        require(base.get('files_sha256') == base_hashes, 'Frozen base file provenance differs: ' + label)
        if spec in config['queue']:
            run_config = read(directory / 'run_config.json')
            require(absolute(base['path']) == model_path, 'Wrong evaluated base directory')
            require(run_config.get('source_sha256') == source_hashes, 'Inference source provenance differs: ' + label)
        if 'best' in spec['role']:
            require(selection.get('method') == 'heldout' and spec['step'] == selection.get('selected_step'),
                    'Best checkpoint must be bound to the heldout selection')
        included_specs.append(spec)
        print(json.dumps({'event': 'independent_model_audit_pass', 'label': label,
                          'n_questions': cache['n_questions']}), flush=True)
    require(models, 'No COMPLETE models to report')
    original_label = next(spec['label'] for spec in specs if spec['role'] == 'base_zero_shot')
    require(original_label in models and models[original_label]['adapter'] is None,
            'Original zero-shot reference is incomplete')
    original_base = models[original_label]['base']
    # An archived model/lock can have a different location; its byte identity cannot differ.
    base_identity = lambda base: {key: value for key, value in base.items() if key not in ('path', 'model_lock_path')}
    require(all(base_identity(model['base']) == base_identity(original_base) for model in models.values()),
            'Original base model provenance differs')
    comparisons = []
    for left, right in itertools.combinations(models, 2):
        comparisons.append({'reference': left, 'candidate': right,
            'domains': compare(models[left], models[right], decisions[left], decisions[right], cache)})
    created = datetime.now().astimezone().isoformat()
    complete = not missing
    audit = {'status': 'PASS', 'created_at': created, 'n_questions': cache['n_questions'],
             'all_available_models_complete': complete, 'stage3_evaluation_complete': complete,
             'all_paired_identities_equal': True, 'cache': cache_audit, 'models': audits,
             'requested_models': labels, 'completed_models': list(models), 'pending_models': missing,
             'new_inference_models': [spec['label'] for spec in config['queue'] if spec['label'] in models],
             'reference_files_sha256': reference_proof,
             'source_root': str(source_root), 'source_sha256': source_hashes,
             'base_files_sha256': base_hashes, 'campaign_sha256': digest(campaign / 'campaign.json'),
             'heldout_selection_evidence_verified': selection_verified,
             'report_implementation_sha256': {'new': digest(Path(__file__)),
                 'imported_helper': digest(ROOT / 'scripts/report_decider_hist50_ood.py')},
             'method': 'Every complete suite independently recomputed against frozen native token hashes, '
                       'paired identities/GT/history, logits/softmax/NLL, confusion matrix, all class metrics, '
                       'hard/expected Pearson and tie-aware Spearman. No OOD checkpoint selection.'}
    return {'created_at': created, 'campaign': str(campaign), 'n_questions': cache['n_questions'],
            'partial': not complete, 'partial_requested': partial, 'models': models,
            'model_specs': {spec['label']: spec for spec in included_specs},
            'checkpoint_selection': selection, 'comparisons': comparisons,
            'audit': audit, 'self_check_only': False}


def model_label(spec, english=False):
    if spec['role'] == 'base_zero_shot':
        return 'Original v8 zero-shot' if english else '原始 v8 zero-shot'
    return spec.get('display_name', f"{spec['role']} · step {spec['step']}")


def render_report(payload):
    models, specs = payload['models'], payload['model_specs']
    labels = {label: model_label(specs[label]) for label in models}
    number = lambda value: 'NA' if value is None else f'{value:.4f}'
    status = '部分完成' if payload['partial'] else '全部完成'
    lines = ['# Stage3：历史至少 50 条的域外评分评测', '',
        f"状态：**{status}**；已审核 {len(models)}/{len(payload['audit']['requested_models'])} 个模型，每模型 {payload['n_questions']:,} 条。", '',
        '所有模型使用完全相同的冻结 8k 原生输入、用户及 GT；实际可见的严格过去历史至少 50 条。各域 1～5 分等量，各域最多 10,000 条；T=1，无校准。目标评分及目标评论不进入输入。', '',
        'Google Local 仅覆盖 2021 New York，不能泛化为美国全国结果；Amazon 为 2023 官方 5-core 范围。此处为长历史用户群体，不能把与旧短历史测试集的差异归因为模型能力变化。', '',
        'checkpoint 按训练终点或独立 heldout 验证集预先指定；本报告不以 OOD 测试指标选取 best，不做测试集选优。', '']
    selection = payload['checkpoint_selection']
    if selection:
        lines += [f"Stage3 best 为独立 heldout 选出的 step {selection['selected_step']}；该选择在本次 OOD 评测前固定。", '']
    if payload['partial']:
        lines += ['尚未完成的模型：' + '、'.join(payload['audit']['pending_models']) + '。部分报告只纳入已封存 COMPLETE 的模型。', '']
    first = next(iter(models.values()))
    table(lines, ['域', '样本数', '每评分档'], [[NAMES[d], first['domains'][d]['n_questions'],
        first['domains'][d]['n_questions'] // 5] for d in DOMAINS])
    table(lines, ['域', '模型', 'Accuracy', 'Macro-F1', 'MAE ↓', 'NLL ↓'],
        [[NAMES[d], labels[label], f"{models[label]['domains'][d]['accuracy']:.2%}",
          f"{models[label]['domains'][d]['macro_f1']:.2%}", number(models[label]['domains'][d]['mae']),
          number(models[label]['domains'][d]['nll'])] for d in DOMAINS for label in models])
    lines += ['## 相关系数', '',
        '硬评分为 argmax 对应的实际评分；期望评分为 Σ(实际评分×选项概率)。两者分别计算 Pearson 和 Spearman。Spearman 对并列值使用平均秩；常数预测对应的相关系数记为 NA。每用户一个 GT，这些跨用户相关系数不是用户内推荐列表排序指标。', '']
    table(lines, ['域', '模型', '硬 Pearson', '期望 Pearson', '硬 Spearman', '期望 Spearman'],
        [[NAMES[d], labels[label], *[number(models[label]['domains'][d][metric]) for metric in
            ('hard_pearson', 'expected_pearson', 'hard_spearman', 'expected_spearman')]]
         for d in DOMAINS for label in models])
    for domain in DOMAINS:
        lines += ['## ' + NAMES[domain] + ' 各评分档', '']
        table(lines, ['评分', '模型', 'GT 数', '预测数', 'Precision', 'Recall', 'F1'],
            [[entry['rating'], labels[label], entry['support'], entry['predicted_count'],
              f"{entry['precision']:.2%}", f"{entry['recall']:.2%}", f"{entry['f1']:.2%}"]
             for rating in range(5) for label in models
             for entry in [models[label]['domains'][domain]['per_class'][rating]]])
    lines += ['## 审核与来源', '',
        '审核 PASS：逐题身份、GT、完整元数据、原生输入 SHA、logits→softmax/NLL、混淆矩阵、各档 P/R/F1、Accuracy、Macro-F1、MAE 及四种相关系数均独立核验或复算。adapter 的实际文件 SHA 与 campaign 证据及评测记录一致；base 与原始 zero-shot 字节来源一致，新推理源码与封存哈希一致。', '',
        '全部已完成模型的两两配对变化保存于 comparison.json；未进行差异显著性检验。', '',
        f"缓存 manifest SHA：`{payload['audit']['cache']['manifest_sha256']}`。生成时间：{payload['created_at']}。", '']
    return '\n'.join(lines)


def write_summary_plot(payload, destinations):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import PercentFormatter

    labels = list(payload['models'])
    metrics = ('accuracy', 'macro_f1', 'hard_pearson', 'expected_pearson', 'hard_spearman', 'expected_spearman')
    titles = ('Accuracy', 'Macro-F1', 'Hard-rating Pearson', 'Expected-rating Pearson',
              'Hard-rating Spearman', 'Expected-rating Spearman')
    fig, axes = plt.subplots(3, 2, figsize=(15, 12), squeeze=False)
    x = np.arange(len(DOMAINS)); width = .8 / len(labels)
    colors = plt.get_cmap('tab20').colors
    for ax, metric, title in zip(axes.flat, metrics, titles):
        for index, label in enumerate(labels):
            values = [payload['models'][label]['domains'][d][metric] for d in DOMAINS]
            # NaN omits undefined correlations rather than presenting them as zero.
            ax.bar(x + (index - (len(labels) - 1) / 2) * width,
                   [np.nan if value is None else value for value in values], width,
                   color=colors[index % len(colors)], label=model_label(payload['model_specs'][label], True))
        ax.set_title(title); ax.set_xticks(x, ['Amazon Books', 'Amazon Movies', 'Google Local (New York)'])
        ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        if metric in ('accuracy', 'macro_f1'):
            ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.set_ylim(bottom=0)
        else:
            ax.axhline(0, color='#94a3b8', linewidth=.7)
    status = 'PARTIAL' if payload['partial'] else 'COMPLETE'
    fig.suptitle(f"Stage3 OOD ({status}): fixed history >=50 cohort, N={payload['n_questions']:,}", fontsize=16)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', bbox_to_anchor=(.5, .035), ncol=min(4, len(labels)), fontsize=8)
    fig.text(.5, .014, 'Best checkpoint selected on heldout, never OOD. Google Local: New York only. Undefined correlations omitted.', ha='center', fontsize=9)
    legend_height = .095 + .019 * ((len(labels) + 3) // 4)
    fig.tight_layout(rect=(0, legend_height, 1, .96))
    for path in destinations:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.stem + '.tmp.png')
        fig.savefig(temporary, dpi=180, facecolor='white'); temporary.replace(path)
    plt.close(fig)


def write_reports(campaign, payload, stem=STEM):
    campaign, stem = Path(campaign), Path(stem)
    rendered = render_report(payload)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    atomic(campaign / 'paired_audit.json', json.dumps(payload['audit'], ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    atomic(campaign / 'comparison.json', serialized); atomic(campaign / 'report.md', rendered)
    atomic(stem.with_suffix('.json'), serialized); atomic(stem.with_suffix('.md'), rendered)
    stream = io.StringIO()
    fields = ['domain', 'model', 'role', 'step', 'rating', 'support', 'predicted_count', 'precision', 'recall', 'f1', *METRICS]
    writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
    for domain in DOMAINS:
        for label, model in payload['models'].items():
            metrics = model['domains'][domain]; spec = payload['model_specs'][label]
            for entry in metrics['per_class']:
                writer.writerow({'domain': domain, 'model': label, 'role': spec['role'], 'step': spec['step'],
                    **{key: entry[key] for key in fields if key in entry}, **{key: metrics[key] for key in METRICS}})
    atomic(stem.with_suffix('.csv'), stream.getvalue())
    write_summary_plot(payload, [campaign / 'summary.png', stem.with_name(stem.name + '_summary.png')])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--partial', action='store_true', help='Only include fully COMPLETE model suites; label missing queue entries')
    args = parser.parse_args(argv)
    payload = audit_campaign(args.campaign, partial=args.partial)
    write_reports(args.campaign.resolve(), payload)
    print(json.dumps({'status': 'PASS', 'partial': payload['partial'], 'models': list(payload['models']),
                      'report': str(args.campaign.resolve() / 'report.md')}), flush=True)


if __name__ == '__main__':
    main()
