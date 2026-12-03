#!/usr/bin/env python3
"""CPU re-audit of fixed hist50 base/step2000 predictions and new step3000."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import io
import json
from pathlib import Path

from report_decider_hist50_ood import (
    ROOT, DOMAINS, NAMES, METRICS, require, read, digest, atomic, table,
    verify_cache, audit_saved_model,
)

MODELS = ('base_zero_shot', 'step2000', 'candidate')
REFERENCES = ('base_zero_shot', 'step2000')
ARCHIVE_FILES = {'adapter_model.safetensors', 'adapter_config.json', 'run_config.json', 'progress.json', 'COMPLETE'}
LABELS = {'base_zero_shot': '原始 v8 zero-shot（复用）', 'step2000': 'Stage2 step 2000（复用）',
          'candidate': 'Stage2 step 3000（新测）'}


def local_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def reference_bindings(config, cache_sha, total):
    """Require the whole frozen old evaluation chain, not an empty SHA map."""
    references = config['reference_models']
    require(len(references) == 2, 'Expected exactly two historical reference models')
    specs = {entry['role']: entry for entry in references}
    require(set(specs) == set(REFERENCES), 'Unexpected reference roles')
    require(specs['base_zero_shot']['step'] == 0 and specs['base_zero_shot']['adapter'] is None
            and specs['step2000']['step'] == 2000, 'Unexpected historical model steps/adapters')
    directories = {role: local_path(spec['directory']) for role, spec in specs.items()}
    old = directories['base_zero_shot'].parent
    require(directories['step2000'].parent == old, 'Historical models belong to different campaigns')
    old_config = read(old / 'campaign.json')
    require(old_config['stage'] == 'movielens_stage2' and old_config['cache_manifest_sha256'] == cache_sha
            and old_config['n_questions'] == total, 'Historical campaign stage/cache/count differs')
    old_specs = {entry['role']: entry for entry in old_config['queue']}
    require(len(old_config['queue']) == 2 and set(old_specs) == {'base_zero_shot', 'candidate'}, 'Wrong old campaign model queue')
    for role, old_role in [('base_zero_shot', 'base_zero_shot'), ('step2000', 'candidate')]:
        left, right = specs[role], old_specs[old_role]
        require(left['label'] == right['label'] and left['step'] == right['step']
                and directories[role] == (old / right['label']).resolve(), 'Historical directory/label/step not bound to original campaign')
        if left['adapter'] is None:
            require(right['adapter'] is None, 'Historical base has an adapter')
        else:
            require(local_path(left['adapter']) == local_path(right['adapter']), 'Historical adapter source differs')
    expected = {local_path(path): sha for path, sha in config['reference_files_sha256'].items()}
    required = {old / name for name in ('campaign.json', 'comparison.json', 'paired_audit.json', 'EVALUATION_COMPLETE', 'COMPLETE')}
    for directory in directories.values():
        required.update(directory / name for name in ('run_config.json', 'metrics.json', 'predictions.jsonl', 'COMPLETE'))
        required.update(directory / 'domains' / (domain + suffix)
                        for domain in DOMAINS for suffix in ('.metrics.json', '.predictions.jsonl', '.COMPLETE'))
    archive = local_path(specs['step2000']['adapter'])
    required.update(archive / name for name in ARCHIVE_FILES)
    require(required <= set(expected), 'Frozen reference hash map lacks required artifacts: ' + str(sorted(map(str, required - set(expected)))))
    for path, sha in expected.items():
        require(digest(path) == sha, 'Frozen reference file changed: ' + str(path))
    old_report, old_audit, old_complete, old_eval = (read(old / name) for name in
        ('comparison.json', 'paired_audit.json', 'COMPLETE', 'EVALUATION_COMPLETE'))
    require(old_report['audit'] == old_audit and old_audit['status'] == 'PASS'
            and old_audit['all_available_models_complete'] and old_audit['stage2_evaluation_complete']
            and old_audit['all_paired_identities_equal'] and not old_report.get('self_check_only', False)
            and old_report['candidate_step'] == 2000 and old_report['n_questions'] == old_audit['n_questions'] == total
            and old_audit['cache']['manifest_sha256'] == cache_sha, 'Historical paired report is not complete on this cache')
    require(old_complete['evaluation_complete'] and old_eval['n_questions_per_model'] == total
            and old_eval['models'] == old_config['queue']
            and old_eval['paired_audit_sha256'] == digest(old / 'paired_audit.json'), 'Historical completion/audit chain differs')
    for role, directory in directories.items():
        require(old_eval['model_complete_sha256'][specs[role]['label']] == digest(directory / 'COMPLETE'), 'Historical model COMPLETE seal differs')
    return specs, directories, old_config, old_report, {'directory': str(old), 'verified_files': len(expected),
        'reference_files_sha256': {str(path): sha for path, sha in expected.items()},
        'predictions_reused_without_inference': list(REFERENCES)}


def verify_adapter(model, spec, hashes, step):
    adapter = model['adapter']; archive = local_path(spec['adapter'])
    require(adapter is not None and adapter['progress']['update'] == spec['step'] == step,
            'Adapter checkpoint step differs')
    require(local_path(adapter['path']) == archive, 'Unexpected adapter path')
    require(set(adapter['files_sha256']) == set(hashes) == ARCHIVE_FILES, 'Adapter hash coverage is incomplete')
    require(read(archive / 'run_config.json')['stage'] == 'movielens32m_enriched_stage2', 'Adapter belongs to a different training stage')
    require(read(archive / 'progress.json') == adapter['progress'], 'Archived progress differs from evaluated progress')
    for name, expected in adapter['files_sha256'].items():
        require(hashes[name] == expected and digest(archive / name) == expected, 'Archived adapter changed: ' + name)


def audit_campaign(campaign):
    config = read(campaign / 'campaign.json')
    require(config['stage'] == 'movielens_stage2' and len(config['queue']) == 1, 'Expected a one-model stage2 inference queue')
    candidate = config['queue'][0]
    require(candidate['role'] == 'candidate' and candidate['step'] == 3000 and candidate['adapter'], 'Inference queue must contain only step3000')
    cache_dir = local_path(config['cache']); cache_sha = config['cache_manifest_sha256']
    cache, cache_audit = verify_cache(cache_dir, cache_sha); total = cache['n_questions']
    require(total == config['n_questions'], 'Campaign and cache counts differ')
    reference_specs, directories, old_config, old_report, reference_proof = reference_bindings(config, cache_sha, total)
    directories['candidate'] = campaign / candidate['label']
    require(directories['candidate'].resolve().parent == campaign.resolve(), 'Candidate result directory is outside this campaign')
    models, audits, decisions = {}, {}, {}
    for role in MODELS:
        models[role], audits[role], decisions[role] = audit_saved_model(directories[role], cache_dir, cache, cache_sha)
        print(json.dumps({'event': 'independent_model_audit_pass', 'role': role, 'n_questions': total,
                          'historical_predictions_reused': role in REFERENCES}), flush=True)
    require(models['base_zero_shot']['adapter'] is None, 'Original zero-shot unexpectedly has an adapter')
    require(all(models[role]['base'] == models['base_zero_shot']['base'] for role in MODELS), 'Base model provenance differs')
    verify_adapter(models['step2000'], reference_specs['step2000'], old_config['archive_file_sha256'], 2000)
    verify_adapter(models['candidate'], candidate, config['archive_file_sha256'], 3000)
    require(old_report['models']['base_zero_shot'] == models['base_zero_shot']
            and old_report['models']['candidate'] == models['step2000'], 'Recomputed historical results differ from their sealed report')
    comparisons = {}
    for reference in REFERENCES:
        comparisons[reference] = {}
        for domain in DOMAINS:
            spec = cache['domains'][domain]; indices = range(spec['first_index'], spec['first_index'] + spec['n_questions'])
            left, right = decisions[reference], decisions['candidate']
            require(all(left[i][0] == right[i][0] for i in indices), 'Paired gold labels differ')
            comparisons[reference][domain] = {
                'n_questions': spec['n_questions'],
                'changed_predictions': sum(left[i][1] != right[i][1] for i in indices),
                'reference_wrong_candidate_correct': sum(left[i][0] != left[i][1] and right[i][0] == right[i][1] for i in indices),
                'reference_correct_candidate_wrong': sum(left[i][0] == left[i][1] and right[i][0] != right[i][1] for i in indices),
                'delta': {metric: (models['candidate']['domains'][domain][metric] - models[reference]['domains'][domain][metric]
                                  if all(models[m]['domains'][domain][metric] is not None for m in (reference, 'candidate')) else None)
                          for metric in METRICS}}
    created = datetime.now().astimezone().isoformat()
    audit = {'status': 'PASS', 'created_at': created, 'n_questions': total,
             'all_available_models_complete': True, 'stage2_evaluation_complete': True,
             'all_paired_identities_equal': True, 'cache': cache_audit, 'models': audits,
             'reference_provenance': reference_proof, 'new_inference_models': ['candidate'],
             'campaign_sha256': digest(campaign / 'campaign.json'),
             'report_implementation_sha256': {'new': digest(Path(__file__)),
                 'imported_helper': digest(ROOT / 'scripts/report_decider_hist50_ood.py')},
             'method': 'All three sealed prediction suites independently re-audited against the same cache IDs, GT, metadata and recomputed native token hashes; logits/softmax/NLL, all class metrics, Pearson and tie-aware Spearman recomputed. Historical inference is reused.'}
    return {'created_at': created, 'candidate_step': 3000, 'reference_steps': {'base_zero_shot': 0, 'step2000': 2000},
            'n_questions': total, 'campaign': str(campaign), 'models': models, 'model_labels': LABELS,
            'comparisons': comparisons, 'audit': audit, 'self_check_only': False}


def render_report(payload):
    models, comparisons = payload['models'], payload['comparisons']; total = payload['n_questions']
    number = lambda value: 'NA' if value is None else f'{value:.4f}'
    lines = ['# 历史至少 50 条：Stage2 step 3000 与 step 2000、zero-shot 对比', '',
        f'三个模型使用完全相同的 {total:,} 个用户、GT 和冻结 8k 原生输入；实际可见历史均不少于 50 条，各域 1～5 分等量。仅 step 3000 进行了新推理；zero-shot 和 step 2000 复用已完成的长历史测评，全部预测重新核验。', '',
        '候选 checkpoint 固定为 MovieLens stage2 step 3000；恢复训练使用暂停时的最新完整 checkpoint，两者分别记录。此处比较同一长历史群体，不能与早先短历史群体的数值直接归因比较。', '']
    table(lines, ['域', '样本数', '每评分档'], [[NAMES[d], models['candidate']['domains'][d]['n_questions'],
          models['candidate']['domains'][d]['n_questions'] // 5] for d in DOMAINS])
    table(lines, ['域', '模型', 'Accuracy', 'Macro-F1', 'MAE ↓', 'NLL ↓'],
        [[NAMES[d], LABELS[m], f"{models[m]['domains'][d]['accuracy']:.2%}",
          f"{models[m]['domains'][d]['macro_f1']:.2%}", number(models[m]['domains'][d]['mae']),
          number(models[m]['domains'][d]['nll'])] for d in DOMAINS for m in MODELS])
    lines += ['## 相关系数', '', '硬评分使用 argmax；期望评分为 Σ(实际评分×选项概率)，T=1、无校准。Spearman 对并列值使用平均秩。每用户一个 GT，相关系数描述跨用户评分关联，不是用户内推荐列表排序。', '']
    table(lines, ['域', '模型', '硬 Pearson', '期望 Pearson', '硬 Spearman', '期望 Spearman'],
        [[NAMES[d], LABELS[m], *[number(models[m]['domains'][d][k]) for k in
            ('hard_pearson', 'expected_pearson', 'hard_spearman', 'expected_spearman')]] for d in DOMAINS for m in MODELS])
    lines += ['## Step 3000 相对两个对照的变化', '']
    table(lines, ['域', '对照', 'Acc/百分点', 'F1/百分点', 'MAE Δ', 'NLL Δ', '期望 Pearson Δ', '期望 Spearman Δ'],
        [[NAMES[d], LABELS[reference], f"{100*comparisons[reference][d]['delta']['accuracy']:+.2f}",
          f"{100*comparisons[reference][d]['delta']['macro_f1']:+.2f}",
          *[number(comparisons[reference][d]['delta'][k]) for k in ('mae', 'nll', 'expected_pearson', 'expected_spearman')]]
         for d in DOMAINS for reference in ('step2000', 'base_zero_shot')])
    for domain in DOMAINS:
        lines += ['## ' + NAMES[domain] + ' 各评分档', '']
        table(lines, ['评分', '模型', 'GT 数', '预测数', 'Precision', 'Recall', 'F1'],
            [[entry['rating'], LABELS[m], entry['support'], entry['predicted_count'], f"{entry['precision']:.2%}",
              f"{entry['recall']:.2%}", f"{entry['f1']:.2%}"] for c in range(5) for m in MODELS
             for entry in [models[m]['domains'][domain]['per_class'][c]]])
    lines += ['## 核验与来源', '',
        f'审核 PASS：3 组各 {total:,} 条预测均匹配同一缓存身份、GT、完整元数据及原生输入 SHA；逐题 logits→softmax/NLL、混淆矩阵、各档 P/R/F1、Accuracy、MAE、Pearson、Spearman 独立复算。旧结果与旧 campaign/adapter/COMPLETE/报告的全部冻结来源哈希已核验。', '',
        f"缓存 manifest SHA：`{payload['audit']['cache']['manifest_sha256']}`。生成时间：{payload['created_at']}。", '',
        '未进行相关系数差异显著性检验。历史结果未重新运行模型推理；新旧 checkpoint 均绑定原始同阶段权重档案。', '']
    return '\n'.join(lines)


def write_reports(campaign, payload, stem):
    text = render_report(payload); serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    atomic(campaign / 'paired_audit.json', json.dumps(payload['audit'], ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    atomic(campaign / 'comparison.json', serialized); atomic(campaign / 'report.md', text)
    atomic(stem.with_suffix('.json'), serialized); atomic(stem.with_suffix('.md'), text)
    stream = io.StringIO(); fields = ['domain', 'model', 'step', 'rating', 'support', 'predicted_count', 'precision', 'recall', 'f1', *METRICS]
    writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
    for domain in DOMAINS:
        for model in MODELS:
            metrics = payload['models'][model]['domains'][domain]
            for entry in metrics['per_class']:
                writer.writerow({'domain': domain, 'model': LABELS[model], 'step': {'base_zero_shot': 0, 'step2000': 2000, 'candidate': 3000}[model],
                    **{k: entry[k] for k in fields if k in entry}, **{k: metrics[k] for k in METRICS}})
    atomic(stem.with_suffix('.csv'), stream.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    args = parser.parse_args(); campaign = args.campaign.resolve()
    payload = audit_campaign(campaign)
    stem = ROOT / 'results/decider_stage2_step3000_hist50_ood'
    write_reports(campaign, payload, stem)
    print(json.dumps({'status': 'PASS', 'n_questions': payload['n_questions'], 'models': list(MODELS),
                      'new_inference_models': ['candidate'], 'report': str(campaign / 'report.md')}), flush=True)


if __name__ == '__main__':
    main()
