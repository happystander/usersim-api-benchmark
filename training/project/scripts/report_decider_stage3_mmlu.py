#!/usr/bin/env python3
"""Independently audit sealed Stage3/Stage2/base MMLU predictions on CPU."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import io
import itertools
import json
import math
from pathlib import Path

import evaluate_decider_benchmarks as evaluator
from report_decider_hist50_ood import ROOT, atomic, canonical, close, digest, read, require, rows, table
from report_decider_stage3_hist50_ood import absolute, model_label, verify_adapter, verify_files, verify_selection

SOURCE_FILES = {'scripts/evaluate_decider_benchmarks.py', 'src/decider_usersim/runtime.py',
                'vendor/decider/decider/prompt.py', 'vendor/decider/decider/model.py'}
METRICS = ('accuracy', 'subject_macro_accuracy', 'macro_f1', 'nll')
IDENTITY = ('index', 'id', 'benchmark', 'subject', 'answer_index', 'metadata')
STEM = ROOT / 'results/decider_stage3_mmlu'


def recompute(predictions):
    matrix = [[0] * 4 for _ in range(4)]
    losses = []
    for pred in predictions:
        gold, guess = pred['answer_index'], pred['prediction']
        matrix[gold][guess] += 1
        maximum = max(pred['logits'])
        losses.append(math.log(math.fsum(math.exp(value - maximum) for value in pred['logits']))
                      + maximum - pred['logits'][gold])
    n = len(predictions); correct = sum(matrix[i][i] for i in range(4))
    classes = []
    for i in range(4):
        support = sum(matrix[i]); predicted = sum(row[i] for row in matrix); tp = matrix[i][i]
        classes.append({'option': 'ABCD'[i], 'support': support, 'predicted_count': predicted, 'tp': tp,
                        'precision': tp / predicted if predicted else 0.0,
                        'recall': tp / support if support else 0.0,
                        'f1': 2 * tp / (support + predicted) if support + predicted else 0.0})
    return {'n_questions': n, 'correct': correct, 'accuracy': correct / n,
            'macro_f1': math.fsum(entry['f1'] for entry in classes) / 4,
            'nll': math.fsum(losses) / n, 'confusion_matrix': matrix, 'per_class': classes}


def check_metrics(saved, computed, label):
    for key in ('n_questions', 'correct', 'confusion_matrix'):
        require(saved[key] == computed[key], 'Saved metric differs: ' + label + '/' + key)
    for key in ('accuracy', 'macro_f1', 'nll'):
        # Saved NLL comes from FP32 torch log_softmax; audit uses scalar float64 logsumexp.
        close(saved[key], computed[key], label + '/' + key, 2e-5 if key == 'nll' else 1e-12)
    close(saved['uniform_random_expected_accuracy'], .25, label + '/uniform_random_expected_accuracy', 1e-12)


def audit_saved_model(spec, campaign_config, questions, sources, native_inputs):
    directory = absolute(spec['directory'])
    config = read(directory / 'run_config.json'); result = read(directory / 'metrics.json')
    marker = read(directory / 'COMPLETE')
    fingerprint = hashlib.sha256(canonical(config)).hexdigest()
    require(fingerprint == result['config_sha256'] == marker['config_sha256'], 'Configuration SHA mismatch')
    require(config['sources'] == sources, 'Different frozen MMLU data/manifest')
    require(config['n_questions'] == result['n_questions'] == marker['n_questions'] == len(questions),
            'Incomplete MMLU suite')
    require(config['protocol'] == result['protocol'] == evaluator.PROTOCOL, 'Different native MCQ protocol')
    require(config['base'] == result['base'] and config['adapter'] == result['adapter'], 'Model provenance differs')
    require(config['source_sha256'] == campaign_config['source_sha256'], 'Inference source provenance differs')
    for key in ('max_length', 'world_size', 'micro_max_rows', 'micro_max_tokens'):
        if key in campaign_config:
            require(config[key] == campaign_config[key], 'Execution configuration differs: ' + key)
    require(absolute(config['base']['path']) == absolute(campaign_config['model'])
            and config['base']['files_sha256'] == campaign_config['base_files_sha256'], 'Frozen base model differs')
    if 'model_lock_sha256' in campaign_config:
        require(config['base']['model_lock_sha256'] == campaign_config['model_lock_sha256'], 'Model lock differs')
    verify_adapter(result, spec)
    require({'metrics.json', 'predictions.jsonl'} <= set(marker['files_sha256']), 'Unsealed result files')
    for name, expected in marker['files_sha256'].items():
        require(digest(directory / name) == expected, 'Changed completed result: ' + name)
    require(set(result['benchmarks']) == {'mmlu'}, 'Unexpected benchmark coverage')
    task = directory / 'tasks/mmlu'
    task_marker = read(task.with_suffix('.COMPLETE'))
    require(task_marker['config_sha256'] == fingerprint and task_marker['n_questions'] == len(questions),
            'Incomplete MMLU task marker')
    saved = result['benchmarks']['mmlu']
    require(read(task.with_suffix('.metrics.json')) == saved and saved['config_sha256'] == fingerprint
            and saved['protocol'] == evaluator.PROTOCOL and saved['benchmark'] == 'mmlu', 'MMLU task metrics differ')
    task_predictions = rows(task.with_suffix('.predictions.jsonl'))
    predictions = []
    for row, pred in itertools.zip_longest(questions, rows(directory / 'predictions.jsonl')):
        require(row is not None and pred is not None, 'Prediction coverage differs')
        require(all(row[key] == pred.get(key) for key in IDENTITY), 'Question identity/GT/metadata differs')
        require(type(pred.get('prediction')) is int and 0 <= pred['prediction'] < 4, 'Invalid option index')
        evaluator.validate_prediction(pred, row)
        require(next(task_predictions, None) == pred, 'Suite/task predictions differ')
        require((pred['input_ids_sha256'], pred['n_tokens']) == native_inputs[row['index']],
                'Recomputed native input SHA/token count differs')
        predictions.append(pred)
    require(next(task_predictions, None) is None, 'Extra task predictions')
    computed = recompute(predictions)
    check_metrics(result['overall'], computed, 'overall')
    check_metrics(saved, computed, 'mmlu')
    groups = defaultdict(list)
    for pred in predictions:
        groups[pred['subject']].append(pred)
    require(set(saved['subjects']) == set(groups), 'MMLU subject coverage differs')
    computed['subjects'] = {subject: recompute(group) for subject, group in sorted(groups.items())}
    for subject, metrics in computed['subjects'].items():
        check_metrics(saved['subjects'][subject], metrics, subject)
    computed['subject_macro_accuracy'] = math.fsum(m['accuracy'] for m in computed['subjects'].values()) / len(groups)
    close(saved['subject_macro_accuracy'], computed['subject_macro_accuracy'], 'MMLU subject-macro accuracy', 1e-12)
    if all(type(pred['metadata'].get('overlap_with_auxiliary_train_10k')) is bool for pred in predictions):
        clean = [pred for pred in predictions if not pred['metadata']['overlap_with_auxiliary_train_10k']]
        saved_clean = saved['known_auxiliary_train_nonoverlap']
        require(saved_clean['excluded_questions'] == len(predictions) - len(clean), 'Overlap exclusion count differs')
        if clean:
            computed['known_auxiliary_train_nonoverlap'] = recompute(clean)
            check_metrics(saved_clean, computed['known_auxiliary_train_nonoverlap'], 'nonoverlap')
    audit = {'status': 'PASS', 'directory': str(directory), 'n_questions': len(questions),
             'n_subjects': len(groups), 'config_sha256': fingerprint,
             'run_config_sha256': digest(directory / 'run_config.json'),
             'complete_sha256': digest(directory / 'COMPLETE'), 'result_files_sha256': marker['files_sha256'],
             'native_input_hashes_recomputed': len(native_inputs), 'adapter_provenance': result['adapter'],
             'model_weights_loaded': False}
    return {'metrics': computed, 'base': result['base'], 'adapter': result['adapter']}, audit, predictions


def paired_counts(left, right):
    require(len(left) == len(right) and all(all(a[k] == b[k] for k in IDENTITY)
            and a['input_ids_sha256'] == b['input_ids_sha256'] and a['n_tokens'] == b['n_tokens']
            for a, b in zip(left, right)), 'Paired identities/GT/native inputs differ')
    return {'n_questions': len(left),
            'changed_predictions': sum(a['prediction'] != b['prediction'] for a, b in zip(left, right)),
            'reference_wrong_candidate_correct': sum(not a['correct'] and b['correct'] for a, b in zip(left, right)),
            'reference_correct_candidate_wrong': sum(a['correct'] and not b['correct'] for a, b in zip(left, right))}


def audit_campaign(campaign, partial=False, tokenizer=None):
    campaign = Path(campaign).resolve(); config = read(campaign / 'campaign.json')
    specs = config['queue']; labels = [spec['label'] for spec in specs]
    require(specs and len(set(labels)) == len(labels), 'Empty queue or duplicate labels')
    require(sum(spec['role'] == 'base_zero_shot' for spec in specs) == 1, 'Expected one fresh original zero-shot run')
    require(len({absolute(spec['directory']) for spec in specs}) == len(specs)
            and all(absolute(spec['directory']).parent == campaign for spec in specs), 'Invalid model output directories')
    missing = [spec['label'] for spec in specs if not (absolute(spec['directory']) / 'COMPLETE').is_file()]
    require(partial or not missing, 'Evaluation is incomplete: ' + ', '.join(missing))
    require(len(missing) < len(specs), 'No COMPLETE models to report')
    data = absolute(config['data']); manifest_path = data.with_suffix('.manifest.json')
    require(digest(data) == config['data_sha256'] and digest(manifest_path) == config['data_manifest_sha256'],
            'Frozen MMLU data/manifest changed')
    questions, sources = evaluator.read_questions([data]); manifest = read(manifest_path)
    subjects = Counter(row['subject'] for row in questions)
    require(len(questions) == config['n_questions'] == manifest['n_records']
            and manifest['sha256'] == config['data_sha256'], 'MMLU manifest size/hash differs')
    require(dict(subjects) == manifest['subject_counts'] and len(subjects) == config['n_subjects'] == 57,
            'Expected all 57 MMLU subjects')
    require(all(row['benchmark'] == 'mmlu' and len(row['options']) == 4 for row in questions), 'Expected four-option MMLU questions')
    require(manifest['source']['split'] == 'test', 'Expected official MMLU test split')
    verify_files(absolute(config['model']), config['base_files_sha256'], 'Frozen base model')
    require(set(config['source_sha256']) == SOURCE_FILES, 'Inference source hash coverage differs')
    verify_files(ROOT, config['source_sha256'], 'Frozen inference source')
    selection_verified = verify_selection(config.get('checkpoint_selection', {}))
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config['model'], local_files_only=True)
    native_inputs = {}
    for row in questions:
        ids = evaluator.encode_question(row, tokenizer, config.get('max_length', 8192))['ids']
        native_inputs[row['index']] = (hashlib.sha256(canonical(ids)).hexdigest(), len(ids))
    models, audits, predictions, included_specs = {}, {}, {}, {}
    for spec in specs:
        label = spec['label']
        if label in missing:
            continue
        if 'best' in spec['role']:
            require(spec['step'] == config.get('checkpoint_selection', {}).get('selected_step'),
                    'Best checkpoint is not the heldout selection')
        models[label], audits[label], predictions[label] = audit_saved_model(spec, config, questions, sources, native_inputs)
        included_specs[label] = spec
        print(json.dumps({'event': 'independent_mmlu_model_audit_pass', 'label': label, 'n_questions': len(questions)}), flush=True)
    first_base = next(iter(models.values()))['base']
    require(all(model['base'] == first_base for model in models.values()), 'Base model provenance differs')
    comparisons = []
    # Controls appear first so every Stage3-control delta is Stage3 minus control.
    order = sorted(models, key=lambda label: (included_specs[label]['role'] != 'base_zero_shot',
                   not included_specs[label]['role'].startswith('stage2'), labels.index(label)))
    for left, right in itertools.combinations(order, 2):
        comparison = {'reference': left, 'candidate': right, **paired_counts(predictions[left], predictions[right]),
            'delta': {key: models[right]['metrics'][key] - models[left]['metrics'][key] for key in METRICS}, 'subjects': {}}
        for subject in sorted(subjects):
            a = [pred for pred in predictions[left] if pred['subject'] == subject]
            b = [pred for pred in predictions[right] if pred['subject'] == subject]
            comparison['subjects'][subject] = {**paired_counts(a, b),
                'accuracy_delta': models[right]['metrics']['subjects'][subject]['accuracy']
                                  - models[left]['metrics']['subjects'][subject]['accuracy']}
        comparisons.append(comparison)
    created = datetime.now().astimezone().isoformat()
    audit = {'status': 'PASS', 'created_at': created, 'n_questions': len(questions), 'n_subjects': len(subjects),
             'mmlu_evaluation_complete': not missing, 'all_available_models_complete': not missing,
             'all_paired_identities_equal': True, 'requested_models': labels, 'completed_models': list(models),
             'pending_models': missing, 'models': audits, 'data': sources[0],
             'native_input_hashes_recomputed': len(native_inputs), 'source_sha256': config['source_sha256'],
             'base_files_sha256': config['base_files_sha256'], 'campaign_sha256': digest(campaign / 'campaign.json'),
             'heldout_selection_evidence_verified': selection_verified,
             'report_implementation_sha256': {name: digest(ROOT / name) for name in
                 ('scripts/report_decider_stage3_mmlu.py', 'scripts/report_decider_stage3_hist50_ood.py',
                  'scripts/report_decider_hist50_ood.py', 'scripts/evaluate_decider_benchmarks.py')},
             'method': 'CPU re-encoding of every frozen question; COMPLETE/config/data/source/adapter seals; '
                       'paired identity/GT/native inputs; logits-softmax-NLL; independently recomputed confusion, '
                       'question-weighted Accuracy, equal-subject Accuracy, option-position Macro-F1 and per-subject metrics.'}
    return {'created_at': created, 'campaign': str(campaign), 'n_questions': len(questions), 'n_subjects': len(subjects),
            'partial': bool(missing), 'models': models, 'model_specs': included_specs,
            'comparisons': comparisons, 'checkpoint_selection': config.get('checkpoint_selection', {}), 'audit': audit}


def render_report(payload):
    models = payload['models']; labels = {label: model_label(payload['model_specs'][label]) for label in models}
    lines = ['# Stage3、Stage2 与原始模型：MMLU 配对评测', '',
        f"状态：**{'部分完成' if payload['partial'] else '全部完成'}**；已审核 {len(models)}/{len(payload['audit']['requested_models'])} 个模型。每模型完整覆盖 MMLU 官方 test 的 {payload['n_questions']:,} 题、57 个学科。", '',
        '本次所有模型均重新推理。使用零样本原生字母答案槽：不含示范题、不生成思维链，保留题文和全部选项、原始选项顺序，T=1、argmax，无校准。这不是排行榜的 few-shot 或 completion-likelihood 协议，不能直接横向比较其分数。', '',
        '主要指标为总题数加权 Accuracy；57 学科等权 Accuracy 为各学科正确率的算术平均。Macro-F1 按 A/B/C/D 选项位置计算，仅作辅助指标；这些选项不是有序评分，不计算评分 Pearson/Spearman。', '',
        'Stage2 step6250 是 Stage3 的直接初始化策略，Stage3 final 为 step1251；step834 由先前独立 heldout 验证集选出，未用 MMLU 或 OOD 测试成绩选优。', '']
    if payload['partial']:
        lines += ['待完成：' + '、'.join(payload['audit']['pending_models']) + '。仅完整 COMPLETE 套件进入本报告。', '']
    table(lines, ['模型', '题数', 'Accuracy', '57 学科等权 Accuracy', '选项 Macro-F1', 'NLL ↓'],
        [[labels[label], model['metrics']['n_questions'], f"{model['metrics']['accuracy']:.2%}",
          f"{model['metrics']['subject_macro_accuracy']:.2%}", f"{model['metrics']['macro_f1']:.2%}",
          f"{model['metrics']['nll']:.4f}"] for label, model in models.items()])
    lines += ['## 同题配对变化', '', '差值为候选减对照；改对为对照答错且候选答对，改错相反。未进行差异显著性检验。', '']
    table(lines, ['候选', '对照', 'Acc / 百分点', '学科等权 / 百分点', 'F1 / 百分点', 'NLL Δ', '预测改变', '改对', '改错'],
        [[labels[pair['candidate']], labels[pair['reference']],
          *[f"{100 * pair['delta'][key]:+.2f}" for key in ('accuracy', 'subject_macro_accuracy', 'macro_f1')],
          f"{pair['delta']['nll']:+.4f}", pair['changed_predictions'], pair['reference_wrong_candidate_correct'],
          pair['reference_correct_candidate_wrong']] for pair in payload['comparisons']])
    lines += ['## 57 学科 Accuracy', '']
    subjects = next(iter(models.values()))['metrics']['subjects']
    table(lines, ['学科', '题数', *labels.values()],
        [[subject, subjects[subject]['n_questions'], *[f"{model['metrics']['subjects'][subject]['accuracy']:.2%}"
            for model in models.values()]] for subject in subjects])
    lines += ['## 审核与来源', '',
        '审核 PASS：逐题身份、GT、元数据及 CPU 重新编码后的原生输入 SHA/长度匹配；logits→softmax/NLL、总题/学科正确率、选项混淆矩阵与 Macro-F1 均独立复核。数据、manifest、推理源码、base 与 adapter 实际 SHA 均核验至 campaign 证据；模型权重未加载。', '',
        '完整学科指标与每一对模型的学科配对变化见 comparison.json 和 subjects.csv。MMLU 数据沿用已审核的固定官方 test 划分；本轮辅助训练题重合审计不等于证明底座预训练或历史 SFT 无污染。', '',
        f"数据 SHA：`{payload['audit']['data']['sha256']}`。生成时间：{payload['created_at']}。", '']
    return '\n'.join(lines)


def write_reports(campaign, payload, stem=STEM):
    campaign, stem = Path(campaign), Path(stem)
    rendered = render_report(payload); serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    atomic(campaign / 'paired_audit.json', json.dumps(payload['audit'], ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    atomic(campaign / 'comparison.json', serialized); atomic(campaign / 'report.md', rendered)
    atomic(stem.with_suffix('.json'), serialized); atomic(stem.with_suffix('.md'), rendered)
    for by_subject in (False, True):
        stream = io.StringIO(); fields = ['model', 'role', 'step'] + (['subject'] if by_subject else [])
        fields += ['n_questions', 'correct', 'accuracy', 'macro_f1', 'nll'] + ([] if by_subject else ['subject_macro_accuracy'])
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for label, model in payload['models'].items():
            spec = payload['model_specs'][label]
            groups = model['metrics']['subjects'].items() if by_subject else [(None, model['metrics'])]
            for subject, metrics in groups:
                row = {'model': label, 'role': spec['role'], 'step': spec['step'],
                       **{key: metrics[key] for key in fields if key in metrics}}
                if by_subject:
                    row['subject'] = subject
                writer.writerow(row)
        target = stem.with_name(stem.name + '_subjects.csv') if by_subject else stem.with_suffix('.csv')
        atomic(target, stream.getvalue())
        if by_subject:
            atomic(campaign / 'subjects.csv', stream.getvalue())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args(argv)
    payload = audit_campaign(args.campaign, partial=args.partial)
    write_reports(args.campaign, payload)
    print(json.dumps({'status': 'PASS', 'partial': payload['partial'], 'models': list(payload['models']),
                      'report': str(args.campaign / 'report.md')}), flush=True)


if __name__ == '__main__':
    main()
