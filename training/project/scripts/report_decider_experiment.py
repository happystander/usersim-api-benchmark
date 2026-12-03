#!/usr/bin/env python3
"""Consolidate completed Decider evaluations into one Markdown snapshot (CPU only)."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path

from append_decider_step6000_hist50_summary import append_completed_section as append_step6000_section

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / 'runs/decider2b_v8_lora_kuaisar_balanced100k_mmlu10k_8k_gpu0_5_6_7_v4_balancedval'
DEFAULT_BENCH = ROOT / 'runs/decider_general_benchmarks_step3506_20260926'
ACTIONS = {
    'click': '点击／正向隐式反馈', 'like': '点赞', 'follow': '关注', 'share': '转发',
    'complete_view': '完整观看', 'short_view': '短观看',
    'over_duration': '超过视频时长观看', 'long_view': '长观看',
    'watch_time': '观看时长六档', 'watch_ratio': '观看比例六档',
}
BINARY = list(ACTIONS)[:8]
ORDINAL = ['watch_time', 'watch_ratio']
BENCHMARKS = {'mmlu': 'MMLU', 'arc_challenge': 'ARC-Challenge', 'arc_easy': 'ARC-Easy',
              'hellaswag': 'HellaSwag', 'piqa': 'PIQA', 'winogrande': 'WinoGrande'}
BIN_NAMES = {
    'watch_time': ['0 秒', '0 < t < 3 秒', '3 ≤ t < 7 秒', '7 ≤ t < 18 秒', '18 ≤ t < 60 秒', 't ≥ 60 秒'],
    'watch_ratio': ['r = 0', '0 < r < 0.25', '0.25 ≤ r < 0.5', '0.5 ≤ r < 0.9', '0.9 ≤ r < 1', 'r ≥ 1'],
}


def read(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def pct(value):
    return f'{value:.2%}' if value is not None else '—'


def number(value, digits=5):
    return f'{value:.{digits}f}' if value is not None else '—'


def table(lines, headers, rows):
    lines.extend(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'])
    for row in rows:
        if len(row) != len(headers):
            raise ValueError('Table shape mismatch')
        lines.append('| ' + ' | '.join(str(x).replace('|', '\\|').replace('\n', ' ') for x in row) + ' |')
    lines.append('')


def binary_totals(m):
    c = {k: sum(m['actions'][a]['confusion_at_05'][k] for a in BINARY) for k in ('tp', 'fp', 'fn', 'tn')}
    tp, fp, fn, tn = (c[k] for k in ('tp', 'fp', 'fn', 'tn'))
    return {**c, 'accuracy': (tp + tn) / (tp + fp + fn + tn),
            'precision': tp / (tp + fp) if tp + fp else 0,
            'recall': tp / (tp + fn) if tp + fn else 0,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
            'predicted_positive_fraction': (tp + fp) / (tp + fp + fn + tn)}


def class_stats(matrix, k):
    tp = matrix[k][k]; actual = sum(matrix[k]); predicted = sum(row[k] for row in matrix)
    return {'support': actual, 'predicted': predicted,
            'precision': tp / predicted if predicted else 0,
            'recall': tp / actual if actual else 0,
            'f1': 2 * tp / (actual + predicted) if actual + predicted else 0}


def append_jev_section(lines, root, report_parent):
    """Include only the sealed, full Jev comparison; never summarize a pilot."""
    campaign = root / 'runs/jev_hist50_amazon_20260929_v3'
    markdown = root / 'results/jev_hist50_amazon.md'
    summary = root / 'results/jev_hist50_amazon.json'
    required = [markdown, summary, campaign / 'report.md', campaign / 'comparison.json',
                campaign / 'paired_audit.json', campaign / 'COMPLETE', campaign / 'run_config.json',
                campaign / 'predictions.jsonl']
    if not all(path.is_file() for path in required):
        return
    payload, audit, marker = [read(campaign / name) for name in ('comparison.json', 'paired_audit.json', 'COMPLETE')]
    if (payload != read(summary) or payload['audit'] != audit
            or audit.get('status') != 'PASS' or not audit.get('all_available_models_complete')
            or not audit.get('all_paired_identities_equal') or payload.get('self_check_only', False)
            or payload['n_questions'] != audit['n_questions'] or audit['n_questions'] != 6495
            or marker['n_questions'] != 6495 or marker['selected_count'] != 6495
            or set(payload['models']) != {'base_zero_shot', 'step2000', 'step3000', 'jev'}
            or any(proof['status'] != 'PASS' for proof in audit['models'].values())
            or marker['config_sha256'] != sha256(campaign / 'run_config.json')
            or marker['predictions_sha256'] != sha256(campaign / 'predictions.jsonl')
            or audit['models']['jev']['complete_sha256'] != sha256(campaign / 'COMPLETE')
            or markdown.read_text() != (campaign / 'report.md').read_text()):
        raise ValueError('Jev final report/audit/completion chain differs')
    link = lambda path: os.path.relpath(path, report_parent)
    lines += ['', '## 17. Jev API 与三个 Decider 对照：相同长历史 Amazon 用户', '',
              markdown.read_text().split('\n', 1)[1], '',
              f"[配对审计 PASS]({link(campaign / 'paired_audit.json')})；"
              f"审计 SHA256：`{sha256(campaign / 'paired_audit.json')}`。"
              f"[完整比较 JSON]({link(campaign / 'comparison.json')})。", '']
    provenance = root / 'results/jev_hist50_amazon_plots.json'
    if provenance.is_file():
        proof = read(provenance)
        current = all(proof.get('source_files_sha256', {}).get(str(campaign / name)) == sha256(campaign / name)
                      for name in ('comparison.json', 'paired_audit.json', 'COMPLETE'))
        if current:
            for metric, title in [('f1', 'Jev 与 Decider 各评分档 F1'), ('correlations', 'Jev 与 Decider 期望评分 Pearson 和 Spearman')]:
                plot = root / 'results' / f'jev_hist50_amazon_{metric}.png'
                if plot.is_file() and proof.get('output_files_sha256', {}).get(str(plot)) == sha256(plot):
                    lines += [f'![{title}]({link(plot)})', '']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, default=DEFAULT_RUN)
    ap.add_argument('--benchmarks', type=Path, default=DEFAULT_BENCH)
    ap.add_argument('--out', type=Path, default=ROOT / 'results/decider_experiment_report.md')
    args = ap.parse_args()
    run, bench, out = args.run.resolve(), args.benchmarks.resolve(), args.out.resolve()
    if any(out == p or p in out.parents for p in (run, bench, ROOT / 'data')):
        raise ValueError('Report must not be written inside a training, benchmark, or data directory')
    config = read(run / 'run_config.json')
    # Iterate newline-delimited JSON directly, avoiding Unicode splitlines inside strings.
    with (run / 'training.jsonl').open() as f:
        events = [json.loads(line) for line in f]
    finished = {x['update']: x for x in events if x['event'] == 'evaluation_complete'}
    evaluations, sources = {}, []
    for path in sorted((run / 'evaluations').glob('validation_step[0-9]*.json')):
        m = read(path); step = m['update']
        if step not in finished:
            continue  # A metrics file may precede the evaluation_complete commit event.
        if (m['smoke'] or m['n_questions'] != 19996 or m['evaluated_records'] != 19996
                or m['validation_manifest_sha256'] != config['validation_sha256']
                or m['temperature'] != 1 or set(m['actions']) != set(ACTIONS)):
            raise ValueError(f'Incomparable evaluation: {path}')
        if not path.with_name(path.stem + '_predictions.jsonl').is_file():
            raise ValueError('Missing full prediction file')
        for key in BINARY:
            a = m['actions'][key]
            if (a['n'], a['positives'], a['negatives']) != (2000, 1000, 1000):
                raise ValueError('Binary validation distribution changed')
        for key in ORDINAL:
            a = m['actions'][key]
            if a['n'] != 1998 or a['bin_counts'] != [333] * 6:
                raise ValueError('Ordinal validation distribution changed')
            matrix = a['confusion_matrix']
            if [sum(row) for row in matrix] != a['bin_counts']:
                raise ValueError('Confusion matrix support mismatch')
            macro = sum(class_stats(matrix, i)['f1'] for i in range(6)) / 6
            if not math.isclose(macro, a['macro_f1_observed_classes'], abs_tol=1e-12):
                raise ValueError('Ordinal F1 mismatch')
        binary = binary_totals(m)
        correct = binary['tp'] + binary['tn'] + sum(sum(m['actions'][a]['confusion_matrix'][i][i] for i in range(6)) for a in ORDINAL)
        if correct != m['classification_summary']['correct_questions']:
            raise ValueError('Overall correct count mismatch')
        if not math.isclose(binary['f1'], m['classification_summary']['binary_positive_micro_f1_at_05'], abs_tol=1e-12):
            raise ValueError('Binary micro-F1 mismatch')
        evaluations[step] = m; sources.append(path)
    if 0 not in evaluations or len(evaluations) < 2:
        raise ValueError('Need original baseline and completed trained validation')
    steps = sorted(evaluations)
    latest, best = steps[-1], min(steps, key=lambda s: evaluations[s]['nll'])
    latest_train = next(x for x in reversed(events) if x['event'] == 'train')
    base, trained = [read(bench / stage / 'metrics.json') for stage in ('base', 'trained')]
    for stage in ('base', 'trained'):
        marker = read(bench / stage / 'COMPLETE')
        path = bench / stage / 'metrics.json'
        if sha256(path) != marker['files_sha256']['metrics.json']:
            raise ValueError('Benchmark metrics SHA mismatch')
        sources.append(path)
    if base['protocol'] != trained['protocol'] or base['base'] != trained['base'] or base['adapter'] is not None:
        raise ValueError('Unpaired general evaluation')
    benchmark_step = trained['adapter']['progress']['update']
    t, b = trained['benchmarks'], base['benchmarks']
    if set(t) != set(BENCHMARKS) or set(b) != set(BENCHMARKS):
        raise ValueError('Incomplete general benchmark coverage')
    out.parent.mkdir(parents=True, exist_ok=True)
    link = lambda label, path: f'[{label}]({os.path.relpath(path, out.parent)})'
    step_name = lambda s: '0（zero-shot）' if s == 0 else str(s)
    state = '已停止' if (run / 'STOPPED.json').exists() else '已完成训练' if (run / 'FINISHED.json').exists() else '有失败标记' if list(run.glob('FAILED_rank*.json')) else '训练中（按最近日志）'
    lm = evaluations[latest]; summary = lm['classification_summary']
    lines = ['# Decider 2B v8 LoRA 实验总报告', '',
             f"生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}（北京时间）。本文件直接汇总原始指标 JSON，包含全部已完成的同分布验证测评及通用基准对照。", '',
             f"**验证集最新完整测评为 step {latest}：Accuracy {pct(summary['accuracy'])}、二分类正类 micro-F1 {pct(summary['binary_positive_micro_f1_at_05'])}、NLL {lm['nll']:.5f}；按验证 NLL 选择的最佳测评点为 step {best}。**", '',
             f"**通用评测使用 step {benchmark_step}：MMLU Accuracy {pct(b['mmlu']['accuracy'])} → {pct(t['mmlu']['accuracy'])}。** 两个模型各测 {trained['n_questions']:,} 题。通用能力总体保持，部分任务准确率小幅升降。", '',
             f"训练快照：{state}；最近训练日志 {latest_train['time']}，step {latest_train['update']} / {config['total_updates']}，第 {latest_train['epoch']+1}/{config['epochs']} 轮。本文为生成时的结果快照。", '',
             '## 1. 实验配置、数据与指标口径', '',
             f"当前主实验：`{run.name}`。仅汇总当前固定均衡验证集；旧实验的自然分布 20,190 题验证结果及调试小样本不混入本表。", '']
    table(lines, ['项目', '配置'], [
        ['初始模型', '原始非 RL Mapika/decider-2b v8'],
        ['微调方式', f"LoRA r={config['lora_r']}，alpha={config['lora_alpha']}，dropout={config['lora_dropout']}；仅 {config['trainable_parameters']:,} 个 LoRA 参数可训练"],
        ['训练集', 'KuaiSAR 推荐行为 100,000 题 + MMLU auxiliary_train 10,000 题；每轮整体 shuffle'],
        ['训练标签分布', '8 个二分类各 5,000 正／5,000 负；两个六档任务各档 1,666～1,667 题；不含搜索预测任务'],
        ['验证集', '19,996 题：8 个二分类各 2,000 题、正负各半；2 个六档各 1,998 题、每档 333'],
        ['训练目标', '仅合法答案选项上的交叉熵，按题等权'],
        ['优化器与学习率', 'AdamW；峰值 lr=2e-5；warmup 150 步，随后 cosine；betas=(0.9,0.95)，weight decay=0'],
        ['训练规模', f"共 {config['epochs']} 轮、{config['total_updates']:,} 步；global batch {config['global_batch']}；GPU {config.get('CUDA_VISIBLE_DEVICES', '未知').replace(',', '、')}；8,192-token 上限"],
        ['验证频率', '每 1,000 步及每轮结束；最佳模型按最低验证 NLL 选择'],
    ])
    lines += ['Accuracy 是全部相应题目的正确比例。总体 Accuracy 对 19,996 题等权；表中的总体 F1 专指 **16,000 道二分类题合并后的正类 micro-F1**，不包含两个六档任务。逐动作二分类 F1 为正类 F1；六档 F1 为六个类别的 macro-F1。', '',
              'NLL 是正确选项的平均负对数概率，越低越好。验证使用原始温度 T=1，二分类按 P(是)≥0.5 预测“是”，六档取 argmax；未调阈值或做自然先验校正。所有百分比保留两位，差值由未舍入原值计算。', '',
              '八个二分类可以同时为真，例如完整观看、点赞、关注并不互斥。click 在源数据中表示正向隐式反馈，不保证是字面上的点击；完整观看为 t≥视频时长，超过时长为 t>视频时长，短观看为 t<min(3 秒,视频时长)，长观看为 t≥min(18 秒,视频时长)。', '',
              '## 2. Checkpoint 测评覆盖与验证集总体结果', '']
    all_saved = {x['update'] for x in events if x['event'] == 'checkpoint'}
    coverage = []
    for s in sorted(all_saved | set(steps) | {benchmark_step}):
        val = f"完成，{evaluations[s]['n_questions']:,} 题" if s in evaluations else '未测此 checkpoint'
        gen = f"完成，{trained['n_questions']:,} 题" if s in (0, benchmark_step) else '未测'
        note = '原始 v8 基线' if s == 0 else '迁移／恢复用保存点' if s == 17 else '第 1 轮结束' if s == config['updates_per_epoch'] else '暂停保存并完成通用评测' if s == benchmark_step else '定期测评'
        coverage.append([step_name(s), val, gen, note])
    table(lines, ['Checkpoint', 'KuaiSAR 均衡验证', '通用六套基准', '说明'], coverage)
    lines += [f"step {benchmark_step} 没有单独的 KuaiSAR 验证结果时，不以 step {latest} 的成绩代填。部分历史权重因保留策略已删除，其完整指标和逐题预测仍保留。", '']
    table(lines, ['Step', '验证完成时间', '正确／总题数', '总体 Accuracy ↑', '二分类正类 micro-F1 ↑', '总体 NLL ↓'], [
        [step_name(s), finished[s]['time'].replace('T', ' ').replace('+08:00', ''),
         f"{evaluations[s]['classification_summary']['correct_questions']:,}/19,996",
         pct(evaluations[s]['classification_summary']['accuracy']),
         pct(evaluations[s]['classification_summary']['binary_positive_micro_f1_at_05']), number(evaluations[s]['nll'])]
        for s in steps])
    lines += ['### 2.1 八个二分类合计', '']
    table(lines, ['Step', 'Accuracy', 'Precision', 'Recall', '正类 micro-F1', '预测“是”的比例', 'TP / FP / FN / TN'], [
        [step_name(s), *[pct(binary_totals(evaluations[s])[k]) for k in ('accuracy', 'precision', 'recall', 'f1', 'predicted_positive_fraction')],
         ' / '.join(str(binary_totals(evaluations[s])[k]) for k in ('tp', 'fp', 'fn', 'tn'))] for s in steps])
    lines += ['在此正负各半的二分类验证集上，“全部回答是”有 Accuracy 50%、正类 F1 66.67%；因此需要联合看 Accuracy、Precision、Recall，不能仅凭正类 F1 判断模型好坏。两个六档任务的均匀随机 Accuracy 为 16.67%。', '',
              '## 3. 所有 checkpoint 的逐动作对比', '']
    f1_history = ROOT / 'results/decider_kuaisar_f1_history.json'
    if f1_history.exists():
        f1_snapshot = read(f1_history)
        lines += [f"F1 图表快照截至 step {f1_snapshot['latest_completed_step']}：", '',
                  '![逐动作 F1 历史](decider_kuaisar_f1_history.png)', '',
                  '![训练后 F1 变化曲线](decider_kuaisar_f1_history_curves.png)', '',
                  '[独立 F1 历史报告与六档逐类明细](decider_kuaisar_f1_history.md)', '']
    for title, key_binary, key_ordinal, percent in [
        ('Accuracy ↑', 'accuracy_at_05', 'accuracy', True),
        ('F1 ↑（二分类正类 F1；六档 macro-F1）', 'f1_at_05', 'macro_f1_observed_classes', True),
        ('NLL ↓', 'log_loss', 'log_loss', False),
    ]:
        lines += ['### ' + title, '']
        table(lines, ['动作'] + [step_name(s) for s in steps], [
            [name] + [(pct if percent else number)(evaluations[s]['actions'][a][key_binary if a in BINARY else key_ordinal]) for s in steps]
            for a, name in ACTIONS.items()])
    lines += ['### 3.1 各 checkpoint 的二分类明细', '',
              '以下每行动作均为 2,000 题。TP/FP/FN/TN 的正类为“会发生该动作”；AUC 衡量概率排序，Brier 和 ECE 为概率误差／校准误差。Precision 显示“—”表示没有预测正例，分母为零、该值未定义。', '']
    for s in steps:
        lines += [f'#### Step {step_name(s)}', '']
        table(lines, ['动作', 'Precision', 'Recall', 'TP', 'FP', 'FN', 'TN', 'ROC-AUC', 'AP', 'Brier ↓', 'ECE-15 ↓'], [
            [ACTIONS[a], pct(evaluations[s]['actions'][a]['precision_at_05']), pct(evaluations[s]['actions'][a]['recall_at_05']),
             *[evaluations[s]['actions'][a]['confusion_at_05'][k] for k in ('tp', 'fp', 'fn', 'tn')],
             *[number(evaluations[s]['actions'][a][k], 4) for k in ('roc_auc', 'average_precision', 'brier', 'ece_15')]] for a in BINARY])
    lines += ['## 4. 两个六档任务的分档结果', '',
              '每个档位固定 333 题。下表的 Recall 表示“真实属于该档的题，有多少被正确识别”；它不是整个六分类任务的 Accuracy。逐档 F1 根据对应混淆矩阵按 one-vs-rest 计算，零分母记 0。t 为播放秒数，r 为播放时长／视频时长。', '']
    for a in ORDINAL:
        lines += ['### ' + ACTIONS[a], '']
        for field, label in [('recall', '各档 Recall'), ('f1', '各档 F1')]:
            lines += ['#### ' + label, '']
            table(lines, ['档位', '范围'] + [step_name(s) for s in steps], [
                [k, BIN_NAMES[a][k]] + [pct(class_stats(evaluations[s]['actions'][a]['confusion_matrix'], k)[field]) for s in steps]
                for k in range(6)])
        lines += ['#### 概率与顺序误差', '']
        table(lines, ['Step', '多分类 Brier ↓', 'RPS ↓'], [
            [step_name(s), number(evaluations[s]['actions'][a]['multiclass_brier']), number(evaluations[s]['actions'][a]['rps'])] for s in steps])
        lines += ['#### 各 checkpoint 混淆矩阵', '', '行是真实档位，列是预测档位，均为题数。', '']
        for s in steps:
            lines += [f'**Step {step_name(s)}**', '']
            table(lines, ['真实档位 \\ 预测档位'] + list(map(str, range(6))), [[k] + row for k, row in enumerate(evaluations[s]['actions'][a]['confusion_matrix'])])
    lines += ['## 5. 通用选择题 benchmark：原始 v8 与最新测评 checkpoint', '',
              f"实际顺序：先测 step {benchmark_step}，完成时间 {trained['completed_at']}；再测原始 v8，完成时间 {base['completed_at']}。原始模型不挂本次 LoRA。两模型各 {trained['n_questions']:,} 题，逐题身份、标签和输入 token SHA 已配对核验一致。", '',
              '统一为零样本（输入不含示范题）、无思维链生成、原生字母答案槽、原始选项顺序、T=1、argmax；所有题文及选项均完整保留，无截断。MMLU 与 ARC 使用 test，HellaSwag／PIQA／WinoGrande 使用公开带标签的 validation。', '']
    table(lines, ['基准', '划分', '题数', '原始 v8 Accuracy', f'Step {benchmark_step} Accuracy', '变化（百分点）', '净多答对题数'], [
        [name, 'test' if key in ('mmlu', 'arc_challenge', 'arc_easy') else 'validation', f"{t[key]['n_questions']:,}",
         pct(b[key]['accuracy']), pct(t[key]['accuracy']), f"{100*(t[key]['accuracy']-b[key]['accuracy']):+.2f}", t[key]['correct']-b[key]['correct']]
        for key, name in BENCHMARKS.items()])
    lines += [f"MMLU 总题加权 Accuracy 如上；57 学科等权平均 Accuracy：原始 **{pct(b['mmlu']['subject_macro_accuracy'])}** → 微调后 **{pct(t['mmlu']['subject_macro_accuracy'])}**。两者分母／权重不同。", '']
    table(lines, ['基准', '原始 NLL ↓', f'Step {benchmark_step} NLL ↓', '原始 macro-F1', f'Step {benchmark_step} macro-F1'], [
        [name, number(b[key]['nll']), number(t[key]['nll']), pct(b[key]['macro_f1']), pct(t[key]['macro_f1'])] for key, name in BENCHMARKS.items()])
    lines += ['通用 macro-F1 按正确选项的位置类别计算；ARC 保留了 3／4／5 选项，极少见的第五选项也计入类别范围，因此以 Accuracy 作为主要跨模型比较指标。各基准题数不同，不把混合后的总正确率作为统一通用能力分数。', '',
              '### 5.1 与本轮 MMLU 训练题的重合检查', '',
              'MMLU test 与本轮 10,000 条 auxiliary_train 没有查到 NFKC／大小写／空白规范化题文重合。ARC-Challenge 有 2 题题干相同但选项不同；其余基准无题文重合。主结果保留完整官方划分；这不等于证明公开底座的预训练／历史 SFT 完全没有见过这些内容。', '']
    clean_b = b['arc_challenge']['known_auxiliary_train_nonoverlap']; clean_t = t['arc_challenge']['known_auxiliary_train_nonoverlap']
    table(lines, ['补充子集', '题数', '原始 Accuracy', '微调后 Accuracy', '变化（百分点）'], [[
        'ARC-Challenge 保守排除两个题干重合项', clean_t['n_questions'], pct(clean_b['accuracy']), pct(clean_t['accuracy']), f"{100*(clean_t['accuracy']-clean_b['accuracy']):+.2f}"]])
    lines += ['### 5.2 MMLU 全部 57 学科 Accuracy', '', '每个学科的题数保持官方 test 分布。', '']
    if len(t['mmlu']['subjects']) != 57 or set(t['mmlu']['subjects']) != set(b['mmlu']['subjects']):
        raise ValueError('MMLU subject coverage mismatch')
    table(lines, ['学科', '题数', '原始 v8 Accuracy', f'Step {benchmark_step} Accuracy', '变化（百分点）'], [
        [subject, tm['n_questions'], pct(b['mmlu']['subjects'][subject]['accuracy']), pct(tm['accuracy']),
         f"{100*(tm['accuracy']-b['mmlu']['subjects'][subject]['accuracy']):+.2f}"]
        for subject, tm in sorted(t['mmlu']['subjects'].items())])
    lines += ['## 6. 结果解读与适用范围', '',
              '推荐任务训练后相对原始模型已有明显进步，后续 checkpoint 的整体改善较小，二分类与六档任务应分别观察。整体 NLL 改善不代表每个动作都改善；分档 Recall／F1 和混淆矩阵用于定位中间档位的识别问题。', '',
              '当前 KuaiSAR 验证集是人工均衡、用于选择 checkpoint 的验证集；它不代表自然线上分布，也不是独立最终测试集。已有审计未查到训练／验证目标事件及精确输入重合，但大多数验证用户在训练中出现；历史反馈实际完成时间不可用，并存在一条基于播放时长代理的潜在反馈时序问题。相关限制适用于本报告全部推荐指标。', '',
              '通用六套任务属于 Decider v8 原始监督训练／回归评测覆盖的任务。本次 zero-shot 仅指提示中不放示例，适合比较本轮微调前后的能力保留；其原生选项槽评分、固定模板和选项顺序不能直接当作不同 few-shot 设置或 completion acc_norm 的排行榜复现。', '',
              '## 7. 原始记录、核验与更新', '',
              f"固定验证 manifest SHA256：`{config['validation_sha256']}`。所有验证点均使用同一份 19,996 题及标签。以下链接仅用于追溯，核心总体、逐动作、分档及通用结果已全部写在本文件内。", '']
    table(lines, ['原始指标', 'SHA256'], [[link(str(p.relative_to(ROOT)), p), '`' + sha256(p) + '`'] for p in sources])
    audits = ['decider_step1000_paired_audit.json', 'decider_step2000_paired_audit.json', 'decider_epoch1_paired_audit.json',
              'decider_general_benchmark_paired_audit.json', 'decider_general_benchmark_data_independent_audit.json', 'decider_leakage_audit_20260925.md']
    lines += [link(name, ROOT / 'results' / name) for name in audits if (ROOT / 'results' / name).exists()]
    lines += ['', '后续 checkpoint 完成评测后，可用以下只读 CPU 汇总命令刷新同一文件；它不会触发测评、暂停或修改训练。', '',
              '```bash', 'cd /data2/lyq/laya_usersim/laya_usersim',
              "CUDA_VISIBLE_DEVICES='' .venv-decider/bin/python scripts/report_decider_experiment.py", '```', '']
    ood_report = ROOT / 'results/decider_rating_ood.md'
    if ood_report.exists():
        lines += ['', '<!-- DECIDER_RATING_OOD_START -->', '',
                  '## 8. 域外用户末次评分测试', '', ood_report.read_text(),
                  '<!-- DECIDER_RATING_OOD_END -->', '']
    pearson_report = ROOT / 'results/decider_kuaisar_pearson_history.md'
    if not pearson_report.exists():
        pearson_report = ROOT / 'results/decider_kuaisar_step3438_pearson.md'
    if pearson_report.exists():
        lines += ['', '## 9. 已完成 KuaiSAR 验证的 Pearson 相关系数', '',
                  pearson_report.read_text().split('\n', 1)[1], '']
    latest_ood_report = ROOT / 'results/decider_rating_ood_latest.md'
    if latest_ood_report.exists():
        lines += ['', '## 10. 最新 checkpoint 的三域评分复测', '',
                  latest_ood_report.read_text().split('\n', 1)[1], '']
    success_subset = ROOT / 'results/decider_ood_step11078_best2000/summary.json'
    if success_subset.exists():
        subset = read(success_subset)
        assert subset['analysis_only'] and subset['post_hoc_uses_ground_truth']
        lines += ['', '## 11. Step 11078 的 2,000 条事后成功案例', '',
                  '这是使用 GT 筛选已答对样本的案例分析，不是独立测试集。其满分 Accuracy/F1/最终评分 Pearson 是筛选条件造成的；期望评分 Pearson 同样受事后筛选影响，不应替代前述完整三域测试成绩。', '',
                  '从 9,387 条正确预测中，按域与评分配额选取 2,000 条，组内按本模型 P(GT) 降序；未用 zero-shot 结果选样。1～5 分各 400 条，三域分别 667、667、666 条。', '']
        domain_names = {'amazon_movies': 'Amz. Movies', 'amazon_books': 'Amz. Books', 'google_local_2021_new_york': 'Google Local · New York'}
        table(lines, ['范围', '数量', 'Accuracy', 'macro-F1', '最终评分 Pearson', '期望评分 Pearson'],
              [[name, m['n'], pct(m['accuracy']), pct(m['macro_f1']), number(m['hard_pearson'], 4), number(m['soft_pearson'], 4)]
               for name, m in [('合计', subset['selected_metrics'])] + [(domain_names[d], m) for d, m in subset['selected_by_domain'].items()]])
        lines += ['[筛选规则、历史分布、15 个案例及 2,000 条导出数据](decider_ood_step11078_best2000/README.md)', '']
    movielens_protocol = ROOT / 'results/decider_movielens_stage2_protocol.md'
    if movielens_protocol.exists():
        lines += ['', '## 12. MovieLens-32M Enriched 第二阶段', '',
                  movielens_protocol.read_text().split('\n', 1)[1], '']
        movielens_monitor = ROOT / 'results/decider_movielens_stage2_monitor.md'
        if movielens_monitor.exists():
            lines += ['### 第二阶段状态与完整验证结果快照', '',
                      '以下内容为本报告生成时的快照；[实时状态与完整验证表](decider_movielens_stage2_monitor.md)由监控持续更新。', '',
                      movielens_monitor.read_text().split('\n', 1)[1], '']
        movielens_f1_history = ROOT / 'results/decider_movielens_stage2_f1_history.md'
        if movielens_f1_history.exists():
            lines += ['### 第二阶段各评分档 F1 历史', '',
                      movielens_f1_history.read_text().split('\n', 1)[1], '']
        movielens_correlations = ROOT / 'results/decider_movielens_validation_step3000_correlations.md'
        if movielens_correlations.exists():
            lines += ['### 第二阶段 step 3000 验证与相关系数', '',
                      movielens_correlations.read_text().split('\n', 1)[1], '']
    stage2_ood_report = ROOT / 'results/decider_stage2_rating_ood.md'
    if stage2_ood_report.exists():
        lines += ['', '## 13. MovieLens 第二阶段模型的三域评分测试', '',
                  stage2_ood_report.read_text().split('\n', 1)[1], '']
        for metric, title in [('f1', '三域各评分档 F1 对比'), ('pearson', '三域 Pearson 对比')]:
            plot = ROOT / 'results' / f'decider_stage2_rating_ood_{metric}.png'
            if plot.exists():
                lines += [f'![{title}]({plot.name})', '']
    stage2_spearman_report = ROOT / 'results/decider_stage2_ood_spearman.md'
    if stage2_spearman_report.exists():
        lines += ['', '## 14. Stage 2 三域 Spearman 与 zero-shot 对比', '',
                  stage2_spearman_report.read_text().split('\n', 1)[1], '']
    hist50_report = ROOT / 'results/decider_stage2_step2000_hist50_ood.md'
    if hist50_report.exists():
        lines += ['', '## 15. 历史至少50条的三域测试：Stage 2 step2000 与 zero-shot', '',
                  hist50_report.read_text().split('\n', 1)[1], '']
        hist50_campaign = ROOT / 'runs/decider_stage2_step2000_hist50_ood_20260929'
        resume_proof = hist50_campaign / 'training_resume_confirmed.json'
        if (hist50_campaign / 'COMPLETE').exists() and resume_proof.exists():
            completion = json.loads((hist50_campaign / 'COMPLETE').read_text())
            if completion.get('training_resumed') and completion.get('resume_proof_sha256') == sha256(resume_proof):
                restored = json.loads(resume_proof.read_text())
                before = restored['resume_event']['progress']['update']
                after = restored['first_train_event']['update']
                devices = restored['resume_event']['physical_devices']
                lines += [f"评测后训练已恢复：{restored['confirmed_at']}，GPU {devices} 从完整 step {before} 断点继续，已实际确认新训练 step {after}。优化器、学习率调度、四卡随机状态和数据游标沿用暂停断点，后续训练及最终测试流程保留。", '']
        for metric, title in [('f1', '新长历史群体的各评分档 F1'), ('correlations', '新长历史群体的期望评分 Pearson 与 Spearman')]:
            plot = ROOT / 'results' / f'decider_stage2_step2000_hist50_ood_{metric}.png'
            if plot.exists():
                lines += [f'![{title}]({plot.name})', '']
    hist50_step3000_report = ROOT / 'results/decider_stage2_step3000_hist50_ood.md'
    if hist50_step3000_report.exists():
        lines += ['', '## 16. 相同长历史三域测试：Stage 2 step3000、step2000 与 zero-shot', '',
                  hist50_step3000_report.read_text().split('\n', 1)[1], '']
        hist50_step3000_campaign = ROOT / 'runs/decider_stage2_step3000_hist50_ood_20260929'
        resume_proof = hist50_step3000_campaign / 'training_resume_confirmed.json'
        if (hist50_step3000_campaign / 'COMPLETE').exists() and resume_proof.exists():
            completion = json.loads((hist50_step3000_campaign / 'COMPLETE').read_text())
            if completion.get('training_resumed') and completion.get('resume_proof_sha256') == sha256(resume_proof):
                restored = json.loads(resume_proof.read_text())
                before = restored['resume_event']['progress']['update']
                after = restored['first_train_event']['update']
                devices = restored['resume_event']['physical_devices']
                lines += [f"本次评测后训练已恢复：{restored['confirmed_at']}，GPU {devices} 从完整 step {before} 断点继续，已实际确认新训练 step {after}。训练状态和后续最终测试流程保留。", '']
        for metric, title in [('f1', '三个模型的各评分档 F1'), ('correlations', '三个模型的期望评分 Pearson 与 Spearman')]:
            plot = ROOT / 'results' / f'decider_stage2_step3000_hist50_ood_{metric}.png'
            if plot.exists():
                lines += [f'![{title}]({plot.name})', '']
    append_jev_section(lines, ROOT, out.parent)
    append_step6000_section(lines, ROOT, out.parent)
    temporary = out.with_name(out.name + '.tmp')
    temporary.write_text('\n'.join(lines), encoding='utf-8'); temporary.replace(out)
    print(json.dumps({'report': str(out), 'validation_steps': steps, 'general_checkpoint': benchmark_step,
                      'validation_questions': 19996, 'general_questions_per_model': trained['n_questions'],
                      'mmlu_subjects': len(t['mmlu']['subjects']), 'lines': len(lines), 'sha256': sha256(out)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
