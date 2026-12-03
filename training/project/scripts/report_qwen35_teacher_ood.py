#!/usr/bin/env python3
"""Audit all fixed-cohort teacher outputs, then compute rating metrics offline."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from collect_qwen35_option_probabilities import (
    PROTOCOL, decode_probabilities, digest, json_hash, require, atomic_json,
    source_rows, text_hash, render, FINAL_PREFIX,
)
from prepare_qwen35_teacher import CACHE_SHA, SOURCE, SOURCE_MANIFEST_SHA
from report_qwen_hist50_ood import compute_metrics, pearson, average_ranks

COUNTS = {'amazon_movies': 3510, 'amazon_books': 2985, 'google_local_2021_new_york': 10000}
NAMES = {'amazon_movies': 'Amazon Movies', 'amazon_books': 'Amazon Books',
         'google_local_2021_new_york': 'Google Local · New York'}


def read(path):
    return json.loads(Path(path).read_text())


def audit(args):
    from transformers import AutoTokenizer
    out = args.out.resolve()
    complete = read(out / 'COMPLETE'); manifest = read(out / 'manifest.json')
    config = read(out / 'run_config.json')
    require(complete['status'] == 'PASS' and complete['n_records'] == 16495
            and manifest['n_records'] == 16495 and manifest['protocol'] == PROTOCOL,
            'Not a complete full teacher OOD evaluation')
    require(config['pilot_per_domain'] == 0, 'Pilot cannot be reported as formal OOD')
    require(complete['manifest_sha256'] == digest(out / 'manifest.json')
            and complete['probabilities_sha256'] == manifest['probabilities_sha256']
            == digest(out / 'probabilities.jsonl')
            and manifest['run_config_sha256'] == digest(out / 'run_config.json')
            and manifest['stage_manifest_sha256'] == digest(out / 'stage_manifest.json'), 'Output seal mismatch')
    require(digest(SOURCE / 'manifest.json') == SOURCE_MANIFEST_SHA, 'Frozen input export changed')
    source_manifest = read(SOURCE / 'manifest.json')
    labels_path = SOURCE / 'labels.jsonl'
    require(digest(labels_path) == source_manifest['files']['labels.jsonl']['sha256'], 'Fixed GT changed')
    require(digest(SOURCE / 'requests.jsonl') == source_manifest['files']['requests.jsonl']['sha256'],
            'Fixed visible input changed')
    require(config['input_sha256'] == digest(args.input) == manifest['input_sha256'], 'Teacher input changed')
    model_proof_path = out.parent / 'teacher_model_inventory.json'
    require(digest(model_proof_path) == config['model_proof_sha256']
            and read(model_proof_path) == manifest['teacher_model'], 'Teacher model inventory changed')
    tokenizer = AutoTokenizer.from_pretrained(config['model'], local_files_only=True)
    labels = {r['id']: r for r in map(json.loads, labels_path.open())}
    source = {r['id']: r for r in map(json.loads, (SOURCE / 'requests.jsonl').open())}
    prediction_rows = list(map(json.loads, (out / 'probabilities.jsonl').open()))
    predictions = {r['sample_id']: r for r in prediction_rows}
    require(len(prediction_rows) == 16495, 'Prediction file has extra/missing rows')
    require(len(predictions) == len(labels) == len(source) == 16495
            and set(predictions) == set(labels) == set(source), 'Prediction/GT/frozen-input identities differ')
    stage_seal = read(out / 'stage_manifest.json')
    require(len(stage_seal) == 3 * 16495, 'Unexpected stage-file count')
    grouped = defaultdict(list); actual_stages = set()
    for index, row in source_rows(args.input):
        sid = row['sample_id']; label = labels[sid]; original = source[sid]; predicted = predictions[sid]
        require(row['phase'] == 'ood' and row['source_index'] == index == label['index'] == original['index']
                and row['domain'] == label['domain'] == original['domain'] == predicted['domain']
                and row['source_input_ids_sha256'] == original['source_input_ids_sha256']
                and row['visible_history_count'] == original['history_kept_count'] >= 50
                and row['prompt'] == original['state'] + '\n\nQuestion: ' + original['instructions']
                and row['options'] == ['1', '2', '3', '4', '5'], 'Teacher visible cohort differs')
        prompt, token_ids, prompt_n = render(row, tokenizer)
        stages = {}
        for stage in ('analysis', 'options', 'probabilities'):
            name = f'{index:08d}.{stage}.json'; path = out / 'stages' / name
            require(not path.is_symlink() and stage_seal[name] == digest(path), 'Stage integrity failure')
            stages[stage] = read(path); actual_stages.add(name)
        analysis = stages['analysis']; options = stages['options']
        for stage in (analysis, options):
            require(stage['sample_id'] == sid and stage['response_sha256'] == json_hash(stage['response']),
                    'Raw response seal mismatch')
            require(stage['response']['model'] == config['served_model_name'], 'Actual server model name changed')
        text = analysis['response']['choices'][0]['text']
        final_prompt = prompt + text + FINAL_PREFIX
        base = {'model': analysis['response']['model'], 'seed': 42, 'top_p': 1.0,
                'top_k': -1, 'min_p': 0.0, 'presence_penalty': 0.0, 'frequency_penalty': 0.0,
                'repetition_penalty': 1.0, 'add_special_tokens': False, 'n': 1}
        analysis_request = {**base, 'prompt': prompt, 'temperature': 0.0, 'max_tokens': 512}
        options_request = {**base, 'prompt': final_prompt, 'temperature': 1.0, 'max_tokens': 1,
                           'allowed_token_ids': token_ids, 'logprobs': len(token_ids),
                           'return_tokens_as_token_ids': True}
        require(json_hash(analysis_request) == analysis['request_sha256']
                and json_hash(options_request) == options['request_sha256'], 'Actual request differs from protocol')
        require(analysis['response']['usage']['prompt_tokens'] == prompt_n
                and options['response']['usage']['prompt_tokens'] == len(tokenizer.encode(final_prompt, add_special_tokens=False)),
                'Actual tokenizer input differs from protocol')
        probabilities, logs = decode_probabilities(options['response'], token_ids)
        require(predicted == stages['probabilities'] and predicted['prompt_sha256'] == row['prompt_sha256']
                and predicted['options_sha256'] == row['options_sha256']
                and predicted['teacher_prompt_sha256'] == text_hash(prompt)
                and predicted['analysis_sha256'] == text_hash(text)
                and predicted['final_prompt_sha256'] == text_hash(final_prompt)
                and predicted['probabilities'] == probabilities and predicted['option_logprobs'] == logs,
                'Reported probabilities differ from audited raw inference')
        selected = max(range(5), key=probabilities.__getitem__)
        require(predicted['predicted_index'] == selected and predicted['temperature'] == 1.0,
                'Hard answer or probability temperature differs')
        grouped[row['domain']].append({'gold': label['gold_rating'], 'hard': selected + 1,
            'expected': math.fsum((i + 1) * p for i, p in enumerate(probabilities)),
            'nll': -logs[label['answer_index']] + math.log(math.fsum(math.exp(x) for x in logs))})
    require(actual_stages == set(stage_seal) and {k: len(v) for k, v in grouped.items()} == COUNTS,
            'Stage coverage or domain sizes differ')
    metrics = {}
    for domain in COUNTS:
        records = grouped[domain]
        gold = [r['gold'] for r in records]; expected = [r['expected'] for r in records]
        metric = compute_metrics((r['gold'], r['hard']) for r in records)
        metric.update(expected_pearson=pearson(gold, expected),
                      expected_spearman=pearson(average_ranks(gold), average_ranks(expected)),
                      nll=math.fsum(r['nll'] for r in records) / len(records))
        metrics[domain] = metric
    report = {'model_id': 'Qwen/Qwen3.5-9B', 'protocol': PROTOCOL, 'domains': metrics,
              'n_questions': 16495, 'cache_manifest_sha256': CACHE_SHA,
              'source_complete_sha256': digest(out / 'COMPLETE')}
    atomic_json(out / 'metrics.json', report)
    lines = ['# Qwen3.5-9B instruct：长历史三域教师测评', '',
             '同一冻结16495条，实际历史≥50，各域1–5分均衡。非thinking模式，先简短分析，再读取A–E完整选项条件概率，T=1。',
             '最终评分取概率argmax；期望评分为Σ(评分×概率)。与此前生成式Qwen相比，最终答案提取方式不同。', '',
             '| 域 | N | Accuracy | Macro-F1 | 整数Pearson | 期望Pearson | 整数Spearman | 期望Spearman |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    number = lambda x: '—' if x is None else f'{x:.4f}'
    for domain, m in metrics.items():
        lines.append(f"| {NAMES[domain]} | {m['n_questions']} | {m['accuracy']:.2%} | {m['macro_f1']:.2%} | "
                     f"{number(m['hard_pearson_valid'])} | {number(m['expected_pearson'])} | "
                     f"{number(m['hard_spearman_valid'])} | {number(m['expected_spearman'])} |")
    for domain, m in metrics.items():
        lines += ['', f'## {NAMES[domain]} 各评分档', '',
                  '| 评分 | GT数 | 预测数 | Precision | Recall | F1 |', '|---|---:|---:|---:|---:|---:|']
        for c in m['per_class']:
            lines.append(f"| {c['rating']} | {c['support']} | {c['predicted_count']} | {c['precision']:.2%} | {c['recall']:.2%} | {c['f1']:.2%} |")
    lines += ['', '所有预测与实际vLLM原始请求/响应、完整选项概率、同一GT逐条核验。',
              '相关系数描述跨用户评分关联，不是用户内推荐排序。没有进行显著性检验。', '']
    (out / 'report.md').write_text('\n'.join(lines))
    audit_record = {'status': 'PASS', 'model_id': 'Qwen/Qwen3.5-9B', 'n_questions': 16495,
                   'cache_manifest_sha256': CACHE_SHA, 'n_audited_stage_files': len(actual_stages),
                   'n_audited_raw_responses': 32990, 'input_sha256': digest(args.input),
                   'complete_sha256': digest(out / 'COMPLETE'), 'metrics_sha256': digest(out / 'metrics.json'),
                   'report_sha256': digest(out / 'report.md'), 'audit_script_sha256': digest(Path(__file__)),
                   'checks': ['fixed_cohort_and_GT', 'strict_past_visible_history', 'no_GT_in_requests',
                              'raw_request_and_response_hashes', 'complete_option_distributions',
                              'argmax_expected_ratings', 'full_coverage_domain_and_per_class_metrics']}
    atomic_json(out / 'independent_audit.json', audit_record)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True)
    audit(p.parse_args())


if __name__ == '__main__':
    main()
