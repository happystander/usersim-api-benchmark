#!/usr/bin/env python3
"""CPU-only audit of saved rating predictions; no model/archive loading."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import io
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'runs/decider_ood_ratings_20260926/base'
STAGE1 = ROOT / 'runs/decider_ood_ratings_step11078_20260928/step_00011078'
DOMAINS = ('amazon_books', 'amazon_movies', 'google_local_2021_new_york')
NAMES = dict(zip(DOMAINS, ('Amz. Books', 'Amz. Movies', 'Google Local · New York')))
IDENTITY = ('index', 'id', 'domain', 'benchmark', 'subject', 'user_id',
            'answer_index', 'gold_rating', 'rating_values', 'metadata')
METRICS = ('accuracy', 'macro_f1', 'mae', 'nll', 'hard_pearson', 'expected_pearson')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False).encode()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rows(path):
    with Path(path).open() as handle:
        for line in handle:
            yield json.loads(line)


def atomic(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(content)
    tmp.replace(path)


def close(actual, expected, label, tolerance=2e-6):
    require(isinstance(actual, (int, float)) and math.isfinite(actual)
            and abs(actual - expected) <= tolerance,
            f'{label}: {actual!r} != {expected!r}')


def pearson(x, y):
    mx, my = math.fsum(x) / len(x), math.fsum(y) / len(y)
    xx = math.fsum((v - mx) ** 2 for v in x)
    yy = math.fsum((v - my) ** 2 for v in y)
    return (math.fsum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(xx * yy)
            if xx and yy else None)


def verify_cache(directory, expected_sha):
    manifest = read(directory / 'manifest.json')
    sha = digest(directory / 'manifest.json')
    marker = read(directory / 'COMPLETE')
    require(sha == expected_sha == marker['manifest_sha256'], 'Cache manifest SHA differs')
    require(manifest['n_questions'] == marker['n_questions'] == 30000, 'Expected 30k cache')
    require(set(manifest['domains']) == set(DOMAINS), 'Unexpected rating domains')
    for domain in DOMAINS:
        spec = manifest['domains'][domain]
        require(spec['n_questions'] == 10000 and spec['rating_values'] == [1, 2, 3, 4, 5]
                and spec['class_counts'] == [2000] * 5, 'Expected 10k balanced five-class domain')
    for name, info in manifest['files'].items():
        path = directory / name
        require(path.stat().st_size == info['bytes'] and digest(path) == info['sha256'],
                'Cache bytes/SHA differs: ' + name)
    tokens = np.memmap(directory / 'tokens.bin', mode='r', dtype='<u4')
    offsets = np.load(directory / 'token_offsets.npy', mmap_mode='r', allow_pickle=False)
    lengths = np.load(directory / 'lengths.npy', mmap_mode='r', allow_pickle=False)
    require(len(offsets) == 30001 and len(lengths) == 30000 and offsets[0] == 0
            and offsets[-1] == len(tokens) and np.array_equal(np.diff(offsets), lengths)
            and np.all((lengths > 0) & (lengths <= manifest['max_length'])), 'Invalid token layout')
    seen = set()
    count = 0
    for index, row in enumerate(rows(directory / 'records.jsonl')):
        require(index < 30000 and row['index'] == index, 'Invalid cache row index/count')
        key = (row['domain'], row['id'])
        require(key not in seen, 'Duplicate cache question'); seen.add(key)
        ids = tokens[int(offsets[index]):int(offsets[index + 1])].tolist()
        require(hashlib.sha256(canonical(ids)).hexdigest() == row['metadata']['input_ids_sha256']
                and len(ids) == row['metadata']['n_tokens'], 'Actual native input SHA/count differs')
        count += 1
    require(count == 30000, 'Missing cache records')
    return manifest, {'status': 'PASS', 'path': str(directory), 'n_questions': count,
                      'manifest_sha256': sha, 'complete_sha256': digest(directory / 'COMPLETE'),
                      'native_token_hashes_recomputed': count, 'files': manifest['files']}


def audit_saved_model(directory, cache_dir, cache, cache_sha):
    """Verify sealed predictions and independently recompute without model weights."""
    config = read(directory / 'run_config.json')
    result = read(directory / 'metrics.json')
    marker = read(directory / 'COMPLETE')
    config_sha = hashlib.sha256(canonical(config)).hexdigest()
    require(config_sha == result['config_sha256'] == marker['config_sha256'], 'Configuration SHA mismatch')
    require(config['cache_manifest'] == cache and config['cache_manifest_sha256'] == cache_sha
            and result['cache_manifest_sha256'] == cache_sha, 'Different evaluation cache')
    require(config['protocol'] == result['protocol'] == cache['protocol'], 'Different evaluation protocol')
    require(result['base'] == config['base'] and result['adapter'] == config['adapter'], 'Model provenance mismatch')
    require(config['n_questions'] == result['n_questions'] == marker['n_questions'] == 30000, 'Incomplete suite')
    require({'metrics.json', 'predictions.jsonl'} <= set(marker['files_sha256']), 'Unsealed result files')
    for name, expected in marker['files_sha256'].items():
        require(digest(directory / name) == expected, 'Changed completed result: ' + name)
    domain_rows, values = {}, {}
    for domain in DOMAINS:
        prefix = directory / 'domains' / domain
        dm = read(prefix.with_suffix('.COMPLETE'))
        require(dm['config_sha256'] == config_sha and dm['n_questions'] == 10000, 'Invalid domain marker')
        for suffix, key in (('.metrics.json', 'metrics_sha256'), ('.predictions.jsonl', 'predictions_sha256')):
            require(digest(prefix.with_suffix(suffix)) == dm[key], 'Changed completed domain result')
        domain_rows[domain] = rows(prefix.with_suffix('.predictions.jsonl'))
        values[domain] = {'matrix': [[0] * 5 for _ in range(5)], 'gold': [], 'hard': [], 'soft': [], 'nll': []}
    decisions = {}
    for expected, pred in itertools.zip_longest(rows(cache_dir / 'records.jsonl'), rows(directory / 'predictions.jsonl')):
        require(expected is not None and pred is not None, 'Prediction coverage mismatch')
        require(all(expected[k] == pred[k] for k in IDENTITY), 'Question identity/GT/history mismatch')
        domain = expected['domain']; ratings = expected['rating_values']; gold = pred['answer_index']; guess = pred['prediction']
        require(next(domain_rows[domain], None) == pred, 'Suite/domain predictions differ')
        require(type(gold) is int and type(guess) is int and 0 <= gold < 5 and 0 <= guess < 5, 'Invalid class index')
        require(pred['gold_rating'] == ratings[gold] and pred['predicted_rating'] == ratings[guess]
                and pred['input_ids_sha256'] == expected['metadata']['input_ids_sha256']
                and pred['n_tokens'] == expected['metadata']['n_tokens']
                and pred['correct'] == (gold == guess), 'Rating/input/correctness mismatch')
        logits, probs = pred['logits'], pred['probabilities']
        require(len(logits) == len(probs) == 5 and all(math.isfinite(v) for v in logits), 'Invalid logits')
        maximum = max(logits); logz = maximum + math.log(math.fsum(math.exp(v - maximum) for v in logits))
        for logit, probability in zip(logits, probs):
            require(0 <= probability <= 1, 'Invalid probability')
            close(probability, math.exp(logit - logz), 'softmax')
        close(math.fsum(probs), 1.0, 'probability sum')
        require(guess == max(range(5), key=logits.__getitem__), 'Argmax disagrees with logits')
        close(pred['nll'], logz - logits[gold], 'NLL')
        soft = math.fsum(v * p for v, p in zip(ratings, probs))
        close(pred['expected_rating'], soft, 'Expected rating')
        a = values[domain]; a['matrix'][gold][guess] += 1
        a['gold'].append(ratings[gold]); a['hard'].append(ratings[guess]); a['soft'].append(soft); a['nll'].append(pred['nll'])
        decisions[expected['index']] = (gold, guess)
    computed = {}
    for domain, a in values.items():
        require(next(domain_rows[domain], None) is None, 'Extra per-domain prediction')
        matrix = a['matrix']; n = len(a['gold']); saved = result['domains'][domain]
        require(n == 10000 and [sum(row) for row in matrix] == [2000] * 5, 'Class coverage differs')
        require(saved == read(directory / 'domains' / (domain + '.metrics.json')), 'Domain metrics differ')
        require(saved['n_questions'] == n and saved['confusion_matrix'] == matrix
                and saved['rating_values'] == [1, 2, 3, 4, 5] and len(saved['per_class']) == 5,
                'Saved confusion/classes differ')
        classes = []
        for c in range(5):
            tp = matrix[c][c]; predicted = sum(row[c] for row in matrix)
            entry = {'rating': c + 1, 'support': 2000, 'predicted_count': predicted, 'tp': tp,
                     'precision': tp / predicted if predicted else 0, 'recall': tp / 2000,
                     'f1': 2 * tp / (2000 + predicted)}
            for key, value in entry.items():
                close(saved['per_class'][c][key], value, domain + '/' + key, 1e-12)
            classes.append(entry)
        correct = sum(matrix[c][c] for c in range(5))
        require(saved['correct'] == correct, 'Correct count differs')
        metrics = {'accuracy': correct / n, 'macro_f1': math.fsum(e['f1'] for e in classes) / 5,
                   'mae': math.fsum(abs(g - p) for g, p in zip(a['gold'], a['hard'])) / n,
                   'nll': math.fsum(a['nll']) / n}
        for key, value in metrics.items():
            close(saved[key], value, domain + '/' + key, 1e-12)
        metrics.update(hard_pearson=pearson(a['gold'], a['hard']), expected_pearson=pearson(a['gold'], a['soft']),
                       n_questions=n, per_class=classes, confusion_matrix=matrix)
        computed[domain] = metrics
    close(result['overall_accuracy'], math.fsum(v['accuracy'] for v in computed.values()) / 3, 'Overall Acc', 1e-12)
    close(result['overall_nll'], math.fsum(v['nll'] for v in computed.values()) / 3, 'Overall NLL', 1e-12)
    audit = {'status': 'PASS', 'directory': str(directory), 'n_questions': 30000,
             'run_config_sha256': digest(directory / 'run_config.json'), 'config_sha256': config_sha,
             'complete_sha256': digest(directory / 'COMPLETE'), 'result_files_sha256': marker['files_sha256'],
             'adapter_provenance': result['adapter'], 'archive_weights_read': False}
    return {'domains': computed, 'base': result['base'], 'adapter': result['adapter']}, audit, decisions


def table(lines, headers, data):
    lines.extend(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'])
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in data)
    lines.append('')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True, help='Campaign directory or campaign.json')
    parser.add_argument('--self-check-existing', type=Path, help='CPU fixture only: audit this saved result as candidate; never emit a stage2 completion')
    parser.add_argument('--output-dir', type=Path, help='Required external output directory for a self-check')
    args = parser.parse_args()
    campaign_file = args.campaign.resolve()
    if campaign_file.is_dir():
        campaign_file /= 'campaign.json'
    config = read(campaign_file); campaign = campaign_file.parent
    require(len(config['queue']) == 1, 'Expected one latest stage2 checkpoint')
    spec = config['queue'][0]
    fixture = args.self_check_existing is not None
    if fixture:
        require(args.output_dir is not None, 'Self-check needs --output-dir')
        output = args.output_dir.resolve()
        require(not output.is_relative_to(ROOT), 'Self-check output must be outside the project')
        candidate = args.self_check_existing.resolve()
    else:
        require(args.output_dir is None, '--output-dir is only for self-checks')
        require(config.get('stage') == 'movielens_stage2', 'Campaign is not a MovieLens stage2 run')
        output = campaign; candidate = campaign / spec['label']
    cache_dir = Path(config['cache']).resolve(); cache_sha = config['cache_manifest_sha256']
    cache, cache_audit = verify_cache(cache_dir, cache_sha)
    models, audits, decisions = {}, {}, {}
    for label, path in [('base_zero_shot', BASE), ('stage1_step11078', STAGE1), ('candidate', candidate)]:
        models[label], audits[label], decisions[label] = audit_saved_model(path, cache_dir, cache, cache_sha)
        print(json.dumps({'event': 'saved_predictions_audit_pass', 'label': label, 'n_questions': 30000}), flush=True)
    require(models['base_zero_shot']['adapter'] is None, 'Zero-shot result has an adapter')
    require(models['stage1_step11078']['adapter']['progress']['update'] == 11078, 'Wrong stage1 reference')
    require(all(m['base'] == models['base_zero_shot']['base'] for m in models.values()), 'Base provenance differs')
    adapter = models['candidate']['adapter']
    require(adapter is not None, 'Candidate has no adapter')
    if not fixture:
        require(adapter['progress']['update'] == spec['step'] == config['paused']['progress']['update'], 'Wrong candidate step')
        require(Path(adapter['path']).resolve() == Path(spec['adapter']).resolve(), 'Wrong candidate adapter')
        expected = config['checkpoint_sha256']['adapter_model.safetensors']
        require(adapter['files_sha256']['adapter_model.safetensors'] == expected, 'Candidate weight provenance differs')
        require(digest(Path(spec['adapter']) / 'adapter_model.safetensors') == expected, 'Candidate current weights changed')
    labels = {'base_zero_shot': '原始 v8 zero-shot', 'stage1_step11078': 'KuaiSAR stage1 step 11078',
              'candidate': ('CPU 自检：已有预测，非 stage2 结果' if fixture else f"MovieLens stage2 step {spec['step']}")}
    paired = {}
    for reference in ('base_zero_shot', 'stage1_step11078'):
        paired[reference] = {}
        for domain in DOMAINS:
            ds = cache['domains'][domain]; start = ds['first_index']; indices = range(start, start + 10000)
            left = decisions[reference]; right = decisions['candidate']
            paired[reference][domain] = {'changed_predictions': sum(left[i][1] != right[i][1] for i in indices),
                'reference_wrong_candidate_correct': sum(left[i][0] != left[i][1] and right[i][0] == right[i][1] for i in indices),
                'reference_correct_candidate_wrong': sum(left[i][0] == left[i][1] and right[i][0] != right[i][1] for i in indices),
                'delta': {k: (models['candidate']['domains'][domain][k] - models[reference]['domains'][domain][k]
                              if models['candidate']['domains'][domain][k] is not None and models[reference]['domains'][domain][k] is not None else None)
                          for k in METRICS}}
    created = datetime.now().astimezone().isoformat()
    audit = {'status': 'SELF_CHECK_PASS' if fixture else 'PASS', 'created_at': created,
             'all_available_models_complete': not fixture, 'n_questions': 30000,
             'stage2_evaluation_complete': not fixture, 'cache': cache_audit, 'models': audits,
             'identity_fields': list(IDENTITY) + ['input_ids_sha256', 'n_tokens'],
             'all_paired_identities_equal': True, 'method': 'All saved predictions match the same 30000 cache records and recomputed native token hashes; independently reconstructed softmax and classification metrics.'}
    payload = {'created_at': created, 'campaign': str(campaign_file), 'self_check_only': fixture,
               'candidate_step': adapter['progress']['update'], 'n_questions': 30000, 'models': models,
               'model_labels': labels, 'comparisons': paired, 'audit': audit}
    lines = ['# MovieLens 第二阶段：三域 OOD 评分对比', '',
             '**仅 CPU 自检，使用已有预测；尚未生成 stage2 测评结果。**' if fixture else f"最新测评：MovieLens stage2 step {spec['step']}。", '',
             '同一固定测试集与 8k 原生输入：Books、Movies、Google Local New York 各 10,000 题，1～5 分各 2,000 题。以严格更早历史预测最后一次交互评分；目标评分不进入输入。T=1、argmax、无校准。', '',
             '原始 v8 zero-shot 不挂 LoRA。stage1 step 11078 是已有历史对照；stage2 从 KuaiSAR 两轮 step 6876 初始化，并非从 11078 继续训练，因此两者差值不能单独归因于 MovieLens 阶段。旧权重已清理时复用已封存预测，不重新推理。', '',
             'Accuracy 为精确评分命中率，macro-F1 为五类等权平均；MAE 越低越好。硬 Pearson 使用 argmax 评分，期望 Pearson 使用 Σ(评分×概率)。', '']
    number = lambda v: 'NA' if v is None else f'{v:.4f}'
    table(lines, ['域', '模型', 'Accuracy', 'macro-F1', 'MAE ↓', '硬 Pearson', '期望 Pearson'],
          [[NAMES[d], labels[label], f"{m['domains'][d]['accuracy']:.2%}", f"{m['domains'][d]['macro_f1']:.2%}",
            number(m['domains'][d]['mae']), number(m['domains'][d]['hard_pearson']), number(m['domains'][d]['expected_pearson'])]
           for d in DOMAINS for label, m in models.items()])
    lines += ['## 最新结果相对历史对照', '']
    table(lines, ['域', '对照', 'Accuracy 变化/百分点', 'macro-F1 变化/百分点'],
          [[NAMES[d], labels[ref], f"{100*paired[ref][d]['delta']['accuracy']:+.2f}",
            f"{100*paired[ref][d]['delta']['macro_f1']:+.2f}"] for d in DOMAINS for ref in paired])
    for domain in DOMAINS:
        lines += ['## ' + NAMES[domain] + ' 各评分档', '']
        table(lines, ['评分', '模型', 'GT 数', '预测数', 'Precision', 'Recall', 'F1'],
              [[e['rating'], labels[label], e['support'], e['predicted_count'], f"{e['precision']:.2%}",
                f"{e['recall']:.2%}", f"{e['f1']:.2%}"] for c in range(5) for label, m in models.items()
               for e in [m['domains'][domain]['per_class'][c]]])
    lines += ['## 核验', '', f"审核状态：{audit['status']}。三组各 30,000 题身份、GT、历史元数据与原生输入 SHA 全部一致，缓存 30,000 段实际 token 已重新计算 SHA；预测 softmax、NLL、混淆矩阵、各档 P/R/F1、Accuracy、MAE 与两种 Pearson 独立复算。", '',
              f'缓存 manifest SHA：`{cache_sha}`。生成时间：{created}。', '',
              '完整模型来源、旧预测与 COMPLETE 哈希见 comparison.json 和 paired_audit.json；本报告不代表已重新加载并验证被清理的旧权重。', '']
    text = '\n'.join(lines)
    for path, content in [(output / 'paired_audit.json', audit), (output / 'comparison.json', payload)]:
        atomic(path, json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    atomic(output / 'report.md', text)
    stream = io.StringIO(); fields = ['domain', 'model', 'rating', 'support', 'predicted_count', 'precision', 'recall', 'f1', *METRICS]
    writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
    for domain in DOMAINS:
        for label, m in models.items():
            dm = m['domains'][domain]
            for entry in dm['per_class']:
                writer.writerow({'domain': domain, 'model': labels[label], **{k: entry[k] for k in fields if k in entry},
                                 **{k: dm[k] for k in METRICS}})
    stem = output / 'fixture_comparison' if fixture else ROOT / 'results/decider_stage2_rating_ood'
    atomic(stem.with_suffix('.md'), text)
    atomic(stem.with_suffix('.json'), json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    atomic(stem.with_suffix('.csv'), stream.getvalue())
    print(json.dumps({'status': audit['status'], 'report': str(output / 'report.md'), 'stage2_evaluation_complete': not fixture}), flush=True)


if __name__ == '__main__':
    main()
