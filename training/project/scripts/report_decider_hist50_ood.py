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
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'runs/decider_ood_ratings_20260926/base'
STAGE1 = ROOT / 'runs/decider_ood_ratings_step11078_20260928/step_00011078'
DOMAINS = ('amazon_books', 'amazon_movies', 'google_local_2021_new_york')
NAMES = dict(zip(DOMAINS, ('Amz. Books', 'Amz. Movies', 'Google Local · New York')))
IDENTITY = ('index', 'id', 'domain', 'benchmark', 'subject', 'user_id',
            'answer_index', 'gold_rating', 'rating_values', 'metadata')
METRICS = ('accuracy', 'macro_f1', 'mae', 'nll', 'hard_pearson', 'expected_pearson', 'hard_spearman', 'expected_spearman')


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
    total = manifest['n_questions']
    require(0 < total <= 30000 and marker['n_questions'] == total, 'Invalid cache size')
    require(set(manifest['domains']) == set(DOMAINS), 'Unexpected rating domains')
    cursor = 0
    spans = []
    for domain, spec in sorted(manifest['domains'].items(), key=lambda item: item[1]['first_index']):
        require(0 < spec['n_questions'] <= 10000 and spec['rating_values'] == [1, 2, 3, 4, 5]
                and spec['n_questions'] % 5 == 0 and spec['class_counts'] == [spec['n_questions'] // 5] * 5, 'Expected a balanced five-class domain capped at 10k')
        require(spec['first_index'] == cursor, 'Domain index ranges overlap or have a gap')
        spans.append((cursor, cursor + spec['n_questions'], domain))
        cursor += spec['n_questions']
    require(cursor == total, 'Domain counts do not sum to cache size')
    for name, info in manifest['files'].items():
        path = directory / name
        require(path.stat().st_size == info['bytes'] and digest(path) == info['sha256'],
                'Cache bytes/SHA differs: ' + name)
    tokens = np.memmap(directory / 'tokens.bin', mode='r', dtype='<u4')
    offsets = np.load(directory / 'token_offsets.npy', mmap_mode='r', allow_pickle=False)
    lengths = np.load(directory / 'lengths.npy', mmap_mode='r', allow_pickle=False)
    require(len(offsets) == total + 1 and len(lengths) == total and offsets[0] == 0
            and offsets[-1] == len(tokens) and np.array_equal(np.diff(offsets), lengths)
            and np.all((lengths > 0) & (lengths <= manifest['max_length'])), 'Invalid token layout')
    seen = set()
    count = 0
    for index, row in enumerate(rows(directory / 'records.jsonl')):
        require(index < total and row['index'] == index, 'Invalid cache row index/count')
        require(any(start <= index < stop and row['domain'] == domain for start, stop, domain in spans),
                'Record domain does not match its frozen index range')
        key = (row['domain'], row['id'])
        require(key not in seen, 'Duplicate cache question'); seen.add(key)
        ids = tokens[int(offsets[index]):int(offsets[index + 1])].tolist()
        require(hashlib.sha256(canonical(ids)).hexdigest() == row['metadata']['input_ids_sha256']
                and len(ids) == row['metadata']['n_tokens'], 'Actual native input SHA/count differs')
        require(row['metadata']['history_original_count'] >= 50 and row['metadata']['history_kept_count'] >= 50, 'History shorter than 50')
        count += 1
    require(count == total, 'Missing cache records')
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
    require(config['n_questions'] == result['n_questions'] == marker['n_questions'] == cache['n_questions'], 'Incomplete suite')
    require({'metrics.json', 'predictions.jsonl'} <= set(marker['files_sha256']), 'Unsealed result files')
    for name, expected in marker['files_sha256'].items():
        require(digest(directory / name) == expected, 'Changed completed result: ' + name)
    domain_rows, values = {}, {}
    for domain in DOMAINS:
        prefix = directory / 'domains' / domain
        dm = read(prefix.with_suffix('.COMPLETE'))
        require(dm['config_sha256'] == config_sha and dm['n_questions'] == cache['domains'][domain]['n_questions'], 'Invalid domain marker')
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
        per_class_n = cache['domains'][domain]['n_questions'] // 5
        require(n == 5 * per_class_n and [sum(row) for row in matrix] == [per_class_n] * 5, 'Class coverage differs')
        require(saved == read(directory / 'domains' / (domain + '.metrics.json')), 'Domain metrics differ')
        require(saved['n_questions'] == n and saved['confusion_matrix'] == matrix
                and saved['rating_values'] == [1, 2, 3, 4, 5] and len(saved['per_class']) == 5,
                'Saved confusion/classes differ')
        classes = []
        for c in range(5):
            tp = matrix[c][c]; predicted = sum(row[c] for row in matrix)
            entry = {'rating': c + 1, 'support': per_class_n, 'predicted_count': predicted, 'tp': tp,
                     'precision': tp / predicted if predicted else 0, 'recall': tp / per_class_n,
                     'f1': 2 * tp / (per_class_n + predicted)}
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
                       hard_spearman=spearman(a['gold'], a['hard']), expected_spearman=spearman(a['gold'], a['soft']),
                       n_questions=n, per_class=classes, confusion_matrix=matrix)
        computed[domain] = metrics
    close(result['overall_accuracy'], math.fsum(v['accuracy'] * v['n_questions'] for v in computed.values()) / cache['n_questions'], 'Overall Acc', 1e-12)
    close(result['overall_nll'], math.fsum(v['nll'] * v['n_questions'] for v in computed.values()) / cache['n_questions'], 'Overall NLL', 1e-12)
    audit = {'status': 'PASS', 'directory': str(directory), 'n_questions': cache['n_questions'],
             'run_config_sha256': digest(directory / 'run_config.json'), 'config_sha256': config_sha,
             'complete_sha256': digest(directory / 'COMPLETE'), 'result_files_sha256': marker['files_sha256'],
             'adapter_provenance': result['adapter'], 'archive_weights_read': False}
    return {'domains': computed, 'base': result['base'], 'adapter': result['adapter']}, audit, decisions


def table(lines, headers, data):
    lines.extend(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'])
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in data)
    lines.append('')


def spearman(x, y):
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    value = float(spearmanr(x, y, nan_policy='raise').statistic)
    require(math.isfinite(value), 'Invalid Spearman')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    config = read(campaign / 'campaign.json')
    require(config['stage'] == 'movielens_stage2', 'Not a stage2 campaign')
    require(len(config['queue']) == 2, 'Expected base and step2000 only')
    specs = {entry['role']: entry for entry in config['queue']}
    require(set(specs) == {'base_zero_shot', 'candidate'}, 'Unexpected model roles')
    require(specs['base_zero_shot']['adapter'] is None and specs['candidate']['step'] == 2000,
            'Expected raw base and stage2 step2000')
    cache_dir = Path(config['cache']).resolve()
    cache_sha = config['cache_manifest_sha256']
    cache, cache_audit = verify_cache(cache_dir, cache_sha)
    total = cache['n_questions']
    require(total == config['n_questions'], 'Campaign/cache size mismatch')
    models, audits, decisions = {}, {}, {}
    for role in ('base_zero_shot', 'candidate'):
        directory = campaign / specs[role]['label']
        models[role], audits[role], decisions[role] = audit_saved_model(directory, cache_dir, cache, cache_sha)
        print(json.dumps({'event': 'model_audit_pass', 'role': role, 'n_questions': total}), flush=True)
    require(models['base_zero_shot']['adapter'] is None, 'Baseline has an adapter')
    require(models['base_zero_shot']['base'] == models['candidate']['base'], 'Base model provenance differs')
    adapter = models['candidate']['adapter']
    require(adapter['progress']['update'] == 2000, 'Candidate is not step2000')
    archive = Path(specs['candidate']['adapter']).resolve()
    require(Path(adapter['path']).resolve() == archive, 'Wrong evaluation adapter')
    require(read(archive / 'run_config.json')['stage'] == 'movielens32m_enriched_stage2',
            'Step2000 adapter belongs to a different training stage')
    require(set(adapter['files_sha256']) == set(config['archive_file_sha256']),
            'Frozen adapter hash coverage differs')
    for name, expected in adapter['files_sha256'].items():
        require(digest(archive / name) == expected, 'Archived adapter changed: ' + name)
        require(config['archive_file_sha256'].get(name) == expected,
                'Adapter differs from the campaign-frozen requested checkpoint: ' + name)
    comparisons = {}
    for domain in DOMAINS:
        spec = cache['domains'][domain]
        indices = range(spec['first_index'], spec['first_index'] + spec['n_questions'])
        left, right = decisions['base_zero_shot'], decisions['candidate']
        comparisons[domain] = {
            'changed_predictions': sum(left[i][1] != right[i][1] for i in indices),
            'base_wrong_candidate_correct': sum(left[i][0] != left[i][1] and right[i][0] == right[i][1] for i in indices),
            'base_correct_candidate_wrong': sum(left[i][0] == left[i][1] and right[i][0] != right[i][1] for i in indices),
            'delta': {metric: (models['candidate']['domains'][domain][metric] - models['base_zero_shot']['domains'][domain][metric]
                               if all(models[m]['domains'][domain][metric] is not None for m in models) else None)
                      for metric in METRICS},
        }
    created = datetime.now().astimezone().isoformat()
    audit = {
        'status': 'PASS', 'created_at': created, 'n_questions': total,
        'all_available_models_complete': True, 'stage2_evaluation_complete': True,
        'all_paired_identities_equal': True, 'cache': cache_audit, 'models': audits,
        'method': 'Independent native token hashes, paired identity/GT/history, softmax/NLL, confusion/classification metrics, Pearson and tie-aware Spearman',
    }
    labels = {'base_zero_shot': '原始 v8 zero-shot', 'candidate': 'MovieLens stage2 step 2000'}
    payload = {'created_at': created, 'candidate_step': 2000, 'n_questions': total,
               'campaign': str(campaign), 'models': models, 'model_labels': labels,
               'comparisons': comparisons, 'audit': audit, 'self_check_only': False}
    number = lambda value: 'NA' if value is None else f'{value:.4f}'
    lines = ['# 历史至少50条：Stage 2 step2000 与 zero-shot 域外评测', '',
             f'同一份新测试集共 {total:,} 条；实际输入严格过去历史至少50条，每域五档等量且不超过10,000条。最后一次交互评分为GT，输入仍使用8k原生格式、T=1，不含目标评分或目标评论。', '',
             '本次改变了测试用户群体，代表长历史用户；不能把与旧短历史测试集的差异当作模型能力提升。Google Local仍为2021 New York范围，Amazon仍为2023官方5-core范围。', '',
             '训练先保存最新完整断点再暂停，评测固定使用stage2 step2000；恢复训练使用暂停时的最新断点，两者不同。', '']
    table(lines, ['域', '样本数', '每评分样本数'],
          [[NAMES[d], cache['domains'][d]['n_questions'], cache['domains'][d]['n_questions'] // 5] for d in DOMAINS])
    table(lines, ['域', '模型', 'Accuracy', 'Macro-F1', 'MAE', 'NLL'],
          [[NAMES[d], labels[m], f"{models[m]['domains'][d]['accuracy']:.2%}",
            f"{models[m]['domains'][d]['macro_f1']:.2%}", number(models[m]['domains'][d]['mae']),
            number(models[m]['domains'][d]['nll'])] for d in DOMAINS for m in models])
    lines += ['## 相关系数', '', '硬评分采用argmax；期望评分为Σ(实际评分×选项概率)。Spearman对并列值取平均秩。系数按域分别计算；每用户一个GT，不等同于用户内推荐列表排序指标。', '']
    table(lines, ['域', '模型', '硬Pearson', '期望Pearson', '硬Spearman', '期望Spearman'],
          [[NAMES[d], labels[m], *[number(models[m]['domains'][d][k]) for k in
             ('hard_pearson', 'expected_pearson', 'hard_spearman', 'expected_spearman')]]
           for d in DOMAINS for m in models])
    lines += ['## Step2000 相对 zero-shot 的变化', '']
    table(lines, ['域', 'Acc/百分点', 'F1/百分点', '期望Pearson Δ', '期望Spearman Δ'],
          [[NAMES[d], f"{100*comparisons[d]['delta']['accuracy']:+.2f}",
            f"{100*comparisons[d]['delta']['macro_f1']:+.2f}",
            number(comparisons[d]['delta']['expected_pearson']), number(comparisons[d]['delta']['expected_spearman'])]
           for d in DOMAINS])
    for domain in DOMAINS:
        lines += ['## ' + NAMES[domain] + ' 各评分档', '']
        table(lines, ['评分', '模型', 'GT数', '预测数', 'Precision', 'Recall', 'F1'],
              [[e['rating'], labels[m], e['support'], e['predicted_count'], f"{e['precision']:.2%}",
                f"{e['recall']:.2%}", f"{e['f1']:.2%}"]
               for c in range(5) for m in models for e in [models[m]['domains'][domain]['per_class'][c]]])
    lines += ['## 核验', '', f'审核PASS：两个模型的全部 {total:,} 个样本ID、GT、历史和输入一致，原生token SHA逐条重算；所有预测文件与COMPLETE哈希一致，全部指标独立复算。', '',
              f'缓存manifest SHA：`{cache_sha}`。生成时间：{created}。未对相关系数变化做显著性检验。', '']
    text = '\n'.join(lines)
    atomic(campaign / 'paired_audit.json', json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    atomic(campaign / 'comparison.json', json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    atomic(campaign / 'report.md', text)
    stem = ROOT / 'results/decider_stage2_step2000_hist50_ood'
    atomic(stem.with_suffix('.md'), text)
    atomic(stem.with_suffix('.json'), json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    stream = io.StringIO()
    fields = ['domain', 'model', 'rating', 'support', 'predicted_count', 'precision', 'recall', 'f1', *METRICS]
    writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
    for domain in DOMAINS:
        for model in models:
            metrics = models[model]['domains'][domain]
            for entry in metrics['per_class']:
                writer.writerow({'domain': domain, 'model': labels[model],
                                 **{k: entry[k] for k in fields if k in entry},
                                 **{k: metrics[k] for k in METRICS}})
    atomic(stem.with_suffix('.csv'), stream.getvalue())
    print(json.dumps({'status': 'PASS', 'n_questions': total, 'report': str(campaign / 'report.md')}), flush=True)


if __name__ == '__main__':
    main()
