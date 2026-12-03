"""Strict, label-sidecar-only scoring for the frozen baseline benchmark.

Inference and fitting never import labels through this module. This standalone
scorer requires exact row coverage and does not replace failures with priors.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(4 << 20), b''):
            h.update(part)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with tmp.open('w') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def read_jsonl(path):
    with Path(path).open() as f:
        for i, line in enumerate(f):
            require(bool(line.strip()), f'Blank JSONL line {i} in {path}')
            row = json.loads(line)
            require(isinstance(row, dict), 'JSONL records must be objects')
            yield row


def uid(row):
    value = row.get('row_uid', row.get('id'))
    require(isinstance(value, str) and value, 'Missing row_uid')
    return value


def indexed(path):
    result = {}
    for r in read_jsonl(path):
        key = uid(r)
        require(key not in result, f'Duplicate prediction/input/label UID: {key}')
        result[key] = r
    require(bool(result), f'Empty JSONL: {path}')
    return result


def safe_correlation(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def reliability(probability, observed, bins):
    p, y = np.asarray(probability, dtype=float), np.asarray(observed, dtype=float)
    membership = np.minimum((p * bins).astype(int), bins - 1)
    entries = []
    for b in range(bins):
        mask = membership == b
        if mask.any():
            entries.append({'bin': b, 'lo': b / bins, 'hi': (b + 1) / bins,
                'n': int(mask.sum()), 'confidence': float(p[mask].mean()),
                'observed_frequency': float(y[mask].mean())})
    return {'ece': sum(e['n'] * abs(e['confidence'] - e['observed_frequency'])
                       for e in entries) / len(p), 'bins': entries}


def validate_probability(row, k):
    require(row.get('status', 'PASS') in ('PASS', 'ok', 'success'),
            f'Inference failure cannot become a prediction: {uid(row)}')
    p = row.get('probabilities')
    require(isinstance(p, list) and len(p) == k and
        all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in p),
        f'Invalid option distribution: {uid(row)}')
    require(abs(sum(p) - 1) < 2e-5, f'Unnormalized probabilities: {uid(row)}')
    pred = int(np.argmax(p))
    supplied = row.get('prediction_index', row.get('prediction', pred))
    require(type(supplied) is int and supplied == pred,
            f'Prediction does not use canonical argmax: {uid(row)}')
    lp = row.get('log_probabilities')
    if lp is not None:
        require(isinstance(lp, list) and len(lp) == k and
            all(type(v) in (int, float) and math.isfinite(v) and v <= 1e-5 for v in lp),
            f'Invalid log probabilities: {uid(row)}')
        require(max(abs(math.exp(v) - q) for v, q in zip(lp, p)) < 2e-5,
                f'Log probability identity mismatch: {uid(row)}')
    return p, pred, lp


def task_metrics(rows):
    require(bool(rows), 'Empty task')
    first = rows[0]
    options = first['options']
    values = first.get('option_values')
    ordered = first.get('ordered', False)
    require(all((r['options'], r.get('option_values'), r.get('ordered', False)) ==
        (options, values, ordered) for r in rows), 'Cannot pool different task semantics')
    k, n = len(options), len(rows)
    p = np.asarray([r['probabilities'] for r in rows], dtype=float)
    y = np.asarray([r['answer_index'] for r in rows], dtype=int)
    pred = np.argmax(p, axis=1)
    onehot = np.eye(k)[y]
    matrix = np.zeros((k, k), dtype=np.int64)
    np.add.at(matrix, (y, pred), 1)
    classes = []
    for c in range(k):
        support, predicted, tp = map(int, (matrix[c].sum(), matrix[:, c].sum(), matrix[c, c]))
        classes.append({'option': options[c], 'value': values[c] if values else None,
            'support': support, 'predicted_count': predicted,
            'precision': tp / predicted if predicted else 0.,
            'recall': tp / support if support else 0.,
            'f1': 2 * tp / (support + predicted) if support + predicted else 0.})
    top = reliability(p.max(axis=1), pred == y, 15)
    cw = [reliability(p[:, c], y == c, 10) for c in range(k)]
    result = {'n_questions': n, 'n_users': len({str(r.get('user_id')) for r in rows}),
        'accuracy': float(np.mean(pred == y)), 'macro_f1': float(np.mean([r['f1'] for r in classes])),
        'micro_f1': float(np.mean(pred == y)), 'nll': float(np.mean([r['nll'] for r in rows])),
        'brier_multiclass_sum': float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
        'top_label_ece_15bins': top['ece'], 'top_label_reliability': top['bins'],
        'classwise_ece_10bins': float(np.mean([r['ece'] for r in cw])),
        'probability_reliability': cw, 'per_class': classes, 'confusion_matrix': matrix.tolist(),
        'observed_frequencies': onehot.mean(axis=0).tolist(),
        'mean_predicted_probabilities': p.mean(axis=0).tolist(),
        'mean_entropy': float(np.mean(-np.sum(p * np.log(np.maximum(p, 1e-300)), axis=1)))}
    if k == 2 and len(set(y.tolist())) == 2:
        result.update(auroc_positive_index_1=float(roc_auc_score(y, p[:, 1])),
            average_precision_positive_index_1=float(average_precision_score(y, p[:, 1])),
            brier_positive=float(np.mean((p[:, 1] - y) ** 2)))
    numeric = values and len(values) == k and all(type(v) in (int, float) for v in values)
    if numeric and (ordered or values == [0, 1]):
        v = np.asarray(values, dtype=float)
        gt, hard, expected = v[y], v[pred], p @ v
        result.update(expected_mae=float(np.mean(np.abs(expected - gt))),
            expected_rmse=float(np.sqrt(np.mean((expected - gt) ** 2))),
            hard_mae=float(np.mean(np.abs(hard - gt))),
            hard_pearson=safe_correlation(hard, gt),
            hard_spearman=safe_correlation(rankdata(hard), rankdata(gt)),
            expected_pearson=safe_correlation(expected, gt),
            expected_spearman=safe_correlation(rankdata(expected), rankdata(gt)))
    if ordered:
        require(numeric and values == sorted(set(values)), 'Ordered values must be explicit ascending numbers')
        cdf = np.cumsum(p, axis=1)[:, :-1]
        truth = (y[:, None] <= np.arange(k - 1)[None, :]).astype(float)
        result['rps_normalized'] = float(np.mean((cdf - truth) ** 2))
    return result


def score(inputs_path, labels_path, prediction_paths):
    inputs, labels = indexed(inputs_path), indexed(labels_path)
    require(set(inputs) == set(labels), 'Input/GT sidecar UIDs differ')
    predictions = {}
    for path in prediction_paths:
        for key, row in indexed(path).items():
            require(key not in predictions, f'Prediction repeated across shards: {key}')
            predictions[key] = row
    require(set(predictions) == set(inputs),
        f'Incomplete or extra inference rows: missing={len(set(inputs)-set(predictions))}, '
        f'extra={len(set(predictions)-set(inputs))}')
    records, groups = [], defaultdict(list)
    for key, inp in inputs.items():
        require(not {'label', 'label_index', 'answer_index', 'gold_rating', 'target_rating'} & set(inp),
                f'Inference input includes heldout label field: {key}')
        gt, prediction = labels[key], predictions[key]
        y = gt.get('label_index', gt.get('answer_index'))
        k = len(inp['options'])
        require(type(y) is int and 0 <= y < k, f'Invalid heldout label: {key}')
        for field in ('domain', 'task', 'options'):
            if field in gt:
                require(gt[field] == inp[field], f'Sidecar task identity differs: {key}/{field}')
            if field in prediction:
                require(prediction[field] == inp[field], f'Prediction task identity differs: {key}/{field}')
        p, pred, lp = validate_probability(prediction, k)
        require(lp is not None or p[y] > 0, 'Zero GT probability requires finite raw log_probabilities for NLL')
        rec = {**inp, 'answer_index': y, 'probabilities': p, 'prediction': pred,
               'nll': -lp[y] if lp is not None else -math.log(p[y])}
        records.append(rec)
        groups[(inp['domain'], inp['task'])].append(rec)
    tasks = {f'{d}__{t}': {'domain': d, 'task': t, **task_metrics(rs)}
             for (d, t), rs in sorted(groups.items())}
    by_domain = defaultdict(list)
    for row in tasks.values():
        by_domain[row['domain']].append(row)
    domains = {d: {'n_questions': sum(t['n_questions'] for t in ts),
        'accuracy': sum(t['accuracy']*t['n_questions'] for t in ts)/sum(t['n_questions'] for t in ts),
        'task_mean_macro_f1': float(np.mean([t['macro_f1'] for t in ts])),
        'nll': sum(t['nll']*t['n_questions'] for t in ts)/sum(t['n_questions'] for t in ts),
        'brier_multiclass_sum': sum(t['brier_multiclass_sum']*t['n_questions'] for t in ts)/sum(t['n_questions'] for t in ts)}
        for d, ts in sorted(by_domain.items())}
    return {'status': 'PASS', 'schema': 'usersim_baseline_metrics_v1',
        'n_questions': len(records), 'tasks': tasks, 'domains': domains,
        'sources_sha256': {'inputs': digest(inputs_path), 'labels': digest(labels_path),
                           'predictions': {str(Path(p).resolve()): digest(p) for p in prediction_paths}},
        'protocol': {'selection': 'fixed before test; no fitting in scorer',
            'coverage': 'all fixed rows, no dropped failures or uniform fallback',
            'f1': 'all declared options; per-domain task-equal Macro-F1',
            'domain_accuracy': 'pooled by question count',
            'correlation': 'within numerical task, expected score sum_k p_k*r_k',
            'calibration': 'measured on supplied sampling distribution; balanced is not natural population'}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs', type=Path, required=True)
    ap.add_argument('--labels', type=Path, required=True)
    ap.add_argument('--predictions', type=Path, nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    result = score(args.inputs, args.labels, args.predictions)
    atomic_json(args.out, result)
    print(json.dumps({'status': result['status'], 'n_questions': result['n_questions'],
                      'domains': result['domains']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
