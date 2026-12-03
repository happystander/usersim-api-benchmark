"""New four-dataset evaluation protocol; existing training sources stay unchanged."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor/decider'))
sys.path.insert(0, str(ROOT / 'src'))
import evaluate_decider_benchmarks as common

PROTOCOL = {
    'name': 'usersim_four_datasets_balanced_long_history_v1',
    'layout': 'native plain state_first; one canonical option-letter slot',
    'temperature': 1.0, 'calibration': 'none',
    'max_length': 10000,
    'packing': 'newest contiguous suffix of complete supplied past-interaction lines; exact native token budget',
    'selection': 'within each task and class: retained history count descending, token count descending, seeded ID hash',
    'sampling': 'without replacement; 2000..5000 questions per dataset; equal GT classes within each task',
    'labels': 'never rendered; no model predictions involved in selection',
    'interpretation': 'balanced long-history cohort, not natural-population probability calibration',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with Path(path).open() as handle:
        for line in handle:
            require(bool(line.strip()), 'Blank JSONL record')
            yield json.loads(line)


def validate_candidate(row):
    for key in ('id', 'domain', 'task', 'context_prefix', 'question'):
        require(isinstance(row.get(key), str) and row[key].strip(), 'Missing text field: ' + key)
    require(isinstance(row.get('user_id'), (int, str)) and not isinstance(row['user_id'], bool), 'Invalid user ID')
    options = row.get('options')
    require(isinstance(options, list) and 2 <= len(options) <= 10
            and all(isinstance(x, str) and x.strip() for x in options)
            and len(set(options)) == len(options), 'Invalid option set')
    require(type(row.get('label')) is int and 0 <= row['label'] < len(options), 'Invalid gold')
    values = row.get('option_values')
    require(isinstance(values, list) and len(values) == len(options)
            and all(type(x) in (int, float) and math.isfinite(x) for x in values)
            and len(set(values)) == len(values), 'Invalid numerical option values')
    require(type(row.get('ordered')) is bool, 'Ordered flag must be explicit')
    if row['ordered']:
        require(values == sorted(values), 'Ordered values must ascend')
    history = row.get('history_lines')
    require(isinstance(history, list) and history
            and all(isinstance(x, str) and x.strip() for x in history), 'Missing complete history lines')
    meta = row.get('metadata')
    require(isinstance(meta, dict) and meta.get('target_source_id') is not None, 'Missing target provenance')
    require(meta.get('history_original_count', len(history)) >= len(history), 'Original history count inconsistent')
    source_ids = meta.get('history_source_ids')
    if source_ids is not None:
        require(isinstance(source_ids, list) and len(source_ids) == len(history), 'History provenance length mismatch')


def pack_candidate(row, tokenizer, max_length=10000):
    """Gold is passed only to native bookkeeping; no partial history rows are kept."""
    from decider.prompt import build, MAX_OPTIONS
    validate_candidate(row)
    lines = row['history_lines']
    prefix = row['context_prefix'] + '\nPrior interactions (oldest to newest):'
    question = SimpleNamespace(text=row['question'], options=row['options'], gold=row['label'])

    def native(start):
        return build(SimpleNamespace(context=prefix + ''.join('\n' + x for x in lines[start:]), qs=[question]),
                     tokenizer, rng=common.CanonicalOptions(), max_options=MAX_OPTIONS,
                     max_ctx_tokens=2**31 - 1, layout='state_first', chat=None)

    empty = native(len(lines))
    require(len(empty['ids']) < max_length, 'Target plus complete question/options exhaust token budget')
    # Encode only the suffix that can plausibly fit, rather than a user's entire lifetime.
    used, start = len(empty['ids']), len(lines)
    while start:
        size = len(tokenizer.encode('\n' + lines[start - 1], add_special_tokens=False))
        if used + size > max_length:
            break
        used += size
        start -= 1
    item = native(start)
    while len(item['ids']) > max_length and start < len(lines):
        start += 1
        item = native(start)
    while start:
        more = native(start - 1)
        if len(more['ids']) > max_length:
            break
        start -= 1
        item = more
    require(start < len(lines), 'Not even one complete historical interaction fits')
    k = len(row['options'])
    require(item['perms'] == [list(range(k))] and item['golds'] == [row['label']]
            and item['nopts'] == [k] and item['slots'] == [len(item['ids']) - 1]
            and len(item['ids']) <= max_length, 'Native canonical prompt contract changed')
    metadata = {
        **row['metadata'], 'history_supplied_count': len(lines),
        'history_kept_count': len(lines) - start, 'history_start_index': start,
        'history_dropped_count': start, 'n_tokens': len(item['ids']),
        'input_ids_sha256': common.json_hash(item['ids']),
        'rendered_context_sha256': hashlib.sha256((prefix + ''.join('\n' + x for x in lines[start:])).encode()).hexdigest(),
    }
    return item, metadata


def selection_key(record, seed=42):
    return (-record['metadata']['history_kept_count'], -record['metadata']['n_tokens'],
            hashlib.sha256(f"{seed}\0{record['id']}".encode()).hexdigest(), record['id'])


class UserSimCache:
    def __init__(self, directory, verify=True):
        self.path = Path(directory).resolve()
        self.manifest = json.loads((self.path / 'manifest.json').read_text())
        marker = json.loads((self.path / 'COMPLETE').read_text())
        self.manifest_sha256 = common.digest(self.path / 'manifest.json')
        require(marker['manifest_sha256'] == self.manifest_sha256, 'Unsealed cache')
        require(self.manifest['protocol'] == PROTOCOL, 'Different usersim protocol')
        if verify:
            for name, info in self.manifest['files'].items():
                path = self.path / name
                require(path.stat().st_size == info['bytes'] and common.digest(path) == info['sha256'],
                        'Changed cache file: ' + name)
        self.tokens = np.memmap(self.path / 'tokens.bin', mode='r', dtype='<u4')
        self.offsets = np.load(self.path / 'token_offsets.npy', mmap_mode='r', allow_pickle=False)
        self.lengths = np.load(self.path / 'lengths.npy', mmap_mode='r', allow_pickle=False)
        self.records = list(rows(self.path / 'records.jsonl'))
        require(len(self.records) == len(self) and len(self.offsets) == len(self) + 1
                and int(self.offsets[-1]) == len(self.tokens)
                and np.array_equal(np.diff(self.offsets), self.lengths)
                and all(0 < n <= self.manifest['max_length'] for n in self.lengths), 'Invalid cache coverage/lengths')
        require([r['index'] for r in self.records] == list(range(len(self)))
                and len({r['id'] for r in self.records}) == len(self), 'Repeated/missing question identities')

    def __len__(self):
        return self.manifest['n_questions']

    def row(self, index):
        return self.records[index]

    def item(self, index):
        row = self.row(index)
        ids = self.tokens[int(self.offsets[index]):int(self.offsets[index + 1])].tolist()
        require(common.json_hash(ids) == row['metadata']['input_ids_sha256'], 'Changed native input')
        return {'ids': ids, 'slots': [len(ids) - 1], 'golds': [row['answer_index']],
                'nopts': [len(row['options'])], 'task': row['task'], 'ex_id': row['id']}


def correlation(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def task_metrics(records):
    from scipy.stats import rankdata
    require(bool(records), 'Empty metric task')
    options, values, ordered = (records[0][key] for key in ('options', 'option_values', 'ordered'))
    require(all((r['options'], r['option_values'], r['ordered']) == (options, values, ordered)
                for r in records), 'Mixed task semantics')
    k, n = len(options), len(records)
    y = np.array([r['answer_index'] for r in records])
    pred = np.array([r['prediction'] for r in records])
    p = np.array([r['probabilities'] for r in records], dtype=float)
    onehot = np.eye(k)[y]
    matrix = np.zeros((k, k), dtype=int)
    np.add.at(matrix, (y, pred), 1)
    classes = []
    for c in range(k):
        support, predicted, tp = int(matrix[c].sum()), int(matrix[:, c].sum()), int(matrix[c, c])
        classes.append({'option': options[c], 'value': values[c], 'support': support,
                        'predicted_count': predicted, 'precision': tp / predicted if predicted else 0.,
                        'recall': tp / support if support else 0.,
                        'f1': 2 * tp / (support + predicted) if support + predicted else 0.})
    reliability = []
    for c in range(k):
        bins = []
        membership = np.minimum((p[:, c] * 10).astype(int), 9)
        for b in range(10):
            mask = membership == b
            if mask.any():
                bins.append({'lo': b / 10, 'hi': (b + 1) / 10, 'n': int(mask.sum()),
                             'mean_probability': float(p[mask, c].mean()),
                             'observed_frequency': float((y[mask] == c).mean())})
        reliability.append({'option': options[c], 'bins': bins,
                            'ece': sum(b['n'] * abs(b['mean_probability'] - b['observed_frequency']) for b in bins) / n})
    result = {'n_questions': n, 'n_users': len({str(r['user_id']) for r in records}),
              'accuracy': float((pred == y).mean()), 'macro_f1': sum(c['f1'] for c in classes) / k,
              'nll': sum(r['nll'] for r in records) / n,
              'brier_multiclass_sum': float(((p - onehot)**2).sum(axis=1).mean()),
              'classwise_ece_10bins': sum(r['ece'] for r in reliability) / k,
              'probability_reliability': reliability, 'per_class': classes, 'confusion_matrix': matrix.tolist(),
              'observed_frequencies': onehot.mean(axis=0).tolist(),
              'mean_predicted_probabilities': p.mean(axis=0).tolist(),
              'balanced_sampling_warning': PROTOCOL['interpretation']}
    # Numeric interpretation is meaningful for ordered tasks and 0/1 binary feedback.
    if ordered or values == [0, 1]:
        v = np.asarray(values, dtype=float)
        gt, hard, expected = v[y], v[pred], p @ v
        result.update(hard_mae=float(np.abs(hard - gt).mean()), expected_mae=float(np.abs(expected - gt).mean()),
                      expected_rmse=float(np.sqrt(((expected - gt)**2).mean())),
                      hard_pearson=correlation(hard, gt), expected_pearson=correlation(expected, gt),
                      hard_spearman=correlation(rankdata(hard), rankdata(gt)),
                      expected_spearman=correlation(rankdata(expected), rankdata(gt)))
    if ordered:
        cumulative = np.cumsum(p, axis=1)[:, :-1]
        observed = (y[:, None] <= np.arange(k - 1)[None, :]).astype(float)
        result['rps_normalized'] = float(((cumulative - observed)**2).mean())
        result['ordinal_metric_scale'] = 'explicit option_values; ordinal bins are not raw continuous outcomes'
    if k == 2:
        result['brier_positive'] = float(((p[:, 1] - y)**2).mean())
    return result


def validate_prediction(record, row):
    common.validate_prediction(record, row)
    for key in ('domain', 'task', 'user_id', 'options', 'option_values', 'ordered'):
        require(record.get(key) == row[key], 'Prediction task identity changed: ' + key)
    require(record['n_tokens'] == row['metadata']['n_tokens']
            and record['input_ids_sha256'] == row['metadata']['input_ids_sha256'], 'Prediction input fingerprint changed')
