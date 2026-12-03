#!/usr/bin/env python3
"""Stream a sealed full-test cohort into paired natural Top-10 reports.

Only compact metric labels, ranking rows and GT-free native/prediction rows are
read. SQLite provides bounded-memory joins and resumable file transactions.
This command neither selects/fits weights nor launches inference or appends MD.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
from decider_usersim.amazon_natural_rerank import (canonical, digest, require,
                                                  require_gt_free, validate_prediction)

RETRIEVERS = ('sasrec', 'tiger')
POLICIES = ('sft4375', 'rl2084')
METHODS = ('sasrec_original', 'tiger_original', 'tiger_sft4375', 'tiger_rl2084')
METRICS = ('recall_at_1', 'recall_at_5', 'recall_at_10', 'ndcg_at_5', 'ndcg_at_10',
           'mrr_at_10', 'pool_recall')
PREDICTION_FIELDS = frozenset(('logits', 'probabilities', 'reranked_item_ids', 'candidate_rankings'))
SCHEMA = 'amazon_full_test_report_v1'


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_bytes(canonical(value) + b'\n'); tmp.replace(path)


def files(values):
    """A plain path or {path, sha256} is accepted for each immutable shard."""
    require(isinstance(values, list) and bool(values), 'Missing immutable input shards')
    result = [Path(value['path'] if isinstance(value, dict) else value).resolve() for value in values]
    require(len(result) == len(set(result)), 'Duplicate immutable input shard path')
    return result


def metric_vector(rank, pool_size):
    require(type(rank) is int and 0 <= rank <= pool_size <= 10, 'Invalid Top-10 GT rank')
    hit = rank > 0
    return np.array((int(hit and rank <= 1), int(hit and rank <= 5), int(hit),
                     1 / math.log2(rank + 1) if hit and rank <= 5 else 0.,
                     1 / math.log2(rank + 1) if hit else 0., 1 / rank if hit else 0., int(hit)), dtype='<f8')


def candidate_pool(row):
    require_gt_free(row)
    ids, scores = row['candidate_item_ids'], row['candidate_scores']
    require(isinstance(ids, list) and len(ids) <= 10 and len(ids) == len(set(ids))
            and all(isinstance(item, str) and item for item in ids), 'Invalid distinct natural candidate IDs')
    require(isinstance(scores, list) and len(scores) == len(ids)
            and all(type(x) in (int, float) and math.isfinite(x) for x in scores)
            and all(a >= b for a, b in zip(scores, scores[1:])), 'Invalid original ranked scores')
    return ids, scores


class Aggregator:
    def __init__(self, spec_path, out):
        self.spec_path, self.out = Path(spec_path).resolve(), Path(out).resolve()
        self.spec = read(self.spec_path); self.evidence = {}
        require(self.spec.get('schema') == 'amazon_full_test_report_spec_v1'
                and self.spec.get('status') == 'PASS'
                and self.spec.get('gt_injection') is False
                and self.spec.get('training_unchanged') is True
                and set(self.spec.get('retrievers', {})) == set(RETRIEVERS),
                'Full-test spec must preserve both fitted retrievers and prohibit GT injection')
        require(bool(self.spec.get('evidence_sha256')), 'Spec requires immutable experiment evidence')
        self.out.mkdir(parents=True, exist_ok=True)
        for path, sha in self.spec['evidence_sha256'].items(): self.bind(path, sha)
        self.bind(self.spec_path)
        self.bind(self.spec['cohort_manifest'])
        self.cohort = read(self.spec['cohort_manifest'])
        require(self.cohort.get('status') == 'PASS', 'Full test cohort is not sealed/audited')
        # Controller supplies compact labels; raw histories must never be read here.
        self.labels = files(self.spec['labels'])
        for path in self.labels: self.require_bound(path)
        for retriever, group in self.spec['retrievers'].items():
            require((retriever == 'sasrec' and not group.get('predictions'))
                    or (retriever == 'tiger' and set(group['predictions']) == set(POLICIES)),
                    'Four strategies require original SASRec/TIGER and both fixed TIGER Decider policies')
            for key in (('rankings', 'native_records') if retriever == 'tiger' else ('rankings',)):
                for path in files(group[key]): self.require_bound(path)
            for values in group.get('predictions', {}).values():
                for path in files(values): self.require_bound(path)
        self.bind(Path(__file__))
        self.db = sqlite3.connect(self.out / 'aggregation.sqlite3')
        self.db.execute('PRAGMA journal_mode=WAL'); self.db.execute('PRAGMA synchronous=NORMAL')
        self.db.execute('PRAGMA cache_size=-32768'); self.db.execute('PRAGMA temp_store=FILE')
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS progress(stage TEXT PRIMARY KEY,line INTEGER NOT NULL,finished INTEGER NOT NULL);
          CREATE TABLE IF NOT EXISTS truth(sample TEXT PRIMARY KEY,domain TEXT NOT NULL,user TEXT NOT NULL,
            target TEXT NOT NULL,source TEXT,timestamp INTEGER,cold INTEGER,repeat_target INTEGER,
            old_cohort INTEGER NOT NULL DEFAULT 0);
          CREATE TABLE IF NOT EXISTS pool(retriever TEXT NOT NULL,sample TEXT NOT NULL,items TEXT NOT NULL,
            scores TEXT NOT NULL,n INTEGER NOT NULL,original_rank INTEGER NOT NULL,native_sha TEXT,
            PRIMARY KEY(retriever,sample));
          CREATE TABLE IF NOT EXISTS prediction(method TEXT NOT NULL,sample TEXT NOT NULL,
            rank INTEGER NOT NULL,PRIMARY KEY(method,sample));
        ''')
        identity = digest(self.spec_path)
        old = self.db.execute("SELECT value FROM meta WHERE key='spec_sha256'").fetchone()
        source = self.evidence[str(Path(__file__).resolve())]
        previous_source = self.db.execute("SELECT value FROM meta WHERE key='report_source_sha256'").fetchone()
        if old is not None and (old[0] != identity or previous_source is None or previous_source[0] != source):
            self.db.close(); raise ValueError('Resume spec changed or report source changed; use a new report directory')
        self.db.execute("INSERT OR IGNORE INTO meta VALUES ('spec_sha256',?)", (identity,))
        self.db.execute("INSERT OR IGNORE INTO meta VALUES ('report_source_sha256',?)", (source,)); self.db.commit()

    def bind(self, path, expected=None):
        path = Path(path).resolve(); sha = digest(path)
        require(expected is None or expected == sha, 'Report evidence changed: ' + str(path))
        require(str(path) not in self.evidence or self.evidence[str(path)] == sha, 'Conflicting report SHA')
        self.evidence[str(path)] = sha
        return sha

    def require_bound(self, path):
        path = Path(path).resolve()
        require(str(path) in self.evidence, 'Input shard missing frozen SHA evidence: ' + str(path))
        # Already hashed once by the top-level evidence verification.
        return path

    def stream(self, stage, paths, consume):
        for path in paths:
            key = stage + '\0' + str(path)
            old = self.db.execute('SELECT line,finished FROM progress WHERE stage=?', (key,)).fetchone()
            if old and old[1]: continue
            cursor = old[0] if old else 0
            total = 0
            try:
                with path.open() as handle:
                    for line_no, line in enumerate(handle, 1):
                        total = line_no
                        if line_no <= cursor: continue
                        require(bool(line.strip()), 'Blank report input record')
                        consume(json.loads(line))
                        if line_no % 1000 == 0:
                            self.db.execute('INSERT OR REPLACE INTO progress VALUES (?,?,0)', (key, line_no))
                            self.db.commit()
                            atomic(self.out / 'progress.json', {'stage': stage, 'path': str(path), 'line': line_no})
                self.db.execute('INSERT OR REPLACE INTO progress VALUES (?,?,1)', (key, total)); self.db.commit()
            except Exception:
                self.db.rollback(); raise

    def truth_for(self, row):
        truth = self.db.execute('SELECT domain,user,target FROM truth WHERE sample=?', (row['sample_id'],)).fetchone()
        require(truth is not None and (row['domain'], row['user_id']) == tuple(truth[:2]),
                'Unknown query or changed domain/user identity')
        return truth

    def load(self):
        def label(row):
            require(row.get('split', 'test') in ('test', 'fulltest'), 'Full evaluation label is not test')
            require(all(isinstance(row.get(key), str) and row[key]
                        for key in ('sample_id', 'domain', 'user_id', 'target_item_id')), 'Invalid compact label identity')
            cold = row.get('cold_target', row.get('target_is_cold'))
            if cold is None and 'target_known' in row:
                require(type(row['target_known']) is bool, 'Invalid target-known flag')
                cold = not row['target_known']
            repeat = row.get('repeat_target', row.get('is_repeat_target', row.get('target_in_history')))
            require(cold is None or type(cold) is bool, 'Invalid cold-target flag')
            require(repeat is None or type(repeat) is bool, 'Invalid repeat-target flag')
            try:
                self.db.execute('INSERT INTO truth(sample,domain,user,target,source,timestamp,cold,repeat_target) VALUES (?,?,?,?,?,?,?,?)',
                                (row['sample_id'], row['domain'], row['user_id'], row['target_item_id'],
                                 row.get('target_source_id'), row.get('target_timestamp'), cold, repeat))
            except sqlite3.IntegrityError as error: raise ValueError('Duplicate full-test query ID') from error
        self.stream('labels', self.labels, label)
        actual = dict(self.db.execute('SELECT domain,count(*) FROM truth GROUP BY domain'))
        expected = self.spec.get('expected_counts', self.cohort.get('counts_by_domain'))
        require(isinstance(expected, dict) and actual == expected and bool(actual),
                'Full-test query count differs from frozen cohort')
        self.domains = tuple(sorted(actual))
        if self.spec.get('old_cohort_labels'):
            for path in files(self.spec['old_cohort_labels']): self.require_bound(path)
            def old_label(row):
                truth = self.truth_for(row)
                require(truth[2] == row['target_item_id'], 'Old 5k physical target differs from full-test label')
                physical = self.db.execute('SELECT source,timestamp FROM truth WHERE sample=?', (row['sample_id'],)).fetchone()
                for index, name in enumerate(('target_source_id', 'target_timestamp')):
                    require(name not in row or physical[index] == row[name], 'Old 5k physical source/time differs')
                require(self.db.execute('UPDATE truth SET old_cohort=1 WHERE sample=? AND old_cohort=0',
                                        (row['sample_id'],)).rowcount == 1, 'Duplicate old-cohort target')
            self.stream('old_cohort', files(self.spec['old_cohort_labels']), old_label)
        for retriever in RETRIEVERS:
            group = self.spec['retrievers'][retriever]
            def rank(row):
                truth = self.truth_for(row); ids, scores = candidate_pool(row)
                value = ids.index(truth[2]) + 1 if truth[2] in ids else 0
                try:
                    self.db.execute('INSERT INTO pool VALUES (?,?,?,?,?,?,NULL)',
                                    (retriever, row['sample_id'], json.dumps(ids), json.dumps(scores), len(ids), value))
                except sqlite3.IntegrityError as error: raise ValueError('Duplicate natural ranked query') from error
            self.stream('rank:' + retriever, files(group['rankings']), rank)
            n = self.db.execute('SELECT count(*) FROM pool WHERE retriever=?', (retriever,)).fetchone()[0]
            require(n == sum(actual.values()), 'Natural rankings omitted full-test queries')
            if retriever == 'sasrec': continue
            def native(row):
                self.truth_for(row); ids, scores = candidate_pool(row)
                found = self.db.execute('SELECT items,scores,n,native_sha FROM pool WHERE retriever=? AND sample=?',
                                        (retriever, row['sample_id'])).fetchone()
                require(found is not None and found[3] is None and json.loads(found[0]) == ids
                        and json.loads(found[1]) == scores and found[2] == row['n_options'],
                        'Native query duplicated or changed the original natural pool')
                require(sorted(row['prompt_candidate_item_ids']) == sorted(ids)
                        and row['requested_k'] == 10 and row['sequence_length'] <= 10000,
                        'Native pool permutation or token budget changed')
                self.db.execute('UPDATE pool SET native_sha=? WHERE retriever=? AND sample=?',
                                (hashlib.sha256(canonical(row)).hexdigest(), retriever, row['sample_id']))
            self.stream('native:' + retriever, files(group['native_records']), native)
            require(self.db.execute('SELECT count(*) FROM pool WHERE retriever=? AND native_sha IS NULL',
                                    (retriever,)).fetchone()[0] == 0, 'Native records omitted full-test queries')
            for policy in POLICIES:
                method = f'{retriever}_{policy}'
                def prediction(row):
                    truth = self.truth_for(row)
                    native_row = {key: value for key, value in row.items() if key not in PREDICTION_FIELDS}
                    # Recompute probability -> item mapping, stable ties, and T=1 softmax.
                    validate_prediction(row, native_row)
                    found = self.db.execute('SELECT items,n,native_sha FROM pool WHERE retriever=? AND sample=?',
                                            (retriever, row['sample_id'])).fetchone()
                    require(found is not None and found[2] == hashlib.sha256(canonical(native_row)).hexdigest(),
                            'SFT/RL prediction changed frozen native inputs or candidate pool')
                    ids = row['reranked_item_ids']; value = ids.index(truth[2]) + 1 if truth[2] in ids else 0
                    try: self.db.execute('INSERT INTO prediction VALUES (?,?,?)', (method, row['sample_id'], value))
                    except sqlite3.IntegrityError as error: raise ValueError('Duplicate policy prediction') from error
                self.stream('prediction:' + method, files(group['predictions'][policy]), prediction)
                require(self.db.execute('SELECT count(*) FROM prediction WHERE method=?', (method,)).fetchone()[0]
                        == sum(actual.values()), 'Policy predictions omitted full-test queries')
        self.db.execute('CREATE INDEX IF NOT EXISTS truth_user ON truth(user,domain,sample)'); self.db.commit()

    def joined(self):
        query = '''SELECT t.sample,t.domain,t.user,t.target,t.source,t.timestamp,t.cold,t.repeat_target,t.old_cohort,
                   s.n,s.original_rank,tg.n,tg.original_rank,p2.rank,p3.rank
                   FROM truth t JOIN pool s ON s.sample=t.sample AND s.retriever='sasrec'
                   JOIN pool tg ON tg.sample=t.sample AND tg.retriever='tiger'
                   JOIN prediction p2 ON p2.sample=t.sample AND p2.method='tiger_sft4375'
                   JOIN prediction p3 ON p3.sample=t.sample AND p3.method='tiger_rl2084'
                   ORDER BY t.user,t.domain,t.sample'''
        yield from self.db.execute(query)

    def summarize(self):
        width = 1 + len(METHODS) * len(METRICS)
        total = np.zeros((len(self.domains), width), dtype='<f8')
        old_total = total.copy(); groups = Counter(); current = None; user = total.copy()
        special = {d: Counter() for d in self.domains}; n = 0
        path = self.out / 'per_query.jsonl'; temporary = path.with_name(path.name + '.tmp')
        with temporary.open('wb') as handle:
            for row in self.joined():
                (sample, domain, uid, target, source, timestamp, cold, repeat, old,
                 sn, sr, tn, tr, ts, tl) = row
                if current is not None and current != uid:
                    groups[user.tobytes()] += 1; user.fill(0)
                current = uid; index = self.domains.index(domain)
                ranks = (sr, tr, ts, tl); sizes = (sn, tn, tn, tn)
                require(not cold or not any(ranks), 'Cold target was unexpectedly retrieved from the original fitted catalog')
                values = np.concatenate(([1.], *(metric_vector(rank, size) for rank, size in zip(ranks, sizes))))
                require(bool(tr) == bool(ts) == bool(tl),
                        'Fixed candidate-pool Recall@10 invariant failed')
                total[index] += values; user[index] += values
                if old: old_total[index] += values
                stats = special[domain]
                stats['n_questions'] += 1
                stats['cold_flag_known'] += int(cold is not None); stats['cold_target_count'] += int(bool(cold))
                stats['repeat_flag_known'] += int(repeat is not None); stats['repeat_target_count'] += int(bool(repeat))
                for retriever, size in (('sasrec', sn), ('tiger', tn)):
                    stats[retriever + '_empty_pool_count'] += int(size == 0)
                    stats[retriever + '_short_pool_count'] += int(size < 10)
                handle.write(canonical({'sample_id': sample, 'domain': domain, 'user_id': uid,
                     'target_item_id': target, 'target_source_id': source, 'target_timestamp': timestamp,
                     'cold_target': None if cold is None else bool(cold),
                     'repeat_target': None if repeat is None else bool(repeat), 'in_old_5k': bool(old),
                     'pool_sizes': {'sasrec': sn, 'tiger': tn},
                     'ranks': dict(zip(METHODS, [rank or None for rank in ranks]))}) + b'\n')
                n += 1
        if current is not None: groups[user.tobytes()] += 1
        require(n == sum(self.spec.get('expected_counts', self.cohort.get('counts_by_domain')).values()),
                'Joined full-test denominator changed')
        temporary.replace(path)
        return total, old_total, special, groups


def means(vectors, domains):
    result = {}
    for scope, value in [('overall', vectors.sum(axis=0)), *zip(domains, vectors)]:
        n = int(value[0]); methods = {}
        for index, method in enumerate(METHODS):
            x = value[1 + index * len(METRICS):1 + (index + 1) * len(METRICS)]
            methods[method] = {'n_questions': n, 'gt_absent_count': n - int(round(x[-1])),
                               **{metric: float(number / n) if n else None for metric, number in zip(METRICS, x)}}
        result[scope] = methods
    return result


def comparison_pairs():
    return [('tiger_original', 'tiger_sft4375', True),
            ('tiger_original', 'tiger_rl2084', True),
            ('tiger_sft4375', 'tiger_rl2084', True),
            ('sasrec_original', 'tiger_original', False)]


def bootstrap(groups, domains, total, *, resamples=2000, seed=42, batch_size=16):
    """Exact global-user cluster bootstrap on losslessly grouped user vectors.

    Users with identical per-domain query counts AND metric sums have identical
    contributions. Their multiplicities can be sampled as one multinomial bin;
    this preserves the distribution of sampling all individual users. It avoids
    retaining full histories, predictions or a resamples x users matrix.
    """
    require(type(resamples) is int and resamples >= 20, 'Need at least 20 bootstrap resamples')
    require(bool(groups), 'Cannot bootstrap an empty cohort')
    width = total.shape[1]
    values = np.stack([np.frombuffer(key, dtype='<f8') for key in groups])
    counts = np.asarray(list(groups.values()), dtype=np.int64); users = int(counts.sum())
    probabilities = counts / users; rng = np.random.default_rng(seed)
    pairs = comparison_pairs(); samples = np.empty((resamples, 1 + len(domains), len(pairs), len(METRICS)))
    for start in range(0, resamples, batch_size):
        end = min(start + batch_size, resamples)
        weights = rng.multinomial(users, probabilities, size=end - start)
        draw = (weights @ values).reshape(end - start, len(domains), width)
        scopes = np.concatenate((draw.sum(axis=1, keepdims=True), draw), axis=1)
        for i, (left, right, _) in enumerate(pairs):
            a, b = METHODS.index(left), METHODS.index(right)
            numerator = (scopes[:, :, 1+b*len(METRICS):1+(b+1)*len(METRICS)]
                         - scopes[:, :, 1+a*len(METRICS):1+(a+1)*len(METRICS)])
            np.divide(numerator, scopes[:, :, :1], out=samples[start:end, :, i],
                      where=scopes[:, :, :1] != 0)
            samples[start:end, :, i][np.broadcast_to(scopes[:, :, :1] == 0, numerator.shape)] = np.nan
    metric_means = means(total, domains); result = {}
    for i, (left, right, same_pool) in enumerate(pairs):
        scopes = {}
        for scope_index, scope in enumerate(('overall', *domains)):
            intervals = {}; differences = {}
            for j, metric in enumerate(METRICS):
                valid = samples[:, scope_index, i, j]; valid = valid[np.isfinite(valid)]
                require(len(valid) > 0, 'No bootstrap replicate contained a report domain')
                low, high = np.quantile(valid, [.025, .975])
                intervals[metric] = {'low': float(low), 'high': float(high)}
                differences[metric] = metric_means[scope][right][metric] - metric_means[scope][left][metric]
            scopes[scope] = {'delta_right_minus_left': differences, 'paired_ci95': intervals,
                             'same_candidate_pool': same_pool,
                             'n_questions': metric_means[scope][left]['n_questions']}
        result[right + '_minus_' + left] = scopes
    return result, {'resamples': resamples, 'seed': seed, 'n_users': users,
                    'n_distinct_user_contribution_vectors': len(groups),
                    'unit': 'global user_id clustered paired query-weighted bootstrap',
                    'algorithm': 'exact multinomial resampling of losslessly grouped identical user contribution vectors',
                    'domain_intervals': 'same global-user resample; each domain retains its resampled query denominator'}


def markdown(payload):
    lines = ['# Amazon 全量测试：自然召回与 Decider 重排', '',
        f"全量口径：{payload['cohort_scope']}。共 {payload['n_questions']:,} 个固定测试目标。",
        'SASRec/TIGER、SFT4375/RL2084 均使用原已完成、仅由原验证集选择的权重；没有重新训练或改变验证集。',
        '自然 Top-10，不插入 GT，不按命中筛样本。冷目标、重复目标及未召回 GT 保留在全部分母中。',
        '每个检索器内部两种 Decider 共用相同原始候选池、随机顺序及冻结上下文，T=1 joint softmax 重排。', '',
        '| 范围 | 方法 | N | R@1 | R@5 | R@10 | NDCG@5 | NDCG@10 | MRR@10 | 池召回 | GT缺失 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for scope, methods in payload['metrics'].items():
        for method, values in methods.items():
            vals = ' | '.join(f"{values[key]:.6f}" for key in METRICS)
            lines.append(f"| {scope} | {method} | {values['n_questions']} | {vals} | {values['gt_absent_count']} |")
    lines += ['', '## 冷目标、重复目标及候选池覆盖', '',
              '| 范围 | 冷目标/已标记 | 重复目标/已标记 | SASRec空池 | TIGER空池 |',
              '|---|---:|---:|---:|---:|']
    for scope, row in payload['cohort_diagnostics'].items():
        lines.append(f"| {scope} | {row['cold_target_count']}/{row['cold_flag_known']} | "
                     f"{row['repeat_target_count']}/{row['repeat_flag_known']} | "
                     f"{row['sasrec_empty_pool_count']} | {row['tiger_empty_pool_count']} |")
    lines += ['', '## 配对变化及95%区间', '',
              '| 比较（右减左） | 范围 | 指标 | Δ | 95%区间 |', '|---|---|---|---:|---|']
    for pair, scopes in payload['comparisons'].items():
        for scope, row in scopes.items():
            for metric in METRICS:
                ci = row['paired_ci95'][metric]
                lines.append(f"| {pair} | {scope} | {metric} | {row['delta_right_minus_left'][metric]:.6f} | "
                             f"[{ci['low']:.6f}, {ci['high']:.6f}] |")
    lines += ['', '固定 Top-10 内重排不能改变池召回与 Recall@10；跨 SASRec/TIGER 的比较包含召回差异。',
              f"区间按全局 user_id 成组抽样 {payload['confidence_intervals']['resamples']} 次；跨域同一用户保留在同一抽样组。", '',
              '## 与旧5,000条结果的可比范围', '', payload['old_5k_comparability'], '',
              '候选位置是名义类别，不计算位置编号的 Pearson/Spearman。', '']
    if payload['old_cohort_metrics']:
        lines += ['全量中的旧测试交集另外列在 comparison.json 的 old_cohort_metrics；不将全量均值直接当作旧5,000条的增减。', '']
    return '\n'.join(lines)


def build_report(spec, out, *, resamples=2000, seed=42):
    out = Path(out).resolve()
    if (out / 'COMPLETE').exists():
        marker = read(out / 'COMPLETE')
        require(marker.get('status') == 'PASS' and marker.get('spec_sha256') == digest(spec), 'Completed report spec changed')
        require(marker.get('report_options') == {'resamples': resamples, 'seed': seed},
                'Completed report bootstrap options changed; use a new report directory')
        for path, sha in marker['files_sha256'].items(): require(digest(out / path) == sha, 'Completed report file changed')
        for path, sha in marker['evidence_sha256'].items(): require(digest(path) == sha, 'Completed report evidence changed')
        return read(out / 'comparison.json')
    aggregator = Aggregator(spec, out)
    try:
        aggregator.load(); total, old_total, diagnostics, groups = aggregator.summarize()
        comparisons, confidence = bootstrap(groups, aggregator.domains, total, resamples=resamples, seed=seed)
        combined = Counter()
        for values in diagnostics.values(): combined.update(values)
        payload = {'schema': SCHEMA, 'status': 'PASS', 'n_questions': int(total[:, 0].sum()),
                   'cohort_scope': aggregator.spec.get('cohort_scope', aggregator.cohort.get('scope', 'frozen full eligible test cohort')),
                   'metrics': means(total, aggregator.domains), 'comparisons': comparisons,
                   'confidence_intervals': confidence, 'cohort_diagnostics': {'overall': dict(combined),
                                                                            **{d: dict(v) for d, v in diagnostics.items()}},
                   'gt_injection': False, 'cold_and_absent_gt_in_denominator': True,
                   'fixed_pool_recall_at_10_invariant': True, 'training_unchanged': True,
                   'old_cohort_metrics': means(old_total, aggregator.domains) if old_total[:, 0].sum() else None,
                   'old_5k_comparability': '旧报告只覆盖已冻结的5,000条抽样测试；本报告覆盖当前全量口径，分母不同。'
                       '仅显式核验 sample_id、user、domain、GT 相同的交集可逐条比较；不声称新均值变化来自模型变化。',
                   'spec': str(aggregator.spec_path), 'evidence_sha256': aggregator.evidence}
        atomic(out / 'comparison.json', payload)
        tmp = out / 'report.md.tmp'; tmp.write_text(markdown(payload)); tmp.replace(out / 'report.md')
        atomic(out / 'COMPLETE', {'schema': SCHEMA, 'status': 'PASS', 'spec_sha256': digest(spec),
                'report_options': {'resamples': resamples, 'seed': seed},
                'files_sha256': {name: digest(out / name) for name in ('comparison.json', 'report.md', 'per_query.jsonl')},
                'evidence_sha256': aggregator.evidence})
        atomic(out / 'progress.json', {'stage': 'complete', 'n_questions': payload['n_questions']})
        return payload
    finally: aggregator.db.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True); parser.add_argument('--out', required=True)
    parser.add_argument('--resamples', type=int, default=2000); parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    result = build_report(args.spec, args.out, resamples=args.resamples, seed=args.seed)
    print(json.dumps({'status': result['status'], 'n_questions': result['n_questions'],
                      'report': str(Path(args.out).resolve() / 'report.md')}))


if __name__ == '__main__': main()
