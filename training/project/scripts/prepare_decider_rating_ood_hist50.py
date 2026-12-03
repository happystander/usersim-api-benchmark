#!/usr/bin/env python3
"""Re-select balanced last-rating tests from complete >=50-history populations.

All inputs are read-only. This builds raw JSONL, not model token caches.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from prepare_amazon_rating_ood import (content_semantics, extract_review, json_records,
    review_records, safe_attributes, safe_metadata, sha256, summarize_user)
from prepare_google_local_rating_ood import read_objects, safe_place
from rating_ood_common import proportional_quotas, selection_hash, stratum_key

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ('amazon_books', 'amazon_movies', 'google_local_2021_new_york')
OUT = ROOT / 'data/processed/decider_rating_ood_hist50_capped10k_v1'
AMAZON = ROOT / 'data/processed/amazon2023_rating_ood20_v1'
GOOGLE = ROOT / 'data/processed/google_local_2021_new_york_rating_ood_v1'


def require(value, message):
    if not value:
        raise ValueError(message)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True, allow_nan=False)


def write_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def log(event, **values):
    print(encoded({'event': event, 'at': datetime.now(timezone.utc).isoformat(), **values}), flush=True)


def rows(path):
    with path.open() as handle:
        for line in handle:
            yield json.loads(line)


def fingerprint(path):
    path = Path(path).resolve()
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha256(path)}


def immutable_db():
    path = GOOGLE / 'build.sqlite3'
    wal = path.with_name(path.name + '-wal')
    require(not wal.exists() or wal.stat().st_size == 0, 'Google DB has an uncheckpointed WAL')
    # Immutable mode also avoids writes to source -shm or -wal files.
    return sqlite3.connect(f'file:{path}?mode=ro&immutable=1', uri=True)


def populations(domain):
    if domain.startswith('amazon_'):
        audit_path = AMAZON / domain / 'population_audit.json'
        audit = json.loads(audit_path.read_text())
        path = audit_path.parent / audit['eligible_users_file']
        proof = fingerprint(path)
        require(proof['sha256'] == audit['eligible_users_sha256'], 'Amazon population SHA differs')
        require(audit['rating_values'] == [1, 2, 3, 4, 5], 'Unexpected actual source rating support')
        eligible = [r for r in rows(path) if r['history_count'] >= 50]
        return eligible, {'population_file': proof, 'population_audit': fingerprint(audit_path),
                          'all_history_eligible_users': audit['eligible_users'], 'source_audit': audit}
    db = immutable_db()
    config = json.loads((GOOGLE / 'build_config.json').read_text())
    old_manifest = json.loads((GOOGLE / 'manifest.json').read_text())
    require((GOOGLE / 'COMPLETE').read_text().strip() == sha256(GOOGLE / 'manifest.json'), 'Google manifest seal differs')
    query = '''SELECT c.user_id,c.target_row,c.timestamp,c.rating,c.history_count,c.ties,c.stratum,c.sample_hash,r.item_id
               FROM candidates c JOIN reviews r ON r.row_id=c.target_row WHERE c.history_count>=50 ORDER BY c.user_id'''
    eligible = []
    for uid, row, timestamp, rating, count, ties, stratum, hashed, item in db.execute(query):
        eligible.append({'user_id': uid, 'target_source_row': row, 'target_timestamp': timestamp,
                         'target_rating': int(rating), 'history_count': count,
                         'same_timestamp_events_excluded': ties, 'stratum': stratum,
                         'sample_hash': hashed, 'target_item_id': item})
    db.close()
    require(old_manifest['rating_values'] == [1, 2, 3, 4, 5], 'Unexpected actual Google rating support')
    return eligible, {'database': fingerprint(GOOGLE / 'build.sqlite3'), 'read_mode': 'immutable read-only; zero-byte WAL required',
                      'source_manifest': fingerprint(GOOGLE / 'manifest.json'), 'source_config': config,
                      'all_history_eligible_users': old_manifest['candidates']['eligible_users']}


def select_users(eligible, domain, seed=42):
    capacities = Counter({str(r): 0 for r in range(1, 6)})
    strata = defaultdict(list)
    seen = set()
    for row in eligible:
        uid = row['user_id']; rating = row['target_rating']; count = row['history_count']
        require(uid not in seen and count >= 50 and rating in [1, 2, 3, 4, 5], 'Invalid population row')
        seen.add(uid)
        row['stratum'] = stratum_key(rating, count)
        row['sample_hash'] = selection_hash(seed, domain, uid)
        strata[row['stratum']].append(row)
        capacities[str(rating)] += 1
    per_class = min(2000, min(capacities.values()))
    require(per_class > 0, 'No balanced history>=50 subset possible')
    quotas, selected = {}, []
    for rating in range(1, 6):
        counts = {key: len(value) for key, value in strata.items() if key.startswith(str(rating) + '|')}
        quotas.update(proportional_quotas(counts, per_class))
    for key, quota in sorted(quotas.items()):
        selected.extend(sorted(strata[key], key=lambda r: (r['sample_hash'], r['user_id']))[:quota])
    selected.sort(key=lambda r: r['user_id'])
    require(len(selected) == 5 * per_class, 'Selection count differs')
    return selected, {'eligible_users': len(eligible), 'last_rating_capacities': dict(sorted(capacities.items())),
        'population_strata': {k: len(v) for k, v in sorted(strata.items())}, 'selected_strata': quotas,
        'per_rating': per_class, 'selected_users': len(selected), 'cap_per_domain': 10000,
        'limited_by_rating_capacity': per_class < 2000, 'seed': seed,
        'selection': 'All >=50 strict-past eligible users; latest (timestamp,source_row) target; equal rating counts; Hamilton natural 50-99/100+ mix per rating; smallest SHA256(seed NUL domain NUL user_id), then user_id; no replacement or model predictions.'}


def amazon_events(domain, selection):
    category = 'Books' if domain == 'amazon_books' else 'Movies_and_TV'
    raw = ROOT / 'data/raw/Amazon2023_5core'
    path = raw / (category + '.csv.gz'); metadata_path = raw / ('meta_' + category + '.jsonl.gz')
    proofs = []
    for source in (path, metadata_path):
        expected = json.loads(source.with_suffix(source.suffix + '.source.json').read_text())
        proof = fingerprint(source)
        require(proof['sha256'] == expected['sha256'] and proof['bytes'] == expected['bytes'], 'Amazon raw source differs')
        proofs.append({**expected, 'path': str(source)})
    selected = {row['user_id']: row for row in selection}
    sequences = defaultdict(list)
    count = 0
    for index, source_row in enumerate(review_records(path, '2023')):
        count += 1
        uid = source_row.get('user_id')
        if uid in selected:
            uid, item, rating, timestamp = extract_review(source_row, '2023')
            sequences[uid].append((index, uid, item, rating, timestamp))
        if count % 2000000 == 0:
            log('raw_rating_scan', domain=domain, rows=count)
    histories, targets, needed = {}, {}, set()
    for uid, summary in selected.items():
        target, history, ties = summarize_user(sequences[uid])
        require((target[0], target[2], target[3], target[4], len(history), ties) ==
                (summary['target_source_row'], summary['target_item_id'], summary['target_rating'],
                 summary['target_timestamp'], summary['history_count'], summary['same_timestamp_events_excluded']),
                'Full raw Amazon target/history differs from complete population')
        targets[uid] = target
        histories[uid] = sorted(history, key=lambda r: (r[4], r[0]), reverse=True)
        needed.update(row[2] for row in [target, *history])
    del sequences
    log('all_histories_extracted', domain=domain, selected_users=len(targets), needed_items=len(needed),
        history_events=sum(map(len, histories.values())))
    metadata = {}; meta_rows = 0
    for row in json_records(metadata_path):
        meta_rows += 1
        item = row.get('parent_asin')
        if item in needed and item not in metadata:
            item, title, categories = safe_metadata(row, '2023')
            metadata[item] = {'title': title, 'categories': categories, 'attributes': safe_attributes(row)}
        if meta_rows % 500000 == 0:
            log('metadata_full_source_scan', domain=domain, rows=meta_rows, matched=len(metadata))
    return targets, histories, metadata, proofs, {'raw_ratings_scanned': count, 'metadata_rows_scanned': meta_rows,
                                                 'needed_items': len(needed), 'metadata_items_found': len(metadata)}


def google_events(selection):
    config = json.loads((GOOGLE / 'build_config.json').read_text())
    proofs = []
    for value in config['source'].values():
        proof = fingerprint(Path(value['path']))
        require(proof['sha256'] == value['sha256'] and proof['bytes'] == value['bytes'], 'Google raw source differs')
        proofs.append(proof)
    db = immutable_db(); targets, histories, needed = {}, {}, set()
    for summary in selection:
        uid = summary['user_id']
        source = list(db.execute('SELECT row_id,user_id,item_id,rating,timestamp FROM reviews WHERE user_id=? ORDER BY timestamp DESC,row_id DESC', (uid,)))
        target, history, ties = summarize_user(source)
        require((target[0], target[2], target[3], target[4], len(history), ties) ==
                (summary['target_source_row'], summary['target_item_id'], summary['target_rating'],
                 summary['target_timestamp'], summary['history_count'], summary['same_timestamp_events_excluded']),
                'Google full reviews differs from candidate summary')
        targets[uid] = target; histories[uid] = history
        needed.update(row[2] for row in [target, *history])
    db.close()
    metadata = {}; count = 0
    for _, row in read_objects(Path(config['source']['places']['path'])):
        count += 1
        item = safe_place(row, '2021')
        if item and item[0] in needed and item[0] not in metadata:
            metadata[item[0]] = item[1]
    return targets, histories, metadata, proofs, {'full_review_database_selected_users_rechecked': len(targets),
        'metadata_rows_scanned': count, 'needed_items': len(needed), 'metadata_items_found': len(metadata)}


def build_domain(job):
    domain, output, seed = job; out = Path(output) / domain; out.mkdir(parents=True, exist_ok=True)
    marker = out / 'COMPLETE'
    if marker.exists():
        require(json.loads(marker.read_text())['manifest_sha256'] == sha256(out / 'manifest.json'), 'Existing complete manifest differs')
        manifest = json.loads((out / 'manifest.json').read_text())
        require(manifest['seed'] == seed and manifest['minimum_history'] == 50, 'Existing output protocol differs')
        for name, proof in manifest['files'].items():
            require(sha256(out / name) == proof['sha256'], 'Existing completed file differs')
        return manifest
    code = {name: sha256(ROOT / 'scripts' / name) for name in
            ('prepare_decider_rating_ood_hist50.py', 'prepare_amazon_rating_ood.py', 'prepare_google_local_rating_ood.py', 'rating_ood_common.py')}
    config = {'domain': domain, 'seed': seed, 'minimum_history': 50, 'cap': 10000, 'code_sha256': code}
    if (out / 'BUILDING.json').exists():
        require(json.loads((out / 'BUILDING.json').read_text()) == config, 'Partial build code/protocol changed')
    else:
        require(not any(out.iterdir()), 'Refusing an unknown nonempty domain directory')
        write_json(out / 'BUILDING.json', config)
    eligible, population_proof = populations(domain)
    selected, capacity = select_users(eligible, domain, seed)
    write_json(out / 'capacity.json', {**capacity, 'sources': population_proof})
    for name, data in (('eligible_hist50.jsonl', sorted(eligible, key=lambda r: r['user_id'])), ('selection.jsonl', selected)):
        with (out / name).open('w') as handle:
            for row in data:
                handle.write(encoded(row) + '\n')
    log('capacity_and_selection', domain=domain, **capacity)
    del eligible
    if domain.startswith('amazon_'):
        targets, histories, metadata, source_proofs, extraction = amazon_events(domain, selected)
        expected_raw = population_proof['source_audit']['source']['sha256']
        require(source_proofs[0]['sha256'] == expected_raw, 'Population and raw ratings sources differ')
    else:
        targets, histories, metadata, source_proofs, extraction = google_events(selected)
    counts = Counter(); coverage = Counter(); lengths = []; longest = {'title_characters': 0, 'record_characters': 0}
    def event(row):
        _, _, item, rating, timestamp = row
        value = {'item_id': item, 'timestamp': timestamp, 'rating': int(rating),
                 'title': '', 'categories': []}
        value.update(metadata.get(item, {}))
        longest['title_characters'] = max(longest['title_characters'], len(value['title']))
        return value
    path = out / 'records.jsonl'; temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as handle:
        for summary in selected:
            uid = summary['user_id']; target_raw = targets[uid]; history_raw = histories[uid]
            target = event(target_raw); history = [event(row) for row in history_raw]
            require(len(history) >= 50 and len(history) == summary['history_count']
                    and all(h['timestamp'] < target['timestamp'] for h in history), 'Invalid strict-past history')
            row_id = summary['target_source_row']
            identity = f'{domain}:amazon2023:row{row_id}' if domain.startswith('amazon_') else f'{domain}:{uid}:{row_id}'
            record = {'id': identity, 'domain': domain, 'user_id': uid, 'target': target, 'history': history,
                      'metadata': {'target_source_row': row_id, 'history_source_rows': [row[0] for row in history_raw],
                        'history_count': len(history), 'timestamp_unit': 'unix_milliseconds', 'history_order': 'most_recent_first',
                        'same_timestamp_events_excluded': summary['same_timestamp_events_excluded'], 'split': 'test',
                        'source_version': '2023' if domain.startswith('amazon_') else '2021',
                        'source_subset': 'official_5core' if domain.startswith('amazon_') else 'New_York',
                        'selection_stratum': summary['stratum'], 'seed': seed, 'minimum_history': 50}}
            line = encoded(record); handle.write(line + '\n')
            longest['record_characters'] = max(longest['record_characters'], len(line))
            counts[str(target['rating'])] += 1; lengths.append(len(history))
            coverage['target_missing_titles'] += not bool(target['title'])
            coverage['history_missing_titles'] += sum(not h['title'] for h in history)
            coverage['target_identifying_content_available'] += content_semantics(target)
            coverage['history_identifying_content_available'] += sum(content_semantics(h) for h in history)
    temporary.replace(path)
    require(dict(counts) == {str(r): capacity['per_rating'] for r in range(1, 6)}, 'Unbalanced output')
    import numpy as np
    n = len(selected); total_history = sum(lengths)
    coverage.update(target_title_available_fraction=1-coverage['target_missing_titles']/n,
                    history_title_available_fraction=1-coverage['history_missing_titles']/total_history,
                    target_identifying_content_fraction=coverage['target_identifying_content_available']/n,
                    history_identifying_content_fraction=coverage['history_identifying_content_available']/total_history)
    manifest = {**config, 'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
        'rating_values': [1, 2, 3, 4, 5], 'rating_counts': dict(sorted(counts.items())), 'n_records': n, 'selected_users': n,
        'eligible_users': capacity['eligible_users'], 'actual_eligible_user_fraction': n/capacity['eligible_users'],
        'capacity': capacity, 'population_sources': population_proof, 'raw_sources': source_proofs,
        'extraction_audit': extraction, 'static_content_coverage': dict(coverage), 'longest': longest,
        'history': {'minimum': min(lengths), 'median': float(np.median(lengths)), 'p95': float(np.quantile(lengths, .95)),
                    'maximum': max(lengths), 'total': total_history, 'mean': total_history/n, 'all_strictly_before_target': True},
        'protocol': {'sample_unit': 'one complete user sequence', 'target': 'latest (timestamp,source_row); original rating is GT only',
          'selection': capacity['selection'], 'history': 'every strict earlier event in the full declared source; no row/token truncation here',
          'raw_history_minimum': 50, 'visible_history_minimum': 'must be separately enforced after native 8k packing',
          'metadata': 'same old safe title/categories plus Amazon main_category/directors/starring/studio/authors; scanned from full raw metadata',
          'metadata_temporality': 'static crawl snapshot, not point-in-time metadata',
          'forbidden_prompt_fields': ['target rating', 'target review', 'target summary', 'global average rating', 'global rating counts'],
          'previous_30k_subset_used_for_selection': False, 'model_predictions_used_for_selection': False},
        'files': {name: {**{k: v for k, v in fingerprint(out / name).items() if k != 'path'},
                         **({'rows': n} if name == 'records.jsonl' else {})}
                  for name in ('records.jsonl', 'selection.jsonl', 'eligible_hist50.jsonl', 'capacity.json', 'BUILDING.json')}}
    write_json(out / 'manifest.json', manifest)
    write_json(marker, {'manifest_sha256': sha256(out / 'manifest.json'), 'n_records': n})
    log('complete', domain=domain, n_records=n, manifest_sha256=sha256(out / 'manifest.json'), history=manifest['history'])
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, default=3, choices=[1, 2, 3])
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(domain, str(args.out.resolve()), args.seed) for domain in DOMAINS]
    if args.workers == 1:
        manifests = list(map(build_domain, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            manifests = list(pool.map(build_domain, jobs))
    bundle = {'schema_version': 1, 'minimum_raw_history': 50, 'seed': args.seed,
              'n_records': sum(m['n_records'] for m in manifests),
              'domains': {m['domain']: {'n_records': m['n_records'], 'rating_counts': m['rating_counts'],
                  'manifest_sha256': sha256(args.out / m['domain'] / 'manifest.json'),
                  'records_sha256': m['files']['records.jsonl']['sha256']} for m in manifests},
              'visible_history_50_requirement': 'Raw sequences are complete; a separate native cache audit must check >=50 interactions remain visible.'}
    write_json(args.out / 'manifest.json', bundle)
    write_json(args.out / 'COMPLETE', {'manifest_sha256': sha256(args.out / 'manifest.json'), 'n_records': bundle['n_records']})
    lines = ['# 三域 OOD：至少 50 条历史的新均衡数据', '',
        '从完整候选池重新选取；每用户仅最后一次交互为 GT，全部严格更早交互为历史。同时间其他交互排除；无重复采样，未按模型预测选样。', '',
        '| 域 | >=50 候选各档容量（1→5） | 每档入选 | 总数 | 历史中位数 / P95 | 目标有识别内容 |',
        '| --- | --- | --- | --- | --- | --- |']
    for m in manifests:
        c = m['capacity']; h = m['history']
        lines.append(f"| {m['domain']} | {list(c['last_rating_capacities'].values())} | {c['per_rating']} | {m['n_records']} | {h['median']:g} / {h['p95']:g} | {m['static_content_coverage']['target_identifying_content_fraction']:.2%} |")
    lines += ['', f"共 {bundle['n_records']:,} 个用户样本。Books 和 Movies 受少数评分档容量限制，未凑满每域 10,000。",
        '每档内部按完整 >=50 人群的 50–99 / 100+ 比例作 Hamilton 分配，seed=42 后按 SHA256 排序无放回取样。', '',
        'Amazon 历史从完整 2023 官方 5-core 原始评分重扫；Google 从已审计的全量 New York reviews/candidates 数据库只读提取。三个域的安全元数据均重新扫描完整原始元数据文件，未将旧抽样 metadata 库当作全量库。', '',
        '这里保证原始历史 >=50 且保留全部历史；8k token 打包后仍 >=50 的要求须由新 token cache 单独核验，尚不能用 raw COMPLETE 代替该检查。静态元数据为抓取快照，不具备历史版本。', '',
        f'数据目录：`{args.out.resolve()}`。每域均含 records.jsonl、完整 eligible_hist50.jsonl、selection.jsonl、capacity.json、manifest.json、COMPLETE，可按哈希与配额重放选择。', '']
    report = ROOT / 'results/decider_rating_ood_hist50_data_report.md'
    report.write_text('\n'.join(lines))
    log('bundle_complete', n_records=bundle['n_records'], output=str(args.out), report=str(report))


if __name__ == '__main__':
    main()
