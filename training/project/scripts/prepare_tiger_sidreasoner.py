#!/usr/bin/env python3
"""Normalize the authors' existing CSV rows and SID catalog without resplitting."""
from __future__ import annotations
import argparse
import ast
import csv
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from decider_usersim import sidreasoner_tiger as t


def prepare(args):
    author = Path(args.author_root).resolve(); out = Path(args.out).resolve()
    name = args.category + '_5_2016-10-2018-11'
    info = author / 'info' / (name + '.txt')
    paths = {split: author / raw / (name + '.csv') for split, raw in
             (('train', 'train'), ('validation', 'valid'), ('test', 'test'))}
    sources = {str(path): t.digest(path) for path in (info, *paths.values())}
    index = author / 'index' / (args.category + '.index.json')
    if index.exists(): sources[str(index)] = t.digest(index)
    if args.source_seal: sources[str(Path(args.source_seal).resolve())] = t.digest(args.source_seal)
    if (out / 'COMPLETE').exists():
        manifest = t.read(out / 'manifest.json')
        t.require(manifest['source_files_sha256'] == sources and manifest['domain'] == args.domain,
                  'Completed normalized data binds another author input')
        t.load_data(out, set(manifest['files'])); return manifest
    t.require(not out.exists(), 'Do not overwrite an incomplete data preparation'); out.mkdir(parents=True)
    records, by_item = [], {}
    for line in info.read_text().splitlines():
        sid, rest = line.split('\t', 1); title, item = rest.rsplit('\t', 1)
        t.sid_tokens(sid); t.require(item not in by_item, 'Duplicate author item ID')
        record = {'item_id': item, 'title': title, 'sid': sid}; records.append(record); by_item[item] = record
    t.atomic(out / 'catalog.json', records)
    if index.exists():
        mapping = t.read(index)
        t.require(set(mapping) == set(by_item) and all(''.join(value) == by_item[str(item)]['sid'] for item, value in mapping.items()),
                  'Author info and official SID index disagree')
    cat = t.catalog(out / 'catalog.json'); counts = {}; maximum = 0
    for split, path in paths.items():
        with path.open(newline='') as source, (out / (split + '.jsonl')).open('w') as labeled, \
                (out / ('queries_' + split + '.jsonl')).open('w') as blind:
            reader = csv.DictReader(source); count = 0
            t.require(set(reader.fieldnames) == {'user_id', 'history_item_title', 'item_title', 'history_item_id',
                'item_id', 'history_item_sid', 'item_sid'}, 'Unexpected author CSV schema')
            for count, raw in enumerate(reader, 1):
                row = {'sample_id': f'{args.domain}:{split}:{count - 1:08d}', 'domain': args.domain,
                    'user_id': raw['user_id'], 'split': split,
                    'history_item_ids': [str(item) for item in ast.literal_eval(raw['history_item_id'])],
                    'history_item_titles': ast.literal_eval(raw['history_item_title']),
                    'history_sids': ast.literal_eval(raw['history_item_sid']),
                    'target_item_id': raw['item_id'], 'target_sid': raw['item_sid'], 'target_title': raw['item_title']}
                t.validate_row(row, cat, labeled=True); maximum = max(maximum, len(row['history_sids']))
                labeled.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                query = {key: value for key, value in row.items() if not key.startswith('target_')}
                t.validate_row(query, cat, labeled=False)
                blind.write(json.dumps(query, ensure_ascii=False, allow_nan=False) + '\n')
            counts[split] = count
    files = {path.name: {'sha256': t.digest(path), 'bytes': path.stat().st_size} for path in out.iterdir() if path.is_file()}
    manifest = {'schema': 'sidreasoner_tiger_data_v1', 'status': 'PASS', 'domain': args.domain, 'category': args.category,
        'max_history': 10, 'observed_max_history': maximum, 'counts': counts,
        'author_sids_unchanged': True, 'split_rows_unchanged': True, 'gt_injection': False,
        'collision_policy': 'Keep original author SID classes; all physical item aliases retained, no extra ordinal',
        'n_items': cat['n_items'], 'n_sids': cat['n_sids'], 'collision_items': cat['collision_items'],
        'source_files_sha256': sources, 'source_sha256': {name: t.digest(ROOT / name) for name in
            ('scripts/prepare_tiger_sidreasoner.py', 'src/decider_usersim/sidreasoner_tiger.py')},
        'smoke': args.smoke, 'files': files}
    t.atomic(out / 'manifest.json', manifest)
    t.atomic(out / 'COMPLETE', {'status': 'PASS', 'manifest_sha256': t.digest(out / 'manifest.json'),
                              'files_sha256': {name: spec['sha256'] for name, spec in files.items()}})
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('author-root', 'category', 'domain', 'out'): parser.add_argument('--' + name, required=True)
    parser.add_argument('--source-seal'); parser.add_argument('--smoke', action='store_true')
    result = prepare(parser.parse_args())
    print(json.dumps({'status': 'PASS', 'counts': result['counts'], 'n_items': result['n_items'], 'n_sids': result['n_sids']}))
