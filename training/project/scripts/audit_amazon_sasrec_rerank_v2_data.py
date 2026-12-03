#!/usr/bin/env python3
"""Read-only complete v2 data-byte, chronology, vocabulary and split audit."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_amazon_sasrec_rerank_v2_data as b


def audit(directory, out):
    directory, out = Path(directory).resolve(), Path(out).resolve()
    b.require(not out.exists() and not b.inside(out, directory), 'Audit receipt must be new and separate from sealed data')
    collection = b.read(directory / 'manifest.json'); complete = b.read(directory / 'COMPLETE')
    b.require(collection.get('status') == complete.get('status') == 'PASS'
              and complete['manifest_sha256'] == b.digest(directory / 'manifest.json'), 'Collection completion changed')
    b.require(set(collection['domains']) == set(b.DOMAINS), 'Incomplete v2 domains')
    old_prepared = None
    for domain in b.DOMAINS:
        manifest = b.read(directory / domain / 'manifest.json')
        candidate = Path(manifest['original_target_identity']['prepared'])
        b.require(old_prepared is None or old_prepared == candidate, 'Domains refer to different old selected targets')
        old_prepared = candidate
    selected = {row['sample_id']: row for row in b.rows(old_prepared / 'targets.jsonl') if row['split'] in ('validation', 'test')}
    b.require(len(selected) == 10000 and Counter(row['split'] for row in selected.values()) == {'validation': 5000, 'test': 5000},
              'Original held-out target set is not fixed 5000+5000')
    physical_targets = {b.physical(row) for row in selected.values()}
    b.require(len(physical_targets) == len(selected), 'Physical GT repeated across old held-out splits/domains')
    excluded_path = old_prepared / b.read(old_prepared / 'selection_manifest.json')['fixed_ood_gt_exclusion']['file']
    excluded = {b.physical(row) for row in b.rows(excluded_path)}
    all_seen = set(); totals = Counter(); domains = {}; evidence = {}
    def bind(path, expected=None):
        path = Path(path); actual = b.digest(path)
        b.require(expected is None or actual == expected, 'Audit evidence SHA changed: ' + str(path))
        evidence[str(path.resolve())] = actual
    bind(directory / 'manifest.json'); bind(directory / 'COMPLETE')
    for domain in b.DOMAINS:
        data = directory / domain; manifest = b.read(data / 'manifest.json'); seal = b.read(data / 'COMPLETE')
        expected = collection['domains'][domain]['manifest_sha256']
        b.require(manifest.get('status') == seal.get('status') == 'PASS' and manifest['domain'] == domain
                  and manifest['schema'] == b.SCHEMA and manifest['cutoff'] == collection['cutoff']
                  and seal['manifest_sha256'] == expected, 'Domain completion/configuration changed')
        bind(data / 'manifest.json', expected); bind(data / 'COMPLETE', collection['domains'][domain]['complete_sha256'])
        identity = manifest['original_target_identity']
        for path, sha in manifest['source_builder_sha256'].items():
            bind(path, sha)
        bind(Path(identity['prepared']) / 'selection_manifest.json', identity['selection_manifest_sha256'])
        bind(Path(identity['prepared']) / 'targets.jsonl', identity['targets_sha256'])
        bind(Path(identity['native']) / 'manifest.json', identity['native_manifest_sha256'])
        bind(Path(identity['native']) / 'COMPLETE', identity['native_complete_sha256'])
        b.require(seal['files_sha256'] == {name: info['sha256'] for name, info in manifest['files'].items()},
                  'Domain file seals differ')
        for name, info in manifest['files'].items():
            path = data / name
            b.require(path.resolve().parent == data and info['file'] == name and path.stat().st_size == info['bytes'],
                      'Domain file escaped or changed size')
            bind(path, info['sha256'])
        vocab = b.read(data / 'vocab.json'); items = vocab['items']; mapping = vocab['item_to_index']
        b.require(items[0] is None and len(set(items[1:])) == len(items) - 1 == manifest['item_count']
                  and mapping == {item: index for index, item in enumerate(items) if index}, 'Invalid v2 vocabulary')
        b.require(manifest['train_item_ids'] == list(range(1, len(items))), 'Fit catalog not exactly the fitted vocabulary')
        frequency = [0] * len(items); users = events = pairs = ties = 0; last_user = None; max_timestamp = 0
        for row in b.rows(data / 'train_sequences.jsonl'):
            user, ids, times, sources = str(row['user_id']), row['items'], row['timestamps'], row['source_ids']
            b.require(last_user is None or user > last_user, 'Duplicate/unordered training user')
            last_user = user
            b.require(len(ids) == len(times) == len(sources) >= manifest['audit']['user_training_min_interactions']
                      and len(set(times)) >= 2 and times == sorted(times)
                      and all(type(t) is int and t < manifest['cutoff'] for t in times), 'Training chronology/source lengths invalid')
            b.require(len(set(sources)) == len(sources), 'Training source repeated in one user prefix')
            for item, timestamp, source in zip(ids, times, sources):
                b.require(type(item) is int and 0 < item < len(items), 'Train item outside actual fit catalog')
                event = (user, items[item], timestamp)
                b.require(source not in selected and event not in physical_targets and event not in excluded,
                          'Held-out physical GT/BooksMovies exclusion leaked into fit')
                frequency[item] += 1
            users += 1; events += len(ids); max_timestamp = max(max_timestamp, times[-1])
            pairs += sum(times[i] < times[i + 1] for i in range(len(times) - 1))
            ties += sum(times[i] == times[i + 1] for i in range(len(times) - 1))
        b.require(all(count > 0 for count in frequency[1:]) and frequency == b.read(data / 'popularity.json')['item_counts'],
                  'Fit catalog/popularity contains unfitted items or wrong event frequencies')
        b.require((users, events) == (manifest['counts']['train_users'], manifest['counts']['train_events'])
                  and pairs == manifest['audit']['strict_next_item_queries_full_prefix']
                  and ties == manifest['audit']['same_time_query_pairs_masked']
                  and max_timestamp == manifest['audit']['max_train_timestamp'], 'Fit event/query audit counts differ')
        by_split = {}
        for split in ('validation', 'test'):
            labels = list(b.rows(data / (split + '.jsonl')))
            raw = list(b.rows(data / ('raw_' + split + '.jsonl')))
            queries = list(b.rows(data / ('queries_' + split + '.jsonl')))
            b.require(len(labels) == len(raw) == len(queries) == manifest['counts'][split], 'Held-out three-way coverage mismatch')
            cold = empty = 0
            for label, context, query in zip(labels, raw, queries):
                sample = label['sample_id']; target = selected[sample]
                b.require(sample not in all_seen and context['sample_id'] == query['sample_id'] == sample,
                          'Held-out GT/sample duplicated, reordered, or absent')
                all_seen.add(sample)
                b.require(target['domain'] == context['domain'] == query['domain'] == label['domain'] == domain
                          and target['user_id'] == context['user_id'] == query['user_id'] == label['user_id']
                          and target['split'] == label['split'] == context['split'] == split
                          and b.physical(context) == b.physical(target)
                          and context['target_source_id'] == label['raw_target_source_id'] == target['target_source_id']
                          and label['raw_target_item_id'] == target['target_item_id']
                          and label['target_timestamp'] == target['target_timestamp'], 'Held-out physical GT differs from original')
                ids, times, ratings, sources = (context[key] for key in
                    ('history_item_ids', 'history_timestamps', 'history_ratings', 'history_source_ids'))
                b.require(len(ids) == len(times) == len(ratings) == len(sources) == context['history_available_count']
                          == target['history_available_count'] and times == sorted(times)
                          and all(timestamp < target['target_timestamp'] for timestamp in times)
                          and target['target_item_id'] not in ids
                          and all((str(context['user_id']), item, timestamp) not in excluded for item, timestamp in zip(ids, times)),
                          'Held-out complete history has target/future/excluded review')
                known = [mapping[item] for item in ids if item in mapping]
                b.require(label['history'] == query['history'] == known and query['history_item_ids'] == ids
                          and set(query) == {'sample_id', 'domain', 'user_id', 'history', 'history_item_ids'}
                          and label['target'] == mapping.get(target['target_item_id']), 'GT-free known-history projection differs')
                b.require(context['history_known_count'] == len(known)
                          and context['history_encoded_count_200'] == min(200, len(known)), 'Known/encoded history counts differ')
                cold += label['target'] is None; empty += not known
            b.require(cold == manifest['audit']['heldout'][split]['n_cold_target']
                      and empty == manifest['audit']['heldout'][split]['n_empty_known_history'], 'Cold/empty audit count differs')
            by_split[split] = {'n_questions': len(labels), 'cold_target': cold, 'empty_known_history': empty}
            totals[split] += len(labels)
        totals['train_users'] += users; totals['train_events'] += events; totals['strict_queries'] += pairs
        domains[domain] = {'train_users': users, 'train_events': events, 'strict_queries': pairs,
                           'item_count': len(items) - 1, 'max_train_timestamp': max_timestamp, 'heldout': by_split}
        b.log('domain_audit_pass', domain=domain, **domains[domain])
    b.require(all_seen == set(selected) and totals['validation'] == totals['test'] == 5000, 'Some original held-out target was dropped')
    b.require(all(totals[key] == collection['counts'][key] for key in ('train_users', 'train_events', 'validation', 'test')),
              'Collection totals differ from actual data')
    result = {'status': 'PASS', 'schema': 'amazon_sasrec_v2_full_cpu_audit_v1', 'directory': str(directory),
        'domains': domains, 'counts': dict(totals), 'evidence_sha256': evidence,
        'source_sha256': {str(Path(__file__).resolve()): b.digest(__file__), str(Path(b.__file__).resolve()): b.digest(b.__file__)},
        'checks': ['all file bytes/hash seals', 'fit-only vocabulary and popularity', 'full strict-cutoff training prefixes',
            'held-out physical/source GT never in fit', 'exact original 5000+5000 targets and split no overlap',
            'GT-free retrieval projection and complete strict-past history', 'cold and empty histories retained']}
    b.dump(out, result)
    b.log('full_audit_pass', out=str(out), **dict(totals))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/processed/amazon_sasrec_rerank_v2_20261013')
    parser.add_argument('--out', type=Path, default=ROOT / 'data/processed/amazon_sasrec_rerank_v2_20261013.audit.json')
    args = parser.parse_args(argv)
    audit(args.data, args.out)


if __name__ == '__main__':
    main()
