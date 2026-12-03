#!/usr/bin/env python3
"""Freeze balanced raw rows whose unchanged native 8k prompt retains >=50 history events."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path

from rating_ood_common import proportional_quotas, selection_hash, stratum_key
from report_decider_stage2_rating_ood import atomic, digest, read, require, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate-cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    cache, out = args.candidate_cache.resolve(), args.out.resolve()
    require(not out.exists(), 'Refusing to overwrite an existing raw selection')
    manifest = read(cache / 'manifest.json'); marker = read(cache / 'COMPLETE')
    cache_sha = digest(cache / 'manifest.json')
    require(marker['manifest_sha256'] == cache_sha, 'Candidate cache marker mismatch')
    require(manifest['max_length'] == 8192, 'Use the unchanged 8k context protocol')
    for name, info in manifest['files'].items():
        require(digest(cache / name) == info['sha256'], 'Candidate cache file changed')
    candidates = defaultdict(list)
    total = 0
    for row in rows(cache / 'records.jsonl'):
        require(row['index'] == total, 'Unexpected candidate record index')
        candidates[row['domain']].append(row)
        total += 1
    require(total == manifest['n_questions'] == marker['n_questions']
            and set(candidates) == set(manifest['domains']), 'Candidate cache coverage differs')
    out.mkdir(parents=True)
    summaries = {}
    for domain, spec in manifest['domains'].items():
        require(spec['rating_values'] == [1, 2, 3, 4, 5], 'Unexpected rating support')
        require(len(candidates[domain]) == spec['n_questions']
                and len({row['user_id'] for row in candidates[domain]}) == spec['n_questions'],
                'Candidate domain coverage or unique users differ')
        groups = defaultdict(list); eligible = Counter({r: 0 for r in range(1, 6)})
        rejected = Counter({r: 0 for r in range(1, 6)})
        for row in candidates[domain]:
            meta = row['metadata']; rating = row['gold_rating']
            require(rating in range(1, 6) and 0 <= meta['history_kept_count'] <= meta['history_original_count'],
                    'Invalid candidate rating or retained history count')
            require(meta['history_original_count'] >= 50, 'Raw candidate history below 50')
            if meta['history_kept_count'] < 50:
                rejected[rating] += 1
                continue
            eligible[rating] += 1
            key = stratum_key(rating, meta['history_original_count'])
            groups[key].append((selection_hash(args.seed, domain, str(row['user_id'])), row['id'], row))
        each = min(2000, min(eligible.values()))
        require(each > 0, 'No balanced nonempty visible-history selection exists: ' + domain)
        selected, quotas = [], {}
        for rating in range(1, 6):
            counts = {key: len(group) for key, group in groups.items() if key.split('|')[0] == str(rating)}
            assigned = proportional_quotas(counts, each); quotas.update(assigned)
            for key, count in assigned.items():
                selected.extend(row for _, _, row in sorted(groups[key], key=lambda entry: entry[:2])[:count])
        selected.sort(key=lambda row: row['metadata']['source_row_index'])
        wanted = {row['metadata']['source_row_index']: row for row in selected}
        require(len(wanted) == 5 * each, 'Duplicate source index')
        source = Path(spec['source']['path']); parent_manifest = Path(spec['source']['manifest_path'])
        require(digest(source) == spec['source']['sha256']
                and digest(parent_manifest) == spec['source']['manifest_sha256'], 'Raw candidate source changed')
        dest = out / domain; dest.mkdir()
        output = dest / 'records.jsonl'; written, labels = 0, Counter()
        with source.open('rb') as src, output.open('wb') as handle:
            for index, line in enumerate(src):
                if index not in wanted:
                    continue
                original, packed = json.loads(line), wanted[index]
                require(original['id'] == packed['id'] and original['user_id'] == packed['user_id']
                        and original['target']['rating'] == packed['gold_rating'], 'Raw/cache identity mismatch')
                require(len(original['history']) >= 50
                        and all(h['timestamp'] < original['target']['timestamp'] for h in original['history']),
                        'Raw history is not strictly past and >=50')
                handle.write(line); written += 1; labels[original['target']['rating']] += 1
        require(written == each * 5 and set(labels) == set(range(1, 6))
                and set(labels.values()) == {each}, 'Unbalanced final records')
        selection = [{'source_row_index': r['metadata']['source_row_index'], 'id': r['id'], 'user_id': r['user_id'],
                      'rating': r['gold_rating'], 'original_history': r['metadata']['history_original_count'],
                      'visible_history': r['metadata']['history_kept_count'],
                      'input_ids_sha256': r['metadata']['input_ids_sha256']} for r in selected]
        atomic(dest / 'selection.json', json.dumps(selection, ensure_ascii=False, indent=2) + '\n')
        result = {
            'schema_version': 1, 'domain': domain, 'rating_values': [1, 2, 3, 4, 5],
            'n_records': written, 'selected_users': written, 'rating_counts': dict(labels),
            'minimum_raw_history': 50, 'minimum_native_visible_history': 50,
            'native_context_budget': 8192, 'candidate_cache': str(cache), 'candidate_cache_manifest_sha256': cache_sha,
            'parent_manifest_path': str(parent_manifest), 'parent_manifest_sha256': digest(parent_manifest),
            'parent_manifest': read(parent_manifest), 'candidate_n_records': len(candidates[domain]),
            'candidate_visible_eligible_rating_counts': dict(eligible), 'candidate_visible_rejected_rating_counts': dict(rejected),
            'selection': {'seed': args.seed, 'each_rating': each, 'quotas': quotas,
                          'rule': 'Within a balanced full-source candidate pool, filter by native visible history >=50, then equal class size bounded by rarest class; Hamilton history strata and lowest seed/domain/user SHA, without replacement or model predictions.'},
            'history_preservation': 'Selected records are byte-identical to raw candidate rows; complete strict-past history retained; original latest target unchanged.',
            'supersedes_twenty_percent_target': True,
            'files': {name: {'sha256': digest(dest / name), 'rows': written}
                      for name in ('records.jsonl', 'selection.json')},
            'builder_sha256': digest(Path(__file__)), 'created_at': datetime.now().astimezone().isoformat(),
        }
        atomic(dest / 'manifest.json', json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        atomic(dest / 'COMPLETE', json.dumps({'manifest_sha256': digest(dest / 'manifest.json'), 'n_records': written}) + '\n')
        summaries[domain] = {'n_records': written, 'each_rating': each, 'visible_rejected_counts': dict(rejected),
                             'manifest_sha256': digest(dest / 'manifest.json')}
    summary = {'status': 'PASS', 'n_records': sum(r['n_records'] for r in summaries.values()), 'domains': summaries}
    atomic(out / 'manifest.json', json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    atomic(out / 'COMPLETE', json.dumps({'manifest_sha256': digest(out / 'manifest.json'), 'n_records': summary['n_records']}) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
