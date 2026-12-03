#!/usr/bin/env python3
"""Select balanced long visible histories and freeze new native OOD inputs, CPU only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import multiprocessing
import os
from pathlib import Path
import shutil

import numpy as np

from usersim_ood4_common import (ROOT, PROTOCOL, UserSimCache, common, pack_candidate,
                                require, rows, selection_key, validate_candidate)

TOKENIZER = None


def init_worker(path):
    global TOKENIZER
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    from transformers import AutoTokenizer
    TOKENIZER = AutoTokenizer.from_pretrained(path, local_files_only=True)


def pack_worker(row):
    item, metadata = pack_candidate(row, TOKENIZER)
    return item['ids'], metadata


def statistics(values):
    return {str(q): float(np.quantile(values, q)) for q in (0, .1, .25, .5, .75, .9, 1)}


def read_quotas(values):
    result = {}
    for value in values:
        task, total = value.split('=')
        require(task and task not in result and int(total) > 0, 'Invalid/repeated task quota')
        result[task] = int(total)
    require(2000 <= sum(result.values()) <= 5000, 'Each domain must contain 2000..5000 questions')
    return result


def prepare_domain(args):
    source, out = Path(args.candidates).resolve(), Path(args.out).resolve()
    require(not out.exists(), 'Immutable output exists')
    quotas = read_quotas(args.quota)
    source_sha = common.digest(source)
    tmp = out.with_name(out.name + '.preparing')
    require(not tmp.exists(), 'Prior unfinished preparation requires review')
    tmp.mkdir(parents=True)
    scratch = tmp / 'candidate_tokens.bin'
    groups, all_ids, definitions, input_counts, rejected = defaultdict(list), set(), {}, Counter(), Counter()
    packed_tokens = 0
    pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'),
                               initializer=init_worker, initargs=(str(args.tokenizer),))
    with source.open('rb') as stream, scratch.open('wb') as token_file:
        batch = []

        def consume(batch):
            nonlocal packed_tokens
            for (source_offset, row), (ids, metadata) in zip(batch, pool.map(pack_worker, [x[1] for x in batch], chunksize=4)):
                task, label = row['task'], row['label']
                input_counts[(task, label)] += 1
                if metadata['history_kept_count'] < args.min_history:
                    rejected[(task, label)] += 1
                    continue
                entry = {key: row[key] for key in ('id', 'domain', 'task', 'user_id', 'options', 'option_values', 'ordered')}
                entry.update(answer_index=label, metadata=metadata, candidate_source_offset=source_offset,
                             candidate_token_offset=packed_tokens)
                token_file.write(np.asarray(ids, dtype='<u4').tobytes())
                packed_tokens += len(ids)
                groups[(task, label)].append(entry)

        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            row = json.loads(line)
            validate_candidate(row)
            require(row['domain'] == args.domain and row['task'] in quotas, 'Unexpected domain/task')
            require(row['id'] not in all_ids, 'Duplicate candidate identity')
            all_ids.add(row['id'])
            definition = {key: row[key] for key in ('options', 'option_values', 'ordered', 'question')}
            require(row['task'] not in definitions or definitions[row['task']] == definition, 'Task semantics vary')
            definitions[row['task']] = definition
            batch.append((offset, row))
            if len(batch) == 64:
                consume(batch)
                batch = []
                print(json.dumps({'event': 'packed_candidates', 'domain': args.domain, 'n': len(all_ids)}, ensure_ascii=False), flush=True)
        if batch:
            consume(batch)
    pool.shutdown()
    require(common.digest(source) == source_sha, 'Candidate source changed during preparation')
    selected, capacities = [], {}
    for task, total in quotas.items():
        require(task in definitions, 'Quota task absent from candidates')
        k = len(definitions[task]['options'])
        require(total % k == 0, 'Task quota must divide evenly into all classes')
        capacities[task] = [len(groups[(task, c)]) for c in range(k)]
        common.atomic_json(tmp / 'capacity.json', {'capacities': capacities, 'requested': quotas})
        for c in range(k):
            group = sorted(groups[(task, c)], key=lambda r: selection_key(r, args.seed))
            require(len(group) >= total // k, f'Insufficient visible-history class capacity: {task}/{c}: {len(group)} < {total // k}')
            selected.extend(group[:total // k])
    selected.sort(key=lambda r: (r['task'], r['id']))
    source_mmap = np.memmap(scratch, mode='r', dtype='<u4')
    offsets, lengths = [0], []
    tasks = {}
    with source.open('rb') as src, (tmp / 'tokens.bin').open('wb') as tf, (tmp / 'records.jsonl').open('w') as rf, (tmp / 'selected_sources.jsonl').open('w') as sf:
        for index, selected_record in enumerate(selected):
            entry = dict(selected_record)
            source_offset, token_offset = entry.pop('candidate_source_offset'), entry.pop('candidate_token_offset')
            n = entry['metadata']['n_tokens']
            ids = source_mmap[token_offset:token_offset + n]
            require(common.json_hash(ids.tolist()) == entry['metadata']['input_ids_sha256'], 'Spool input hash mismatch')
            tf.write(ids.tobytes())
            offsets.append(offsets[-1] + n)
            lengths.append(n)
            entry.update(index=index, benchmark=entry['domain'] + '__' + entry['task'], subject=entry['task'])
            rf.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + '\n')
            src.seek(source_offset)
            original = json.loads(src.readline())
            require(original['id'] == entry['id'], 'Candidate source offset mismatch')
            sf.write(json.dumps(original, ensure_ascii=False, allow_nan=False) + '\n')
            task = tasks.setdefault(entry['benchmark'], {'domain': args.domain, 'task': entry['task'],
                                   'first_index': index, 'n_questions': 0, **definitions[entry['task']]})
            task['n_questions'] += 1
    del source_mmap
    scratch.unlink()
    for name, values, dtype in (('token_offsets', offsets, np.uint64), ('lengths', lengths, np.uint32)):
        np.save(tmp / (name + '.npy'), np.asarray(values, dtype=dtype), allow_pickle=False)
    artifacts = ('tokens.bin', 'records.jsonl', 'selected_sources.jsonl', 'token_offsets.npy', 'lengths.npy', 'capacity.json')
    tokenizer = Path(args.tokenizer)
    manifest = {
        'schema_version': 1, 'domain': args.domain, 'n_questions': len(selected), 'n_tokens': offsets[-1],
        'n_users': len({str(r['user_id']) for r in selected}),
        'n_unique_targets': len({(str(r['user_id']), str(r['metadata']['target_source_id'])) for r in selected}),
        'max_length': 10000, 'min_visible_history': args.min_history, 'seed': args.seed,
        'protocol': PROTOCOL, 'tasks': tasks, 'quotas': quotas,
        'class_capacities_after_packing': capacities,
        'candidate_counts': {f'{k[0]}/{k[1]}': v for k, v in input_counts.items()},
        'short_visible_history_rejections': {f'{k[0]}/{k[1]}': v for k, v in rejected.items()},
        'source': {'path': str(source), 'sha256': source_sha},
        'packing': {'tokens': statistics(lengths),
                    'history_kept': statistics([r['metadata']['history_kept_count'] for r in selected]),
                    'history_supplied': statistics([r['metadata']['history_supplied_count'] for r in selected])},
        'tokenizer_path': str(tokenizer.resolve()),
        'tokenizer_files_sha256': {p.name: common.digest(p) for p in tokenizer.iterdir() if p.name in
            ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'added_tokens.json', 'decider_config.json')},
        'source_sha256': {str(p.relative_to(ROOT)): common.digest(p) for p in
            (Path(__file__), ROOT / 'scripts/usersim_ood4_common.py', ROOT / 'vendor/decider/decider/prompt.py')},
        'files': {name: {'bytes': (tmp / name).stat().st_size, 'sha256': common.digest(tmp / name)} for name in artifacts},
        'created_at': datetime.now().astimezone().isoformat(),
    }
    common.atomic_json(tmp / 'manifest.json', manifest)
    common.atomic_json(tmp / 'COMPLETE', {'manifest_sha256': common.digest(tmp / 'manifest.json'), 'n_questions': len(selected)})
    out.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, out)
    print(json.dumps({'event': 'domain_complete', 'path': str(out), 'n': len(selected), 'packing': manifest['packing']}), flush=True)


def merge_domains(args):
    out = Path(args.out).resolve()
    require(not out.exists(), 'Combined cache already exists')
    caches = [UserSimCache(path) for path in args.data]
    require({c.manifest['domain'] for c in caches} == {'mind', 'kuairec', 'tenrec', 'kuairand'}, 'Exactly four required domains must be ready')
    require(all(c.manifest['tokenizer_files_sha256'] == caches[0].manifest['tokenizer_files_sha256'] for c in caches), 'Tokenizer differs across domains')
    tmp = out.with_name(out.name + '.preparing')
    require(not tmp.exists(), 'Unfinished merged cache requires review')
    tmp.mkdir(parents=True)
    offsets, lengths, tasks, domain_info, seen = [0], [], {}, {}, set()
    index = 0
    with (tmp / 'tokens.bin').open('wb') as tf, (tmp / 'records.jsonl').open('w') as rf:
        for cache in sorted(caches, key=lambda c: c.manifest['domain']):
            require(2000 <= len(cache) <= 5000, 'Domain size outside user range')
            base_index = index
            for key, spec in cache.manifest['tasks'].items():
                tasks[key] = {**spec, 'first_index': spec['first_index'] + index}
            for row in cache.records:
                require(row['id'] not in seen, 'Repeated ID across domains')
                seen.add(row['id'])
                item = cache.item(row['index'])
                tf.write(np.asarray(item['ids'], dtype='<u4').tobytes())
                offsets.append(offsets[-1] + len(item['ids']))
                lengths.append(len(item['ids']))
                rf.write(json.dumps({**row, 'index': index}, ensure_ascii=False, allow_nan=False) + '\n')
                index += 1
            domain_info[cache.manifest['domain']] = {'path': str(cache.path), 'manifest_sha256': cache.manifest_sha256,
                'n_questions': len(cache), 'first_index': base_index, 'manifest': cache.manifest}
    np.save(tmp / 'token_offsets.npy', np.asarray(offsets, dtype=np.uint64), allow_pickle=False)
    np.save(tmp / 'lengths.npy', np.asarray(lengths, dtype=np.uint32), allow_pickle=False)
    artifacts = ('tokens.bin', 'records.jsonl', 'token_offsets.npy', 'lengths.npy')
    manifest = {'schema_version': 1, 'protocol': PROTOCOL, 'max_length': 10000, 'n_questions': index,
                'tasks': tasks, 'domains': domain_info, 'n_tokens': offsets[-1],
                'tokenizer_files_sha256': caches[0].manifest['tokenizer_files_sha256'],
                'files': {name: {'bytes': (tmp / name).stat().st_size, 'sha256': common.digest(tmp / name)} for name in artifacts}}
    common.atomic_json(tmp / 'manifest.json', manifest)
    common.atomic_json(tmp / 'COMPLETE', {'manifest_sha256': common.digest(tmp / 'manifest.json'), 'n_questions': index})
    os.replace(tmp, out)
    print(json.dumps({'event': 'four_domain_cache_complete', 'n': index, 'path': str(out)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    p = subs.add_parser('domain')
    p.add_argument('--domain', choices=('mind', 'kuairec', 'tenrec', 'kuairand'), required=True)
    p.add_argument('--candidates', required=True)
    p.add_argument('--quota', nargs='+', required=True, help='Per-task TOTAL, e.g. click=4000')
    p.add_argument('--out', required=True)
    p.add_argument('--tokenizer', default=str(ROOT / 'data/models/decider_2b_v8'))
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--min-history', type=int, default=51)
    p.add_argument('--seed', type=int, default=42)
    p = subs.add_parser('merge')
    p.add_argument('--data', nargs=4, required=True)
    p.add_argument('--out', required=True)
    args = parser.parse_args()
    prepare_domain(args) if args.command == 'domain' else merge_domains(args)


if __name__ == '__main__':
    main()
