#!/usr/bin/env python3
"""GT-free natural TIGER retrieval on frozen Amazon validation or test queries."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
import torch.distributed as dist
import amazon_tiger_four_gpu_runtime as tiger
import train_amazon_tiger_four_gpu as common

SOURCES = common.SOURCES


def prepare(args):
    corpus = tiger.load_corpus(args.data, training=False)
    semantic = tiger.load_semantics(args.semantic, corpus['identity'])
    queries_path = Path(args.queries).resolve() if args.queries else corpus['directory'] / ('queries_' + args.split + '.jsonl')
    tiger.require(queries_path in {corpus['directory'] / 'queries_validation.jsonl', corpus['directory'] / 'queries_test.jsonl'},
                  'TIGER requires the unchanged sealed GT-free query file')
    queries = list(tiger.json_rows(queries_path)); sample_ids = set()
    actual_split = 'validation' if queries_path.name == 'queries_validation.jsonl' else 'test'
    tiger.require(len(queries) == corpus['manifest']['counts'][actual_split], 'TIGER query count differs from fixed cohort')
    for row in queries:
        tiger.require(set(row) <= {'sample_id', 'domain', 'user_id', 'history', 'history_item_ids'}
            and row['domain'] == corpus['manifest']['domain'] and row['sample_id'] not in sample_ids
            and isinstance(row['history_item_ids'], list), 'TIGER retrieval query contains target/future/duplicate fields')
        mapped = [corpus['vocab']['item_to_index'][item] for item in row['history_item_ids'] if item in corpus['vocab']['item_to_index']]
        tiger.require('history' not in row or row['history'] == mapped, 'Known/raw query history mismatch')
        row['history'] = mapped; sample_ids.add(row['sample_id'])
    cp = tiger.checkpoint_identity(args.checkpoint)
    tiger.require(cp['config']['schema'] == 'amazon_tiger_training_v1'
        and tiger.identity_equal(cp['config']['data_identity'], corpus['identity'])
        and tiger.identity_equal(cp['config']['semantic_identity'], semantic['identity'])
        and tiger.allowed_checkpoint_sources(cp, common.source_identity(), args.legacy_checkpoint_proof)
        and (args.smoke or not cp['config'].get('smoke')), 'TIGER checkpoint belongs to another corpus/source/semantic tokenizer')
    config = {'schema': 'amazon_tiger_rank_config_v1', 'domain': corpus['manifest']['domain'],
        'data_identity': corpus['identity'], 'semantic_identity': semantic['identity'], 'checkpoint': cp,
        'queries_path': str(queries_path), 'queries_sha256': tiger.digest(queries_path), 'split': actual_split,
        'k': args.k, 'beam_size': args.beam_size, 'batch_size': args.batch_size,
        'world_size': args.world_size, 'cpu': args.cpu, 'smoke': args.smoke,
        'legacy_checkpoint_proof': {'path': str(Path(args.legacy_checkpoint_proof).resolve()),
            'sha256': tiger.digest(args.legacy_checkpoint_proof)} if args.legacy_checkpoint_proof else None,
        'source_sha256': common.source_identity(), 'physical_devices': [] if args.cpu else list(map(int, args.devices.split(',')))}
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out / 'run_config.json').exists():
        tiger.require(tiger.read(out / 'run_config.json') == config, 'Frozen TIGER ranking configuration changed')
    else:
        tiger.atomic_json(out / 'run_config.json', config)
    return corpus, semantic, queries, config


def complete_valid(out):
    marker = tiger.read(out / 'COMPLETE')
    tiger.require(marker.get('status') == 'PASS' and marker['ranking_manifest_sha256'] == tiger.digest(out / 'ranking_manifest.json')
        and set(marker['files_sha256']) == {'ranking_manifest.json', 'predictions.jsonl'}, 'Changed TIGER ranking seal')
    for name, expected in marker['files_sha256'].items():
        tiger.require(tiger.digest(out / name) == expected, 'Changed completed TIGER ranking file')


def rank(args):
    rank_id, world, device = common.setup(args)
    try:
        corpus, semantic, queries, config = prepare(args); out = Path(args.out).resolve()
        if (out / 'COMPLETE').exists():
            complete_valid(out); return
        local = queries[rank_id::world]
        wanted = {str(row['user_id']) for row in local}; fit_seen = {}
        # Entire strict training prefixes are exclusions even if encoder sees only latest200.
        for row in tiger.json_rows(corpus['directory'] / 'train_sequences.jsonl'):
            user = str(row['user_id'])
            if user in wanted:
                tiger.require(user not in fit_seen, 'Duplicate strict fitted user prefix')
                fit_seen[user] = set(row['items'])
        for row in local:
            tiger.require(fit_seen.get(str(row['user_id']), set()) <= set(row['history']),
                'Complete query history omits an eligible strict T1 user prefix; natural candidate comparison would change')
        model = tiger.TIGER(tiger.TIGERConfig(**config['checkpoint']['config']['model'])).to(device)
        model.load_state_dict(torch.load(Path(args.checkpoint) / 'model.pt', map_location='cpu', weights_only=True), strict=True)
        model.eval(); trie = tiger.SemanticTrie(semantic); records = []
        for start in range(0, len(local), args.batch_size):
            batch = local[start:start + args.batch_size]
            tops = tiger.constrained_topk(model, [row['history'] for row in batch], [row['user_id'] for row in batch],
                semantic, trie, k=args.k, beam_size=args.beam_size,
                fit_seen=[fit_seen.get(str(row['user_id']), set()) for row in batch], item_counts=corpus['counts'])
            for row, top in zip(batch, tops):
                items = [corpus['vocab']['items'][item] for item in top['item_ids']]
                tiger.require(len(items) == len(set(items)) and not set(items) & set(row['history_item_ids'])
                    and len(items) == min(args.k, top['available_candidates']), 'Invalid natural TIGER candidates')
                records.append({'sample_id': row['sample_id'], 'domain': row['domain'], 'user_id': row['user_id'],
                    'candidate_item_ids': items, 'candidate_scores': top['scores'],
                    'checkpoint_sha256': config['checkpoint']['files_sha256']['model.pt'],
                    'known_history_count': len(row['history']), 'history_count': len(row['history_item_ids']),
                    'ranking_source': top['ranking_source'], 'fitted_catalog_candidate_count': top['available_candidates']})
            print(json.dumps({'rank': rank_id, 'event': 'ranking_progress', 'n_completed': min(start + args.batch_size, len(local)),
                             'n_questions': len(local)}), flush=True)
        shard = out / f'predictions.rank{rank_id}.jsonl'
        with shard.open('w') as stream:
            for row in records:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
        tiger.atomic_json(out / f'predictions.rank{rank_id}.COMPLETE.json', {'status': 'PASS',
            'config_sha256': tiger.digest(out / 'run_config.json'), 'n_questions': len(records), 'sha256': tiger.digest(shard)})
        common.barrier(world)
        if rank_id == 0:
            combined = {}
            for peer in range(world):
                marker = tiger.read(out / f'predictions.rank{peer}.COMPLETE.json')
                path = out / f'predictions.rank{peer}.jsonl'
                tiger.require(marker['config_sha256'] == tiger.digest(out / 'run_config.json')
                    and marker['sha256'] == tiger.digest(path), 'TIGER peer ranking changed')
                rows = list(tiger.json_rows(path))
                tiger.require(marker['n_questions'] == len(rows)
                    and [row['sample_id'] for row in rows] == [row['sample_id'] for row in queries[peer::world]],
                    'Incomplete/duplicate TIGER rank query coverage')
                for row in rows:
                    tiger.require(row['sample_id'] not in combined, 'Duplicate TIGER prediction')
                    combined[row['sample_id']] = row
            path = out / 'predictions.jsonl'
            with path.open('w') as stream:
                for query in queries:
                    stream.write(json.dumps(combined[query['sample_id']], allow_nan=False) + '\n')
            manifest = {'schema': 'amazon_tiger_rank_v1', 'status': 'PASS', 'domain': corpus['manifest']['domain'],
                'n_questions': len(queries), 'split': config['split'], 'k': args.k, 'beam_size': args.beam_size,
                'data_manifest_sha256': corpus['identity']['manifest_sha256'], 'vocab_sha256': corpus['identity']['vocab_sha256'],
                'queries_path': config['queries_path'], 'queries_sha256': config['queries_sha256'],
                'checkpoint': config['checkpoint'], 'semantic_identity': semantic['identity'],
                'source_sha256': config['source_sha256'], 'predictions_sha256': tiger.digest(path),
                'cutoff': corpus['manifest']['cutoff'], 'masked_seen': True, 'gt_injection': False,
                'score_definition': 'Natural log joint teacher-forced semantic-ID+EOS sequence probability; full unmasked token softmax, no constrained-child renormalization; empty histories use fitted event-frequency fallback',
                'retrieval_policy': 'Entire strict T1 fitted catalog eligible; approximate beam64 decoding, valid unique item addresses only; full user train-prefix and complete past query-history excluded; latest200 known items encoded; no GT argument',
                'algorithm_short_pool': False}
            tiger.atomic_json(out / 'ranking_manifest.json', manifest)
            tiger.atomic_json(out / 'COMPLETE', {'status': 'PASS',
                'ranking_manifest_sha256': tiger.digest(out / 'ranking_manifest.json'),
                'files_sha256': {name: tiger.digest(out / name) for name in ('ranking_manifest.json', 'predictions.jsonl')}})
        common.barrier(world)
    finally:
        if world > 1:
            dist.destroy_process_group()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'semantic', 'checkpoint', 'out'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--split', choices=('validation', 'test'), default='test'); parser.add_argument('--queries')
    parser.add_argument('--k', '--candidate-k', type=int, default=10)
    parser.add_argument('--beam-size', type=int, default=64); parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--world-size', type=int, default=3); parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--smoke', action='store_true'); parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--legacy-checkpoint-proof')
    parser.add_argument('--devices', default='3,6,7')
    args = parser.parse_args(argv)
    tiger.require(args.k > 0 and args.beam_size >= args.k and args.batch_size > 0, 'Invalid TIGER retrieval dimensions')
    tiger.require(args.world_size in (1, 2, 3, 4) and (args.cpu or (args.devices in ('3,6,7','0,3,6,7') and args.world_size == len(args.devices.split(',')))), 'Invalid ranking topology')
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.prepare_only:
        _, _, queries, config = prepare(args)
        print(json.dumps({'status': 'PREFLIGHT_PASS', 'n_questions': len(queries), 'out': args.out})); return
    rank(args)


if __name__ == '__main__':
    main()
