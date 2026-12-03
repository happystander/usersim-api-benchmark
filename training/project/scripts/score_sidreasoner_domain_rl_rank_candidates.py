#!/usr/bin/env python3
"""CPU-only true TIGER likelihoods for all existing variable-K training pools."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import torch
from decider_usersim import sidreasoner_tiger as t
from decider_usersim.amazon_natural_rerank import canonical, require_gt_free
from decider_usersim.sidreasoner_tiger_candidate_score import (
    RANK_SIGNAL_SOURCE, SCORE_SCHEMA, candidate_ranks, score_candidates,
)
import train_tiger_sidreasoner as training

SOURCES = ('scripts/score_sidreasoner_domain_rl_rank_candidates.py',
           'src/decider_usersim/sidreasoner_tiger_candidate_score.py',
           'src/decider_usersim/sidreasoner_tiger.py',
           'src/decider_usersim/amazon_natural_rerank.py')
STOP = False


def read_seal(directory, manifest_name='manifest.json'):
    directory = Path(directory).resolve(); seal = t.read(directory / 'COMPLETE')
    manifest = t.read(directory / manifest_name)
    t.require(seal['status'] == manifest['status'] == 'PASS', 'Unfinished input')
    if 'manifest_sha256' in seal:
        t.require(t.digest(directory / manifest_name) == seal['manifest_sha256'], 'Manifest changed')
    for name, expected in seal.get('files_sha256', {}).items():
        path = (directory / name).resolve()
        t.require(path.is_relative_to(directory) and t.digest(path) == expected, 'Sealed file changed')
    return manifest, seal


def prepare(args):
    data, source, natural = map(lambda p: Path(p).resolve(),
                                (args.data, args.source_cache, args.top14))
    manifest, cat, identity = t.load_data(data, ('queries_train.jsonl',))
    queries = list(t.json_rows(data / 'queries_train.jsonl'))
    cache, _ = read_seal(source)
    t.require(cache['schema'] == 'sidreasoner_domain_rl_var_k_native_v4'
              and cache['domain'] == manifest['domain'] and cache['n_questions'] == manifest['counts']['train']
              and cache['all_official_train_rows_preserved'] is True,
              'Expected original complete variable-K training cache')
    # Only records are parsed. The independent labels/golds are hashed as opaque
    # source evidence, and are never interpreted or passed to the scoring API.
    records = list(t.json_rows(source / 'records.jsonl'))
    top_manifest, _ = read_seal(natural, 'ranking_manifest.json')
    ranked = list(t.json_rows(natural / 'predictions.jsonl'))
    checkpoint = t.checkpoint_identity(args.checkpoint); config = checkpoint['config']
    finished = t.read(args.tiger_finished)
    without_path = lambda x: {k: v for k, v in x.items() if k != 'path'}
    t.require(finished['status'] == 'PASS' and finished['test_used_for_selection'] is False
              and finished['selection_metric'] == 'validation_sid_ndcg_at_10'
              and finished['best_checkpoint_complete_sha256'] == checkpoint['complete_sha256']
              and without_path(config['data_identity']) == without_path(identity)
              and config['source_sha256'] == training.sources()
              and top_manifest['checkpoint']['complete_sha256'] == checkpoint['complete_sha256']
              and top_manifest['k'] == top_manifest['beam_size'] == 14,
              'Not the original validation-selected TIGER and natural Top-14')
    t.require(len(queries) == len(records) == len(ranked) == cache['n_questions'], 'Missing rows')
    for index, (query, record, beam) in enumerate(zip(queries, records, ranked)):
        t.validate_row(query, cat, labeled=False); require_gt_free(record); require_gt_free(beam)
        t.require(query['sample_id'] == record['sample_id'] == beam['sample_id']
                  == f'{manifest["domain"]}:train:{index:08d}'
                  and record['index'] == beam['index'] == index
                  and all(beam[key] == value for key, value in query.items())
                  and set(record['candidate_item_ids']) == set(record['prompt_candidate_item_ids'])
                  and 8 <= len(record['candidate_item_ids']) == record['n_options'] <= 14,
                  'Source query/pool/order changed')
    config = {'schema': 'sidreasoner_tiger_candidate_score_run_v5', 'domain': manifest['domain'],
        'n_questions': len(queries), 'source_cache_manifest_sha256': t.digest(source / 'manifest.json'),
        'source_cache_complete_sha256': t.digest(source / 'COMPLETE'),
        'source_records_sha256': t.digest(source / 'records.jsonl'),
        'queries_sha256': t.digest(data / 'queries_train.jsonl'),
        'catalog_sha256': t.digest(data / 'catalog.json'),
        'source_top14_complete_sha256': t.digest(natural / 'COMPLETE'),
        'source_tiger_finished_sha256': t.digest(args.tiger_finished),
        'checkpoint_complete_sha256': checkpoint['complete_sha256'],
        'checkpoint_model_sha256': checkpoint['files_sha256']['model.pt'],
        'rank_signal_source': RANK_SIGNAL_SOURCE, 'metric_supervision_not_parsed': True,
        'full_vocabulary_softmax': True, 'includes_eos': True, 'length_normalization': False,
        'candidate_pool_shuffle_unchanged': True, 'tie_break': 'lexical_original_sid',
        'cpu_only': True, 'cpu_threads': args.cpu_threads, 'batch_size': args.batch_size,
        'candidate_micro_batch': args.candidate_micro_batch,
        'source_sha256': {name: t.digest(ROOT / name) for name in SOURCES}}
    return queries, records, ranked, cat, checkpoint, config


def validate_record(value, query, record):
    sids = record['candidate_item_ids']; scores = value['candidate_tiger_scores']
    require_gt_free(value)
    t.require(value['sample_id'] == query['sample_id'] == record['sample_id']
              and value['index'] == record['index'] and value['candidate_sids'] == sids
              and value['candidate_tiger_ranks'] == candidate_ranks(sids, scores),
              'Scored candidate identity, coverage or rank differs')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'source-cache', 'top14', 'checkpoint', 'tiger-finished', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--candidate-micro-batch', type=int, default=256)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    t.require(args.cpu_threads > 0 and args.batch_size > 0 and args.candidate_micro_batch > 0,
              'Invalid CPU scoring budget')
    t.require(not os.environ.get('CUDA_VISIBLE_DEVICES'), 'Scorer must have no visible GPUs')
    torch.set_num_threads(args.cpu_threads)
    def stop(*_):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    with (out / 'score.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queries, records, ranked, cat, checkpoint, config = prepare(args)
        if (out / 'run_config.json').exists():
            t.require(t.read(out / 'run_config.json') == config, 'Scoring resume recipe changed')
        else: t.atomic(out / 'run_config.json', config)
        if (out / 'COMPLETE').exists():
            read_seal(out, 'score_manifest.json'); return
        path = out / 'predictions.jsonl'; count = 0; compared = 0; max_error = 0.
        if path.exists():
            t.require(args.resume, 'Existing score journal needs resume')
            with path.open('rb+') as handle:
                while True:
                    position = handle.tell(); line = handle.readline()
                    if not line: break
                    if not line.endswith(b'\n'):
                        handle.truncate(position); break
                    value = json.loads(line); validate_record(value, queries[count], records[count])
                    compared += value['beam_score_comparison_count']
                    max_error = max(max_error, value['beam_score_max_abs_error']); count += 1
        model = t.TIGER(t.ModelConfig(**checkpoint['config']['model']))
        model.load_state_dict(torch.load(Path(args.checkpoint) / 'model.pt', map_location='cpu', weights_only=True), strict=True)
        model.eval(); started = time.time()
        with path.open('ab') as stream:
            for start in range(count, len(queries), args.batch_size):
                if STOP:
                    t.atomic(out / 'STOPPED.json', {'status': 'STOPPED', 'completed': start}); return
                batch = queries[start:start + args.batch_size]
                pools = [row['candidate_item_ids'] for row in records[start:start + len(batch)]]
                scored = score_candidates(model, batch, pools, cat,
                                          candidate_micro_batch=args.candidate_micro_batch)
                for offset, (query, sids, scores) in enumerate(zip(batch, pools, scored)):
                    index = start + offset
                    natural = dict(zip(ranked[index]['candidate_sids'], ranked[index]['candidate_scores']))
                    errors = [abs(score - natural[sid]) for sid, score in zip(sids, scores) if sid in natural]
                    error = max(errors, default=0.)
                    t.require(error < 2e-4, f'Teacher-forced and original beam score differ: {error}')
                    value = {'sample_id': query['sample_id'], 'domain': query['domain'], 'index': index,
                        'candidate_sids': sids, 'candidate_tiger_scores': scores,
                        'candidate_tiger_ranks': candidate_ranks(sids, scores),
                        'beam_score_comparison_count': len(errors), 'beam_score_max_abs_error': error}
                    validate_record(value, query, records[index])
                    stream.write(canonical(value) + b'\n')
                    compared += len(errors); max_error = max(max_error, error)
                stream.flush(); os.fsync(stream.fileno())
                done = min(start + len(batch), len(queries)); elapsed = time.time() - started
                progress = {'status': 'RUNNING', 'domain': config['domain'], 'completed': done,
                    'n_questions': len(queries), 'new_rows_per_second': (done - count) / elapsed,
                    'beam_score_comparison_count': compared, 'beam_score_max_abs_error': max_error}
                t.atomic(out / 'status.json', progress); print(json.dumps(progress), flush=True)
        for name, sha in config['source_sha256'].items():
            t.require(t.digest(ROOT / name) == sha, 'Frozen candidate score source changed')
        t.atomic(out / 'score_manifest.json', {**config, 'schema': SCORE_SCHEMA, 'status': 'PASS',
            'beam_score_comparison_count': compared, 'beam_score_max_abs_error': max_error,
            'predictions_sha256': t.digest(path)})
        t.atomic(out / 'COMPLETE', {'status': 'PASS', 'n_questions': len(queries),
            'files_sha256': {name: t.digest(out / name) for name in
                             ('run_config.json', 'score_manifest.json', 'predictions.jsonl')}})


if __name__ == '__main__': main()
