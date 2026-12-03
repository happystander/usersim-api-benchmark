#!/usr/bin/env python3
"""GT-blind full-catalog SID beam ranking from the completed validation-best TIGER."""
from __future__ import annotations
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import torch
from decider_usersim import sidreasoner_tiger as t
import train_tiger_sidreasoner as training
SOURCES = training.SOURCES
STOP = False


def validate_prediction(row, query, cat, checkpoint, k):
    require = t.require
    sids, scores, groups = row['candidate_sids'], row['candidate_scores'], row['candidate_item_groups']
    require(all(row[key] == value for key, value in query.items())
        and len(sids) == len(scores) == len(groups) == k and len(sids) == len(set(sids))
        and all(sid in cat['sid_items'] for sid in sids)
        and groups == [cat['sid_items'][sid] for sid in sids]
        and all(isinstance(score, (float, int)) and math.isfinite(score) for score in scores)
        and row['checkpoint_sha256'] == checkpoint['files_sha256']['model.pt'], 'Changed or invalid SID prediction')


def restore_journal(path, queries, cat, checkpoint, k, repair=False):
    if not path.exists(): return 0
    count = 0
    with path.open('r+b' if repair else 'rb') as handle:
        while True:
            position = handle.tell(); line = handle.readline()
            if not line: break
            if not line.endswith(b'\n'):
                t.require(repair, 'Incomplete sealed prediction line')
                handle.truncate(position); handle.flush(); os.fsync(handle.fileno()); break
            t.require(count < len(queries), 'Too many or duplicate SID predictions')
            row = json.loads(line); t.require(row['index'] == count, 'Prediction journal has a gap or duplicate index')
            validate_prediction(row, queries[count], cat, checkpoint, k); count += 1
    return count


def rank(args):
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    with (out / 'ranking.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest, cat, identity = t.load_data(args.data, ('queries_' + args.split + '.jsonl',))
        queries = list(t.json_rows(Path(args.data) / ('queries_' + args.split + '.jsonl')))
        for row in queries: t.validate_row(row, cat, labeled=False)
        t.require(len(queries) == manifest['counts'][args.split]
            and len({row['sample_id'] for row in queries}) == len(queries), 'A released query was omitted or deduplicated')
        checkpoint = t.checkpoint_identity(args.checkpoint); config = checkpoint['config']
        t.require(config['schema'] == 'sidreasoner_tiger_training_v1' and config['data_identity'] == identity
            and config['source_sha256'] == training.sources() and (args.smoke or config['smoke'] is False),
            'The checkpoint binds another dataset/source or smoke run')
        finished_path = Path(config['out']) / 'FINISHED.json'
        if not args.allow_incomplete:
            finished = t.read(finished_path)
            t.require(finished['status'] == 'PASS' and finished['test_used_for_selection'] is False
                and Path(finished['best_checkpoint']).resolve() == Path(checkpoint['path'])
                and finished['best_checkpoint_complete_sha256'] == checkpoint['complete_sha256'],
                'Only the completed validation-selected best checkpoint may enter official ranking')
        t.require(out != Path(args.data).resolve() and not out.is_relative_to(Path(args.data).resolve())
            and not out.is_relative_to(Path(config['out']).resolve()), 'Ranking output overlaps immutable data/training')
        run_config = {'schema': 'sidreasoner_tiger_rank_config_v1', 'data_identity': identity, 'checkpoint': checkpoint,
            'domain': manifest['domain'], 'split': args.split, 'n_questions': len(queries), 'k': args.k,
            'queries_sha256': t.digest(Path(args.data) / ('queries_' + args.split + '.jsonl')),
            'beam_size': args.beam_size, 'length_penalty': 0., 'full_catalog': True, 'seen_filter': False,
            'metric_supervision_not_read': True, 'gt_injection': False, 'source_sha256': training.sources(),
            'batch_size': args.batch_size, 'cpu': args.cpu, 'device': args.device, 'smoke': args.smoke}
        config_path = out / 'run_config.json'
        if config_path.exists(): t.require(t.read(config_path) == run_config, 'Ranking resume configuration differs')
        else: t.atomic(config_path, run_config)
        if (out / 'COMPLETE').exists():
            marker = t.read(out / 'COMPLETE')
            t.require(marker['status'] == 'PASS', 'Invalid ranking completion')
            for name, sha in marker['files_sha256'].items(): t.require(t.digest(out / name) == sha, 'Completed ranking changed')
            return
        if args.prepare_only: print(json.dumps({'status': 'PASS', 'n_questions': len(queries), 'gpu_started': False})); return
        if args.cpu:
            t.require(args.smoke, 'CPU ranking is only for explicit smoke'); torch.set_num_threads(2); device = torch.device('cpu')
        else:
            t.require(args.device in (3, 6, 7) and os.environ.get('CUDA_VISIBLE_DEVICES') == str(args.device), 'Wrong single-GPU ranking placement')
            torch.cuda.set_device(0); device = torch.device('cuda', 0)
        model = t.TIGER(t.ModelConfig(**config['model'])).to(device)
        model.load_state_dict(torch.load(Path(args.checkpoint) / 'model.pt', map_location='cpu', weights_only=True), strict=True); model.eval()
        path = out / 'predictions.jsonl'
        t.require(args.resume or not path.exists(), 'An existing journal requires --resume')
        count = restore_journal(path, queries, cat, checkpoint, args.k, repair=args.resume)
        if args.resume and (out / 'STOPPED.json').exists():
            (out / 'STOPPED.json').rename(out / ('STOPPED.previous.' + str(time.time_ns()) + '.json'))
        with path.open('ab') as handle:
            for start in range(count, len(queries), args.batch_size):
                if STOP:
                    t.atomic(out / 'STOPPED.json', {'status': 'STOPPED', 'completed': start}); return
                batch = queries[start:start + args.batch_size]
                predictions = t.predict(model, batch, cat, beam_size=args.beam_size, k=args.k)
                for offset, (query, prediction) in enumerate(zip(batch, predictions)):
                    record = {**query, **prediction, 'index': start + offset,
                        'checkpoint_sha256': checkpoint['files_sha256']['model.pt']}
                    validate_prediction(record, query, cat, checkpoint, args.k)
                    handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) .encode() + b'\n')
                handle.flush(); os.fsync(handle.fileno())
                print(json.dumps({'event': 'ranking_progress', 'completed': min(start + args.batch_size, len(queries)),
                                  'n_questions': len(queries), 'domain': manifest['domain'], 'split': args.split}), flush=True)
        t.require(restore_journal(path, queries, cat, checkpoint, args.k) == len(queries), 'Official ranking omitted a row')
        training.guard(config)
        rank_manifest = {**run_config, 'schema': 'sidreasoner_tiger_rank_v1', 'status': 'PASS',
            'predictions_sha256': t.digest(path), 'collision_policy': 'Each author SID is one option; retain all item aliases sorted lexically by physical item-ID string'}
        t.atomic(out / 'ranking_manifest.json', rank_manifest)
        t.atomic(out / 'COMPLETE', {'status': 'PASS', 'n_questions': len(queries),
            'files_sha256': {name: t.digest(out / name) for name in ('run_config.json', 'ranking_manifest.json', 'predictions.jsonl')}})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'checkpoint', 'out'): parser.add_argument('--' + name, required=True)
    parser.add_argument('--split', choices=('train', 'validation', 'test'), default='test')
    parser.add_argument('--device', type=int, default=3); parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--k', type=int, default=10); parser.add_argument('--beam-size', type=int, default=10)
    for name in ('cpu', 'smoke', 'resume', 'prepare-only', 'allow-incomplete'): parser.add_argument('--' + name, action='store_true')
    args = parser.parse_args(argv)
    t.require(0 < args.k <= args.beam_size and args.batch_size > 0
        and (args.smoke or (args.k == args.beam_size == 10 and not args.allow_incomplete)), 'Invalid official SID ranking recipe')
    def stopped(*_):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, stopped); signal.signal(signal.SIGINT, stopped)
    rank(args)


if __name__ == '__main__': main()
