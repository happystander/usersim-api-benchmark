#!/usr/bin/env python3
"""Run the real two-rank CPU CLI chain before sealing the queued TIGER source.

RQ-VAE fitting, exact epoch-boundary optimizer/RNG recovery, TIGER fitting,
retrieval and native packing are exercised with explicit smoke-only execution.
No GPU, actual user data, checkpoint under evaluation, or prior campaign is used.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
from decider_usersim import amazon_tiger as tiger
from decider_usersim.amazon_natural_rerank import NaturalRerankDataset, prediction_record, ranking_metrics
import build_amazon_tiger_natural_rerank as builder
import train_amazon_tiger as training

SOURCES = tuple(dict.fromkeys(('scripts/check_amazon_tiger_cpu_integration.py',
                              *training.SOURCES, *builder.SOURCES,
                              'vendor/decider/decider/prompt.py',
                              'tests/test_amazon_tiger.py')))


def require_sources(pins):
    for name, sha in pins.items(): tiger.require(tiger.digest(ROOT / name) == sha, 'CPU integration source changed: ' + name)


def resume_audit(directory, checkpoint, *, expected_path=None):
    """Recompute both saved rank RNG and optimizer state digests from CP1."""
    import torch
    identity = tiger.checkpoint_identity(checkpoint)
    payload = torch.load(Path(checkpoint) / 'training_state.pt', map_location='cpu', weights_only=False)
    saved_optimizer = tiger.state_digest(payload['optimizer'])
    result = []
    for rank in range(2):
        row = tiger.read(Path(directory) / f'resume_audit.rank{rank}.json')
        saved_rng = tiger.state_digest(payload['rng_by_rank'][rank])
        tiger.require(row['status'] == 'PASS' and row['optimizer_restored'] is True and row['rng_restored'] is True
                      and row['progress'] == identity['progress']
                      and Path(row['checkpoint']).resolve() == Path(expected_path or checkpoint).resolve()
                      and row['optimizer_state_sha256'] == row['checkpoint_optimizer_state_sha256'] == saved_optimizer
                      and row['rng_state_sha256'] == row['checkpoint_rng_state_sha256'] == saved_rng,
                      'Real CPU rank optimizer/RNG bytes differ from the archived checkpoint')
        result.append(row)
    tiger.require(result[0]['checkpoint'] == result[1]['checkpoint'], 'Ranks resumed different checkpoints')
    return result


def run(out):
    out = Path(out).resolve(); out.parent.mkdir(parents=True, exist_ok=True)
    source_sha256 = {name: tiger.digest(ROOT / name) for name in SOURCES}
    if out.exists():
        existing = tiger.read(out)
        if existing.get('status') == 'PASS' and existing.get('source_sha256') == source_sha256:
            require_sources(source_sha256)
            for name, sha in existing['evidence_sha256'].items(): tiger.require(tiger.digest(name) == sha, 'CPU integration evidence changed')
            return existing
        out.rename(out.with_name(out.name + '.previous.' + datetime.now().strftime('%Y%m%dT%H%M%S%f')))
    work = Path(tempfile.mkdtemp(prefix='tiger_cpu_two_rank_', dir=out.parent))
    spec = importlib.util.spec_from_file_location('tiger_fixture', ROOT / 'tests/test_amazon_tiger.py')
    fixture = importlib.util.module_from_spec(spec); spec.loader.exec_module(fixture)
    data, embeddings = fixture.make_tiger_fixture(work, num_items=32, history_length=221)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1')
    stage_results = {}
    def command(script, args, stage, *, two_rank=True):
        require_sources(source_sha256)
        prefix = [sys.executable]
        if two_rank: prefix += ['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2']
        cmd = [*prefix, str(ROOT / 'scripts' / script), *map(str, args)]
        with (work / (stage + '.log')).open('x') as log:
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        tiger.require(result.returncode == 0, 'CPU integration failed in ' + stage + '; inspect ' + str(work / (stage + '.log')))
        stage_results[stage] = {'status': 'PASS', 'command': cmd, 'returncode': result.returncode, 'world_size': 2 if two_rank else 1}

    semantic = work / 'semantic'
    rq_args = ['--data', data, '--embeddings', embeddings, '--out', semantic, '--cpu', '--smoke', '--world-size', 2,
               '--global-batch', 16, '--epochs', 2, '--codebook-size', 4, '--latent-dim', 8, '--log-every', 1,
               '--continuous-warmup-updates', 4]
    command('fit_semantics_amazon_tiger.py', [*rq_args, '--stop-after-warmup-updates', 2], 'rq_warmup_partial')
    warmup_checkpoint = Path((semantic / 'latest_checkpoint.txt').read_text().strip())
    warmup_archive = work / 'archive' / 'rq_warmup_step2_checkpoint'
    shutil.copytree(warmup_checkpoint, warmup_archive)
    warmup_progress = tiger.read(warmup_archive / 'progress.json')
    tiger.require(warmup_progress['phase'] == 'continuous_warmup' and warmup_progress['warmup_update'] == 2
                  and warmup_progress['epoch'] == warmup_progress['update'] == 0
                  and warmup_progress['quantizer_initialized'] is False,
                  'RQ smoke did not stop at the intended exact partial continuous warmup')
    command('fit_semantics_amazon_tiger.py', [*rq_args, '--resume', 'latest', '--stop-after-epoch', 1], 'rq_epoch1')
    warmup_resume = resume_audit(semantic, warmup_archive, expected_path=warmup_checkpoint)
    audit_archive = work / 'archive' / 'warmup_resume_audits'; audit_archive.mkdir()
    for rank in range(2): shutil.copy2(semantic / f'resume_audit.rank{rank}.json', audit_archive / f'resume_audit.rank{rank}.json')
    rq_checkpoint = Path((semantic / 'latest_checkpoint.txt').read_text().strip())
    rq_archive = work / 'archive' / 'rq_epoch1_checkpoint'
    shutil.copytree(rq_checkpoint, rq_archive)
    rq_progress = tiger.read(rq_archive / 'progress.json')
    tiger.require(rq_progress['epoch'] == 1 and rq_progress['update'] == 2 and rq_progress['items_seen'] == 32,
                  'RQ smoke first epoch did not visit every fitted item exactly once')
    tiger.require(rq_progress['warmup_update'] == 4 and rq_progress['quantizer_initialized'] is True
                  and rq_progress['phase'] == 'residual_quantization', 'RQ did not complete warmup and initialize its quantizer once')
    command('fit_semantics_amazon_tiger.py', [*rq_args, '--resume', 'latest'], 'rq_epoch2_resume')
    rq_resume = resume_audit(semantic, rq_archive, expected_path=rq_checkpoint)
    codes = tiger.load_semantics(semantic, tiger.load_corpus(data)['identity'])

    train = work / 'training'
    train_args = ['--data', data, '--semantic', semantic, '--out', train, '--cpu', '--smoke', '--world-size', 2,
                  '--train-limit', 32, '--validation-limit', 2, '--global-batch', 16, '--min-epochs', 2,
                  '--max-epochs', 2, '--eval-every-epochs', 1, '--hidden-dim', 16, '--num-heads', 2,
                  '--head-dim', 8, '--feedforward-dim', 32, '--num-encoder-layers', 1, '--num-decoder-layers', 1,
                  '--log-every', 1, '--workers', 0]
    command('train_amazon_tiger.py', [*train_args, '--stop-after-epoch', 1], 'train_epoch1')
    checkpoint = Path((train / 'latest_checkpoint.txt').read_text().strip())
    first = tiger.checkpoint_identity(checkpoint)
    tiger.require(first['progress']['epoch'] == 1 and first['progress']['update'] == 2 and first['progress']['queries_seen'] == 32,
                  'TIGER smoke first epoch did not visit every selected query exactly once')
    command('train_amazon_tiger.py', [*train_args, '--resume', 'latest'], 'train_epoch2_resume')
    train_resume = resume_audit(train, checkpoint)
    finished = tiger.read(train / 'FINISHED.json')
    tiger.require(finished['status'] == 'PASS' and finished['progress']['epoch'] == 2 and finished['progress']['update'] == 4
                  and finished['progress']['queries_seen'] == 64 and finished['progress']['tokens_seen'] == 320,
                  'Two complete TIGER smoke epochs did not preserve exact query/token coverage')
    corpus = tiger.load_corpus(data, training=True); all_queries = tiger.TrainingQueries(corpus['train'], codes)
    expected = sum(int((record['timestamps'][:-1] < record['timestamps'][1:]).sum()) for record in corpus['train'])
    tiger.require(len(all_queries) == expected == 440 and len(set(map(tuple, all_queries.specs.tolist()))) == expected,
                  'Full strict next-item dataset omitted or repeated queries')
    samplers = [tiger.BucketedDistributedSampler(all_queries.lengths, rank, 2, 16, 17) for rank in range(2)]
    draws = [list(sampler) for sampler in samplers]
    tiger.require(sorted(index for shard in draws for index in shard if index >= 0) == list(range(expected)),
                  'Production length-bucketed two-rank sampler changed full strict query coverage')
    events = [json.loads(line) for rank in range(2) for line in (train / f'events.rank{rank}.jsonl').read_text().splitlines()]
    tiger.require(any(row.get('max_encoder_tokens') == 801 for row in events), 'Smoke omitted full 200-item encoder context')

    ranked = work / 'ranked/test'
    command('rank_amazon_tiger.py', ['--data', data, '--semantic', semantic, '--checkpoint', finished['best_checkpoint'],
                                   '--out', ranked, '--split', 'test', '--cpu', '--smoke', '--world-size', 2,
                                   '--candidate-k', 10, '--beam-size', 16, '--batch-size', 1], 'rank_test')
    builder.verify_rankings([ranked / 'predictions.jsonl'], k=10, split='test')
    predictions = list(tiger.json_rows(ranked / 'predictions.jsonl'))
    queries = list(tiger.json_rows(data / 'queries_test.jsonl'))
    for row, query in zip(predictions, queries):
        tiger.require(row['sample_id'] == query['sample_id'] and row['candidate_item_ids']
                      and len(row['candidate_item_ids']) == len(set(row['candidate_item_ids'])) == 10
                      and not set(row['candidate_item_ids']) & set(query['history_item_ids']), 'TIGER inserted seen/duplicate items or omitted natural Top-10')

    raw = []
    labels = list(tiger.json_rows(data / 'test.jsonl'))
    for index, (query, label, record) in enumerate(zip(queries, labels, corpus['train'])):
        raw.append({'sample_id': query['sample_id'], 'domain': query['domain'], 'user_id': query['user_id'], 'split': 'test',
                    'target_item_id': label['raw_target_item_id'], 'target_source_id': 'independent-fixture-gt-' + str(index),
                    'target_timestamp': label['target_timestamp'], 'history_item_ids': query['history_item_ids'],
                    'history_timestamps': record['timestamps'].tolist(), 'history_ratings': [4.] * len(record['items'])})
    raw_path = work / 'raw_test.jsonl'; raw_path.write_text(''.join(json.dumps(row) + '\n' for row in raw))
    metadata = work / 'metadata.sqlite3'; database = sqlite3.connect(metadata)
    database.execute('CREATE TABLE metadata(domain TEXT,item_id TEXT,payload TEXT)')
    database.commit(); database.close()
    native, independent = work / 'native/test', work / 'labels/test'
    command('build_amazon_tiger_natural_rerank.py', ['--raw-history', raw_path, '--rankings', ranked / 'predictions.jsonl',
                 '--metadata-db', metadata, '--model', ROOT / 'data/models/decider_2b_v8', '--out', native,
                 '--labels-out', independent, '--split', 'test', '--k', 10, '--expected-rows', 2], 'build_native', two_rank=False)
    cache = NaturalRerankDataset(native)
    flip_path = work / 'raw_test_gt_flip.jsonl'
    flip_path.write_text(''.join(json.dumps({**row, 'target_item_id': 'COLD-' + row['sample_id']}) + '\n' for row in raw))
    native_flip, independent_flip = work / 'native_gt_flip/test', work / 'labels_gt_flip/test'
    command('build_amazon_tiger_natural_rerank.py', ['--raw-history', flip_path, '--rankings', ranked / 'predictions.jsonl',
                 '--metadata-db', metadata, '--model', ROOT / 'data/models/decider_2b_v8', '--out', native_flip,
                 '--labels-out', independent_flip, '--split', 'test', '--k', 10, '--expected-rows', 2], 'build_native_gt_flip', two_rank=False)
    flipped = NaturalRerankDataset(native_flip)
    for name in ('tokens.bin', 'records.jsonl', 'token_offsets.npy', 'lengths.npy', 'nopts.npy', 'slots.npy'):
        tiger.require(tiger.digest(native / name) == tiger.digest(native_flip / name), 'GT changed model-visible native inputs')
    dummy_probabilities = [prediction_record(row, [0.] * 10, [.1] * 10) for row in cache.rows]
    flip_labels = list(tiger.json_rows(independent_flip / 'labels.jsonl'))
    metrics = ranking_metrics(dummy_probabilities, flip_labels)
    tiger.require(metrics['overall']['n_questions'] == metrics['overall']['gt_absent_count'] == 2
                  and metrics['top10_recall_invariant'] and metrics['pool_recall_invariant'], 'Cold/absent GT was selected out or injected')

    require_sources(source_sha256)
    evidence = {str(path.resolve()): tiger.digest(path) for path in work.rglob('*') if path.is_file()}
    result = {'status': 'PASS', 'world_size': 2, 'physical_devices': [], 'gpu_started': False,
              'execution_host': socket.gethostname(), 'all_stages': stage_results,
              'source_sha256': source_sha256, 'evidence_sha256': evidence,
              'training_resume_exact': True, 'semantic_resume_exact': True, 'top10_gt_free': True,
              'continuous_warmup_partial_resume_exact': True, 'continuous_warmup_updates_fixture': 4,
              'train_query_coverage_verified': True,
              'full_fixture_legal_queries': expected, 'full_fixture_sampler_visits_each_query_once': True,
              'actual_smoke_training_queries_per_epoch': 32, 'actual_smoke_training_epochs': 2,
              'max_encoder_tokens_observed': 801, 'native_gt_flip_identical': True,
              'semantic_resume_audits': rq_resume, 'warmup_resume_audits': warmup_resume, 'training_resume_audits': train_resume,
              'semantic_code_statistics': {key: codes['config'].get(key) for key in ('num_items', 'collision_size', 'level_code_utilization')},
              'native_questions': len(cache), 'fixture_directory': str(work),
              'limitations': 'Synthetic content fixture and small backbone verify CLI/causality/recovery contracts; production GPU smoke and real recommendation metrics remain required.',
              'finished_at': datetime.now().astimezone().isoformat()}
    tiger.atomic_json(out, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/amazon_tiger_decider_rerank_20261014/preflight/tiger_cpu_two_rank.json')
    args = parser.parse_args(argv); result = run(args.out)
    print(json.dumps({'status': result['status'], 'world_size': 2, 'gpu_started': False, 'out': str(args.out.resolve())}))


if __name__ == '__main__': main()
