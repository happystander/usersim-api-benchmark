#!/usr/bin/env python3
"""Exercise real two-to-three-rank optimizer resume and natural retrieval on CPU."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
import numpy as np
import torch
from decider_usersim import amazon_tiger as original
import amazon_tiger_four_gpu_runtime as migration


def run(out):
    out = Path(out).resolve(); out.parent.mkdir(parents=True, exist_ok=True)
    source_names = ('scripts/amazon_tiger_four_gpu_runtime.py', 'scripts/train_amazon_tiger_four_gpu.py',
        'scripts/rank_amazon_tiger_four_gpu.py', 'scripts/evaluate_decider_amazon_natural_rerank_four_gpu.py',
        'scripts/check_amazon_tiger_migrated_cpu.py')
    source_pins = {name: original.digest(ROOT / name) for name in source_names}
    def guard_sources():
        original.require(all(original.digest(ROOT / name) == sha for name, sha in source_pins.items()),
                         'Migration test source changed while the real CPU chain was running')
    work = Path(tempfile.mkdtemp(prefix='tiger_world3_cpu_', dir=out.parent))
    spec = importlib.util.spec_from_file_location('fixture', ROOT / 'tests/test_amazon_tiger.py')
    fixture = importlib.util.module_from_spec(spec); spec.loader.exec_module(fixture)
    data, _ = fixture.make_tiger_fixture(work, num_items=32, history_length=221)
    semantic = work / 'semantic'; semantic.mkdir()
    packed, _ = fixture.tiny_semantic(32, codebook_size=8)
    np.save(semantic / 'semantic_ids.npy', packed['ids'])
    original.atomic_json(semantic / 'semantic_config.json', packed['config'])
    original.atomic_json(semantic / 'semantic_manifest.json', {'status': 'PASS',
        'semantic_config': packed['config'], 'identity': {'data_identity': original.load_corpus(data)['identity']}})
    original.atomic_json(semantic / 'COMPLETE', {'status': 'PASS', 'schema': 'amazon_tiger_semantic_complete_v1',
        'semantic_manifest_sha256': original.digest(semantic / 'semantic_manifest.json'),
        'files_sha256': {name: original.digest(semantic / name) for name in ('semantic_ids.npy', 'semantic_config.json', 'semantic_manifest.json')}})
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
        OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    stages = {}
    def command(script, args, label, world):
        guard_sources()
        cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={world}',
               str(ROOT / 'scripts' / script), *map(str, args)]
        with (work / (label + '.log')).open('w') as log:
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        original.require(result.returncode == 0, 'CPU migration stage failed: ' + str(work / (label + '.log')))
        guard_sources()
        stages[label] = {'status': 'PASS', 'command': cmd, 'world_size': world}
    recipe = ['--data', data, '--semantic', semantic, '--cpu', '--smoke', '--train-limit', 32,
        '--validation-limit', 2, '--global-batch', 16, '--min-epochs', 2, '--max-epochs', 2,
        '--eval-every-epochs', 1, '--hidden-dim', 16, '--num-heads', 2, '--head-dim', 8,
        '--feedforward-dim', 32, '--num-encoder-layers', 1, '--num-decoder-layers', 1,
        '--beam-size', 16, '--log-every', 1, '--workers', 0]
    old = work / 'original_world2'
    command('train_amazon_tiger.py', [*recipe, '--out', old, '--world-size', 2, '--stop-after-epoch', 1], 'original_epoch1', 2)
    source = Path((old / 'latest_checkpoint.txt').read_text().strip())
    target = work / 'migrated_world3'
    command('train_amazon_tiger_four_gpu.py', [*recipe, '--out', target, '--world-size', 3,
        '--migration-source-checkpoint', source, '--migration-best-checkpoint', source, '--resume', 'latest'],
        'migrated_epoch2', 3)
    proof = migration.verify_migration(target)
    finished = original.read(target / 'FINISHED.json')
    original.require(finished['progress']['epoch'] == 2 and finished['progress']['update'] == 4
        and finished['progress']['queries_seen'] == 64 and finished['progress']['tokens_seen'] == 320,
        'World-size migration changed original global batch/query/epoch coverage')
    imported = original.read(target / 'migration.json')['imported_checkpoints']['original_latest_checkpoint']['target']
    state = torch.load(Path(imported['path']) / 'training_state.pt', map_location='cpu', weights_only=False)
    for rank in range(3):
        audit = original.read(target / f'resume_audit.rank{rank}.json')
        original.require(audit['optimizer_restored'] and audit['rng_restored']
            and audit['optimizer_state_sha256'] == original.state_digest(state['optimizer'])
            and audit['rng_state_sha256'] == original.state_digest(state['rng_by_rank'][rank]),
            'Migrated rank optimizer/RNG was not restored exactly from imported checkpoint')
    # Inspect the entire production-sized sampler, across many bucket boundaries,
    # including the non-divisible global256 / world3 case.
    lengths = np.asarray([1 + index % 220 for index in range(1903)])
    sampler_cases = []
    for world in (3, 4):
        for global_batch in (16, 256):
            for epoch in (0, 5):
                base = original.BucketedDistributedSampler(lengths, 0, 1, global_batch, 7); base.set_epoch(epoch)
                expected = list(base); shards = []
                for rank in range(world):
                    sampler = migration.BucketedDistributedSampler(lengths, rank, world, global_batch, 7)
                    sampler.set_epoch(epoch); shards.append(list(sampler))
                local_batch = (global_batch + world - 1) // world
                original.require(all(len(shard) == base.n_batches * local_batch for shard in shards), 'Unequal local shapes')
                rebuilt = []
                for batch in range(base.n_batches):
                    gathered = [shards[rank][batch * local_batch + offset]
                        for offset in range(local_batch) for rank in range(world)]
                    original.require(all(index == -1 for index in gathered[global_batch:]), 'Migration added a valid query')
                    rebuilt.extend(gathered[:global_batch])
                original.require(rebuilt == expected and sorted(index for index in rebuilt if index >= 0) == list(range(len(lengths))),
                    'Migration changed seeded global batch ordering or query coverage')
                sampler_cases.append({'world': world, 'global_batch': global_batch, 'epoch': epoch, 'status': 'PASS'})
    ranked = work / 'ranked'
    command('rank_amazon_tiger_four_gpu.py', ['--data', data, '--semantic', semantic,
        '--checkpoint', finished['best_checkpoint'], '--out', ranked, '--world-size', 3,
        '--cpu', '--smoke', '--beam-size', 16, '--batch-size', 1], 'natural_top10', 3)
    result = {'status': 'PASS', 'world_size': 3, 'gpu_started': False, 'work': str(work),
        'training_resume_exact_from_imported_checkpoint': True, 'optimizer_unchanged_across_migration': True,
        'original_global_batch_order_unchanged': True, 'full_query_coverage_unchanged': True,
        'future_training_bitwise_identical': False, 'max_history_items': 200,
        'stages': stages, 'sampler_cases': sampler_cases, 'migration_proof': proof,
        'ranking_complete_sha256': original.digest(ranked / 'COMPLETE'),
        'source_sha256': source_pins}
    guard_sources()
    original.atomic_json(out, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--out', required=True)
    args = parser.parse_args(); print(json.dumps(run(args.out)))
