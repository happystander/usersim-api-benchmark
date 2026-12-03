#!/usr/bin/env python3
"""Verify a real mid-epoch TIGER cursor survives two-to-three-rank migration."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
from decider_usersim import amazon_tiger as tiger
import amazon_tiger_four_gpu_runtime as migration


def run(fixture_proof, out):
    original = tiger.read(fixture_proof)
    tiger.require(original['status'] == 'PASS', 'Complete original migration CPU fixture is required')
    fixture = Path(original['work']); out = Path(out).resolve(); out.parent.mkdir(parents=True, exist_ok=True)
    pins = {**original['source_sha256'], 'scripts/check_amazon_tiger_partial_migration_cpu.py': tiger.digest(__file__)}
    def guard():
        tiger.require(all(tiger.digest(ROOT / name) == sha for name, sha in pins.items()), 'Partial migration source changed')
    work = Path(tempfile.mkdtemp(prefix='tiger_partial_world3_cpu_', dir=out.parent))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
        OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    stages = {}
    def command(script, args, stage, world):
        guard()
        cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={world}',
               str(ROOT / 'scripts' / script), *map(str, args)]
        with (work / (stage + '.log')).open('w') as log:
            completed = subprocess.run(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        tiger.require(completed.returncode == 0, 'Partial migration CPU stage failed: ' + str(work / (stage + '.log')))
        guard(); stages[stage] = {'status': 'PASS', 'command': cmd}
    recipe = ['--data', fixture / 'data', '--semantic', fixture / 'semantic', '--cpu', '--smoke',
        '--train-limit', 32, '--validation-limit', 2, '--global-batch', 16, '--min-epochs', 2, '--max-epochs', 3,
        '--eval-every-epochs', 1, '--hidden-dim', 16, '--num-heads', 2, '--head-dim', 8,
        '--feedforward-dim', 32, '--num-encoder-layers', 1, '--num-decoder-layers', 1,
        '--beam-size', 16, '--log-every', 1, '--workers', 0, '--save-every-updates', 1]
    old = work / 'original'; new = work / 'migrated'
    command('train_amazon_tiger.py', [*recipe, '--out', old, '--world-size', 2, '--stop-after-epoch', 2], 'old_world2', 2)
    source = old / 'checkpoints/epoch_001_step_000000003'
    best = old / 'checkpoints/epoch_001_step_000000002'
    source_identity = tiger.checkpoint_identity(source)
    tiger.require(source_identity['progress']['epoch'] == 1 and source_identity['progress']['next_batch'] == 1
        and source_identity['progress']['update'] == 3 and source_identity['progress']['queries_seen'] == 48,
        'Real original checkpoint must be partway through the second epoch')
    command('train_amazon_tiger_four_gpu.py', [*recipe, '--out', new, '--world-size', 3,
        '--migration-source-checkpoint', source, '--migration-best-checkpoint', best, '--resume', 'latest'], 'new_world3', 3)
    proof = migration.verify_migration(new)
    finished = tiger.read(new / 'FINISHED.json')
    tiger.require(finished['progress']['epoch'] == 3 and finished['progress']['next_batch'] == 0
        and finished['progress']['update'] == 6 and finished['progress']['queries_seen'] == 96
        and finished['progress']['tokens_seen'] == 480, 'Partial cursor migration duplicated or omitted training queries')
    resumed = []
    for rank in range(3):
        audit = tiger.read(new / f'resume_audit.rank{rank}.json')
        tiger.require(audit['status'] == 'PASS' and audit['progress'] == source_identity['progress']
            and audit['optimizer_restored'] and audit['rng_restored'], 'A rank resumed the wrong partial progress')
        resumed.append(audit)
    events = [json.loads(line) for line in (new / 'events.rank0.jsonl').read_text().splitlines()]
    updates = [row['update'] for row in events if row['event'] == 'train_progress']
    tiger.require(updates == [4, 5, 6], 'Migrated training repeated a completed global batch')
    result = {'status': 'PASS', 'gpu_started': False, 'world_size': 3, 'work': str(work),
        'original_partial_progress': source_identity['progress'], 'final_progress': finished['progress'],
        'actual_resumed_updates': updates, 'cursor_and_visit_counts_preserved': True,
        'stages': stages, 'rank_resume_audits': resumed, 'migration_audit': proof,
        'source_sha256': pins, 'fixture_proof_sha256': tiger.digest(fixture_proof)}
    guard(); tiger.atomic_json(out, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture-proof', required=True); parser.add_argument('--out', required=True)
    args = parser.parse_args()
    result = run(args.fixture_proof, args.out)
    print(json.dumps({'status': result['status'], 'actual_resumed_updates': result['actual_resumed_updates'], 'proof': args.out}))
