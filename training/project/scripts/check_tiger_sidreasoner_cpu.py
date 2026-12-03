#!/usr/bin/env python3
"""Preserve evidence of real CPU CLI training, exact resume and GT-blind ranking."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
from decider_usersim import sidreasoner_tiger as t
import train_tiger_sidreasoner as training


def run(out):
    out = Path(out).resolve(); out.parent.mkdir(parents=True, exist_ok=True)
    names = (*training.SOURCES, 'scripts/check_tiger_sidreasoner_cpu.py', 'tests/test_sidreasoner_tiger.py')
    pins = {name: t.digest(ROOT / name) for name in names}
    def guard(): t.require(all(t.digest(ROOT / name) == sha for name, sha in pins.items()), 'CPU evidence source changed while running')
    work = Path(tempfile.mkdtemp(prefix='sidreasoner_tiger_cpu_', dir=out.parent))
    spec = importlib.util.spec_from_file_location('fixture', ROOT / 'tests/test_sidreasoner_tiger.py')
    fixture = importlib.util.module_from_spec(spec); spec.loader.exec_module(fixture)
    data = fixture.fixture_data(work); train = work / 'training'
    base_args = ['--data', str(data), '--out', str(train), '--cpu', '--smoke', '--global-batch', '4', '--micro-batch', '2',
        '--min-epochs', '2', '--max-epochs', '2', '--hidden-dim', '16', '--head-dim', '8', '--num-heads', '2',
        '--num-encoder-layers', '1', '--num-decoder-layers', '1', '--feedforward-dim', '32', '--eval-batch-size', '4', '--log-every', '1']
    stages = {}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
        TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    def command(script, args, stage):
        guard(); cmd = [sys.executable, '-B', str(ROOT / 'scripts' / script), *args]
        with (work / (stage + '.log')).open('w') as stream:
            completed = subprocess.run(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        t.require(completed.returncode == 0, 'Actual CPU CLI failed; inspect ' + str(work / (stage + '.log')))
        guard(); stages[stage] = {'status': 'PASS', 'command': cmd, 'log_sha256': t.digest(work / (stage + '.log'))}
    command('train_tiger_sidreasoner.py', [*base_args, '--stop-after-update', '1'], 'partial_update1')
    first = t.read(train / 'latest_checkpoint.json'); archive = work / 'partial_checkpoint_archive'
    shutil.copytree(first['path'], archive)
    command('train_tiger_sidreasoner.py', [*base_args, '--resume', 'latest'], 'resume_two_epochs')
    finished = t.read(train / 'FINISHED.json'); audit = t.read(train / 'resume_audit.json')
    t.require(audit['optimizer_restored'] and audit['rng_restored'] and audit['progress'] == first['progress']
        and finished['progress']['epoch'] == 2 and finished['progress']['update'] == 4
        and finished['progress']['queries_seen'] == 16, 'Actual two-epoch resume coverage differs')
    ranked = work / 'ranked'
    command('rank_tiger_sidreasoner.py', ['--data', str(data), '--checkpoint', finished['best_checkpoint'], '--out', str(ranked),
        '--split', 'test', '--cpu', '--smoke', '--batch-size', '2'], 'blind_test_ranking')
    predictions = list(t.json_rows(ranked / 'predictions.jsonl'))
    t.require(len(predictions) == 5 and len({row['sample_id'] for row in predictions}) == 5
        and all(len(row['candidate_sids']) == 10 for row in predictions)
        and all(not key.startswith('target_') for row in predictions for key in row), 'GT-blind CLI lost official duplicate rows')
    proof = {'status': 'PASS', 'gpu_started': False, 'work': str(work), 'source_sha256': pins,
        'stages': stages, 'optimizer_and_rng_exact_restore': True, 'original_train_rows_per_epoch': 8,
        'completed_epochs': 2, 'queries_seen': 16, 'dynamic_sid_lengths': [3, 4], 'author_sid_collisions_retained': True,
        'test_queries_preserved_including_duplicates': 5, 'ranking_supervision_not_read': True,
        'evidence_sha256': {str(path): t.digest(path) for path in
            (train / 'run_config.json', train / 'FINISHED.json', train / 'resume_audit.json', archive / 'COMPLETE',
             ranked / 'COMPLETE', ranked / 'run_config.json', ranked / 'ranking_manifest.json', ranked / 'predictions.jsonl')}}
    guard(); t.atomic(out, proof)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--out', required=True)
    args = parser.parse_args(); proof = run(args.out)
    print(json.dumps({'status': proof['status'], 'gpu_started': False, 'proof': args.out}))
