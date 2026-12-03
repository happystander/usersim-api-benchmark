#!/usr/bin/env python3
"""Run frozen Stage3/Stage2/original-v8 MMLU comparisons on four GPUs."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_decider_latest_rating_ood import atomic_json, read, require_free_gpus, sha256
from run_decider_stage3_hist50_ood import now, stop_child
import evaluate_decider_benchmarks as evaluator

OUT = ROOT / 'runs/decider_stage3_mmlu_20261006'
OOD = ROOT / 'runs/decider_stage3_hist50_ood_20261006'
DATA = ROOT / 'data/processed/decider_general_benchmarks_v1/mmlu.jsonl'
DEVICES = (0, 3, 6, 7)
EVAL_SOURCES = ('scripts/evaluate_decider_benchmarks.py', 'src/decider_usersim/runtime.py',
                'vendor/decider/decider/prompt.py', 'vendor/decider/decider/model.py')
CONTROL_SOURCES = ('scripts/run_decider_stage3_mmlu.py', 'scripts/run_decider_stage3_hist50_ood.py',
                   'scripts/run_decider_latest_rating_ood.py')


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    prior = read(OOD / 'campaign.json')
    if read(OOD / 'COMPLETE')['status'] != 'PASS':
        raise ValueError('Expected the completed, fixed Stage3 checkpoint selection')
    rows, sources = evaluator.read_questions([DATA])
    if len(rows) != 14042 or {r['benchmark'] for r in rows} != {'mmlu'}:
        raise ValueError('Expected full official MMLU test')
    if len({r['subject'] for r in rows}) != 57 or any(len(r['options']) != 4 for r in rows):
        raise ValueError('Expected 57 MMLU subjects, each question with four options')
    if sha256(DATA) != 'fa92bf1126e06eeca7e73b75b6856220f46040f0608c3300cc60910c6bcc1db4':
        raise ValueError('Historical audited MMLU data changed')
    if any(r['metadata'].get('overlap_with_auxiliary_train_10k') is not False for r in rows):
        raise ValueError('MMLU auxiliary training overlap audit is missing or positive')
    model = Path(prior['model'])
    base, _ = evaluator.model_identity(model, None, ROOT / 'configs/decider_model_lock.json')
    queue = []
    for original in prior['queue']:
        _, identity = evaluator.model_identity(model, original['adapter'], ROOT / 'configs/decider_model_lock.json')
        if identity['files_sha256'] != original['adapter_files_sha256']:
            raise ValueError('Previously selected checkpoint changed')
        queue.append(dict(original, directory=str(OUT / original['label'])))
    queue.append({'label': 'base_zero_shot', 'role': 'base_zero_shot', 'step': 0,
                  'display_name': 'Original v8 zero-shot', 'adapter': None,
                  'adapter_files_sha256': {}, 'directory': str(OUT / 'base_zero_shot')})
    evidence = [OOD / 'campaign.json', OOD / 'COMPLETE',
                ROOT / 'results/decider_general_benchmark_data_independent_audit.json',
                DATA.parent / 'manifest.json', DATA.parent / 'COMPLETE']
    config = {'schema_version': 1, 'experiment': 'stage3_mmlu_20261006',
              'model': str(model), 'base_files_sha256': base['files_sha256'],
              'model_lock_sha256': base['model_lock_sha256'],
              'data': str(DATA), 'data_sha256': sha256(DATA),
              'data_manifest_sha256': sha256(DATA.with_suffix('.manifest.json')),
              'sources': sources, 'n_questions': 14042, 'n_subjects': 57,
              'physical_devices': list(DEVICES), 'world_size': 4,
              'max_length': 8192, 'micro_max_rows': 128, 'micro_max_tokens': 65536,
              'protocol': evaluator.PROTOCOL, 'queue': queue,
              'source_sha256': {n: sha256(ROOT / n) for n in EVAL_SOURCES},
              'campaign_code_sha256': {n: sha256(ROOT / n) for n in CONTROL_SOURCES},
              'evidence_sha256': {str(p): sha256(p) for p in evidence},
              'checkpoint_selection': prior['checkpoint_selection'],
              'baseline_equivalence': prior['baseline_equivalence'],
              'training_resume': False, 'all_models_fresh_inference': True,
              'report_policy': 'Separate CPU report and immutable canonical append after inference'}
    path = OUT / 'campaign.json'
    if path.exists() and read(path) != config:
        raise ValueError('Existing frozen campaign differs')
    atomic_json(path, config)
    print(json.dumps({'status': 'PASS', 'n_questions': len(rows), 'queue': [s['label'] for s in queue]}))


def verify(config, full=False):
    if config['physical_devices'] != list(DEVICES) or config['world_size'] != 4:
        raise ValueError('Four-GPU scope changed')
    for group in ('source_sha256', 'campaign_code_sha256'):
        for name, value in config[group].items():
            if sha256(ROOT / name) != value:
                raise ValueError('Frozen source changed: ' + name)
    for name, value in config['evidence_sha256'].items():
        if sha256(name) != value:
            raise ValueError('Frozen evidence changed: ' + name)
    for name, value in config['checkpoint_selection']['validation_files_sha256'].items():
        if sha256(name) != value:
            raise ValueError('Heldout selection evidence changed')
    if sha256(DATA) != config['data_sha256'] or sha256(DATA.with_suffix('.manifest.json')) != config['data_manifest_sha256']:
        raise ValueError('Fixed MMLU data changed')
    if sha256(ROOT / 'configs/decider_model_lock.json') != config['model_lock_sha256']:
        raise ValueError('Base model lock changed')
    for spec in config['queue']:
        for name, value in spec['adapter_files_sha256'].items():
            if sha256(Path(spec['adapter']) / name) != value:
                raise ValueError('Requested checkpoint changed')
    if full:
        for name, value in config['base_files_sha256'].items():
            if sha256(Path(config['model']) / name) != value:
                raise ValueError('Base model changed')


def command(config, spec):
    out = Path(spec['directory'])
    cmd = [str(ROOT / '.venv-decider/bin/torchrun'), '--standalone', '--nproc_per_node=4',
           str(ROOT / 'scripts/evaluate_decider_benchmarks.py'), '--model', config['model'],
           '--data', config['data'], '--out', str(out), '--max-length', str(config['max_length']),
           '--micro-max-rows', str(config['micro_max_rows']),
           '--micro-max-tokens', str(config['micro_max_tokens']), '--log-every', '500']
    if spec['adapter']:
        cmd += ['--adapter', spec['adapter']]
    if (out / 'run_config.json').exists():
        cmd += ['--resume']
    return cmd


def run():
    config = read(OUT / 'campaign.json'); verify(config, full=True)
    stop = [False]
    def request_stop(*_): stop[0] = True
    signal.signal(signal.SIGTERM, request_stop); signal.signal(signal.SIGINT, request_stop)
    def status(state, **extra):
        atomic_json(OUT / 'status.json', {'state': state, 'pid': os.getpid(), 'updated_at': now(), **extra})
    owns_controller = False
    try:
        with ExitStack() as stack:
            for p in [OUT / 'controller.lock', ROOT / 'logs/runs/kev_gpu0_7.lock', ROOT / 'logs/runs/decider_gpu5_6.lock']:
                f = stack.enter_context(p.open('a')); fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if p == OUT / 'controller.lock': owns_controller = True
            if (OUT / 'INFERENCE_COMPLETE').exists():
                for spec in config['queue']:
                    d = Path(spec['directory']); done = read(d / 'COMPLETE')
                    for name, value in done['files_sha256'].items():
                        if sha256(d / name) != value: raise ValueError('Completed results changed')
                return
            atomic_json(OUT / 'gpu_snapshot_before.json', require_free_gpus(DEVICES))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='0,3,6,7', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                       OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', NCCL_IB_DISABLE='1', NCCL_P2P_DISABLE='1',
                       PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                       PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider'))
            for spec in config['queue']:
                if stop[0] or (OUT / 'STOP').exists(): status('stopped'); return
                verify(config); cmd = command(config, spec)
                with (OUT / (spec['label'] + '.log')).open('a') as log:
                    child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        atomic_json(OUT / (spec['label'] + '_launch.json'),
                                    {'pid': child.pid, 'argv': cmd, 'physical_devices': list(DEVICES), 'started_at': now()})
                        status('evaluating', current=spec['label'], child_pid=child.pid)
                        while child.poll() is None:
                            if stop[0] or (OUT / 'STOP').exists():
                                stop_child(child); status('stopped', current=spec['label']); return
                            time.sleep(1)
                        if child.returncode: raise RuntimeError(f"{spec['label']} returned {child.returncode}")
                    finally:
                        stop_child(child)
                d = Path(spec['directory']); done = read(d / 'COMPLETE')
                if done['n_questions'] != 14042: raise ValueError('Incomplete MMLU coverage')
                for name, value in done['files_sha256'].items():
                    if sha256(d / name) != value: raise ValueError('Incomplete result seal')
                status('checkpoint_complete', current=spec['label'])
            atomic_json(OUT / 'INFERENCE_COMPLETE', {'status': 'PASS', 'completed_at': now(),
                        'campaign_sha256': sha256(OUT / 'campaign.json'), 'n_questions_per_model': 14042,
                        'models': [s['label'] for s in config['queue']]})
            status('inference_complete', report='pending CPU audit and canonical append')
    except BaseException as error:
        if owns_controller: status('failed', exception=str(error), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    prepare() if args.prepare else run()
