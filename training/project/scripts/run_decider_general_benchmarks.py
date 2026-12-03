#!/usr/bin/env python3
"""Run the paused LoRA checkpoint first, then the released base on identical data."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def atomic_json(path, value):
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-run', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--data', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    args.training_run = args.training_run.resolve()
    args.adapter = args.adapter.resolve()
    args.model = args.model.resolve()
    args.data = [p.resolve() for p in args.data]
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    evaluator = ROOT / 'scripts/evaluate_decider_benchmarks.py'
    torchrun = ROOT / '.venv-decider/bin/torchrun'
    progress = json.loads((args.adapter / 'progress.json').read_text())
    stopped = json.loads((args.training_run / 'STOPPED.json').read_text())
    control = json.loads((args.training_run / 'control.json').read_text())
    if (not (args.adapter / 'COMPLETE').exists()
            or stopped['progress'] != progress
            or Path(stopped['checkpoint']).resolve() != args.adapter
            or control.get('action') != 'save_and_stop'):
        raise RuntimeError('Training must be safely paused at the requested complete checkpoint')
    if (args.out / 'COMPLETE').exists():
        raise RuntimeError('This campaign already completed')
    lock_path = ROOT / 'logs/runs/kev_gpu0_7.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu_lines = subprocess.check_output([
            'nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader,nounits'
        ], text=True).splitlines()
        gpu_ids = {row.split(',')[1].strip() for row in gpu_lines
                   if row.split(',')[0].strip() in ('0', '7')}
        if len(gpu_ids) != 2:
            raise RuntimeError('Physical GPUs 0 and 7 were not both found')
        compute = subprocess.check_output([
            'nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'
        ], text=True).splitlines()
        if any(row.split(',')[0].strip() in gpu_ids for row in compute):
            raise RuntimeError('GPU 0 or 7 has a compute process; refusing to compete with it')
        hashed_paths = args.data + [evaluator, Path(__file__).resolve(),
                                   args.adapter / 'adapter_model.safetensors',
                                   args.adapter / 'adapter_config.json',
                                   args.adapter / 'progress.json']
        config = {
            'model': str(args.model), 'adapter': str(args.adapter),
            'training_run': str(args.training_run), 'progress': progress,
            'data_in_execution_order': [str(p) for p in args.data],
            'physical_gpus': [0, 7], 'order': ['trained', 'base'],
            'training_after_evaluation': 'remain_paused',
            'sha256': {str(p): sha256(p) for p in hashed_paths},
        }
        config_path = args.out / 'campaign.json'
        if config_path.exists():
            if not args.resume or json.loads(config_path.read_text()) != config:
                raise RuntimeError('Existing campaign requires explicit resume with identical inputs/code')
        else:
            atomic_json(config_path, config)
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES='0,7', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                   TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider'))

        def status(stage, **kwargs):
            value = {'time': datetime.now().astimezone().isoformat(), 'pid': os.getpid(),
                     'stage': stage, 'training_status': 'paused', **kwargs}
            atomic_json(args.out / 'status.json', value)
            print(json.dumps(value, ensure_ascii=False), flush=True)

        status('ready', update=progress['update'])
        try:
            for label in ('trained', 'base'):
                output = args.out / label
                # The original model cannot start until the full trained suite is complete.
                if label == 'base' and not (args.out / 'trained/COMPLETE').exists():
                    raise RuntimeError('Trained model evaluation did not commit COMPLETE')
                command = [str(torchrun), '--standalone', '--nproc_per_node=2', str(evaluator),
                           '--model', str(args.model), '--data', *map(str, args.data),
                           '--out', str(output), '--micro-max-rows', '128',
                           '--micro-max-tokens', '65536', '--max-length', '8192']
                if label == 'trained':
                    command.extend(['--adapter', str(args.adapter)])
                if args.resume and (output / 'run_config.json').exists():
                    command.append('--resume')
                status(label + '_running', command=command, output=str(output))
                with (args.out / (label + '.log')).open('a') as log:
                    subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
                if not (output / 'COMPLETE').exists():
                    raise RuntimeError(label + ' exited without a complete result')
                status(label + '_complete', output=str(output))
            # Evaluation has no authority to clear the user's pause request.
            if json.loads((args.training_run / 'control.json').read_text()) != control:
                raise RuntimeError('Training control changed during the evaluation campaign')
            status('complete', update=progress['update'])
            atomic_json(args.out / 'COMPLETE', {'completed_at': datetime.now().astimezone().isoformat()})
        except BaseException as error:
            status('failed', error=repr(error))
            raise


if __name__ == '__main__':
    main()
