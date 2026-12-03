#!/usr/bin/env python3
"""Predict using only the checkpoint selected on source validation NLL.

This bridge reads sealed training artifacts and unlabeled inputs. Scoring is a
separate process, after predictions are frozen. It does not import a GT sidecar.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def selected_checkpoint(run):
    run = Path(run).resolve()
    complete = json.loads((run / 'COMPLETE').read_text())
    require(complete.get('status') == 'PASS' and complete.get('production_result_eligible'),
            'Need a completed production training run')
    for relative, expected in complete['files_sha256'].items():
        path = (run / relative).resolve()
        require(path.is_relative_to(run) and sha(path) == expected,
                'Changed training artifact: ' + relative)
    reports = []
    paths = sorted(run.glob('validation_epoch*.json'))
    sealed_reports = {name for name in complete['files_sha256']
                      if name.startswith('validation_epoch') and name.endswith('.json')}
    require({p.name for p in paths} == sealed_reports, 'Unsealed/missing validation report')
    for path in paths:
        epoch = int(path.stem.removeprefix('validation_epoch'))
        value = json.loads(path.read_text())['mean_task_nll']
        require(type(value) in (int, float) and math.isfinite(value), 'Nonfinite validation NLL')
        reports.append((value, epoch))
    require(reports, 'No source validation reports')
    _, epoch = min(reports)
    checkpoint = run / 'checkpoints' / f'epoch{epoch}'
    require(checkpoint == Path(complete['best_checkpoint']).resolve()
            == Path((run / 'best_checkpoint.txt').read_text().strip()).resolve(),
            'Checkpoint does not match fixed validation-only selection rule')
    return checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    checkpoint = selected_checkpoint(args.run_dir)
    config = json.loads((args.run_dir/'config.json').read_text())
    require(config['schema'] == 'source_multitask_categorical_response_training_v1' and
            config['architecture'] in ('mmoe','ple'), 'Need an authentic MMoE/PLE response run')
    ready = json.loads((args.inputs.parent / 'READY.json').read_text())
    require(Path(ready['inputs']['path']).resolve() == args.inputs.resolve()
            and ready['inputs']['sha256'] == sha(args.inputs)
            and ready['inputs']['bytes'] == args.inputs.stat().st_size,
            'Changed/unsealed held-out input')
    trainer = Path(__file__).resolve().with_name('train_response_mtl_baselines.py')
    subprocess.run([sys.executable, str(trainer), 'predict', '--checkpoint', str(checkpoint),
                    '--inputs', str(args.inputs.resolve()), '--output', str(args.output.resolve()),
                    '--batch-size', str(args.batch_size), '--device', args.device], check=True)


if __name__ == '__main__':
    main()
