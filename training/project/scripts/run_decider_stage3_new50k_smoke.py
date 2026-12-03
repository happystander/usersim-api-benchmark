#!/usr/bin/env python3
"""Run the fresh50k trainer's small real four-GPU integration check."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from run_decider_stage3_new50k_campaign import ROOT, trainer_command, atomic, close_owned_child
from run_decider_latest_rating_ood import require_free_gpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    out = ROOT / 'runs/decider_stage3_new50k_smoke_20261006'
    out.mkdir(parents=True, exist_ok=True)
    phase = 'resume' if args.resume else 'initial'
    if (out / 'run_config.json').exists() != args.resume:
        raise ValueError('Use --resume exactly when the smoke run already exists')
    cmd = trainer_command(args.resume)
    cmd[cmd.index('--out') + 1] = str(out)
    cmd[cmd.index('--log-every') + 1] = '1'
    cmd += ['--smoke', '--train-limit', '96', '--validation-limit', '16', '--max-updates', '2']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0,3,6,7', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
               NCCL_IB_DISABLE='1', NCCL_P2P_DISABLE='1',
               PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider'))
    with ExitStack() as stack:
        for path in (out / 'controller.lock', ROOT / 'logs/runs/kev_gpu0_7.lock', ROOT / 'logs/runs/decider_gpu5_6.lock'):
            lock = stack.enter_context(path.open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic(out / (phase + '_gpu_snapshot.json'), require_free_gpus((0, 3, 6, 7)))
        log = stack.enter_context((out / (phase + '_torchrun.log')).open('a', buffering=1))
        start = time.monotonic()
        child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        # The helper uses its module OUT for a stop request; bind it to this owned smoke run.
        import run_decider_stage3_new50k_campaign as campaign
        campaign.OUT = out
        stack.callback(close_owned_child, child)
        atomic(out / (phase + '_launch.json'), {'pid': child.pid, 'command': cmd,
               'physical_devices': [0, 3, 6, 7], 'started_at': datetime.now().astimezone().isoformat()})
        code = child.wait()
        result = {'returncode': code, 'elapsed_s': time.monotonic() - start,
                  'finished_at': datetime.now().astimezone().isoformat()}
        atomic(out / (phase + '_exit.json'), result)
        print(json.dumps(result), flush=True)
        if code:
            raise SystemExit(code)


if __name__ == '__main__':
    main()
