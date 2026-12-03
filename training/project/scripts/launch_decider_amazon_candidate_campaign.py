#!/usr/bin/env python3
"""Detach the frozen two-card Amazon candidate experiment, after CPU audits."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess

from run_decider_amazon_candidate_campaign import OUT, PYTHON, ROOT, common, environment, now, require, verify_plan


def main():
    plan = verify_plan()
    require(plan['physical_devices'] == [6, 7] and plan['n_train'] == 50000,
            'Wrong authorized two-card experiment')
    os.environ['CUDA_VISIBLE_DEVICES'] = '6,7'
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 2,
            'The two authorized CUDA devices must be visible')
    command = [str(PYTHON), str(ROOT / 'scripts/run_decider_amazon_candidate_campaign.py')]
    with (OUT / 'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = OUT / 'launch.json'
        if path.exists():
            previous = json.loads(path.read_text())
            process = Path('/proc') / str(previous['pid']) / 'cmdline'
            require(not process.exists() or str(command[1]).encode() not in process.read_bytes(),
                    'The campaign controller is already running')
        with (OUT / 'controller.log').open('a', buffering=1) as log:
            child = subprocess.Popen(command, cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                record = {'pid': child.pid, 'command': command, 'launched_at': now(),
                          'campaign_plan_sha256': common.digest(OUT / 'campaign_plan.json'),
                          'launcher_sha256': common.digest(__file__), 'physical_devices': [6, 7]}
                common.atomic_json(path, record)
            except BaseException:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
                raise
    print(json.dumps(record))


if __name__ == '__main__':
    main()
