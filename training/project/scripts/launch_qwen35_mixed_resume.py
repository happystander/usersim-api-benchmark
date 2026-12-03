#!/usr/bin/env python3
"""Launch the audited existing four-GPU campaign outside the restricted sandbox."""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import subprocess

import run_qwen35_mixed_experiment as campaign


def main():
    out = campaign.OUT
    revision = out / 'revisions/20261005_tokenizer_nfc_recovery'
    with (out / 'manual_resume.lock').open('a') as launch_lock:
        fcntl.flock(launch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = campaign.read(out / 'outer_campaign.json')
        audit = campaign.read(revision / 'recovery_audit.json')
        campaign.require(audit.get('status') == 'READY_FOR_HOST_LAUNCH', 'Recovery is not prepared')
        campaign.require(audit['new_outer_config_sha256'] == campaign.sha(out / 'outer_campaign.json')
                         and audit['soft_run_config_sha256'] == campaign.sha(out / 'teacher_soft/run_config.json')
                         and audit['input_preflight_sha256'] == campaign.sha(out / 'teacher_soft_input_preflight.json'),
                         'Reviewed recovery inputs changed')
        campaign.verify(config)
        campaign.require(config['physical_gpus'] == [0, 3, 6, 7]
                         and config['tensor_parallel_size'] == 4, 'Unexpected GPU selection')
        campaign.require_teacher_input_preflight(config)
        with (out / 'outer_controller.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior_launch = out / 'recovery_launch_20261005_nfc.json'
        if prior_launch.exists():
            pid = campaign.read(prior_launch)['pid']
            path = Path(f'/proc/{pid}/cmdline')
            campaign.require(not path.exists() or b'run_qwen35_mixed_experiment.py' not in path.read_bytes(),
                             'This recovery controller is already running')
        command = [str(campaign.PYTHON), str(campaign.ROOT / 'scripts/run_qwen35_mixed_experiment.py'), '--run']
        with (out / 'outer_console.log').open('ab', buffering=0) as log:
            process = subprocess.Popen(command, cwd=campaign.ROOT, env=campaign.environment(),
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        launch = {'time': campaign.now(), 'pid': process.pid, 'argv': command,
                  'config_sha256': campaign.sha(out / 'outer_campaign.json'),
                  'revision': str(revision), 'physical_gpus': [0, 3, 6, 7]}
        campaign.atomic(prior_launch, launch)
        print(launch, flush=True)


if __name__ == '__main__':
    main()
