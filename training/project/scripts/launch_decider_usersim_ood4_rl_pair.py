#!/usr/bin/env python3
"""Detach only the prepared, authorized four-GPU SFT/RL comparison controller."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess

from run_decider_usersim_ood4_rl_pair import OUT, PYTHON, ROOT, common, now, require


def main():
    proof = json.loads((OUT / 'preflight.json').read_text())
    require(proof['status'] == 'PASS' and proof['physical_devices'] == [0, 3, 6, 7], 'Prepare before launching')
    for path, expected in proof['source_sha256'].items():
        require(common.digest(path) == expected, 'Prepared source changed')
    command = [str(PYTHON), str(ROOT / 'scripts/run_decider_usersim_ood4_rl_pair.py')]
    with (OUT / 'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch = OUT / 'launch.json'
        if launch.exists():
            previous = json.loads(launch.read_text())
            process = Path('/proc') / str(previous['pid']) / 'cmdline'
            require(not process.exists() or str(command[1]).encode() not in process.read_bytes(), 'Controller is already alive')
        with (OUT / 'controller.log').open('a', buffering=1) as log:
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            try:
                record = {'pid': child.pid, 'command': command, 'launched_at': now(),
                          'preflight_sha256': common.digest(OUT / 'preflight.json'),
                          'launcher_sha256': common.digest(__file__), 'physical_devices': [0, 3, 6, 7]}
                common.atomic_json(launch, record)
            except BaseException:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                child.wait(timeout=45)
                raise
    print(json.dumps(record))


if __name__ == '__main__':
    main()
