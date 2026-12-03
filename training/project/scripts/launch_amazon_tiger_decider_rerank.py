"""Start a CPU controller which waits for SASRec and Decider evaluation to finish."""
from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import time

import amazon_tiger_campaign_common as c
import run_amazon_tiger_decider_rerank as campaign


def main():
    c.OUT.mkdir(parents=True, exist_ok=True)
    with (c.OUT / 'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        campaign.verify_plan()
        if (c.OUT / 'COMPLETE').exists():
            c.verify_seal(c.OUT)
            print(json.dumps({'status': 'complete', 'out': str(c.OUT)}))
            return
        receipt_path = c.OUT / 'launch.json'
        if receipt_path.exists() and c.owned_controller(c.read(receipt_path)['pid']):
            print(json.dumps({'status': 'already_running', **c.read(receipt_path)}))
            return
        c.require(not (c.OUT / 'control.json').exists(), 'A stop request is still active')
        command = [str(c.PYTHON), str(c.ROOT / 'scripts/run_amazon_tiger_decider_rerank.py')]
        with (c.OUT / 'controller.log').open('a', buffering=1) as log:
            process = subprocess.Popen(command, cwd=c.ROOT, env=c.environment(), stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        receipt = {'status': 'launched', 'time': c.now(), 'pid': process.pid, 'command': command,
                   'physical_devices': list(c.DEVICES), 'plan_sha256': c.digest(c.OUT / 'plan.json'),
                   'wait_for_complete': str(c.PREVIOUS / 'COMPLETE')}
        try:
            c.atomic_json(receipt_path, receipt)
            time.sleep(1)
            c.require(process.poll() is None, 'Controller exited at startup; inspect its own controller.log')
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise
        print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
