"""Launch only the owned current-host TIGER continuation controller."""
from __future__ import annotations
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import amazon_tiger_migrated_campaign_common as c
import run_amazon_tiger_decider_rerank_migrated as campaign


def process_identity(pid, *, proc_root=Path('/proc')):
    """An unrelated or reused PID is never considered ours and is never signalled."""
    if type(pid) is not int or pid <= 1:
        return None
    proc = Path(proc_root) / str(pid)
    try:
        if proc.stat().st_uid != os.getuid():
            return None
        argv = [part.decode() for part in (proc / 'cmdline').read_bytes().split(b'\0') if part]
        expected = str(c.ROOT / 'scripts/run_amazon_tiger_decider_rerank_migrated.py')
        if expected not in argv or (proc / 'cwd').resolve() != c.ROOT.resolve():
            return None
        fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return {'pid': pid, 'process_start_ticks': int(fields[19]), 'argv': argv}
    except (OSError, UnicodeError, ValueError, IndexError):
        return None


def owned_controller(pid, *, expected_start_ticks=None, proc_root=Path('/proc')):
    identity = process_identity(pid, proc_root=proc_root)
    return identity is not None and (expected_start_ticks is None
        or identity['process_start_ticks'] == expected_start_ticks)


def stop_started_controller(process, start_ticks):
    if process.poll() is not None:
        return
    c.require(owned_controller(process.pid, expected_start_ticks=start_ticks),
              'Refusing to signal a PID that is no longer the launched owned controller')
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        c.require(owned_controller(process.pid, expected_start_ticks=start_ticks), 'Controller identity changed before forced stop')
        try: os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        process.wait()


def main():
    c.OUT.mkdir(parents=True, exist_ok=True)
    with (c.OUT / 'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        campaign.verify_plan()
        if (c.OUT / 'COMPLETE').exists():
            c.verify_seal(c.OUT); print(json.dumps({'status': 'complete', 'out': str(c.OUT)})); return
        receipt_path = c.OUT / 'launch.json'
        previous = c.read(receipt_path) if receipt_path.exists() else None
        if previous and owned_controller(previous['pid'], expected_start_ticks=previous.get('process_start_ticks')):
            print(json.dumps({**previous, 'status': 'already_running'})); return
        c.require(not (c.OUT / 'control.json').exists(), 'An explicit stop request is still active')
        command = [str(c.PYTHON), '-B', str(c.ROOT / 'scripts/run_amazon_tiger_decider_rerank_migrated.py')]
        with (c.OUT / 'controller.log').open('a', buffering=1) as log:
            process = subprocess.Popen(command, cwd=c.ROOT, env=c.environment(), stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        identity = process_identity(process.pid)
        c.require(identity is not None, 'Launched controller identity could not be verified')
        start_ticks = identity['process_start_ticks']
        receipt = {'status': 'launched', 'time': c.now(), 'pid': process.pid,
            'process_start_ticks': start_ticks, 'command': command, 'physical_devices': list(c.DEVICES),
            'plan_sha256': c.digest(c.OUT / 'plan.json'), 'out': str(c.OUT)}
        try:
            if previous:
                c.atomic_json(c.OUT / f'launch.previous.{time.time_ns()}.json', previous)
            c.atomic_json(receipt_path, receipt)
            time.sleep(1)
            c.require(process.poll() is None and owned_controller(process.pid, expected_start_ticks=start_ticks),
                      'Controller exited at startup; inspect controller.log')
        except BaseException:
            stop_started_controller(process, start_ticks)
            raise
        print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__': main()
