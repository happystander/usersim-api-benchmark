#!/usr/bin/env python3
"""Safely insert SASRec transfer evaluation without changing frozen experiments."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('scripts', 'src', 'vendor/decider')]
import run_sidreasoner_sasrec_tiger_rl_transfer as campaign
import handoff_sidreasoner_tiger_prior_c_extension as previous

base = campaign.base


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=str(campaign.DEFAULT_OUT))
    args = parser.parse_args(argv)
    out = Path(args.out).resolve()
    cfg = base.read(out / 'experiment_config.json')
    base.require(cfg['out'] == str(out), 'Handoff output identity changed')
    campaign.verify_transfer(cfg)
    validation = base.read(out / 'cpu_validation.json')
    base.require(validation.get('status') == 'PASS'
                 and validation.get('config_sha256') == base.sha256_file(out / 'experiment_config.json'),
                 'Frozen CPU validation is required before queue handoff')
    parent, extra = Path(cfg['parent_out']), Path(cfg['extension_out'])
    directory = out / 'handoff'
    directory.mkdir(parents=True, exist_ok=True)
    new_entry = ROOT / 'scripts/run_sidreasoner_sasrec_tiger_rl_transfer.py'
    old_entry = ROOT / 'scripts/run_sidreasoner_tiger_prior_c_extension.py'
    with (directory / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = base.read(parent / 'controller_launch.json')
        live = previous.identity(current['pid'])
        if live and str(new_entry) in live['argv']:
            previous.verify_controller(current, new_entry)
            base.require(current.get('transfer_config_sha256') == base.sha256_file(out / 'experiment_config.json'),
                         'A transfer controller is already using another configuration')
            print({'status': 'already_running', 'pid': current['pid']}, flush=True)
            return
        before_path = directory / 'before.json'
        if before_path.exists():
            before = base.read(before_path)
            base.require(before['transfer_config_sha256'] == base.sha256_file(out / 'experiment_config.json'),
                         'Handoff restart configuration differs')
            launch = before['launch']
        else:
            old = previous.verify_controller(current, old_entry)
            launch = current
            before = {'status': 'prepared', 'time': base.now(), 'launch': current, 'identity': old,
                      'transfer_config_sha256': base.sha256_file(out / 'experiment_config.json'),
                      'permanent_artifacts': {str(root): previous.sealed_markers(root) for root in (parent, extra)},
                      'previous_state': base.read(parent / 'status.json')}
            base.atomic_json(before_path, before)
        live = previous.identity(launch['pid'])
        if live and live.get('process_state') != 'Z':
            old = previous.verify_controller(launch, old_entry)
            fd = os.pidfd_open(old['pid'])
            try:
                previous.verify_controller(launch, old_entry)
                signal.pidfd_send_signal(fd, signal.SIGTERM)
            finally:
                os.close(fd)
            start = time.monotonic()
            while True:
                alive = previous.identity(old['pid'])
                if alive is None or alive.get('process_state') == 'Z':
                    break
                base.require(alive['start_ticks'] == old['start_ticks'], 'Original PID identity changed')
                base.require(time.monotonic() - start < 650, 'Original controller has not checkpointed and stopped')
                time.sleep(1)
        for root, evidence in before['permanent_artifacts'].items():
            previous.verify_preserved(root, evidence)
        campaign.verify_transfer(cfg)
        for root, prefix in ((parent, 'parent_'), (extra, 'extension_')):
            for name in ('controller_launch.json', 'status.json', 'STOPPED.json', 'FAILED.json'):
                path, archived = root / name, directory / (prefix + name)
                if path.exists() and not archived.exists():
                    archived.write_bytes(path.read_bytes())
                if path.exists() and name in ('STOPPED.json', 'FAILED.json'):
                    path.rename(directory / (prefix + name + '.archived.' + str(time.time_ns())))
        command = [str(base.PYTHON), '-B', str(new_entry), '--parent-out', str(parent),
                   '--extension-out', str(extra), '--out', str(out)]
        with (out / 'controller.log').open('a') as handle:
            process = subprocess.Popen(command, cwd=ROOT, env=base.environment(),
                                       stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        identity = previous.identity(process.pid)
        base.require(identity is not None, 'New transfer controller exited during launch')
        launch = {'status': 'started', 'time': base.now(), 'pid': process.pid,
                  'start_ticks': identity['start_ticks'], 'uid': os.getuid(), 'entrypoint': str(new_entry),
                  'out': str(parent), 'extension_out': str(extra), 'transfer_out': str(out),
                  'config_sha256': base.sha256_file(parent / 'experiment_config.json'),
                  'extension_config_sha256': base.sha256_file(extra / 'experiment_config.json'),
                  'transfer_config_sha256': base.sha256_file(out / 'experiment_config.json')}
        for root in (parent, extra, out):
            base.atomic_json(root / 'controller_launch.json', launch)
        base.atomic_json(directory / 'COMPLETE', {'status': 'PASS', 'time': base.now(),
                         'previous_controller_pid': before['launch']['pid'], 'new_controller_pid': process.pid,
                         'preserved_permanent_artifact_files': sum(len(v) for v in before['permanent_artifacts'].values()),
                         'files_sha256': {'before.json': base.sha256_file(before_path)}})
        print({'status': 'started', 'pid': process.pid, 'transfer_out': str(out)}, flush=True)


if __name__ == '__main__':
    main()
