#!/usr/bin/env python3
"""Identity-checked, resumable handoff to the all-C epoch-four controller."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('scripts', 'src', 'vendor/decider')]
import run_sidreasoner_tiger_prior_c_extension as extension

base = extension.base


def identity(pid):
    proc = Path('/proc') / str(pid)
    try:
        raw = (proc / 'stat').read_text()
        fields = raw.rsplit(')', 1)[1].split()
        return {'pid': pid, 'uid': proc.stat().st_uid, 'start_ticks': int(fields[19]),
                'process_state': fields[0], 'cwd': str((proc / 'cwd').resolve()),
                'argv': (proc / 'cmdline').read_bytes().decode().strip('\0').split('\0')}
    except (FileNotFoundError, ProcessLookupError):
        return None


def verify_controller(launch, entrypoint):
    pid = launch['pid']
    found = identity(pid)
    base.require(found is not None and found['uid'] == os.getuid()
                 and found['start_ticks'] == launch['start_ticks']
                 and found['cwd'] == str(ROOT) and str(entrypoint) in found['argv'],
                 'Controller process identity differs; no signal sent')
    return found


def sealed_markers(parent):
    """Bind permanent checkpoint and sealed-result payloads, not only markers.

    Rotating recovery checkpoints are deliberately excluded: a graceful stop
    may replace those while retaining every epoch endpoint and initialization.
    """
    parent = Path(parent).resolve()
    result = {}
    for p in sorted(parent.rglob('COMPLETE')):
        if p.is_file():
            if p.parent.name.startswith('.'):
                continue
            if p.parent.parent.name == 'checkpoints':
                progress = base.read(p.parent / 'progress.json')
                if not progress.get('epoch_endpoint') and progress.get('update') != 0:
                    continue
            result[str(p.relative_to(parent))] = base.sha256_file(p)
            marker = base.read(p)
            for name, expected in marker.get('files_sha256', {}).items():
                payload = (p.parent / name).resolve()
                base.require(payload.is_relative_to(parent) and payload.is_file(),
                             'Unsafe sealed payload path: ' + str(payload))
                base.require(base.sha256_file(payload) == expected,
                             'Previously sealed payload already changed: ' + str(payload))
                result[str(payload.relative_to(parent))] = expected
    return result


def verify_preserved(parent, markers):
    for name, expected in markers.items():
        path = (Path(parent) / name).resolve()
        base.require(path.is_relative_to(Path(parent).resolve()) and base.sha256_file(path) == expected,
                     'Previously complete artifact changed during handoff: ' + name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-out', default=str(base.DEFAULT_OUT))
    parser.add_argument('--out', default=str(extension.DEFAULT_OUT))
    args = parser.parse_args(argv)
    parent, out = Path(args.parent_out).resolve(), Path(args.out).resolve()
    config = base.read(out / 'experiment_config.json')
    base.require(config['parent_out'] == str(parent) and config['out'] == str(out), 'Handoff configuration path changed')
    extension.verify_extension(config)
    validation = base.read(out / 'cpu_validation.json')
    base.require(validation.get('status') == 'PASS'
                 and validation.get('config_sha256') == base.sha256_file(out / 'experiment_config.json'),
                 'Frozen CPU validation is required before handoff')
    directory = out / 'handoff'
    directory.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (directory / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch = base.read(parent / 'controller_launch.json')
        entrypoint = ROOT / 'scripts/run_sidreasoner_tiger_prior_c_extension.py'
        found = identity(launch['pid'])
        if found and str(entrypoint) in found['argv']:
            verify_controller(launch, entrypoint)
            base.require(launch.get('extension_config_sha256') == base.sha256_file(out / 'experiment_config.json'),
                         'An extension controller uses another configuration')
            print(json.dumps({'status': 'already_running', 'pid': launch['pid']}), flush=True)
            return
        before_path = directory / 'before.json'
        if before_path.exists():
            before = base.read(before_path)
            base.require(before.get('extension_config_sha256') == base.sha256_file(out / 'experiment_config.json'),
                         'Handoff resume uses another configuration')
            # If the original identity still lives, it is the only allowed
            # signal target. A dead original may safely proceed to relaunch.
            launch = before['launch']
            found = identity(launch['pid'])
        else:
            old = verify_controller(launch, recovery_entrypoint())
            before = {'status': 'prepared', 'time': base.now(), 'launch': launch, 'identity': old,
                      'extension_config_sha256': base.sha256_file(out / 'experiment_config.json'),
                      'complete_markers_sha256': sealed_markers(parent),
                      'parent_state': base.read(parent / 'status.json')}
            base.atomic_json(before_path, before)
        if found and found.get('process_state') != 'Z':
            old = verify_controller(launch, recovery_entrypoint())
            # An open pidfd cannot accidentally refer to a recycled PID.
            descriptor = os.pidfd_open(old['pid'])
            try:
                verify_controller(launch, recovery_entrypoint())
                signal.pidfd_send_signal(descriptor, signal.SIGTERM)
            finally:
                os.close(descriptor)
            start = time.monotonic()
            while True:
                live = identity(old['pid'])
                if live is None or live.get('process_state') == 'Z':
                    break
                base.require(live['start_ticks'] == old['start_ticks'], 'Old PID changed while waiting')
                base.require(time.monotonic() - start < 650, 'Original controller has not checkpointed and stopped')
                time.sleep(1)
        verify_preserved(parent, before['complete_markers_sha256'])
        extension.verify_extension(config)
        for name in ('controller_launch.json', 'status.json', 'STOPPED.json', 'FAILED.json'):
            source = parent / name
            target = directory / ('previous_' + name)
            if source.exists() and not target.exists():
                target.write_bytes(source.read_bytes())
            if source.exists() and name in ('STOPPED.json', 'FAILED.json'):
                source.rename(directory / (name + '.archived.' + str(time.time_ns())))
        logfile = out / 'controller.log'
        command = [str(base.PYTHON), '-B', str(entrypoint), '--parent-out', str(parent), '--out', str(out)]
        with logfile.open('a') as handle:
            child = subprocess.Popen(command, cwd=ROOT, env=base.environment(),
                                     stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        new_identity = identity(child.pid)
        base.require(new_identity is not None, 'Extension controller exited during launch')
        new_launch = {'status': 'started', 'time': base.now(), 'pid': child.pid,
                      'start_ticks': new_identity['start_ticks'], 'uid': os.getuid(),
                      'entrypoint': str(entrypoint), 'out': str(parent), 'extension_out': str(out),
                      'config_sha256': base.sha256_file(parent / 'experiment_config.json'),
                      'extension_config_sha256': base.sha256_file(out / 'experiment_config.json'),
                      'source_sha256': config['source_sha256']}
        base.atomic_json(out / 'controller_launch.json', new_launch)
        base.atomic_json(parent / 'controller_launch.json', new_launch)
        base.atomic_json(directory / 'COMPLETE', {'status': 'PASS', 'time': base.now(),
                         'previous_controller_pid': launch['pid'], 'new_controller_pid': child.pid,
                         'preserved_artifact_files': len(before['complete_markers_sha256']),
                         'files_sha256': {'before.json': base.sha256_file(before_path)}})
        print(json.dumps(new_launch), flush=True)


def recovery_entrypoint():
    return ROOT / 'scripts/resume_sidreasoner_tiger_prior_experiment.py'


if __name__ == '__main__':
    main()
