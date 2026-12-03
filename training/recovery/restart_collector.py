#!/usr/bin/env python3
"""Restart the frozen CPU collector only after an actual live full-queue recovery.

This does not start, stop, search for or inspect GPU jobs. A failed preflight
leaves the prior collector receipts untouched. Old runtime files are archived
by content hash; no scientific aggregate, source or model file is removed.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_FILES = ('EXIT.json', 'EVENTS.jsonl', 'PROCESS.json', 'STATUS.json',
                 'LAUNCH.json', 'READY_RUNNING.json', 'REMOTE_WATCHER.stderr',
                 'collector.log', 'COLLECTED_EPOCHS.json')
METADATA_FILES = ('CONTROLLER_STARTED.json', 'FAILED.json')
RECOVERY_RESULTS = ('RESTART_READY.json', 'RESTART_FAILED.json')
READY_STATE = 'WAITING_REGISTERED_INOTIFY_AND_PIDFD_EVENTS'
IDENTITY_KEYS = ('pid', 'uid', 'start_ticks')


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def require(value, message):
    if not value: raise ValueError(message)
def now(): return datetime.now().astimezone().isoformat()
def atomic(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    temp.replace(path)


def identity(pid):
    proc = Path('/proc') / str(pid)
    fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
    return {'pid': pid, 'uid': proc.stat().st_uid, 'start_ticks': int(fields[19]),
            'state': fields[0]}


def alive(saved):
    try:
        actual = identity(int(saved['pid']))
    except (FileNotFoundError, ProcessLookupError):
        return False
    return all(saved[k] == actual[k] for k in ('pid', 'uid', 'start_ticks')) and actual['state'] not in ('Z', 'X')


def validate_remote(payload, expected):
    require(payload['config_sha256'] == expected, 'Remote campaign config differs')
    receipt, actual = payload['controller'], payload['actual_process']
    require(receipt['config_sha256'] == expected, 'Controller/config binding differs')
    require(receipt.get('collection_full_campaign') is True,
            'Full16-endpoint collector requires an explicit full-queue controller')
    require(actual['state'] not in ('Z', 'X') and
            all(receipt[k] == actual[k] for k in ('pid', 'uid', 'start_ticks')),
            'Registered remote controller is not alive with the same identity')
    require(not payload['failure_exists'] and not payload['final_exists'],
            'Do not start a watcher on a terminal campaign')
    require(re.fullmatch('[0-9a-f]{64}', receipt.get('transport_config_sha256', '')),
            'Explicit transport identity missing')
    return receipt


REMOTE_PROBE = r'''
import hashlib,json,sys
from pathlib import Path
r=Path(sys.argv[1]); c=json.loads((r/'CONTROLLER_STARTED.json').read_text())
p=Path('/proc')/str(c['pid']); f=(p/'stat').read_text().rsplit(')',1)[1].split()
print(json.dumps({'config_sha256':hashlib.sha256((r/'experiment_config.json').read_bytes()).hexdigest(),
'controller':c,'actual_process':{'pid':c['pid'],'uid':p.stat().st_uid,'start_ticks':int(f[19]),'state':f[0]},
'failure_exists':(r/'FAILED.json').exists(),'final_exists':(r/'COMPLETE.json').exists()}))
'''


def probe(args):
    command = ['ssh', '-S', args.control_socket, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
               args.remote, 'python3', '-', shlex.quote(str(ROOT))]
    result = subprocess.run(command, input=REMOTE_PROBE, capture_output=True, text=True, timeout=30)
    require(result.returncode == 0, 'Remote controller preflight failed: ' + result.stderr[-1500:])
    payload = json.loads(result.stdout)
    validate_remote(payload, args.expected_config_sha256)
    return payload


def archive_runtime(campaign, destination):
    """Call only under the restart lock after live-controller validation."""
    require(not destination.exists(), 'Archive already exists')
    files = [campaign / 'collection' / name for name in RUNTIME_FILES]
    files += [campaign / 'remote_results' / name for name in METADATA_FILES]
    files += [campaign / 'recovery_20261202' / name for name in RECOVERY_RESULTS]
    existing = [p for p in files if p.exists()]
    require(all(p.is_file() and not p.is_symlink() for p in existing), 'Unexpected runtime artifact type')
    pins = {str(p.relative_to(campaign)): sha(p) for p in existing}
    destination.mkdir(parents=True)
    atomic(destination / 'MANIFEST.json', {'at': now(), 'status': 'PRESERVED_PRIOR_ATTEMPT',
                                         'files_sha256': pins})
    for p in existing:
        relative = p.relative_to(campaign)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        require(sha(p) == pins[str(relative)], 'Runtime file changed during archive')
        p.rename(target)
        require(sha(target) == pins[str(relative)], 'Archive hash changed')
    return pins


def await_readiness(child, spawned, expected_controller, expected_config, area, seconds=45):
    """Bounded local-only handshake; never accept a different remote PID lifetime."""
    require(0 < seconds <= 45, 'Readiness deadline must be at most45 seconds')
    deadline = time.monotonic() + seconds
    area = Path(area)
    while True:
        require(child.poll() is None, 'New collector exited before verified readiness')
        process_path, status_path = area / 'PROCESS.json', area / 'STATUS.json'
        if process_path.exists():
            process = read(process_path)
            require(all(process.get(key) == spawned[key] for key in IDENTITY_KEYS),
                    'Collector PROCESS identity differs from the launched child')
            require(process.get('expected_config_sha256') == expected_config,
                    'Collector PROCESS/config binding differs')
            if status_path.exists():
                status = read(status_path)
                if status.get('status') == READY_STATE:
                    controller = status.get('controller', {})
                    require(all(controller.get(key) == expected_controller[key] for key in IDENTITY_KEYS),
                            'Watcher bound a different remote controller PID lifetime')
                    require(alive(spawned), 'Collector process identity changed during readiness')
                    return {'status': status, 'process': process, 'observed_at': now(),
                            'timeout_seconds': seconds, 'local_files_only': True}
                require(status.get('status') not in ('FAIL_PRESERVED_NO_RESTART',
                        'COMPLETE_ALL16_EPOCHS_AND_FINAL_VERIFIED'),
                        'Collector reached a terminal state before verified readiness')
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Collector did not register the expected watcher within45 seconds')
        time.sleep(min(0.1, remaining))


def interrupt_owned_collector(child, spawned):
    """SIGINT only this launch's same-UID/PID/start-time collector, never its group."""
    if child is None:
        return {'status': 'NOT_LAUNCHED', 'signal_sent': False}
    if spawned is None:
        return {'status': 'REFUSED_NO_SPAWN_IDENTITY', 'signal_sent': False}
    if not hasattr(os, 'pidfd_open') or not hasattr(signal, 'pidfd_send_signal'):
        return {'status': 'REFUSED_NO_PIDFD_SIGNAL_SUPPORT', 'signal_sent': False}
    descriptor = None
    try:
        descriptor = os.pidfd_open(child.pid, 0)
        actual = identity(child.pid)
    except (FileNotFoundError, ProcessLookupError):
        if descriptor is not None: os.close(descriptor)
        return {'status': 'ALREADY_EXITED', 'signal_sent': False}
    except OSError as error:
        if descriptor is not None: os.close(descriptor)
        return {'status': 'REFUSED_IDENTITY_UNREADABLE', 'signal_sent': False, 'error': repr(error)}
    if actual['uid'] != os.getuid() or not all(actual[key] == spawned[key] for key in IDENTITY_KEYS):
        os.close(descriptor)
        return {'status': 'REFUSED_PROCESS_IDENTITY_CHANGED', 'signal_sent': False,
                'expected': spawned, 'actual': actual}
    if actual['state'] in ('Z', 'X'):
        os.close(descriptor)
        return {'status': 'ALREADY_EXITED', 'signal_sent': False}
    try:
        # The pidfd pins the checked process lifetime even if its numeric PID
        # is reused after the UID/start-time check and before this syscall.
        signal.pidfd_send_signal(descriptor, signal.SIGINT)
    except ProcessLookupError:
        return {'status': 'EXITED_BEFORE_SIGNAL', 'signal_sent': False}
    except OSError as error:
        return {'status': 'SIGINT_FAILED', 'signal_sent': False, 'error': repr(error)}
    finally:
        os.close(descriptor)
    # The frozen collector's finally block terminates only its own SSH client.
    # No SIGKILL fallback and no remote/controller/training signal is permitted.
    try:
        code = child.wait(timeout=25)
        return {'status': 'SIGINT_SENT_COLLECTOR_EXITED', 'signal_sent': True,
                'exit_code': code, 'target_pid': child.pid, 'process_group_signalled': False}
    except subprocess.TimeoutExpired:
        return {'status': 'SIGINT_SENT_COLLECTOR_NOT_YET_EXITED', 'signal_sent': True,
                'target_pid': child.pid, 'process_group_signalled': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--remote', default='lyq@10.249.42.159')
    parser.add_argument('--control-socket', required=True)
    parser.add_argument('--expected-config-sha256', required=True)
    parser.add_argument('--controller-pid', type=int, required=True)
    parser.add_argument('--timeout-seconds', type=int, default=30 * 86400)
    parser.add_argument('--launch', action='store_true')
    args = parser.parse_args(argv)
    require(re.fullmatch('[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+', args.remote), 'Invalid remote target')
    require(re.fullmatch('[0-9a-f]{64}', args.expected_config_sha256), 'Invalid config fingerprint')
    require(0 < args.timeout_seconds <= 30 * 86400, 'Invalid finite collector deadline')
    require(sha(ROOT / 'experiment_config.json') == args.expected_config_sha256, 'Local config differs')
    area = ROOT / 'collection'
    prepared = read(area / 'PREPARED.json')
    require(all(sha(area / name) == pin for name, pin in prepared['source_sha256'].items()),
            'Frozen collector source changed')
    with (ROOT / 'recovery_20261202/collector_restart.lock').open('a') as recovery_lock:
        fcntl.flock(recovery_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (area / 'collector.lock').open('a') as old_lock:
            fcntl.flock(old_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (area / 'PROCESS.json').exists():
                require(not alive(read(area / 'PROCESS.json')), 'Previous collector is still live')
            evidence = probe(args)
            require(evidence['controller']['pid'] == args.controller_pid, 'Unexpected remote controller PID')
            atomic(ROOT / 'recovery_20261202/COLLECTOR_PREFLIGHT.json',
                   {'at': now(), 'status': 'PASS_LIVE_FULL_QUEUE', 'launch_requested': args.launch,
                    'remote': args.remote, 'evidence': evidence, 'GPU_queries': 0})
            if not args.launch:
                print(json.dumps({'status': 'PREPARED_NOT_LAUNCHED', 'controller_pid': args.controller_pid}))
                return
            label = datetime.now().strftime('%Y%m%dT%H%M%S') + '_' + str(os.getpid())
            destination = ROOT / 'recovery_20261202/collector_attempts' / label
            archive_runtime(ROOT, destination)
        # Release the actual collector lock before the new child acquires it.
        command = [sys.executable, '-B', str(area / 'collect.py'), 'run', '--campaign', str(ROOT),
                   '--remote', args.remote, '--remote-campaign', str(ROOT),
                   '--control-socket', args.control_socket, '--expected-config-sha256', args.expected_config_sha256,
                   '--timeout-seconds', str(args.timeout_seconds)]
        child = None
        spawned = None
        receipt = {'at': now(), 'status': 'CHILD_LAUNCHED_NOT_YET_EVENT_READY',
                   'command': command, 'archive': str(destination),
                   'remote_controller': evidence['controller'], 'GPU_queries': 0,
                   'restart_helper_sha256': sha(__file__)}
        try:
            with (area / 'collector.log').open('ab', buffering=0) as stream:
                child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                         start_new_session=True, cwd=area)
            spawned = identity(child.pid)
            require(spawned['uid'] == os.getuid(), 'Launched collector UID differs')
            receipt['process'] = spawned
            atomic(area / 'LAUNCH.json', receipt)
            handshake = await_readiness(child, spawned, evidence['controller'],
                                        args.expected_config_sha256, area)
            ready = {**receipt, 'at': now(), 'status': 'READY_RUNNING_VERIFIED',
                     'readiness': handshake, 'full_campaign_watcher': True}
            atomic(area / 'READY_RUNNING.json', ready)
            atomic(ROOT / 'recovery_20261202/RESTART_READY.json', ready)
            print(json.dumps(ready, ensure_ascii=False))
        except BaseException as error:
            cleanup = interrupt_owned_collector(child, spawned)
            failure = {**receipt, 'at': now(), 'status': 'FAIL_NOT_READY',
                       'error': repr(error), 'cleanup': cleanup,
                       'remote_or_training_signals': False, 'full_campaign_watcher_verified': False}
            atomic(ROOT / 'recovery_20261202/RESTART_FAILED.json', failure)
            raise


if __name__ == '__main__':
    main()
