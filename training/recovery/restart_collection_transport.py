#!/usr/bin/env python3
"""Attach the frozen full-campaign collector through explicit local/NS transport."""
from __future__ import annotations
import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys

import restart_collector as reuse
import collect_transport as transport

ROOT = reuse.ROOT
HERE = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--connection-config', required=True)
    parser.add_argument('--connection-sha256', required=True)
    parser.add_argument('--expected-config-sha256', required=True)
    parser.add_argument('--controller-pid', type=int, required=True)
    parser.add_argument('--timeout-seconds', type=int, default=30 * 86400)
    parser.add_argument('--launch', action='store_true')
    args = parser.parse_args(argv)
    reuse.require(re.fullmatch('[0-9a-f]{64}', args.expected_config_sha256), 'Invalid experiment hash')
    reuse.require(0 < args.timeout_seconds <= 30 * 86400, 'Invalid finite collection deadline')
    reuse.require(reuse.sha(args.connection_config) == args.connection_sha256, 'Transport spec changed')
    reuse.require(reuse.sha(ROOT / 'experiment_config.json') == args.expected_config_sha256, 'Local experiment changed')
    spec = transport.validate_spec(reuse.read(args.connection_config))
    area = ROOT / 'collection'
    pins = reuse.read(area / 'PREPARED.json')['source_sha256']
    reuse.require(all(reuse.sha(area / name) == value for name, value in pins.items()), 'Frozen collector sources changed')
    with (HERE / 'collector_restart.lock').open('a') as recovery_lock:
        fcntl.flock(recovery_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (area / 'collector.lock').open('a') as prior_lock:
            fcntl.flock(prior_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (area / 'PROCESS.json').exists():
                reuse.require(not reuse.alive(reuse.read(area / 'PROCESS.json')), 'Previous collector still alive')
            evidence = transport.controller_probe(spec)
            controller = reuse.validate_remote(evidence, args.expected_config_sha256)
            reuse.require(controller['pid'] == args.controller_pid, 'Unexpected GPU controller identity')
            reuse.atomic(HERE / 'COLLECTION_TRANSPORT_PREFLIGHT.json', {
                'status': 'PASS_LIVE_FULL_CAMPAIGN', 'at': reuse.now(), 'evidence': evidence,
                'transport': spec, 'launch_requested': args.launch, 'GPU_queries': 0})
            if not args.launch:
                print('PASS_PREPARED_NOT_LAUNCHED')
                return
            label = datetime.now().strftime('%Y%m%dT%H%M%S') + '_' + str(os.getpid())
            archive = HERE / 'collector_attempts' / label
            reuse.archive_runtime(ROOT, archive)
            previous = area / 'COLLECTION_TRANSPORT.json'
            if previous.exists():
                reuse.require(previous.is_file() and not previous.is_symlink(), 'Unsafe previous transport receipt')
                target = archive / 'collection/COLLECTION_TRANSPORT.json'
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(previous.read_bytes())
                reuse.require(reuse.sha(target) == reuse.sha(previous), 'Previous transport archive differs')
                reuse.atomic(archive / 'EXTRA_COLLECTION_TRANSPORT.json',
                             {'files_sha256': {'collection/COLLECTION_TRANSPORT.json': reuse.sha(target)}})
        command = [sys.executable, '-B', str(HERE / 'collect_transport.py'),
                   '--connection-config', args.connection_config, '--connection-sha256', args.connection_sha256,
                   '--expected-config-sha256', args.expected_config_sha256,
                   '--timeout-seconds', str(args.timeout_seconds)]
        child, spawned = None, None
        record = {'at': reuse.now(), 'status': 'LAUNCHED_NOT_YET_READY', 'command': command,
                  'archive': str(archive), 'GPU_queries': 0, 'transport': spec,
                  'restart_source_sha256': reuse.sha(__file__),
                  'collector_transport_source_sha256': reuse.sha(HERE / 'collect_transport.py')}
        try:
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
            with (area / 'collector.log').open('ab', buffering=0) as stream:
                child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                         env=env, start_new_session=True, cwd=area)
            spawned = reuse.identity(child.pid)
            reuse.require(spawned['uid'] == os.getuid(), 'Unexpected collector owner')
            record['process'] = spawned
            reuse.atomic(area / 'LAUNCH.json', record)
            handshake = reuse.await_readiness(child, spawned, controller, args.expected_config_sha256, area)
            ready = {**record, 'at': reuse.now(), 'status': 'READY_RUNNING_VERIFIED',
                     'readiness': handshake, 'full_campaign_watcher': True}
            reuse.atomic(area / 'READY_RUNNING.json', ready)
            reuse.atomic(HERE / 'RESTART_READY.json', ready)
            print('PASS_READY_RUNNING_VERIFIED')
        except BaseException as error:
            cleanup = reuse.interrupt_owned_collector(child, spawned)
            reuse.atomic(HERE / 'RESTART_FAILED.json', {**record, 'at': reuse.now(), 'status': 'FAIL_NOT_READY',
                         'error': repr(error), 'cleanup': cleanup, 'remote_or_training_signals': False})
            raise


if __name__ == '__main__': main()
