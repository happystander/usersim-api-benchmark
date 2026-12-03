#!/usr/bin/env python3
"""Explicit local/namespace transport for the unchanged report-only collector.

The registered event watcher runs in the same UID/path namespace as its GPU
controller. Report files remain at their physical /data3 paths, so namespace
SSH copies use ordinary host-side rsync. No models, GT or GPU telemetry here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
sys.path.insert(0, str(CAMPAIGN / 'collection'))
import collect as frozen
from reporting import atomic, now, read, require, safe_relative, sha

SCHEMA = 'decider_component_collection_transport_v1'
ALLOWED_HOSTS = {'lyq@10.249.42.159', 'lyq@10.249.44.191', 'lyq@10.249.40.204'}
NAMESPACE_ENTRY = '/data4/lyq/decider_ablation_namespace_20261202/a800_namespace_entry.py'
NAMESPACE_ENTRY_SHA = '0d9d95f3671168889da765f7f02762bd0a42945270cf87ec766da8a76f5ba32b'


def validate_spec(spec):
    require(spec.get('schema') == SCHEMA, 'Unknown collection transport schema')
    conn = spec['connection']
    require(conn.get('kind') in ('local', 'ssh'), 'Unknown connection kind')
    prefix = spec.get('execution_prefix_argv', [])
    if conn['kind'] == 'ssh':
        require(conn.get('host') in ALLOWED_HOSTS and Path(conn.get('socket', '')).is_absolute(),
                'Collection connection is outside the authorized nodes')
    else:
        require(not prefix, 'Local collector must use its real local namespace')
    if prefix:
        require(conn.get('host') == 'lyq@10.249.40.204', 'Namespace bridge is A800-specific')
        require(prefix == ['python3', '-B', NAMESPACE_ENTRY, '--mode', 'canonical', '--'],
                'Only the fixed reviewed namespace entry may prefix a watcher')
        ns = spec['execution_namespace']
        require(ns.get('entry_path') == NAMESPACE_ENTRY and
                ns.get('entry_source_sha256') == NAMESPACE_ENTRY_SHA and
                ns.get('host_uid') == 1021 and ns.get('namespace_uid') == 0 and
                ns.get('host_gid') == 1021 and ns.get('namespace_gid') == 0 and
                ns.get('uid_map') == ns.get('gid_map') == [[0, 1021, 1]] and
                ns.get('hostname') == 'klclab-X660-G45', 'Invalid namespace/UID transport contract')
    return spec


def base_ssh(spec):
    conn = spec['connection']
    if conn['kind'] == 'local': return []
    return ['ssh', '-S', conn['socket'], '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
            '-o', 'ConnectTimeout=10', conn['host']]


def watcher_prefix(spec):
    connection = base_ssh(spec)
    prefix = spec.get('execution_prefix_argv', [])
    return [*connection, shlex.join(prefix)] if prefix else connection


def check_namespace_entry(spec):
    """One host-side CPU source check before entering the reviewed namespace."""
    if not spec.get('execution_prefix_argv'): return {'status': 'NOT_REQUIRED'}
    ns = spec['execution_namespace']
    program = ('from pathlib import Path;import hashlib;'
               'p=Path(' + repr(ns['entry_path']) + ');'
               'assert hashlib.sha256(p.read_bytes()).hexdigest()==' + repr(ns['entry_source_sha256']))
    result = subprocess.run([*base_ssh(spec), 'python3', '-B', '-c', shlex.quote(program)],
                            capture_output=True, text=True, timeout=30)
    require(result.returncode == 0, 'Namespace entry source check failed: ' + result.stderr[-1000:])
    return {'status': 'PASS', 'entry_source_sha256': ns['entry_source_sha256'], 'GPU_queries': 0}


def controller_probe(spec, campaign=CAMPAIGN):
    check_namespace_entry(spec)
    program = """
from pathlib import Path
import hashlib,json,sys
r=Path(sys.argv[1]);c=json.loads((r/'CONTROLLER_STARTED.json').read_text())
p=Path('/proc')/str(c['pid']);f=(p/'stat').read_text().rsplit(')',1)[1].split()
print(json.dumps({'config_sha256':hashlib.sha256((r/'experiment_config.json').read_bytes()).hexdigest(),
'controller':c,'actual_process':{'pid':c['pid'],'uid':p.stat().st_uid,'start_ticks':int(f[19]),'state':f[0]},
'failure_exists':(r/'FAILED.json').exists(),'final_exists':(r/'COMPLETE.json').exists()}))
"""
    command = [*watcher_prefix(spec), 'python3', '-B', '-', str(campaign)]
    result = subprocess.run(command, input=program, capture_output=True, text=True, timeout=30)
    require(result.returncode == 0, 'Controller identity observation failed: ' + result.stderr[-1500:])
    return json.loads(result.stdout)


class TransportCollector(frozen.Collector):
    def __init__(self, args, spec):
        super().__init__(args)
        self.transport = validate_spec(spec)
        self.copy_ssh = base_ssh(spec)
        self.ssh = watcher_prefix(spec)

    def sync(self, paths, name):
        if self.transport['connection']['kind'] != 'local':
            # The immutable report paths are on /data3, outside the only bind.
            # Keep rsync on the host while the event/PID watcher enters its NS.
            active = self.ssh
            try:
                self.ssh = self.copy_ssh
                return super().sync(paths, name)
            finally:
                self.ssh = active
        paths = sorted(set(str(safe_relative(path)) for path in paths))
        forbidden = {'predictions.jsonl', 'per_query.jsonl', 'trainer_state.pt', 'adapter_model.safetensors'}
        require(paths and all(not forbidden.intersection(Path(path).parts) for path in paths),
                'Raw/model artifact outside report-only allowlist')
        require(not self.remote_results.is_symlink() and
                self.remote_results.resolve() == self.campaign / 'remote_results',
                'Local report destination root must be the real campaign directory')
        self.remote_results.mkdir(parents=True, exist_ok=True)
        for relative in paths:
            source = self.campaign / relative
            target = self.remote_results / relative
            require(source.is_file() and not source.is_symlink() and
                    source.resolve().is_relative_to(self.campaign), 'Unsafe local report source')
            require(target.resolve().is_relative_to(self.remote_results), 'Unsafe local report destination')
            for parent in target.parents:
                if parent == self.remote_results: break
                require(not parent.is_symlink(), 'Local report destination parent is a symlink')
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(target.name + '.tmp.' + str(os.getpid()))
            shutil.copyfile(source, temp)
            os.replace(temp, target)
        request = self.area / 'requests' / (name + '.receipt.json')
        request.parent.mkdir(parents=True, exist_ok=True)
        atomic(request, {'at': now(), 'exit_code': 0, 'files': paths,
                         'transport': 'local_report_only_atomic_copy', 'GPU_queries': 0})


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--connection-config', required=True)
    parser.add_argument('--connection-sha256', required=True)
    parser.add_argument('--expected-config-sha256', required=True)
    parser.add_argument('--timeout-seconds', type=int, default=30 * 86400)
    args = parser.parse_args(argv)
    require(sha(args.connection_config) == args.connection_sha256, 'Collection connection config changed')
    spec = validate_spec(read(args.connection_config))
    args.campaign = str(CAMPAIGN)
    args.remote_campaign = str(CAMPAIGN)
    args.report_path = '/data2/lyq/laya_usersim/report/component_ablations_20261201.md'
    args.remote = spec['connection'].get('host', 'local')
    args.control_socket = spec['connection'].get('socket', 'local-no-SSH')
    return args, spec


def main(argv=None):
    args, spec = parse_args(argv)
    check_namespace_entry(spec)
    atomic(CAMPAIGN / 'collection/COLLECTION_TRANSPORT.json', {
        'schema': SCHEMA, 'at': now(), 'spec': spec,
        'connection_config_sha256': args.connection_sha256,
        'transport_source_sha256': sha(__file__), 'frozen_sources_sha256': frozen.source_pins(),
        'event_watcher_namespace': 'controller namespace' if spec.get('execution_prefix_argv') else 'host',
        'report_copy_namespace': 'physical host paths', 'GPU_queries': 0})
    TransportCollector(args, spec).run()


if __name__ == '__main__': main()
