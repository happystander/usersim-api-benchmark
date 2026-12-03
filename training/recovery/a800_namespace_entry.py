"""A800-only private namespace entry; no GPU probing or allocation.

Host UID1021 creates a new user+mount namespace. Within that namespace the
entry binds one fixed campaign-owned source to its fixed logical target and
executes argv without a shell. It never enters an existing namespace.
Canonical mode requires a separately prepared/verified readiness marker.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys


CAMPAIGN = 'decider_component_ablations_20261201'
ROOT = Path('/data4/lyq/decider_ablation_namespace_20261202')
HOST_UID = 1021
HOST_GID = 1021
HOSTNAME = 'klclab-X660-G45'
OWNERSHIP_NAME = 'NAMESPACE_OWNERSHIP.json'
CANONICAL_READY_NAME = 'CANONICAL_READY.json'
CONFIG_SHA256 = '57bf39ca4f8e81d86aafe738b6ce0b9ffeb64f2e6137786b9ef99402e6ddeb5c'
UNSHARE = '/usr/bin/unshare'
MOUNT = '/usr/bin/mount'
MODES = {
    'selftest': (ROOT / 'probe_source', ROOT / 'probe_target'),
    'canonical': (ROOT / 'canonical', Path('/data2/lyq/laya_usersim/laya_usersim')),
}


class EntryFailure(Exception):
    pass


def ownership_payload():
    return {'campaign': CAMPAIGN, 'purpose': 'A800 private namespace transport',
            'host_uid': HOST_UID, 'host_gid': HOST_GID, 'root': str(ROOT),
            'fixed_bindings': {mode: {'source': str(pair[0]), 'target': str(pair[1])}
                               for mode, pair in MODES.items()}}


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def process_start_ticks(pid):
    return int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19])


def boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def read_map(path):
    return [[int(value) for value in row.split()] for row in Path(path).read_text().splitlines()]


def validate_single_mapping(rows, host_id, kind):
    if rows != [[0, host_id, 1]]:
        raise EntryFailure(f'Unexpected {kind} mapping; expected only namespace0 -> host{host_id}')


def check_directory(path, expected_uid):
    path = Path(path)
    information = path.lstat()
    if not stat.S_ISDIR(information.st_mode) or path.resolve(strict=True) != path:
        raise EntryFailure('Expected a real directory without symlink aliases: ' + str(path))
    if information.st_uid != expected_uid:
        raise EntryFailure('Unexpected owner UID for ' + str(path))


def check_marker(path, expected_uid):
    information = path.lstat()
    if not stat.S_ISREG(information.st_mode) or information.st_uid != expected_uid:
        raise EntryFailure('Ownership marker must be a regular own file')
    if information.st_mode & 0o022:
        raise EntryFailure('Ownership marker must not be group/world writable')
    if json.loads(path.read_text()) != ownership_payload():
        raise EntryFailure('Fixed campaign ownership marker does not exactly match')


def validate_paths(mode, expected_uid, *, target_must_be_empty):
    if mode not in MODES:
        raise EntryFailure('Unknown fixed binding mode')
    check_directory(ROOT, expected_uid)
    check_marker(ROOT / OWNERSHIP_NAME, expected_uid)
    source, target = MODES[mode]
    check_directory(source, expected_uid)
    check_directory(target, expected_uid)
    if source == target or source in target.parents or target in source.parents:
        raise EntryFailure('Bind source/target overlap')
    if target_must_be_empty and next(target.iterdir(), None) is not None:
        raise EntryFailure('Host bind target must be empty; will not cover preexisting content')
    if mode == 'canonical':
        ready_path = ROOT / CANONICAL_READY_NAME
        information = ready_path.lstat()
        if not stat.S_ISREG(information.st_mode) or information.st_uid != expected_uid:
            raise EntryFailure('Missing regular own canonical readiness marker')
        ready = json.loads(ready_path.read_text())
        required = {'status': 'PASS', 'campaign': CAMPAIGN, 'source': str(source),
                    'target': str(target), 'experiment_config_sha256': CONFIG_SHA256,
                    'project_source_closure_files': 515,
                    'all_frozen_input_hashes_verified': True,
                    'host_uid': HOST_UID, 'host_gid': HOST_GID}
        if any(ready.get(key) != value for key, value in required.items()):
            raise EntryFailure('Canonical readiness marker is incomplete or mismatched')
    return source, target


def require_host():
    if socket.gethostname() != HOSTNAME or os.getuid() != HOST_UID or os.getgid() != HOST_GID:
        raise EntryFailure('This entry is restricted to the declared A800 host UID/GID')


def host_context(mode):
    require_host()
    validate_paths(mode, HOST_UID, target_must_be_empty=True)
    return {'mode': mode, 'host_uid': HOST_UID, 'host_gid': HOST_GID,
            'wrapper_pid': os.getpid(), 'wrapper_start_ticks': process_start_ticks(os.getpid()),
            'host_mount_namespace': os.readlink('/proc/self/ns/mnt'),
            'host_user_namespace': os.readlink('/proc/self/ns/user'),
            'boot_id': boot_id(), 'hostname': socket.gethostname(),
            'entry_source_sha256': file_sha256(__file__)}


def verify_inner(context, mode):
    if context.get('mode') != mode or context.get('host_uid') != HOST_UID \
            or context.get('host_gid') != HOST_GID or context.get('hostname') != HOSTNAME:
        raise EntryFailure('Host launch context mismatch')
    if socket.gethostname() != HOSTNAME or os.getuid() != 0 or os.getgid() != 0:
        raise EntryFailure('Expected namespace UID/GID0 on the declared A800 node')
    if boot_id() != context.get('boot_id') or file_sha256(__file__) != context.get('entry_source_sha256'):
        raise EntryFailure('Boot or entry source changed across namespace boundary')
    if os.getppid() != context.get('wrapper_pid') \
            or process_start_ticks(os.getppid()) != context.get('wrapper_start_ticks'):
        raise EntryFailure('Namespace child is not attached to its declared live host wrapper')
    uid_map = read_map('/proc/self/uid_map')
    gid_map = read_map('/proc/self/gid_map')
    validate_single_mapping(uid_map, HOST_UID, 'UID')
    validate_single_mapping(gid_map, HOST_GID, 'GID')
    for kind in ('mnt', 'user'):
        current = os.readlink('/proc/self/ns/' + kind)
        key = 'host_mount_namespace' if kind == 'mnt' else 'host_user_namespace'
        if current == context.get(key):
            raise EntryFailure('A new private ' + kind + ' namespace was not created')
    validate_paths(mode, 0, target_must_be_empty=True)
    return uid_map, gid_map


def inner(mode, context, command):
    uid_map, gid_map = verify_inner(context, mode)
    source, target = MODES[mode]
    # Both operations are in the newly verified private namespace only.
    subprocess.run([MOUNT, '--make-rprivate', '/'], check=True)
    if any('shared:' in row or 'master:' in row for row in Path('/proc/self/mountinfo').read_text().splitlines()):
        raise EntryFailure('Mount propagation is not fully private after make-rprivate')
    subprocess.run([MOUNT, '--bind', str(source), str(target)], check=True)
    if target.resolve(strict=True) != target:
        raise EntryFailure('Logical canonical target no longer resolves to itself')
    before = source.stat(); after = target.stat()
    if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
        raise EntryFailure('Bind target does not expose the fixed source inode')
    receipt = {'event': 'A800_PRIVATE_NAMESPACE_BOUND', 'status': 'PASS', 'mode': mode,
               'hostname': socket.gethostname(), 'boot_id': boot_id(),
               'host_uid': HOST_UID, 'namespace_uid': os.getuid(),
               'host_gid': HOST_GID, 'namespace_gid': os.getgid(),
               'uid_map': uid_map, 'gid_map': gid_map,
               'pid': os.getpid(), 'start_ticks': process_start_ticks(os.getpid()),
               'host_wrapper_pid': context['wrapper_pid'],
               'host_wrapper_start_ticks': context['wrapper_start_ticks'],
               'mount_namespace': os.readlink('/proc/self/ns/mnt'),
               'host_mount_namespace': context['host_mount_namespace'],
               'user_namespace': os.readlink('/proc/self/ns/user'),
               'source': str(source), 'target': str(target), 'logical_resolved_target': str(target.resolve()),
               'entry_source_sha256': file_sha256(__file__),
               'GPU_queries': 0, 'CUDA_calls': 0, 'global_mounts_changed': False}
    # Preserve the requested command's stdout for its own machine-readable RPC.
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True), file=sys.stderr, flush=True)
    os.execvpe(command[0], command, os.environ.copy())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=tuple(MODES), required=True)
    parser.add_argument('--_inner-context', help=argparse.SUPPRESS)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    try:
        if not command:
            raise EntryFailure('A command argv after -- is required')
        if args._inner_context is not None:
            inner(args.mode, json.loads(args._inner_context), command)
            raise EntryFailure('exec unexpectedly returned')
        context = host_context(args.mode)
        result = subprocess.run([
            UNSHARE, '--user', '--map-root-user', '--mount', '--propagation', 'private',
            sys.executable, '-B', str(Path(__file__).resolve()), '--mode', args.mode,
            '--_inner-context', json.dumps(context, separators=(',', ':')), '--', *command,
        ], check=False)
        return result.returncode if result.returncode >= 0 else 128 - result.returncode
    except Exception as error:
        print(json.dumps({'status': 'FAIL', 'event': 'A800_NAMESPACE_ENTRY_REJECTED',
                          'error': type(error).__name__ + ': ' + str(error),
                          'GPU_queries': 0, 'CUDA_calls': 0,
                          'global_mounts_changed': False}, ensure_ascii=False), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
