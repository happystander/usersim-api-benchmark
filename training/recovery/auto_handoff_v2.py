#!/usr/bin/env python3
"""V2 idle-event handoff with an explicitly pinned A800 namespace transport.

This consumer never surveys GPUs. Only a claimed eligible window triggers one
exact-device bootstrap admission and a context-free CUDA UUID check on its node.
The bridge still performs its own admission before every actual GPU child.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import ctypes
from datetime import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import select
import shlex
import socket
import struct
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
TRANSPORT = HERE / 'transport_executor.py'
PROBE = HERE / 'probe_cuda_uuid.py'
PYTHON = Path('/data2/lyq/laya_usersim/laya_usersim/.venv-decider/bin/python')
OUT = HERE / 'auto_handoff_v2'
V1_OUT = HERE / 'auto_handoff'
V1_SOURCE = HERE / 'auto_handoff.py'
V1_SOURCE_SHA = '6b5aaea18b1df6df8410e10b4236d6988678af710588fe52bd05d93cb9a2086c'
ALLOWED_NODES = ('l40', 'local', 'l20', 'a800')
SCHEMA = 'decider_ablation_idle_event_handoff_v2'
IDENTITY = ('pid', 'uid', 'start_ticks')
PUBLIC_DAEMON_ENV = {'CUDA_VISIBLE_DEVICES': ''}
ENTRY_PATH = '/data4/lyq/decider_ablation_namespace_20261202/a800_namespace_entry.py'
ENTRY_SHA = '0d9d95f3671168889da765f7f02762bd0a42945270cf87ec766da8a76f5ba32b'
ENTRY_PREFIX = ['python3', '-B', ENTRY_PATH, '--mode', 'canonical', '--']
ENTRY_HOST = 'klclab-X660-G45'


def now(): return datetime.now().astimezone().isoformat()
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def require(value, message):
    if not value: raise ValueError(message)
def digest(value): return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def read_id_map(path):
    return [[int(column) for column in line.split()] for line in Path(path).read_text().splitlines()]


def translate_uid(uid, mapping):
    matches = [outside + uid - inside for inside, outside, length in mapping if inside <= uid < inside + length]
    require(len(matches) == 1, 'Process UID is not covered by the observed UID map')
    return matches[0]


def namespace_policy(node, row):
    prefix = row.get('execution_prefix_argv', [])
    policy = row.get('execution_namespace')
    if node != 'a800':
        require(not prefix and policy is None, 'Namespace execution is restricted to the declared A800 node')
        return None
    require(prefix == ENTRY_PREFIX, 'A800 must use the exact pinned canonical namespace argv')
    required = {'entry_path': ENTRY_PATH, 'entry_source_sha256': ENTRY_SHA,
        'host_uid': 1021, 'host_gid': 1021, 'namespace_uid': 0, 'namespace_gid': 0,
        'uid_map': [[0, 1021, 1]], 'gid_map': [[0, 1021, 1]], 'hostname': ENTRY_HOST}
    require(isinstance(policy, dict) and all(policy.get(key) == value for key, value in required.items()),
            'A800 namespace identity policy differs from the audited one-to-one map')
    require(not row.get('ready') or policy.get('proofs'), 'A800 requires canonical namespace acceptance proofs')
    for proof in policy.get('proofs', []):
        require(Path(proof['path']).is_absolute() and re.fullmatch('[0-9a-f]{64}', proof['sha256']),
                'Invalid namespace proof pin')
    return policy


def execution_context(request):
    policy = namespace_policy(request['node'], request['node_readiness'])
    uid_map = read_id_map('/proc/self/uid_map'); gid_map = read_id_map('/proc/self/gid_map')
    value = {'namespace_uid': os.getuid(), 'namespace_gid': os.getgid(), 'uid_map': uid_map, 'gid_map': gid_map,
        'host_uid': translate_uid(os.getuid(), uid_map), 'host_gid': translate_uid(os.getgid(), gid_map),
        'hostname': socket.gethostname(), 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'user_namespace': os.readlink('/proc/self/ns/user'), 'mount_namespace': os.readlink('/proc/self/ns/mnt'),
        'pid_namespace': os.readlink('/proc/self/ns/pid'), 'PID_namespace_created_by_entry': False,
        'entry_source_sha256': None, 'execution_prefix_argv': request['node_readiness'].get('execution_prefix_argv', [])}
    if policy:
        require(value['namespace_uid'] == value['namespace_gid'] == 0
            and value['host_uid'] == policy['host_uid'] and value['host_gid'] == policy['host_gid']
            and uid_map == policy['uid_map'] and gid_map == policy['gid_map']
            and value['hostname'] == policy['hostname'], 'RPC is outside the declared A800 namespace identity')
        require(sha(policy['entry_path']) == policy['entry_source_sha256'], 'Namespace entry source changed')
        for proof in policy['proofs']:
            require(sha(proof['path']) == proof['sha256'], 'Namespace acceptance proof changed')
            require(str(read(proof['path']).get('status', '')).startswith('PASS'), 'Namespace acceptance did not pass')
        value['entry_source_sha256'] = policy['entry_source_sha256']
        value['namespace_acceptance_proofs'] = policy['proofs']
    return value


def assert_v1_quiescent():
    """No source mutation, signal, or implicit V1-to-V2 takeover is permitted."""
    require(sha(V1_SOURCE) == V1_SOURCE_SHA, 'Frozen V1 source changed')
    receipt = V1_OUT / 'PROCESS.json'
    if receipt.exists():
        require(process_state(read(receipt)) in ('EXITED', 'EXITED_IDENTITY_CHANGED'),
                'V1 consumer is active or unreadable; root must perform an explicit verified switch')
    state = V1_OUT / 'STATE.json'
    if state.exists(): require(not read(state).get('active_request'), 'V1 has an active/uncertain owned request')


def reject_legacy_node_owner():
    legacy = V1_OUT / 'OWNED_JOB.json'
    if not legacy.exists(): return
    claim = read(legacy)['request']['claim_id']; directory = V1_OUT / 'node_claims' / claim
    path = directory / 'EXIT.json'
    if path.exists():
        receipt = read(path)
        if receipt.get('classification') != 'UNKNOWN' and (receipt.get('natural_exit') is True
            or receipt.get('no_model_started') is True or receipt.get('no_new_GPU_child_started') is True): return
    raise ValueError('V1 node-owned target is active or unproven; refuse a V2 duplicate')


@contextmanager
def consumer_locks(out):
    with ExitStack() as locks:
        # V1 uses this same lock. Keep it locked throughout V2's lifetime.
        legacy_lock = locks.enter_context((V1_OUT / 'claim.lock').open('r+'))
        fcntl.flock(legacy_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert_v1_quiescent()
        lock = locks.enter_context((Path(out) / 'claim.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def process_identity(pid):
    root = Path('/proc') / str(pid)
    fields = root.joinpath('stat').read_text().rsplit(')', 1)[1].split()
    status = dict(line.split(':', 1) for line in root.joinpath('status').read_text().splitlines() if ':' in line)
    uid = int(status['Uid'].split()[0]); mapping = read_id_map('/proc/self/uid_map')
    try: host_uid = translate_uid(uid, mapping)
    except ValueError: host_uid = None  # Unmapped foreign UID; its numeric UID still disproves an owned UID0 identity.
    return {'pid': int(pid), 'uid': uid, 'namespace_uid': uid,
            'host_uid': host_uid, 'uid_map': mapping,
            'start_ticks': int(fields[19]), 'state': fields[0]}


def process_state(expected):
    """Absence differs from unreadable identity; uncertainty never means exit."""
    try: actual = process_identity(expected['pid'])
    except (FileNotFoundError, ProcessLookupError): return 'EXITED'
    except (OSError, ValueError, KeyError): return 'UNKNOWN'
    if not all(actual[k] == expected[k] for k in IDENTITY): return 'EXITED_IDENTITY_CHANGED'
    if 'host_uid' in expected and actual['host_uid'] != expected['host_uid']: return 'EXITED_IDENTITY_CHANGED'
    return 'EXITED' if actual['state'] in ('Z', 'X') else 'ACTIVE'


class DirectoryEvents:
    """inotify on parent directories catches atomic replace; no content polling."""
    def __init__(self, directory):
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        library = ctypes.CDLL(None, use_errno=True)
        library.inotify_init1.argtypes = [ctypes.c_int]
        library.inotify_init1.restype = ctypes.c_int
        library.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
        library.inotify_add_watch.restype = ctypes.c_int
        self.fd = library.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if self.fd < 0: raise OSError(ctypes.get_errno(), 'inotify_init1')
        # CLOSE_WRITE, MOVED_TO, CREATE; watch overflow causes a fresh file read.
        if library.inotify_add_watch(self.fd, os.fsencode(directory), 0x8 | 0x80 | 0x100) < 0:
            code = ctypes.get_errno(); os.close(self.fd); raise OSError(code, 'inotify_add_watch')

    def wait(self, timeout):
        if not select.select([self.fd], [], [], timeout)[0]: return set()
        data = os.read(self.fd, 1024 * 1024); names = set(); offset = 0
        while offset + 16 <= len(data):
            _, mask, _, length = struct.unpack_from('iIII', data, offset)
            raw = data[offset + 16:offset + 16 + length].split(b'\0', 1)[0]
            names.add(raw.decode(errors='replace') if not mask & 0x4000 else '*OVERFLOW*')
            offset += 16 + length
        return names

    def close(self): os.close(self.fd)
    def __enter__(self): return self
    def __exit__(self, *_): self.close()


def validate_readiness(value):
    require(value.get('schema') == 'decider_component_ablation_auto_node_readiness_v1', 'Unknown node readiness schema')
    # Keep the parent-owned readiness document intact; normalize only in memory.
    value = {**value, 'probe_source_sha256': value.get('probe_source_sha256', value.get('probe_sha256'))}
    for name in ('original_config_sha256', 'transport_source_sha256', 'probe_source_sha256'):
        require(re.fullmatch('[0-9a-f]{64}', value.get(name, '')), 'Missing readiness source pin: ' + name)
    require(isinstance(value.get('nodes'), dict), 'Missing node readiness')
    for node, row in value['nodes'].items():
        require(node in ALLOWED_NODES, 'Node outside authorized ready-node scope')
        namespace_policy(node, row)
        require(row.get('required_at_claim_start') is True, 'Actual UUID bootstrap is required at every claim')
        require((not row.get('ready') or row.get('cpu_proofs')) and isinstance(row.get('graphics_allowlist', []), list), 'Missing CPU acceptance proof')
        connection = row['connection']
        require(connection.get('kind') in ('local', 'ssh'), 'Invalid node transport')
        if connection['kind'] == 'ssh':
            require(re.fullmatch('[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+', connection.get('host', '')), 'Invalid SSH host')
            require(Path(connection.get('socket', '')).is_absolute(), 'An existing absolute control socket is required')
        for proof in row['cpu_proofs']:
            require(Path(proof['path']).is_absolute() and re.fullmatch('[0-9a-f]{64}', proof['sha256']), 'Invalid CPU proof pin')
        for budget in row.get('minimum_free_bytes', []):
            require(budget.get('path') == str(CAMPAIGN) and type(budget.get('min')) is int
                    and 0 < budget['min'] <= 1024 ** 4, 'Invalid explicit campaign output-space budget')
        for rule in row.get('graphics_allowlist', []):
            require(rule.get('uid') == 128 and type(rule.get('pid')) is int and rule['pid'] > 0
                    and rule.get('name') == '/usr/lib/xorg/Xorg' and 0 <= rule.get('max_mib', 99) <= 8,
                    'Graphics allowance must be the audited tiny Xorg identity')
    return value


def fresh_candidate(row, consumed, at=None):
    try:
        at = at or datetime.now().astimezone()
        age = (at - datetime.fromisoformat(row['last_observed_utc'])).total_seconds()
        return bool(row['node'] in ALLOWED_NODES and row.get('eligible') is True and not row.get('reasons')
            and row.get('window_id') and row['window_id'] not in consumed and 0 <= age <= 240
            and row['sampled_idle_seconds'] >= 600 and row['idle_observations'] >= 6
            and type(row['index']) is int and row['index'] >= 0 and row['uuid'].startswith('GPU-'))
    except (TypeError, ValueError, KeyError): return False


def select_candidate(eligibility, readiness, consumed, at=None):
    groups = {}
    for row in eligibility.get('gpus', []):
        node = row.get('node'); ready = readiness['nodes'].get(node, {})
        if not ready.get('ready') or not fresh_candidate(row, consumed, at): continue
        require(row.get('connection') == ready['connection'], 'Eligibility transport differs from accepted node')
        groups.setdefault(node, []).append(row)
    # Prefer any two-rank node to a single endpoint GPU; prefer original6/7.
    choices = []
    for node, rows in groups.items():
        require(len({r['index'] for r in rows}) == len({r['uuid'] for r in rows}) == len(rows), 'Duplicate eligible devices')
        rows.sort(key=lambda r: r['index'])
        by_index = {r['index']: r for r in rows}
        chosen = [by_index[6], by_index[7]] if 6 in by_index and 7 in by_index else rows[:2]
        choices.append((0 if len(chosen) == 2 else 1,
                        0 if [r['index'] for r in chosen] == [6, 7] else 1,
                        ALLOWED_NODES.index(node), node, chosen))
    if not choices: return None
    *_, node, rows = min(choices, key=lambda r: r[:3])
    return {'node': node, 'mode': 'safe-queue' if len(rows) == 2 else 'endpoint-only', 'gpus': rows}


def graphics_rules(rows, readiness_node):
    rules = []
    for row in rows:
        for client in row.get('processes', []):
            require(client.get('type') == 'G' and client.get('uid') == 128
                and client.get('comm') == client.get('executable_basename') == client.get('reported_name_basename') == 'Xorg',
                'Candidate contains a foreign or unapproved client')
            matches = [rule for rule in readiness_node.get('graphics_allowlist', []) if rule['pid'] == client.get('pid')]
            require(len(matches) == 1, 'Candidate Xorg has no exact audited allowance')
            rule = matches[0]
            rules.append({'index': row['index'], 'pid': rule['pid'], 'name': rule['name'], 'max_mib': rule['max_mib']})
    return rules


def make_request(selection, readiness, eligibility, readiness_sha):
    node = selection['node']; accepted = readiness['nodes'][node]
    body = {'schema': SCHEMA, 'node': node, 'mode': selection['mode'], 'gpus': selection['gpus'],
        'node_readiness': accepted, 'readiness_sha256': readiness_sha,
        'eligibility_snapshot_sha256': digest(eligibility), 'eligibility_at': eligibility['at'],
        'original_config_sha256': readiness['original_config_sha256'],
        'transport_source_sha256': readiness['transport_source_sha256'],
        'probe_source_sha256': readiness['probe_source_sha256'], 'auto_source_sha256': sha(__file__),
        'graphics_allowlist': graphics_rules(selection['gpus'], accepted),
        'selection_is_not_test_based': True, 'collection_full_campaign': selection['mode'] == 'safe-queue',
        'collector_namespace_required': node == 'a800',
        'original_v1_source_sha256': V1_SOURCE_SHA}
    # Window identities, rather than watch cycles/timestamps, determine claims.
    body['claim_id'] = digest({'node': node, 'windows': sorted(r['window_id'] for r in selection['gpus'])})[:24]
    return body


PREFIX_GUARD = '''import hashlib,json,os,sys
path,pin,argv=sys.argv[1:]
if hashlib.sha256(open(path,'rb').read()).hexdigest()!=pin:
 raise SystemExit('Pinned namespace entry source differs')
command=json.loads(argv)
os.execvpe(command[0],command,os.environ.copy())
'''


def rpc_target_argv(request, action):
    # The node imports the scientific bridge during CPU bootstrap; it therefore
    # requires the frozen scientific venv. On A800 this path becomes available
    # only after the outer stdlib namespace entry has mounted the canonical root.
    command = [str(PYTHON), '-B', str(Path(__file__).resolve()), '_node', '--action', action]
    row = request['node_readiness']; policy = namespace_policy(request['node'], row)
    if not policy: return command
    # This guard runs on the host before entering any namespace. The prefix
    # comes only from the pinned readiness policy, never the eligibility JSON.
    return ['python3', '-B', '-c', PREFIX_GUARD, policy['entry_path'], policy['entry_source_sha256'],
            json.dumps(row['execution_prefix_argv'] + command)]


def rpc(connection, action, request, timeout=360):
    target = rpc_target_argv(request, action)
    if connection['kind'] == 'ssh':
        command = ['ssh', '-S', connection['socket'], '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
            '-o', 'ConnectTimeout=5', '-o', 'ConnectionAttempts=1', '-o', 'ServerAliveInterval=10',
            '-o', 'ServerAliveCountMax=2', connection['host'],
            shlex.join(target)]
    else:
        require(not request['node_readiness'].get('execution_prefix_argv'), 'A800 namespace transport requires its SSH node')
        command = target
    try:
        environment = os.environ.copy(); environment.update(PUBLIC_DAEMON_ENV)
        result = subprocess.run(command, input=json.dumps(request), text=True, capture_output=True,
                                timeout=timeout, env=environment)
        if result.returncode:
            return {'status': 'UNKNOWN', 'reason': 'Node observation/transport failed; exit of owned GPU job is unproven',
                    'returncode': result.returncode, 'stderr': result.stderr[-1500:], 'stdout': result.stdout[-1500:]}
        response = json.loads(result.stdout)
        require(response.get('claim_id') == request['claim_id'], 'Node replied for another claim')
        if request['node'] == 'a800':
            context = response.get('execution_context', {})
            policy = request['node_readiness']['execution_namespace']
            require(context.get('namespace_uid') == 0 and context.get('host_uid') == 1021
                and context.get('uid_map') == policy['uid_map'] and context.get('gid_map') == policy['gid_map']
                and context.get('entry_source_sha256') == policy['entry_source_sha256'],
                'A800 RPC response lacks the declared namespace identity')
            response['namespace_entry_stderr'] = result.stderr[-8000:]
        return response
    except (subprocess.TimeoutExpired, OSError, ValueError) as error:
        return {'status': 'UNKNOWN', 'reason': repr(error), 'owned_job_exit_inferred': False}


def node_directory(request): return OUT / 'node_claims' / request['claim_id']


def inspect_owned(request):
    directory = node_directory(request); exit_path = directory / 'EXIT.json'
    if exit_path.exists():
        receipt = read(exit_path)
        proven = receipt.get('natural_exit') is True or receipt.get('no_model_started') is True \
                 or receipt.get('no_new_GPU_child_started') is True
        if proven and receipt.get('classification') != 'UNKNOWN':
            return {'status': 'TERMINAL', 'claim_id': request['claim_id'], 'receipt': receipt}
        return {'status': 'UNKNOWN', 'claim_id': request['claim_id'], 'receipt': receipt,
                'reason': 'Receipt does not prove natural target exit or that no model started'}
    if (directory / 'UNCERTAIN.json').exists():
        return {'status': 'UNKNOWN', 'claim_id': request['claim_id'],
                'receipt': read(directory / 'UNCERTAIN.json'), 'reason': 'Owned target termination was not proven'}
    own = directory / 'WRAPPER_STARTED.json'
    if not own.exists(): return {'status': 'UNKNOWN', 'claim_id': request['claim_id'], 'reason': 'No owned identity or terminal receipt'}
    expected = read(own); status = process_state(expected)
    if status != 'ACTIVE':
        return {'status': 'UNKNOWN', 'claim_id': request['claim_id'], 'identity_observation': status,
                'reason': 'Missing natural terminal receipt; do not assume job exit'}
    value = {'status': 'ACTIVE', 'claim_id': request['claim_id'], 'wrapper': expected}
    if (directory / 'TARGET_STARTED.json').exists(): value['target'] = read(directory / 'TARGET_STARTED.json')
    controller = CAMPAIGN / 'CONTROLLER_STARTED.json'
    if controller.exists():
        candidate = read(controller)
        if candidate.get('config_sha256') == request['original_config_sha256'] and process_state(candidate) == 'ACTIVE':
            value['controller'] = candidate
    return value


def validate_node_request(request):
    require(request.get('schema') == SCHEMA, 'Unknown handoff request')
    require(re.fullmatch('[0-9a-f]{24}', request.get('claim_id', '')), 'Invalid claim id')
    require(request['auto_source_sha256'] == sha(__file__), 'Node handoff source differs')
    require(request['transport_source_sha256'] == sha(TRANSPORT), 'Node bridge source differs')
    require(request['probe_source_sha256'] == sha(PROBE), 'Node CUDA probe source differs')
    require(request['original_config_sha256'] == sha(CAMPAIGN / 'experiment_config.json'), 'Node scientific config differs')
    require(request['node'] in ALLOWED_NODES and request['mode'] in ('safe-queue', 'endpoint-only'), 'Invalid node/mode')
    count = len(request['gpus'])
    require(count == 2 if request['mode'] == 'safe-queue' else count == 1, 'Automatic mode must match actual rank count')
    for proof in request['node_readiness']['cpu_proofs']:
        require(sha(proof['path']) == proof['sha256'], 'Node CPU acceptance proof differs')
        require(str(read(proof['path']).get('status', '')).startswith('PASS'), 'Node CPU acceptance failed')
    require(request['graphics_allowlist'] == graphics_rules(request['gpus'], request['node_readiness']), 'Graphics allowance differs')
    execution_context(request)


def load_bridge():
    spec = importlib.util.spec_from_file_location('auto_handoff_transport_bridge', TRANSPORT)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    return module


def disk_admission(request, directory):
    observations = []
    try:
        for budget in request['node_readiness'].get('minimum_free_bytes', []):
            require(budget.get('path') == str(CAMPAIGN) and type(budget.get('min')) is int
                    and 0 < budget['min'] <= 1024 ** 4, 'Invalid explicit campaign output-space budget')
            stats = os.statvfs(budget['path']); free = stats.f_bavail * stats.f_frsize
            observations.append({'path': budget['path'], 'required_bytes': budget['min'], 'available_bytes': free})
            require(free >= budget['min'], 'Campaign output space is below the declared minimum')
    except BaseException as error:
        atomic(directory / 'DISK_ADMISSION.json', {'status': 'FAIL', 'at': now(), 'observations': observations,
            'error': repr(error), 'GPU_queries': 0, 'model_started': False,
            'claim_sha256': sha(directory / 'REQUEST.json')})
        raise
    atomic(directory / 'DISK_ADMISSION.json', {'status': 'PASS', 'at': now(), 'observations': observations,
        'GPU_queries': 0, 'claim_sha256': sha(directory / 'REQUEST.json')})


def bootstrap(request, directory):
    """One exact NVML observation, then one context-free CUDA UUID probe."""
    require(all(fresh_candidate(row, set()) for row in request['gpus']), 'Eligibility expired before node claim')
    os.environ.update(PUBLIC_DAEMON_ENV)
    try: disk_admission(request, directory)
    except BaseException as error: return 'HARD_FAILURE', repr(error)
    bridge = load_bridge(); indices = [r['index'] for r in request['gpus']]
    bindings = [{'index': r['index'], 'uuid': r['uuid']} for r in request['gpus']]
    xml = directory / 'BOOTSTRAP_NVML.raw.xml'; stderr = directory / 'BOOTSTRAP_NVML.stderr.txt'
    try:
        result = subprocess.run(['nvidia-smi', '-q', '-x', '-i', ','.join(map(str, indices))],
                                text=True, capture_output=True, timeout=30)
        xml.write_text(result.stdout or ''); stderr.write_text(result.stderr or '')
        require(result.returncode == 0, 'Bootstrap exact-device NVML failed')
        devices = bridge.admission_xml(result.stdout, indices, bindings, request['graphics_allowlist'])
    except BaseException as error:
        if not xml.exists():
            raw = getattr(error, 'stdout', '') or ''; xml.write_text(raw.decode(errors='replace') if isinstance(raw, bytes) else raw)
        if not stderr.exists(): stderr.write_text('')
        category = classify_failure(repr(error))
        atomic(directory / 'BOOTSTRAP_NVML.json', {'status': 'FAIL', 'classification': category,
               'error': repr(error), 'raw_xml_sha256': sha(xml), 'one_shot': True})
        return category, repr(error)
    atomic(directory / 'BOOTSTRAP_NVML.json', {'status': 'PASS', 'devices': devices,
           'raw_xml_sha256': sha(xml), 'one_shot': True, 'claim_sha256': sha(directory / 'REQUEST.json')})
    command = [sys.executable, '-B', str(PROBE)]
    for binding in bindings: command += ['--gpu', str(binding['index']) + '=' + binding['uuid']]
    environment = os.environ.copy()
    environment.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=','.join(map(str, indices)))
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60, env=environment)
        (directory / 'CUDA_UUID.stdout.json').write_text(result.stdout or '')
        (directory / 'CUDA_UUID.stderr.txt').write_text(result.stderr or '')
        require(result.returncode == 0, 'CUDA UUID bootstrap failed')
        proof = json.loads(result.stdout)
        # Probe schema is validated below; source pin is part of every request.
        validate_mapping_proof(proof, bindings)
    except BaseException as error:
        atomic(directory / 'BOOTSTRAP_CUDA_MAPPING.json', {'status': 'FAIL', 'error': repr(error),
               'classification': 'HARD_FAILURE', 'claim_sha256': sha(directory / 'REQUEST.json'),
               'probe_source_sha256': sha(PROBE)})
        return 'HARD_FAILURE', repr(error)
    atomic(directory / 'BOOTSTRAP_CUDA_MAPPING.json', {'status': 'PASS', 'at': now(),
           'host': socket.gethostname(), 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
           'claim_sha256': sha(directory / 'REQUEST.json'), 'probe_source_sha256': sha(PROBE),
           'proof': proof, 'model_loaded': False, 'CUDA_context_created': False,
           'execution_context': execution_context(request)})
    return 'PASS', None


def validate_mapping_proof(proof, bindings):
    require(proof.get('status') == 'PASS', 'CUDA mapping proof did not pass')
    require(proof.get('source_sha256') == sha(PROBE) and proof.get('CUDA_context_created') is False,
            'CUDA mapping probe identity/context contract differs')
    require(proof.get('hostname') == socket.gethostname()
            and proof.get('boot_id') == Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'CUDA mapping proof belongs to another host/boot')
    require(proof.get('environment') == {'CUDA_VISIBLE_DEVICES': ','.join(str(b['index']) for b in bindings),
                                        'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}, 'CUDA mapping environment differs')
    rows = proof.get('bindings', [])
    require(len(rows) == len(bindings), 'CUDA mapping proof omitted a rank')
    for rank, (row, expected) in enumerate(zip(rows, bindings)):
        require(row.get('rank') == rank and row.get('nvml_index') == expected['index']
                and row.get('actual_uuid') == row.get('expected_uuid') == expected['uuid'], 'CUDA/NVML UUID ordering differs')


def classify_failure(error):
    busy = ('Actual GPU is occupied:', 'Actual GPU has a compute or unknown client:',
            'Actual GPU has an unapproved graphics client:')
    if any(fragment in error for fragment in busy): return 'GPU_ADMISSION_BUSY'
    if 'TimeoutExpired' in error: return 'UNKNOWN'
    return 'HARD_FAILURE'


def transport_command(request, action, graphics_path):
    command = [str(PYTHON), '-B', str(TRANSPORT), action, '--mode', request['mode'], '--graphics-allowlist', str(graphics_path)]
    for row in request['gpus']: command += ['--gpu', str(row['index']) + '=' + row['uuid']]
    return command


def node_launch(request):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'node_claim.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate_node_request(request)
        reject_legacy_node_owner()
        directory = node_directory(request); directory.mkdir(parents=True, exist_ok=True)
        saved = directory / 'REQUEST.json'
        if saved.exists():
            require(read(saved) == request, 'Claim request changed')
            return inspect_owned(request)
        own = OUT / 'OWNED_JOB.json'
        if own.exists():
            prior = read(own); observation = inspect_owned(prior['request'])
            require(observation['status'] == 'TERMINAL', 'A prior owned GPU job is active or uncertain; no duplicate launch')
        controller = CAMPAIGN / 'CONTROLLER_STARTED.json'
        if controller.exists():
            prior_state = process_state(read(controller))
            require(prior_state in ('EXITED', 'EXITED_IDENTITY_CHANGED'),
                    'Another controller is active or its identity is unreadable; no duplicate launch')
        atomic(saved, request)
        atomic(directory / 'EXECUTION_CONTEXT.json', {'request_sha256': sha(saved),
               'context': execution_context(request)})
        if request['mode'] == 'endpoint-only' and (CAMPAIGN / 'runs/no_rhfc/reports/epoch1/COMPLETE').exists():
            receipt = {'status': 'PASS', 'classification': 'ENDPOINT_ALREADY_COMPLETE', 'claim_id': request['claim_id'],
                       'at': now(), 'no_new_GPU_child_started': True}
            atomic(directory / 'EXIT.json', receipt)
            return {'status': 'TERMINAL', 'claim_id': request['claim_id'], 'receipt': receipt}
        category, error = bootstrap(request, directory)
        if category != 'PASS':
            receipt = {'status': 'FAIL', 'classification': category, 'error': error,
                       'claim_id': request['claim_id'], 'at': now(), 'no_model_started': True}
            atomic(directory / 'EXIT.json', receipt)
            return {'status': 'TERMINAL', 'claim_id': request['claim_id'], 'receipt': receipt}
        atomic(directory / 'GRAPHICS_ALLOWLIST.json', request['graphics_allowlist'])
        command = [sys.executable, '-B', str(Path(__file__).resolve()), '_worker', '--request', str(saved)]
        with (directory / 'worker.log').open('a') as log:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True)
        identity = process_identity(child.pid)
        atomic(directory / 'WRAPPER_STARTED.json', {'at': now(), **identity, 'claim_id': request['claim_id'],
                'command': command, 'request_sha256': sha(saved), 'execution_context': execution_context(request)})
        atomic(OUT / 'OWNED_JOB.json', {'request': request, 'wrapper': identity,
               'claim_sha256': sha(saved), 'claim_directory': str(directory),
               'execution_context': execution_context(request)})
    # Wait for actual transport process spawn/exit, not for a GPU to become free.
    with DirectoryEvents(directory) as events:
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            observation = inspect_owned(request)
            if observation['status'] != 'ACTIVE' or 'target' in observation: return observation
            events.wait(min(60, max(0, deadline - time.monotonic())))
    return {'status': 'UNKNOWN', 'claim_id': request['claim_id'], 'reason': 'Owned wrapper has no target receipt within startup timeout'}


def worker(request_path):
    os.environ.update(PUBLIC_DAEMON_ENV)
    request = read(request_path); directory = node_directory(request)
    receipt = {'claim_id': request['claim_id'], 'at': now(), 'request_sha256': sha(request_path),
               'execution_context': execution_context(request)}
    child = None; natural_finished = False
    try:
        validate_node_request(request)
        require(read(directory / 'BOOTSTRAP_CUDA_MAPPING.json')['status'] == 'PASS', 'Mapping bootstrap is absent')
        graphics = directory / 'GRAPHICS_ALLOWLIST.json'
        prepare = transport_command(request, 'prepare', graphics)
        result = subprocess.run(prepare, text=True, capture_output=True, timeout=600)
        (directory / 'prepare.stdout.txt').write_text(result.stdout or '')
        (directory / 'prepare.stderr.txt').write_text(result.stderr or '')
        require(result.returncode == 0, 'Bridge prepare failed: ' + result.stderr[-1500:])
        prepared = json.loads(result.stdout)
        atomic(directory / 'PREPARED.json', prepared)
        command = transport_command(request, 'run', graphics)
        with (directory / 'transport.log').open('a') as log:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, close_fds=True)
        atomic(directory / 'TARGET_STARTED.json', {'at': now(), **process_identity(child.pid),
               'command': command, 'transport_id': prepared['transport_id'], 'request_sha256': sha(request_path),
               'collection_full_campaign': request['collection_full_campaign'],
               'collector_namespace_required': request['collector_namespace_required'],
               'execution_context': execution_context(request)})
        code = child.wait()
        natural_finished = True
        receipt.update(natural_exit=True, returncode=code, transport_id=prepared['transport_id'])
        terminal = Path(prepared['session']) / ('COMPLETE.json' if code == 0 else 'FAILED.json')
        require(terminal.exists(), 'Bridge exited without its natural terminal receipt')
        body = read(terminal)
        receipt.update(transport_terminal=str(terminal), transport_terminal_sha256=sha(terminal),
                       status='PASS' if code == 0 else 'FAIL',
                       classification='OWNED_JOB_COMPLETE' if code == 0 else classify_failure(body.get('error', '')),
                       error=body.get('error'))
    except BaseException as error:
        if child is not None and not natural_finished:
            # The wrapper's failure says nothing about its child's lifetime.
            # Keep this uncertain handle blocking future automatic allocation.
            receipt.update(status='UNKNOWN', classification='UNKNOWN', error=repr(error),
                           traceback=traceback.format_exc(), natural_exit=False,
                           owned_target_exit_inferred=False)
            atomic(directory / 'UNCERTAIN.json', receipt)
            return
        receipt.update(status='FAIL', classification=classify_failure(repr(error)), error=repr(error),
                       traceback=traceback.format_exc(), natural_exit=natural_finished,
                       no_model_started=child is None)
    atomic(directory / 'EXIT.json', receipt)


def wait_owned(request, timeout):
    directory = node_directory(request)
    with DirectoryEvents(directory) as events:
        deadline = time.monotonic() + timeout
        while True:
            observation = inspect_owned(request)
            if observation['status'] != 'ACTIVE': return observation
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return {'status': 'UNKNOWN', 'claim_id': request['claim_id'], 'reason': 'Owned-job event wait timed out; job exit unproven'}
            events.wait(min(remaining, 60))


class Consumer:
    def __init__(self, out, readiness_path, eligible_path, *, stop_after_start=False, max_days=30):
        self.out = Path(out); self.out.mkdir(parents=True, exist_ok=True)
        self.readiness_path = Path(readiness_path); self.eligible_path = Path(eligible_path)
        self.stop_after_start = stop_after_start; self.deadline = time.monotonic() + max_days * 86400
        state = self.out / 'STATE.json'
        self.state = read(state) if state.exists() else {'schema': SCHEMA, 'consumed_windows': [], 'active_request': None}
        require(self.state['schema'] == SCHEMA, 'Unknown consumer state')
        legacy = V1_OUT / 'STATE.json'
        if legacy.exists():
            old = read(legacy)
            for window in old.get('consumed_windows', []):
                if window not in self.state['consumed_windows']: self.state['consumed_windows'].append(window)
            self.state['inherited_v1_state_sha256'] = sha(legacy)

    def save(self, status, **extra):
        self.state.update(status=status, at=now(), **extra); atomic(self.out / 'STATE.json', self.state)

    def handle_observation(self, request, observation):
        directory = self.out / 'claims' / request['claim_id']
        atomic(directory / 'LAST_OBSERVATION.json', observation)
        status = observation['status']
        if status == 'UNKNOWN':
            self.save('STOPPED_UNKNOWN_OWNED_JOB', active_request=request, observation=observation); return 'STOP'
        if status == 'ACTIVE':
            self.save('OWNED_JOB_ACTIVE', active_request=request, observation=observation)
            atomic(directory / 'STARTED.json', {'at': now(), 'claim_id': request['claim_id'],
                   'observation': observation, 'collection_full_campaign': request['collection_full_campaign'],
                   'training_or_evaluation_complete': False})
            if self.stop_after_start:
                atomic(self.out / 'HANDOFF_STARTED.json', {'at': now(), 'claim_id': request['claim_id'],
                    'node': request['node'], 'mode': request['mode'], 'observation': observation,
                    'full_campaign_complete': False})
                return 'STOP'
            remaining = max(1, int(self.deadline - time.monotonic()))
            observation = rpc(request['node_readiness']['connection'], 'wait',
                              {**request, 'wait_seconds': remaining}, timeout=remaining + 40)
            return self.handle_observation(request, observation)
        require(status == 'TERMINAL', 'Unknown node response')
        receipt = observation['receipt']; atomic(directory / 'EXIT.json', receipt)
        category = receipt.get('classification')
        if category in ('GPU_ADMISSION_BUSY', 'ENDPOINT_ALREADY_COMPLETE'):
            self.save('WAIT_NEW_IDLE_WINDOW', active_request=None, last_terminal=receipt)
            return 'WAIT'
        if category == 'OWNED_JOB_COMPLETE':
            self.save('ONE_OWNED_JOB_COMPLETE', active_request=None, last_terminal=receipt)
            atomic(self.out / 'COMPLETE.json', {'at': now(), 'status': 'PASS_ONE_OWNED_JOB',
                   'claim_id': request['claim_id'], 'full_campaign_complete': request['mode'] == 'safe-queue',
                   'receipt': receipt})
            return 'STOP'
        self.save('STOPPED_HARD_FAILURE' if category != 'UNKNOWN' else 'STOPPED_UNKNOWN_OWNED_JOB',
                  active_request=request if category == 'UNKNOWN' else None, last_terminal=receipt)
        atomic(self.out / 'FAILED.json', {'at': now(), 'classification': category,
               'claim_id': request['claim_id'], 'receipt': receipt, 'automatic_retry_permitted': False})
        return 'STOP'

    def process_event(self):
        if not self.eligible_path.exists(): return 'WAIT'
        readiness = validate_readiness(read(self.readiness_path)); eligibility = read(self.eligible_path)
        selection = select_candidate(eligibility, readiness, set(self.state['consumed_windows']))
        if selection is None:
            self.save('WAIT_ELIGIBLE_ACCEPTED_NODE'); return 'WAIT'
        request = make_request(selection, readiness, eligibility, sha(self.readiness_path))
        directory = self.out / 'claims' / request['claim_id']; directory.mkdir(parents=True, exist_ok=True)
        require(not (directory / 'REQUEST.json').exists(), 'Consumed window claim unexpectedly duplicated')
        atomic(directory / 'REQUEST.json', request)
        # Commit before SSH. If SSH times out, the claim remains active/unknown.
        self.state['consumed_windows'].extend(r['window_id'] for r in request['gpus'])
        self.save('CLAIMED_BEFORE_REMOTE_ACTION', active_request=request)
        observation = rpc(request['node_readiness']['connection'], 'launch', request, timeout=420)
        return self.handle_observation(request, observation)

    def run(self):
        require(not (self.out / 'FAILED.json').exists(), 'Hard/unknown failure needs explicit root review; no automatic restart')
        if self.state.get('active_request'):
            request = self.state['active_request']
            result = self.handle_observation(request, rpc(request['node_readiness']['connection'], 'status', request))
            if result == 'STOP': return
        with DirectoryEvents(self.eligible_path.parent) as events:
            if self.process_event() == 'STOP': return
            while time.monotonic() < self.deadline:
                names = events.wait(min(60, max(0, self.deadline - time.monotonic())))
                if self.eligible_path.name in names or '*OVERFLOW*' in names:
                    if self.process_event() == 'STOP': return
        self.save('FINITE_EVENT_WAIT_DEADLINE')


def main(argv=None):
    # The daemon, SSH bootstrap, source imports and CPU prepare see no GPUs.
    # Only the context-free UUID probe and bridge's real GPU children opt in.
    os.environ.update(PUBLIC_DAEMON_ENV)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', '_node', '_worker'))
    parser.add_argument('--readiness', default=str(HERE / 'AUTO_NODE_READINESS_V2.json'))
    parser.add_argument('--eligible', default=str(HERE / 'idle_watch/ELIGIBLE.json'))
    parser.add_argument('--out', default=str(OUT))
    parser.add_argument('--stop-after-start', action='store_true')
    parser.add_argument('--max-days', type=float, default=30)
    parser.add_argument('--action', dest='node_action', choices=('launch', 'status', 'wait'))
    parser.add_argument('--request')
    args = parser.parse_args(argv)
    if args.action == '_worker': worker(args.request); return
    if args.action == '_node':
        request = json.load(sys.stdin)
        require(re.fullmatch('[0-9a-f]{24}', request.get('claim_id', '')), 'Invalid node claim identity')
        context = execution_context(request)
        try:
            if args.node_action == 'launch': value = node_launch(request)
            elif args.node_action == 'wait': value = wait_owned(request, min(int(request['wait_seconds']), 30 * 86400))
            else: value = inspect_owned(request)
        except (ValueError, BlockingIOError) as error:
            value = {'status': 'TERMINAL', 'claim_id': request['claim_id'], 'receipt': {
                'status': 'FAIL', 'classification': 'HARD_FAILURE', 'error': repr(error),
                'natural_exit': False, 'at': now(), 'automatic_retry_permitted': False}}
        value['execution_context'] = context
        print(json.dumps(value, ensure_ascii=False)); return
    require(0 < args.max_days <= 30, 'Event consumer deadline must be <=30days')
    readiness = validate_readiness(read(args.readiness))
    require(sha(TRANSPORT) == readiness['transport_source_sha256'], 'Local bridge source differs')
    require(sha(PROBE) == readiness['probe_source_sha256'], 'Local CUDA probe source differs')
    require(sha(CAMPAIGN / 'experiment_config.json') == readiness['original_config_sha256'], 'Original config differs')
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    config = {'schema': SCHEMA, 'auto_source_sha256': sha(__file__), 'readiness_path': str(Path(args.readiness).resolve()),
        'eligible_path': str(Path(args.eligible).resolve()), 'scientific_config_sha256': readiness['original_config_sha256'],
        'transport_source_sha256': readiness['transport_source_sha256'], 'probe_source_sha256': readiness['probe_source_sha256'],
        'allowed_nodes': list(ALLOWED_NODES), 'GPU_polling': False, 'maximum_days': args.max_days,
        'stop_after_start': args.stop_after_start, 'public_daemon_environment_override': PUBLIC_DAEMON_ENV,
        'v1_source_sha256': V1_SOURCE_SHA, 'v1_cross_version_lock': str(V1_OUT / 'claim.lock'),
        'namespace_entry_source_sha256': ENTRY_SHA,
        'namespace_entry_prefix': ENTRY_PREFIX}
    config_path = out / 'CONFIG.json'
    if config_path.exists(): require(read(config_path) == config, 'Immutable consumer configuration differs')
    else: atomic(config_path, config)
    atomic(out / 'PREPARED.json', {'at': now(), 'status': 'PASS_CPU_PREPARE_ONLY', 'config': config,
                                 'readiness_snapshot_sha256': sha(args.readiness), 'GPU_queries': 0, 'remote_actions': 0})
    if args.action == 'prepare': print(json.dumps({'status': 'PASS_CPU_PREPARE_ONLY', 'out': str(out)})); return
    with consumer_locks(out):
        old = out / 'PROCESS.json'
        if old.exists():
            require(process_state(read(old)) in ('EXITED', 'EXITED_IDENTITY_CHANGED'),
                    'Another event consumer is active or its identity is unreadable')
        atomic(out / 'PROCESS.json', {'at': now(), **process_identity(os.getpid()),
               'config': config, 'GPU_queries': 0, 'no_reservation_or_foreign_mutation': True,
               'public_environment_override': PUBLIC_DAEMON_ENV})
        try:
            Consumer(out, args.readiness, args.eligible, stop_after_start=args.stop_after_start, max_days=args.max_days).run()
        except BaseException as error:
            atomic(out / 'FAILED.json', {'at': now(), 'status': 'FAIL_CLOSED', 'error': repr(error),
                   'traceback': traceback.format_exc(), 'automatic_retry_permitted': False})
            raise


if __name__ == '__main__': main()
