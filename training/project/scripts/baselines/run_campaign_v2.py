#!/usr/bin/env python3
"""Run a sealed baseline DAG without touching other users' GPU processes.

V2 reads one process snapshot per adoption/monitoring decision, avoiding the
normal-exit race in the frozen V1 controller. V1 is never changed.

Each GPU stage receives one physical card from 0/3/6/7. A flock and a fresh
nvidia-smi XML inspection are both required. Child processes have independent
sessions; controller restart adopts only exact UID/PID/start-ticks/argv/cwd
identities. No process is killed. Only explicitly permitted exit codes may be
retried once, with existing resumable artifacts and unchanged arguments.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

SCHEMA = 'usersim_baseline_campaign_plan_v1'
STATE_SCHEMA = 'usersim_baseline_campaign_state_v1'
SHARED = Path('/data3/lyq/usersim_baselines_20261022')
GPUS = (0, 3, 6, 7)
TERMINAL = {'PASS', 'FAIL'}
DESKTOP_NAMES = {'snapd-desktop-integration', 'Xorg', 'Xwayland', 'gnome-shell'}
IMPLEMENTATION_REVISION = 'baseline_campaign_v2_single_snapshot'
PARENT_SOURCE_PATH = Path(__file__).resolve().with_name('run_campaign.py')
PARENT_SOURCE_SHA256 = '5158d59d7ae49b3e46cc2f806fefb48833058b6a8b0d4922ad10b4fefd1591a7'
_READ_PROCESS = object()


def require(condition, message):
    if not condition: raise ValueError(message)


def now(): return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with temp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    temp.replace(path)


def read(path): return json.loads(Path(path).read_text())


def resolve_file(spec, workdir):
    value = spec['path'] if isinstance(spec, dict) else spec
    require(isinstance(value, str) and value, 'Artifact path missing')
    p = Path(value)
    return (Path(workdir) / p).resolve() if not p.is_absolute() else p.resolve()


def validate_plan(plan):
    require(plan.get('schema', SCHEMA) == SCHEMA and isinstance(plan.get('stages'), list)
            and plan['stages'], 'Invalid campaign plan')
    require(tuple(plan.get('gpu_ids', GPUS)) == GPUS, 'Only physical GPUs 0/3/6/7 are authorized')
    require(isinstance(plan.get('source_sha256'), dict) and plan['source_sha256'], 'Plan needs pinned runtime sources')
    keys = [s.get('key') for s in plan['stages']]
    require(all(isinstance(k, str) and re.fullmatch(r'[A-Za-z0-9_.-]+', k) for k in keys)
            and len(keys) == len(set(keys)), 'Invalid/duplicate stage keys')
    for stage in plan['stages']:
        require(stage.get('resource') in ('cpu', 'gpu'), 'Unknown stage resource')
        require(isinstance(stage.get('argv'), list) and stage['argv']
                and all(isinstance(x, str) and x for x in stage['argv']), 'Stage argv must be explicit string list')
        require(Path(stage['argv'][0]).is_absolute(), 'Use an absolute executable path')
        require(Path(stage['workdir']).is_absolute() and Path(stage['workdir']).is_dir(), 'Invalid stage workdir')
        deps = stage.get('dependencies', [])
        require(isinstance(deps, list) and len(deps) == len(set(deps))
                and all(x in keys and x != stage['key'] for x in deps), 'Invalid stage dependencies')
        require(isinstance(stage.get('ready_files', []), list)
                and isinstance(stage.get('complete_files'), list) and stage['complete_files'], 'Need explicit completion artifacts')
        require(isinstance(stage.get('retry_exit_codes', []), list)
                and all(type(x) is int and x != 0 for x in stage.get('retry_exit_codes', [])), 'Retries require explicit nonzero recoverable exit codes')
        require(stage.get('max_retries', 1) in (0, 1), 'At most one unchanged recovery attempt is allowed')
    remaining = set(keys); done = set()
    while remaining:
        ready = {s['key'] for s in plan['stages'] if s['key'] in remaining and set(s.get('dependencies', [])) <= done}
        require(ready, 'Campaign dependencies contain a cycle')
        remaining -= ready; done |= ready
    return plan


def file_pins(specs, workdir, require_status=False):
    pins = {}
    for spec in specs:
        p = resolve_file(spec, workdir)
        require(p.is_file() and p.stat().st_size > 0, 'Missing/empty artifact: ' + str(p))
        sha = digest(p)
        if isinstance(spec, dict) and spec.get('sha256'):
            require(sha == spec['sha256'], 'Artifact hash differs: ' + str(p))
        if require_status and (p.suffix == '.json' or p.name == 'COMPLETE'):
            payload = read(p)
            if isinstance(payload, dict) and 'status' in payload:
                require(str(payload['status']).upper() in {'PASS', 'SUCCESS', 'COMPLETE', 'COMPLETED', 'READY'},
                        'Producer reports a failed artifact: ' + str(p))
        pins[str(p)] = {'sha256': sha, 'bytes': p.stat().st_size}
    return pins


def verify_pins(pins):
    for path, info in pins.items():
        p = Path(path)
        require(p.is_file() and p.stat().st_size == info['bytes'] and digest(p) == info['sha256'],
                'Sealed artifact changed: ' + path)


def process_identity(pid):
    path = Path('/proc') / str(pid)
    try:
        stat = (path / 'stat').read_text(); tail = stat[stat.rfind(')') + 2:].split()
        if tail[0] == 'Z': return None
        uid = int(next(x for x in (path / 'status').read_text().splitlines() if x.startswith('Uid:')).split()[1])
        argv = [x.decode() for x in (path / 'cmdline').read_bytes().split(b'\0') if x]
        return {'pid': int(pid), 'uid': uid, 'start_ticks': int(tail[19]),
                'argv': argv, 'cwd': str((path / 'cwd').resolve()), 'session_id': os.getsid(pid)}
    except (FileNotFoundError, ProcessLookupError): return None


def verify_process(expected, actual=_READ_PROCESS):
    # Callers that already inspected /proc pass that exact snapshot. Reading it
    # twice can mistake a task's normal exit for a changed/reused PID.
    if actual is _READ_PROCESS:
        actual = process_identity(expected['pid'])
    require(actual == expected and actual is not None and actual['uid'] == os.getuid(),
            'Running PID identity differs; refusing to adopt or signal it')
    return actual


def parse_gpu_xml(xml, gpu):
    root = ET.fromstring(xml); cards = root.findall('gpu')
    require(len(cards) == 1, 'GPU probe must return exactly the requested card')
    card = cards[0]
    minor = card.findtext('minor_number')
    require(minor is not None and int(minor) == gpu, 'nvidia-smi GPU identity mismatch')
    raw = card.findtext('fb_memory_usage/used', '')
    m = re.fullmatch(r'\s*([0-9.]+)\s*(MiB|GiB)\s*', raw)
    require(m is not None, 'GPU memory accounting unavailable')
    memory = float(m[1]) * (1024 if m[2] == 'GiB' else 1)
    processes = []
    for p in card.findall('processes/process_info'):
        kind, name = p.findtext('type'), p.findtext('process_name', '')
        processes.append({'pid': p.findtext('pid'), 'type': kind, 'name': name})
        require(kind == 'G' and Path(name).name in DESKTOP_NAMES, 'GPU has a compute/unknown/foreign application')
    require(memory < 512, 'GPU memory is not idle (<512MiB required)')
    return {'gpu': gpu, 'memory_used_mib': memory, 'processes': processes, 'status': 'PASS'}


def probe_gpu(gpu):
    require(gpu in GPUS, 'Unauthorized physical GPU')
    result = subprocess.run(['nvidia-smi', '-i', str(gpu), '-q', '-x'], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
    require(result.returncode == 0, 'nvidia-smi probe failed: ' + result.stderr[-500:])
    return parse_gpu_xml(result.stdout, gpu)


def task_environment(shared, resource, gpu=None, extra=None):
    shared = Path(shared)
    env = dict(os.environ); env.update(extra or {})
    paths = {'HF_HOME': shared / 'cache/huggingface', 'HF_HUB_CACHE': shared / 'cache/huggingface/hub',
        'HF_DATASETS_CACHE': shared / 'cache/huggingface/datasets', 'TORCH_HOME': shared / 'cache/torch',
        'XDG_CACHE_HOME': shared / 'cache', 'VLLM_CACHE_ROOT': shared / 'cache/vllm',
        'TRITON_CACHE_DIR': shared / 'cache/triton', 'TORCHINDUCTOR_CACHE_DIR': shared / 'cache/inductor',
        'MPLCONFIGDIR': shared / 'cache/matplotlib', 'TMPDIR': shared / 'cache/tmp',
        'TEMP': shared / 'cache/tmp', 'TMP': shared / 'cache/tmp'}
    for name, path in paths.items(): path.mkdir(parents=True, exist_ok=True); env[name] = str(path)
    env['CUDA_VISIBLE_DEVICES'] = str(gpu) if resource == 'gpu' else ''
    env['PYTHONUNBUFFERED'] = '1'
    env['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    env['TOKENIZERS_PARALLELISM'] = 'false'
    return env


class Campaign:
    def __init__(self, plan_path, out, shared=SHARED, max_cpu=2):
        self.plan_path, self.out, self.shared = Path(plan_path).resolve(), Path(out).resolve(), Path(shared).resolve()
        self.plan_sha = digest(self.plan_path); self.plan = validate_plan(read(self.plan_path))
        self.max_cpu = max_cpu; require(max_cpu >= 1, 'Positive CPU concurrency required')
        self.source_path = Path(__file__).resolve(); self.source_sha = digest(self.source_path)
        self.out.mkdir(parents=True, exist_ok=True); (self.out / 'stages').mkdir(exist_ok=True)
        self.children = {}; self.locks = {}; self.log_handles = {}
        self.controller_lock = (self.out / '.controller.lock').open('a')
        fcntl.flock(self.controller_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = {'schema': STATE_SCHEMA, 'plan_path': str(self.plan_path), 'plan_sha256': self.plan_sha,
                  'controller_source_sha256': self.source_sha, 'gpu_ids': list(GPUS),
                  'implementation_revision': IMPLEMENTATION_REVISION,
                  'parent_controller_source_path': str(PARENT_SOURCE_PATH),
                  'parent_controller_source_sha256': PARENT_SOURCE_SHA256,
                  'shared': str(self.shared), 'max_cpu': max_cpu}
        cp = self.out / 'campaign_config.json'
        if cp.exists(): require(read(cp) == config, 'Campaign plan/controller/config changed; use a separately audited run')
        else: atomic_json(cp, config)
        self.config = config; self.check_identity()
        self.states = {}
        for stage in self.plan['stages']:
            directory = self.out / 'stages' / stage['key']; directory.mkdir(exist_ok=True)
            state_path = directory / 'state.json'
            state = read(state_path) if state_path.exists() else {'key': stage['key'], 'status': 'PENDING',
                'attempts': [], 'stage_sha256': json_hash(stage), 'plan_sha256': self.plan_sha}
            require(state['stage_sha256'] == json_hash(stage) and state['plan_sha256'] == self.plan_sha,
                    'Resumed stage identity differs')
            self.states[stage['key']] = state
            if state['status'] == 'PASS': self.verify_complete(stage)
            elif state['status'] == 'RUNNING': self.adopt(stage)

    def stage_dir(self, stage): return self.out / 'stages' / stage['key']

    def save(self, stage): atomic_json(self.stage_dir(stage) / 'state.json', self.states[stage['key']])

    def check_identity(self):
        require(digest(PARENT_SOURCE_PATH) == PARENT_SOURCE_SHA256,
                'Frozen parent controller source changed; V2 provenance no longer verifies')
        require(digest(self.plan_path) == self.plan_sha and digest(self.source_path) == self.source_sha,
                'Controller/plan changed while running; no further stages may launch')
        root = Path(self.plan.get('source_root', self.plan_path.parent)).resolve()
        for name, sha in self.plan['source_sha256'].items():
            path = Path(name) if Path(name).is_absolute() else root / name
            require(digest(path) == sha, 'Pinned campaign runtime source changed: ' + name)

    def acquire_gpu(self, gpu, idle=True):
        (self.shared / 'locks').mkdir(parents=True, exist_ok=True)
        f = (self.shared / 'locks' / ('gpu' + str(gpu) + '.lock')).open('a')
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            evidence = probe_gpu(gpu) if idle else None
            self.locks[gpu] = f
            return evidence
        except (BlockingIOError, ValueError, OSError, subprocess.TimeoutExpired):
            f.close(); raise

    def release_gpu(self, gpu):
        if gpu in self.locks:
            self.locks.pop(gpu).close()

    def adopt(self, stage):
        state = self.states[stage['key']]; attempt = state['attempts'][-1]
        identity = attempt['process_identity']
        actual = process_identity(identity['pid'])
        if actual is not None:
            verify_process(identity, actual)
            require(identity['argv'] == attempt['argv'] and identity['cwd'] == stage['workdir']
                    and identity['session_id'] == identity['pid'], 'Saved process is not this independent task')
            if stage['resource'] == 'gpu': self.acquire_gpu(attempt['gpu'], idle=False)
            self.children[stage['key']] = None
        else:
            # A dead adopted process has no reliable exit code. Only complete
            # producer artifacts can prove success; absence never triggers retry.
            self.finish(stage, None, lost=True)

    def resume_argv(self, stage):
        argv = list(stage['argv']); flag = stage.get('resume_flag', '--resume')
        files = stage.get('resume_files', [])
        if flag and files and all(resolve_file(x, stage['workdir']).is_file() for x in files) and flag not in argv:
            argv.append(flag)
        return argv

    def launch(self, stage, gpu=None, probe=None):
        self.check_identity(); state = self.states[stage['key']]
        for key in stage.get('dependencies', []):
            dependency = next(s for s in self.plan['stages'] if s['key'] == key)
            self.verify_complete(dependency)
        ready_pins = file_pins(stage.get('ready_files', []), stage['workdir'])
        argv = self.resume_argv(stage)
        # Starting over an existing failed producer output without an explicit
        # resume proof is unsafe; permitted retries must be actual resumption.
        if state['attempts']:
            flag = stage.get('resume_flag', '--resume')
            require(flag and flag in argv and stage.get('resume_files'), 'Retry has no verified resumable output')
        log_path = self.stage_dir(stage) / 'run.log'; handle = log_path.open('ab')
        env = task_environment(self.shared, stage['resource'], gpu, stage.get('env'))
        child = subprocess.Popen(argv, cwd=stage['workdir'], env=env, stdin=subprocess.DEVNULL,
                                 stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        identity = process_identity(child.pid)
        # Ultra-short CPU commands may finish before /proc is inspected.
        if identity is not None:
            require(identity['argv'] == argv and identity['uid'] == os.getuid()
                    and identity['cwd'] == stage['workdir'] and identity['session_id'] == child.pid,
                    'Launched child canonical identity does not match its command')
        attempt = {'attempt': len(state['attempts']) + 1, 'started_at': now(), 'argv': argv,
            'process_identity': identity or {'pid': child.pid, 'exited_before_identity': True},
            'pid': child.pid, 'gpu': gpu, 'gpu_probe': probe, 'ready_files_sha256': ready_pins,
            'plan_sha256': self.plan_sha, 'config_sha256': json_hash(self.config),
            'environment': {k: env[k] for k in ('CUDA_VISIBLE_DEVICES', 'HF_HOME', 'TORCH_HOME', 'TMPDIR')},
            'log_path': str(log_path)}
        state['attempts'].append(attempt); state['status'] = 'RUNNING'; state.pop('waiting_reason', None)
        self.children[stage['key']] = child; self.log_handles[stage['key']] = handle; self.save(stage)

    def verify_complete(self, stage):
        marker = read(self.stage_dir(stage) / 'COMPLETE.json')
        require(marker.get('status') == 'PASS' and marker.get('plan_sha256') == self.plan_sha
                and marker.get('stage_sha256') == json_hash(stage), 'Stage completion identity differs')
        verify_pins(marker['files_sha256'])
        return marker

    def finish(self, stage, exit_code, lost=False):
        state = self.states[stage['key']]; attempt = state['attempts'][-1]
        self.children.pop(stage['key'], None)
        handle = self.log_handles.pop(stage['key'], None)
        if handle: handle.close()
        self.release_gpu(attempt.get('gpu'))
        attempt.update(finished_at=now(), exit_code=exit_code, exit_code_observed=not lost)
        try:
            require(exit_code == 0 or lost, 'Child exited with code ' + str(exit_code))
            verify_pins(attempt['ready_files_sha256'])
            pins = file_pins(stage['complete_files'], stage['workdir'], require_status=True)
            marker = {'schema': STATE_SCHEMA, 'status': 'PASS', 'key': stage['key'],
                'plan_sha256': self.plan_sha, 'stage_sha256': json_hash(stage),
                'controller_source_sha256': self.source_sha, 'files_sha256': pins,
                'attempt': attempt, 'finished_at': now()}
            atomic_json(self.stage_dir(stage) / 'COMPLETE.json', marker)
            state['status'] = 'PASS'
        except (ValueError, FileNotFoundError, json.JSONDecodeError) as error:
            state['error'] = str(error)
            ready_unchanged = True
            try: verify_pins(attempt['ready_files_sha256'])
            except (ValueError, FileNotFoundError) as e:
                ready_unchanged = False; state['error'] += '; unsafe recovery: ' + str(e)
            can_retry = (not lost and exit_code in stage.get('retry_exit_codes', [])
                         and len(state['attempts']) <= stage.get('max_retries', 1)
                         and ready_unchanged
                         and stage.get('resume_files')
                         and all(resolve_file(x, stage['workdir']).is_file() for x in stage['resume_files']))
            state['status'] = 'PENDING' if can_retry else 'FAIL'
            if can_retry: state['recovery_reason'] = 'one explicit recoverable exit code; same argv/inputs/seed'
        self.save(stage)

    def tick(self):
        self.check_identity()
        for stage in self.plan['stages']:
            if stage['key'] not in self.children: continue
            child = self.children[stage['key']]
            if child is None:
                expected = self.states[stage['key']]['attempts'][-1]['process_identity']
                actual = process_identity(expected['pid'])
                if actual is None: self.finish(stage, None, lost=True)
                else: verify_process(expected, actual)
            else:
                code = child.poll()
                if code is not None: self.finish(stage, code)
        for stage in self.plan['stages']:
            state = self.states[stage['key']]
            if state['status'] != 'PENDING': continue
            dependencies = [self.states[x]['status'] for x in stage.get('dependencies', [])]
            if 'FAIL' in dependencies:
                state.update(status='FAIL', blocked=True, error='dependency_failed'); self.save(stage); continue
            if any(x != 'PASS' for x in dependencies): continue
            try: file_pins(stage.get('ready_files', []), stage['workdir'])
            except (ValueError, FileNotFoundError) as e:
                state['waiting_reason'] = str(e); self.save(stage); continue
            if stage['resource'] == 'cpu':
                running_cpu = sum(s['resource'] == 'cpu' and s['key'] in self.children for s in self.plan['stages'])
                if running_cpu >= self.max_cpu: continue
                try: self.launch(stage)
                except (ValueError, OSError) as e:
                    state.update(status='FAIL', error='launch: ' + str(e)); self.save(stage)
            else:
                for gpu in GPUS:
                    if gpu in self.locks: continue
                    try: probe = self.acquire_gpu(gpu)
                    except (BlockingIOError, ValueError, OSError, subprocess.TimeoutExpired) as e:
                        state['waiting_reason'] = str(e); continue
                    try: self.launch(stage, gpu, probe)
                    except (ValueError, OSError) as e:
                        self.release_gpu(gpu); state.update(status='FAIL', error='launch: ' + str(e)); self.save(stage)
                    break
                self.save(stage)
        summary = {'schema': STATE_SCHEMA, 'updated_at': now(), 'plan_sha256': self.plan_sha,
            'controller_source_sha256': self.source_sha, 'pid': os.getpid(),
            'counts': dict(Counter(x['status'] for x in self.states.values())), 'stages': self.states}
        atomic_json(self.out / 'status.json', summary)
        done = all(s['status'] in TERMINAL for s in self.states.values())
        if done:
            for stage in self.plan['stages']:
                if self.states[stage['key']]['status'] == 'PASS': self.verify_complete(stage)
            atomic_json(self.out / 'COMPLETE.json', {'schema': STATE_SCHEMA,
                'status': 'FAIL' if any(s['status'] == 'FAIL' for s in self.states.values()) else 'PASS',
                'plan_sha256': self.plan_sha, 'controller_source_sha256': self.source_sha,
                'counts': summary['counts'], 'status_sha256': digest(self.out / 'status.json'), 'finished_at': now()})
        return done

    def close(self):
        # Deliberately no child signals. Independent sessions continue if this
        # supervisor stops; exact process identities permit audited adoption.
        for handle in self.log_handles.values(): handle.close()
        for handle in self.locks.values(): handle.close()
        self.controller_lock.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', required=True, type=Path); p.add_argument('--out', required=True, type=Path)
    p.add_argument('--shared', type=Path, default=SHARED); p.add_argument('--max-cpu', type=int, default=2)
    p.add_argument('--poll-seconds', type=float, default=5); p.add_argument('--detach', action='store_true')
    p.add_argument('--once', action='store_true', help='One scheduler iteration, mainly for inspection/tests')
    args = p.parse_args(argv)
    require(0 < args.poll_seconds <= 60, 'Polling interval must be in (0,60] seconds')
    if args.detach:
        args.out.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), '--plan', str(args.plan.resolve()),
               '--out', str(args.out.resolve()), '--shared', str(args.shared.resolve()),
               '--max-cpu', str(args.max_cpu), '--poll-seconds', str(args.poll_seconds)]
        with (args.out / 'controller.log').open('ab') as f:
            child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                start_new_session=True, env=task_environment(args.shared, 'cpu'))
        identity = process_identity(child.pid)
        atomic_json(args.out / 'controller_process.json', {'argv': cmd, 'process_identity': identity,
                    'pid': child.pid, 'plan_sha256': digest(args.plan), 'started_at': now()})
        print(json.dumps({'pid': child.pid, 'log': str(args.out / 'controller.log')})); return 0
    campaign = Campaign(args.plan, args.out, args.shared, args.max_cpu)
    try:
        while True:
            done = campaign.tick()
            if done or args.once: break
            time.sleep(args.poll_seconds)
        return 1 if done and read(args.out / 'COMPLETE.json')['status'] != 'PASS' else 0
    except Exception as e:
        atomic_json(args.out / 'CONTROLLER_FAILED.json', {'status': 'FAIL', 'error': str(e),
                    'plan_sha256': campaign.plan_sha, 'time': now(), 'children_not_signaled': True})
        raise
    finally: campaign.close()


if __name__ == '__main__': raise SystemExit(main())
