#!/usr/bin/env python3
"""Pause-safe rank-hint inference campaign, followed by the unchanged RL queue.

All GPU children use physical GPU 0 and the original queue's UUID flock. A
normal evaluation failure still hands training back; an explicit stop/cancel
of this campaign keeps it paused. No original source or frozen recipe changes.
"""
from __future__ import annotations

import argparse
import ast
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_sidreasoner_domain_rl_var_k_queue as q

SCHEMA = 'sidreasoner_rank_hint_campaign_v1'
QUEUE = 'scripts/run_sidreasoner_domain_rl_var_k_queue.py'
HINT_EVALUATOR = 'scripts/evaluate_sidreasoner_rank_hint.py'
PLAIN_EVALUATOR = 'scripts/evaluate_sidreasoner_domain_rl_var_k.py'
REPORTER = 'scripts/report_sidreasoner_rank_hint.py'
SELF = 'scripts/run_sidreasoner_rank_hint_campaign.py'
SOURCES = (SELF, QUEUE, HINT_EVALUATOR, PLAIN_EVALUATOR, REPORTER)
STOP_PATHS = ('control.json', 'STOPPED.json', 'rl/amazon_games/STOP_REQUEST.json',
              'rl/amazon_games/STOPPED.json')
read, digest, atomic, require, now = q.read, q.digest, q.atomic, q.require, q.now


class CampaignStopped(RuntimeError):
    pass


def path(value, *, resolve=True):
    p = Path(value)
    if not p.is_absolute(): p = ROOT / p
    p = p.resolve() if resolve else Path(os.path.abspath(p))
    require(p.is_relative_to(ROOT.resolve()), 'Configured path escaped ROOT: ' + str(p))
    return p


def load_config(filename):
    cfg = read(filename)
    required = {'schema', 'out', 'python', 'model', 'model_lock', 'old_run', 'old_queue_config',
                'queue_plan_sha256', 'paused_checkpoint', 'report_config', 'report_out', 'jobs'}
    allowed = required | {'micro_max_rows', 'micro_max_tokens', 'poll_seconds', 'resume_timeout_seconds'}
    require(required <= set(cfg) <= allowed and cfg['schema'] == SCHEMA, 'Wrong rank-hint campaign config')
    cfg = dict(cfg)
    for key in ('out', 'model', 'model_lock', 'old_run', 'old_queue_config', 'paused_checkpoint',
                'report_config', 'report_out'):
        cfg[key] = str(path(cfg[key]))
    cfg['python'] = str(path(cfg['python'], resolve=False))
    require(Path(cfg['python']).is_file() and os.access(cfg['python'], os.X_OK), 'Missing campaign Python')
    cfg.setdefault('micro_max_rows', 24); cfg.setdefault('micro_max_tokens', 49152)
    cfg.setdefault('poll_seconds', 30); cfg.setdefault('resume_timeout_seconds', 900)
    require(all(type(cfg[k]) is int and cfg[k] > 0 for k in
                ('micro_max_rows', 'micro_max_tokens', 'poll_seconds', 'resume_timeout_seconds'))
            and cfg['micro_max_tokens'] >= 10048, 'Invalid campaign batch/poll settings')
    out, old = Path(cfg['out']), Path(cfg['old_run'])
    require(out != old and not out.is_relative_to(old) and not old.is_relative_to(out)
            and out != ROOT.resolve(), 'Campaign and original queue need independent outputs')
    require(Path(cfg['report_out']).is_relative_to(out), 'Report must be in the new campaign output')
    require(Path(cfg['paused_checkpoint']).parent == old / 'rl/amazon_games/checkpoints',
            'Only the paused Games queue checkpoint can be handed back')
    require(isinstance(cfg['queue_plan_sha256'], str) and len(cfg['queue_plan_sha256']) == 64,
            'Original queue plan SHA is required')
    require(isinstance(cfg['jobs'], list) and bool(cfg['jobs']), 'At least one full-split evaluation is required')
    normalized = []; names = set(); outputs = set()
    for raw in cfg['jobs']:
        require(set(raw) <= {'name', 'domain', 'epoch', 'data', 'labels', 'adapter', 'out', 'variant'}
                and {'name', 'domain', 'epoch', 'data', 'labels', 'adapter', 'out'} <= set(raw), 'Wrong evaluation job keys')
        job = dict(raw); job.setdefault('variant', 'rank_hint')
        require(isinstance(job['name'], str) and job['name'] and all(c.isalnum() or c in '_-' for c in job['name'])
                and job['name'] not in names, 'Unsafe or duplicate job name')
        require(job['domain'] == 'amazon_industrial' and type(job['epoch']) is int and job['epoch'] in (0, 1, 2)
                and job['variant'] in ('rank_hint', 'no_hint'), 'Only Industrial complete-epoch paired evaluation is authorized')
        for key in ('data', 'labels', 'adapter', 'out'): job[key] = str(path(job[key]))
        require(Path(job['out']).is_relative_to(out) and Path(job['out']) != out
                and job['out'] not in outputs, 'Evaluation outputs must be distinct campaign subdirectories')
        for key in ('data', 'labels', 'adapter'):
            source = Path(job[key])
            require(source != out and not source.is_relative_to(out) and not out.is_relative_to(source),
                    'Evaluation input overlaps campaign output')
        names.add(job['name']); outputs.add(job['out']); normalized.append(job)
    cfg['jobs'] = normalized
    return cfg


def source_paths(old_cfg):
    names = set(SOURCES)
    for filename in (HINT_EVALUATOR, PLAIN_EVALUATOR, REPORTER):
        for node in ast.parse((ROOT / filename).read_text()).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'SOURCES' for t in node.targets):
                values = ast.literal_eval(node.value)
                require(isinstance(values, (list, tuple)) and all(isinstance(v, str) for v in values),
                        'Source closure must be a static string sequence')
                names.update(values)
    return sorted({str(path(p)) for p in names} | set(q.source_paths(old_cfg)))


def paused_identity(cfg, *, require_latest=False):
    checkpoint = Path(cfg['paused_checkpoint']); marker = read(checkpoint / 'COMPLETE')
    progress = read(checkpoint / 'progress.json'); config = read(checkpoint / 'run_config.json')
    require(marker.get('schema') == 'sidreasoner_domain_rl_var_k_checkpoint_v4'
            and marker.get('stage') == q.STAGE and marker.get('domain') == 'amazon_games'
            and marker.get('update') == progress.get('update') and marker.get('epoch') == progress.get('epoch')
            and set(marker.get('files_sha256', {})) == set(q.CP_FILES), 'Paused checkpoint seal/cursor is incomplete')
    for name, expected in marker['files_sha256'].items():
        require(digest(checkpoint / name) == expected, 'Paused checkpoint file changed: ' + name)
    require(config == read(checkpoint.parents[1] / 'run_config.json')
            and config.get('stage') == q.STAGE and config.get('domain') == 'amazon_games'
            and config.get('reward_weight') == .8 and config.get('ce_weight') == .2 and config.get('kl_weight') == .001
            and type(progress.get('update')) is int and progress['update'] > 0,
            'Paused checkpoint differs from its unchanged Games training run')
    if require_latest:
        require(Path((checkpoint.parents[1] / 'latest_checkpoint.txt').read_text().strip()).resolve() == checkpoint,
                'Queue latest checkpoint moved after the requested pause')
    return {'path': str(checkpoint), 'complete_sha256': digest(checkpoint / 'COMPLETE'),
            'files_sha256': marker['files_sha256'], 'progress': progress}


def bind_native(directory, evidence):
    directory = Path(directory); q.bind_seal(directory, evidence)
    manifest = read(directory / 'manifest.json')
    for spec in manifest.get('files', {}).values():
        target = (directory / spec['file']).resolve()
        require(target.is_relative_to(directory.resolve()), 'Native file escaped its sealed input')
        q.bind(target, evidence, spec['sha256'])


def freeze(filename, cfg):
    out = Path(cfg['out']); old_cfg = q.load_config(cfg['old_queue_config'])
    require(Path(old_cfg['out']) == Path(cfg['old_run']) and old_cfg['allowed_gpus'] == [0]
            and old_cfg['max_parallel'] == 1 and old_cfg['python'] == cfg['python']
            and old_cfg['model'] == cfg['model'] and old_cfg['model_lock'] == cfg['model_lock'],
            'Resume target differs from the unchanged GPU-0 queue')
    queue_plan = Path(cfg['old_run']) / 'queue_plan.json'
    require(digest(queue_plan) == cfg['queue_plan_sha256'], 'Original queue plan differs')
    q.verify_plan(cfg['old_queue_config'], old_cfg, read(queue_plan), full=True)
    plan_path = out / 'campaign_plan.json'
    if plan_path.exists():
        plan = read(plan_path); verify_plan(filename, cfg, plan, full=True); return old_cfg, plan
    identity = paused_identity(cfg, require_latest=True)
    sources = {name: digest(name) for name in source_paths(old_cfg)}; evidence = {}
    for filename_ in (queue_plan, Path(cfg['old_queue_config']), Path(cfg['report_config'])):
        q.bind(filename_, evidence)
    checkpoint = Path(cfg['paused_checkpoint']); q.bind(checkpoint / 'COMPLETE', evidence)
    for name, expected in identity['files_sha256'].items(): q.bind(checkpoint / name, evidence, expected)
    for job in cfg['jobs']:
        bind_native(job['data'], evidence); q.bind_seal(job['labels'], evidence)
        for name in q.INIT_FILES: q.bind(Path(job['adapter']) / name, evidence)
    stop_markers = {name: digest(Path(cfg['old_run']) / name) for name in STOP_PATHS
                    if (Path(cfg['old_run']) / name).exists()}
    if 'control.json' in stop_markers:
        control = read(Path(cfg['old_run']) / 'control.json')
        require(control.get('stop') is True and control.get('reason') == 'user_requested_rank_hint_evaluation',
                'Only this rank-hint pause request may be cleared automatically')
    assignment = read(Path(cfg['old_run']) / 'assignments/amazon_games.json')
    require(assignment.get('gpu', {}).get('index') == 0 and assignment['gpu'].get('uuid'),
            'Paused domain is not assigned to physical GPU 0')
    plan = {'schema': SCHEMA + '_plan', 'config': cfg, 'config_path': str(Path(filename).resolve()),
            'config_sha256': digest(filename), 'machine': q.machine_identity(),
            'sources_sha256': sources, 'evidence_sha256': evidence, 'paused_checkpoint': identity,
            'stop_markers_sha256': stop_markers, 'gpu': assignment['gpu'], 'created_at': now()}
    atomic(plan_path, plan); return old_cfg, plan


def verify_plan(filename, cfg, plan, *, full=False):
    require(plan.get('schema') == SCHEMA + '_plan' and plan.get('config') == cfg
            and plan.get('config_path') == str(Path(filename).resolve())
            and plan.get('config_sha256') == digest(filename) and plan.get('machine') == q.machine_identity(),
            'Frozen campaign config or machine changed')
    require(set(plan['sources_sha256']) == set(source_paths(q.load_config(cfg['old_queue_config']))),
            'Frozen campaign source closure changed')
    for name, expected in plan['sources_sha256'].items():
        require(digest(name) == expected, 'Frozen campaign source changed: ' + name)
    require(paused_identity(cfg) == plan['paused_checkpoint'], 'Frozen paused checkpoint changed')
    if full:
        for name, expected in plan['evidence_sha256'].items():
            require(digest(name) == expected, 'Frozen campaign input changed: ' + name)


def checkpoint_proof(checkpoint, out):
    """CPU-only: hash the actual optimizer/scheduler/RNG inside the sealed state."""
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Paused state proof must hide every GPU')
    sys.path.insert(0, str(ROOT / 'src'))
    import torch
    from decider_usersim.sidreasoner_domain_rl import state_digest
    checkpoint = path(checkpoint); marker = read(checkpoint / 'COMPLETE')
    require(digest(checkpoint / 'trainer_state.pt') == marker['files_sha256']['trainer_state.pt'],
            'Paused trainer state changed before CPU state proof')
    state = torch.load(checkpoint / 'trainer_state.pt', map_location='cpu', weights_only=False)
    require(state['config'] == read(checkpoint / 'run_config.json')
            and state['progress'] == read(checkpoint / 'progress.json') and len(state['rng_by_rank']) == 1,
            'Paused optimizer/RNG cursor differs from checkpoint metadata')
    atomic(out, {'status': 'PASS', 'checkpoint': str(checkpoint), 'complete_sha256': digest(checkpoint / 'COMPLETE'),
                 'trainer_state_sha256': digest(checkpoint / 'trainer_state.pt'), 'progress': state['progress'],
                 'optimizer_sha256': state_digest(state['optimizer']), 'scheduler_sha256': state_digest(state['scheduler']),
                 'rng_sha256': state_digest(state['rng_by_rank'][0]), 'gpu_started': False})


class Campaign:
    def __init__(self, filename, cfg, old_cfg, plan):
        self.filename, self.cfg, self.old_cfg, self.plan = Path(filename), cfg, old_cfg, plan
        self.out = Path(cfg['out']); self.stop = threading.Event(); self.lease = None

    def status(self, state, stage, **values):
        atomic(self.out / 'status.json', {'schema': SCHEMA + '_status', 'time': now(), 'pid': os.getpid(),
            'state': state, 'stage': stage, 'physical_devices': [0], **values})

    def guard(self):
        control = self.out / 'control.json'
        if control.exists():
            request = read(control)
            require(request.get('stop') is True or request.get('cancel') is True, 'Unknown campaign control request')
            self.stop.set()
        if self.stop.is_set(): raise CampaignStopped('Rank-hint campaign explicitly stopped; training kept paused')

    def environment(self, gpu=None):
        return dict(os.environ, CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
                    OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                    TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
                    HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                    PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', NCCL_IB_DISABLE='1', NCCL_P2P_DISABLE='1',
                    RANK='0', LOCAL_RANK='0', WORLD_SIZE='1',
                    PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider') + ':' + str(ROOT / 'scripts'))

    def command(self, script, *args):
        return [self.cfg['python'], '-B', str(ROOT / script), *map(str, args)]

    def recover_children(self):
        """A prior controller SIGKILL cannot overlap its surviving evaluator."""
        allowed = {str(ROOT / script) for script in (SELF, HINT_EVALUATOR, PLAIN_EVALUATOR, REPORTER)}
        for registry in sorted((self.out / 'processes').glob('*.json')):
            record = read(registry); identity = record.get('identity')
            if record.get('state') != 'running' or not identity: continue
            require(identity.get('script') in allowed and identity.get('argv') == record.get('command')
                    and identity.get('uid') == os.getuid() and identity.get('cwd') == str(ROOT.resolve()),
                    'Previous child registry does not establish ownership')
            if q.same_process(identity):
                record['recovery_cleanup'] = q.stop_owned(identity)
                require(not record['recovery_cleanup']['still_same_process'], 'Previous owned child did not stop')
            record.update(state='recovered', recovered_at=now()); atomic(registry, record)

    def child(self, command, stage, *, gpu=None):
        self.guard(); verify_plan(self.filename, self.cfg, self.plan)
        if gpu is not None:
            require(gpu == 0 and self.lease is not None, 'GPU child requires the held physical GPU-0 lease')
            self.wait_idle()
        self.status('running', stage)
        scripts = [arg for arg in command if arg in {str(ROOT / s) for s in (SELF, HINT_EVALUATOR, PLAIN_EVALUATOR, REPORTER)}]
        require(len(scripts) == 1, 'Unrecognized campaign child command')
        log_path = self.out / 'logs' / (stage + '.log'); log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a', buffering=1) as log:
            process = subprocess.Popen(command, cwd=ROOT, env=self.environment(gpu), stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            identity = None; registry = self.out / 'processes' / f'{stage}.{time.time_ns()}.{process.pid}.json'
            record = {'stage': stage, 'command': command, 'state': 'starting', 'started_at': now(), 'gpu': gpu}
            try:
                identity = q.bind_child(process, command, scripts[0])
                if identity is None:
                    require(process.returncode == 0, 'Child failed before identity binding: ' + stage)
                else:
                    record.update(identity=identity, state='running'); atomic(registry, record)
                    while process.poll() is None:
                        self.guard()
                        try: process.wait(timeout=1)
                        except subprocess.TimeoutExpired: pass
                    require(process.returncode == 0, 'Campaign child failed: ' + stage)
            except BaseException:
                if process.poll() is None:
                    if identity is None:
                        identity = q.process_snapshot(process.pid)
                        require(identity is not None and identity['ppid'] == os.getpid()
                                and identity['argv'] == command, 'Cannot establish own failed-startup child')
                    record['cleanup'] = q.stop_owned(identity, process=process)
                record.update(state='stopped' if self.stop.is_set() else 'failed', ended_at=now())
                atomic(registry, record); raise
            record.update(state='finished', ended_at=now(), returncode=process.returncode); atomic(registry, record)
        verify_plan(self.filename, self.cfg, self.plan)

    def evaluator(self, job):
        return HINT_EVALUATOR if job['variant'] == 'rank_hint' else PLAIN_EVALUATOR

    def eval_command(self, job, *, prepare=False):
        args = ['evaluate', '--data', job['data'], '--adapter', job['adapter'], '--model', self.cfg['model'],
                '--model-lock', self.cfg['model_lock'], '--out', job['out'], '--domain', job['domain'],
                '--epoch', job['epoch'], '--device', 0, '--micro-max-rows', self.cfg['micro_max_rows'],
                '--micro-max-tokens', self.cfg['micro_max_tokens']]
        if prepare: args.append('--prepare-only')
        elif (Path(job['out']) / 'run_config.json').exists(): args.append('--resume')
        return self.command(self.evaluator(job), *args)

    def state_proof(self):
        proof = read(self.out / 'paused_state_proof.json'); identity = self.plan['paused_checkpoint']
        require(proof.get('status') == 'PASS' and proof.get('checkpoint') == identity['path']
                and proof.get('complete_sha256') == identity['complete_sha256']
                and proof.get('trainer_state_sha256') == identity['files_sha256']['trainer_state.pt']
                and proof.get('progress') == identity['progress'] and proof.get('gpu_started') is False
                and all(isinstance(proof.get(key), str) and len(proof[key]) == 64
                        for key in ('optimizer_sha256', 'scheduler_sha256', 'rng_sha256')),
                'CPU optimizer/scheduler/RNG proof differs from the paused checkpoint')
        prepared = self.out / 'PREPARED.json'
        if prepared.exists():
            require(read(prepared).get('paused_state_proof_sha256') == digest(self.out / 'paused_state_proof.json'),
                    'Prepared CPU optimizer/RNG proof changed')
        return proof

    def prepare(self):
        self.status('preparing', 'cpu_preflight')
        if not (self.out / 'paused_state_proof.json').exists():
            self.child(self.command(SELF, '--checkpoint-proof', self.cfg['paused_checkpoint'], '--proof-out',
                                    self.out / 'paused_state_proof.json'), 'paused_state_proof')
        self.state_proof()
        for job in self.cfg['jobs']:
            self.child(self.eval_command(job, prepare=True), 'prepare_' + job['name'])
        atomic(self.out / 'PREPARED.json', {'status': 'PASS', 'time': now(), 'gpu_started': False,
            'plan_sha256': digest(self.out / 'campaign_plan.json'),
            'preflight_sha256': {str(Path(job['out']) / name): digest(Path(job['out']) / name)
                for job in self.cfg['jobs'] for name in ('PREPARED', 'run_config.json')},
            'paused_state_proof_sha256': digest(self.out / 'paused_state_proof.json')})

    def pause(self, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.guard(); self.stop.wait(min(1., deadline - time.monotonic()))

    def wait_idle(self):
        while True:
            self.guard()
            row = next((r for r in q.probe_gpus() if r['index'] == 0 and r['uuid'] == self.plan['gpu']['uuid']), None)
            require(row is not None, 'Assigned A800 GPU-0 UUID changed')
            if q.idle(row): return row
            self.status('waiting_for_gpu', 'physical_gpu_0_busy', gpu=row)
            self.pause(self.cfg['poll_seconds'])

    def acquire(self):
        while self.lease is None:
            row = self.wait_idle()
            self.lease = q.acquire_gpu(row, probe=q.probe_gpus)
            if self.lease is None: self.pause(self.cfg['poll_seconds'])
        self.status('running', 'gpu_0_reserved', gpu=self.lease.row)

    def evaluations(self):
        self.acquire()
        for job in self.cfg['jobs']:
            out = Path(job['out']); evaluator = self.evaluator(job)
            if not (out / 'COMPLETE').exists(): self.child(self.eval_command(job), 'evaluate_' + job['name'], gpu=0)
            self.child(self.command(evaluator, 'audit', '--out', out), 'audit_' + job['name'])
            metrics = out / 'metrics'
            if metrics.exists() and not (metrics / 'COMPLETE').exists():
                metrics.rename(metrics.with_name('metrics.incomplete.' + str(time.time_ns())))
            if not (metrics / 'COMPLETE').exists():
                self.child(self.command(evaluator, 'metrics', '--evaluation', out, '--labels', job['labels'],
                                        '--out', metrics), 'metrics_' + job['name'])
        report = Path(self.cfg['report_out'])
        if report.exists() and not (report / 'COMPLETE').exists():
            report.rename(report.with_name('report.incomplete.' + str(time.time_ns())))
        if not (report / 'COMPLETE').exists():
            self.child(self.command(REPORTER, '--config', self.cfg['report_config'], '--out', report), 'report')
        evidence = {}; q.bind_seal(report, evidence)
        verify_plan(self.filename, self.cfg, self.plan, full=True)
        atomic(self.out / 'EVALUATION_COMPLETE.json', {'status': 'PASS', 'time': now(),
            'plan_sha256': digest(self.out / 'campaign_plan.json'), 'report_evidence_sha256': evidence})

    def archive_stop_markers(self):
        old = Path(self.cfg['old_run']); marker = self.out / 'RESUME_HANDOFF.json'
        if marker.exists(): handoff = read(marker)
        else:
            archive = old / 'pause_history' / ('rank_hint_' + str(time.time_ns()))
            handoff = {'status': 'PREPARING', 'time': now(), 'archive': str(archive), 'files': {},
                       'paused_checkpoint': self.plan['paused_checkpoint']}
            atomic(marker, handoff)
        archive = path(handoff['archive'])
        require(archive.is_relative_to(old / 'pause_history'), 'Resume archive escaped original queue')
        for name in STOP_PATHS:
            source = old / name; expected = self.plan['stop_markers_sha256'].get(name)
            if source.exists():
                require(expected is not None and digest(source) == expected,
                        'A new or modified stop request arrived; refusing automatic resume: ' + name)
                if name == 'control.json':
                    request = read(source)
                    require(request.get('stop') is True and request.get('reason') == 'user_requested_rank_hint_evaluation',
                            'A different user pause request must remain in place')
                target = archive / name; target.parent.mkdir(parents=True, exist_ok=True)
                require(not target.exists(), 'Duplicate pause-history destination')
                source.rename(target); handoff['files'][name] = expected; atomic(marker, handoff)
            elif name in handoff['files']:
                require(digest(archive / name) == handoff['files'][name], 'Archived stop marker changed')
            elif expected is not None:
                target = archive / name
                require(target.exists() and digest(target) == expected,
                        'Paused stop marker disappeared before handoff: ' + name)
                handoff['files'][name] = expected; atomic(marker, handoff)
        launch = old / 'controller_launch.json'
        if launch.exists() and not (archive / 'controller_launch.json').exists():
            archive.mkdir(parents=True, exist_ok=True); shutil.copyfile(launch, archive / 'controller_launch.json')
        handoff.update(status='READY', archive=str(archive)); atomic(marker, handoff)
        return handoff

    def resume_proof(self):
        expected = self.state_proof(); run = Path(self.cfg['old_run']) / 'rl/amazon_games'
        proof_path = run / f"resume_proof_step_{expected['progress']['update']:08d}.json"
        if not proof_path.exists(): return None
        proof = read(proof_path)
        require(proof.get('status') == 'PASS' and proof.get('checkpoint') == expected['checkpoint']
                and proof.get('progress') == expected['progress']
                and all(proof.get(key) == expected[key] for key in
                        ('optimizer_sha256', 'scheduler_sha256', 'rng_sha256')),
                'Resumed optimizer/scheduler/RNG differs from exact paused state')
        metrics = run / 'metrics.jsonl'
        if not metrics.exists(): return None
        latest = None
        with metrics.open() as stream:
            for line in stream:
                try: row = json.loads(line)
                except json.JSONDecodeError: continue  # Concurrent last-line append only; never modify the log.
                if row.get('event') == 'train' and row.get('domain') == 'amazon_games' \
                        and row.get('update', -1) > expected['progress']['update']:
                    latest = row
        if latest is None: return None
        return {'status': 'PASS', 'time': now(), 'paused_checkpoint': self.plan['paused_checkpoint'],
                'resume_proof': str(proof_path), 'resume_proof_sha256': digest(proof_path),
                'optimizer_sha256': expected['optimizer_sha256'], 'scheduler_sha256': expected['scheduler_sha256'],
                'rng_sha256': expected['rng_sha256'], 'train_log': str(metrics), 'observed_train_update': latest}

    def queue_waiting_for_gpu(self):
        status = Path(self.cfg['old_run']) / 'status.json'
        if not status.exists(): return False
        value = read(status)
        return value.get('state') == 'waiting_for_gpu' or any(
            row.get('stage') == 'waiting_for_assigned_gpu' and row.get('state') == 'running'
            for row in value.get('domains', {}).values())

    def resume_training(self):
        self.guard(); self.status('resuming', 'verify_original_queue_and_paused_state')
        q.verify_plan(self.cfg['old_queue_config'], self.old_cfg,
                      read(Path(self.cfg['old_run']) / 'queue_plan.json'), full=True)
        require(paused_identity(self.cfg) == self.plan['paused_checkpoint'], 'Paused checkpoint changed during evaluation')
        self.state_proof(); self.archive_stop_markers()
        old = Path(self.cfg['old_run']); launch_path = old / 'controller_launch.json'
        command = self.command(QUEUE, '--config', self.cfg['old_queue_config'])
        identity = None; process = None; launched_here = False; owned = False
        if launch_path.exists():
            launch = read(launch_path); legacy = launch.get('process_identity', {})
            if legacy:
                candidate = {**legacy, 'start_ticks': legacy.get('process_start_ticks')}
                candidate.pop('process_start_ticks', None)
                if q.same_process(candidate):
                    require(candidate['argv'] == command, 'Another live queue controller has a different command')
                    previous = self.out / 'RESUMED_QUEUE_LAUNCH.json'
                    require(previous.exists() and read(previous).get('identity') == candidate,
                            'A live queue exists without this campaign handoff ownership; refusing adoption')
                    identity = candidate
                    owned = True
        if identity is None:
            self.guard()
            require(paused_identity(self.cfg, require_latest=True) == self.plan['paused_checkpoint'],
                    'Latest checkpoint moved before exact resume launch')
            with (old / 'controller.log').open('a', buffering=1) as log:
                process = subprocess.Popen(command, cwd=ROOT, env=self.environment(), stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                identity = q.bind_child(process, command, ROOT / QUEUE)
                require(identity is not None, 'Original queue exited before resume identity binding')
            legacy = {**identity, 'process_start_ticks': identity['start_ticks']}; legacy.pop('start_ticks')
            atomic(launch_path, {'command': command, 'process_identity': legacy})
            launched_here = owned = True
        atomic(self.out / 'RESUMED_QUEUE_LAUNCH.json', {'command': command, 'identity': identity,
            'launched_here': launched_here, 'time': now()})
        deadline = time.monotonic() + self.cfg['resume_timeout_seconds']
        try:
            while True:
                self.guard()
                proof = self.resume_proof()
                if proof:
                    proof.update(queue_identity=identity, queue_plan_sha256=self.cfg['queue_plan_sha256'])
                    atomic(self.out / 'TRAINING_RESUMED.json', proof); self.status('complete', 'training_resumed'); return
                require(q.same_process(identity), 'Original queue stopped before exact restoration and the next logged update')
                if time.monotonic() >= deadline:
                    require(self.queue_waiting_for_gpu(),
                            'Original queue is running but resume proof/new update was not observed before timeout')
                    deadline = time.monotonic() + self.cfg['resume_timeout_seconds']
                    self.status('resuming', 'waiting_for_training_gpu', queue_identity=identity)
                self.status('resuming', 'waiting_for_exact_resume_proof_and_new_update', queue_identity=identity)
                self.pause(1)
        except CampaignStopped:
            if owned and q.same_process(identity):
                atomic(self.out / 'resumed_queue_stop_audit.json', q.stop_owned(identity, process=process))
            raise

    def run(self):
        error = None
        try:
            if not (self.out / 'EVALUATION_COMPLETE.json').exists():
                self.prepare(); verify_plan(self.filename, self.cfg, self.plan, full=True)
                self.evaluations()
            else:
                verify_plan(self.filename, self.cfg, self.plan, full=True)
                evidence = {}; q.bind_seal(self.cfg['report_out'], evidence)
                require(evidence == read(self.out / 'EVALUATION_COMPLETE.json')['report_evidence_sha256'],
                        'Previous completed evaluation report changed')
        except BaseException as caught:
            error = caught
            stopped = isinstance(caught, (CampaignStopped, KeyboardInterrupt)) or self.stop.is_set()
            atomic(self.out / ('STOPPED.json' if stopped else 'FAILED.json'),
                   {'status': 'STOPPED' if stopped else 'FAILED', 'time': now(), 'error': repr(caught)})
            self.status('stopped' if stopped else 'failed', 'evaluation_interrupted', error=repr(caught))
        finally:
            if self.lease is not None: self.lease.close(); self.lease = None
            if not isinstance(error, (CampaignStopped, KeyboardInterrupt)) and not self.stop.is_set():
                try:
                    self.guard(); self.resume_training()
                except BaseException as resume_error:
                    atomic(self.out / 'RESUME_FAILED.json', {'status': 'FAILED', 'time': now(), 'error': repr(resume_error),
                        'original_evaluation_error': repr(error) if error else None})
                    self.status('failed', 'resume_failed', error=repr(resume_error))
                    raise
        if error is not None: raise error
        atomic(self.out / 'COMPLETE', {'status': 'PASS', 'time': now(),
            'plan_sha256': digest(self.out / 'campaign_plan.json'), 'files_sha256': {
                name: digest(self.out / name) for name in ('EVALUATION_COMPLETE.json', 'TRAINING_RESUMED.json')}})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config'); parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--checkpoint-proof'); parser.add_argument('--proof-out')
    args = parser.parse_args(argv)
    if args.checkpoint_proof:
        require(not args.config and args.proof_out, 'CPU state proof requires only checkpoint/proof-out')
        return checkpoint_proof(args.checkpoint_proof, args.proof_out)
    require(args.config and not args.proof_out, 'A campaign --config is required')
    cfg = load_config(args.config); out = Path(cfg['out']); out.mkdir(parents=True, exist_ok=True)
    with (out / '.campaign.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old_cfg, plan = freeze(args.config, cfg); campaign = Campaign(args.config, cfg, old_cfg, plan)
        for sig in (signal.SIGINT, signal.SIGTERM): signal.signal(sig, lambda *_: campaign.stop.set())
        campaign.guard(); campaign.recover_children()
        if args.prepare_only:
            campaign.prepare(); campaign.status('prepared', 'cpu_preflight_complete'); return
        if (out / 'COMPLETE').exists():
            verify_plan(args.config, cfg, plan, full=True)
            require(campaign.resume_proof() is not None, 'Completed campaign lost its exact resume proof'); return
        campaign.run()


if __name__ == '__main__': main()
