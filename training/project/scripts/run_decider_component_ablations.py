#!/usr/bin/env python3
"""Finite, outcome-independent component ablation training/evaluation queue.

GPU admission happens once immediately before each actual GPU child. Busy GPUs
stop the queue; this program never searches, reserves, waits for, or kills foreign
GPU workloads. The stdlib-only child wrapper leaves natural exit receipts even if
the parent controller disconnects. Original scientific kernels are imported intact.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import csv
from datetime import datetime
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
import traceback
import xml.etree.ElementTree as ET


def now(): return datetime.now().astimezone().isoformat()
def read(path): return json.loads(Path(path).read_text())
def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2 ** 20), b''): digest.update(block)
    return digest.hexdigest()
def fingerprint(value): return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
def require(value, message):
    if not value: raise ValueError(message)
def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)
def process_identity(pid):
    proc = Path('/proc') / str(pid)
    fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
    return {'pid': pid, 'uid': proc.stat().st_uid, 'start_ticks': int(fields[19]),
            'command': (proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace').strip()}


def same_process_alive(identity):
    try:
        proc = Path('/proc') / str(identity['pid'])
        fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
        return (proc.stat().st_uid == identity['uid'] and int(fields[19]) == identity['start_ticks']
                and fields[0] not in ('Z', 'X'))
    except FileNotFoundError:
        return False


def internal_child(request_file):
    """Keep this entry stdlib-only: no torch import or model/GPU initialization."""
    request_file = Path(request_file).resolve(); request = read(request_file)
    require(sha(__file__) == request['wrapper_source_sha256'], 'Child wrapper source changed')
    require(fingerprint(request['command']) == request['command_sha256'], 'Child command changed')
    output = request_file.parent
    interrupted = [False]
    signal.signal(signal.SIGTERM, lambda *_: interrupted.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: interrupted.__setitem__(0, True))
    env = os.environ.copy()
    for key in request['environment_remove']: env.pop(key, None)
    env.update(request['environment_override'])
    with (output / 'child.log').open('ab', buffering=0) as stream:
        child = subprocess.Popen(request['command'], cwd=request['cwd'], env=env,
                                 stdout=stream, stderr=subprocess.STDOUT)
        identity = process_identity(child.pid)
        atomic(output / 'TARGET_STARTED.json', {'status': 'RUNNING', 'at': now(), **identity,
                  'wrapper': process_identity(os.getpid()), 'command_sha256': request['command_sha256']})
        code = child.wait()
    receipt = {'status': 'PASS' if code == 0 and not interrupted[0] else 'FAIL',
               'at': now(), 'exit_code': code, 'natural_child_exit_observed': not interrupted[0],
               'interrupted': interrupted[0], 'target': identity,
               'command_sha256': request['command_sha256'], 'request_sha256': sha(request_file),
               'stage_identity': request['stage_identity'], 'request': str(request_file)}
    atomic(output / 'EXIT.json', receipt)
    return 0 if receipt['status'] == 'PASS' else code or 1


if '--internal-run-stage' in sys.argv:
    i = sys.argv.index('--internal-run-stage')
    raise SystemExit(internal_child(sys.argv[i + 1]))


PROJECT = Path(__file__).resolve().parents[1]
CAMPAIGN = PROJECT.parent
CANONICAL = Path('/data2/lyq/laya_usersim/laya_usersim')
sys.path[:0] = [str(PROJECT / p) for p in ('scripts', 'src', 'vendor/decider')]
import train_decider_component_ablation as training
import evaluate_decider_component_ablation as evaluation

PYTHON = CANONICAL / '.venv-decider/bin/python'
ARCHIVE = CANONICAL / 'archives/l20_return_20261015/root'
MODEL = ARCHIVE / 'data/models/decider_2b_v8'
MODEL_LOCK = ARCHIVE / 'configs/decider_model_lock.json'
SFT = ARCHIVE / 'runs/decider_joint_sft210k_then_rl50k_20261007/sft/checkpoints/step_00004375'
DATA = CANONICAL / 'data/processed/sidreasoner_joint_rl_20261021'
PURE_C = CAMPAIGN / 'rhfc_prepare/data_no_rhfc'
PRIOR = CANONICAL / 'runs/sidreasoner_tiger_prior_soft_20261018'
ARMS = ('no_rhfc', 'no_tiger_soft_prior', 'no_extra_kl', 'injected_weight_1')
DOMAINS = ('amazon_industrial', 'amazon_games', 'amazon_office')
GPUS = {6: 'GPU-35a013a8-1dbe-bb11-7666-4d2cf7a26344',
        7: 'GPU-ca7cfc49-9441-fcbb-f8b8-538045062dfa'}
SCHEMA = 'decider_component_ablation_campaign_v1'
SCRUB_ENV = ('WORLD_SIZE', 'RANK', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'GROUP_RANK',
             'ROLE_RANK', 'ROLE_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT',
             'TORCHELASTIC_RUN_ID', 'TORCHELASTIC_RESTART_COUNT')


def overrides(gpus=()):
    return {'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1',
            'PYTHONNOUSERSITE': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
            'TRITON_CACHE_DIR': str(CAMPAIGN / 'cache/triton'),
            'TORCHINDUCTOR_CACHE_DIR': str(CAMPAIGN / 'cache/inductor'),
            'PYTHONPATH': ':'.join(str(PROJECT / p) for p in ('scripts', 'src', 'vendor/decider')),
            'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'TOKENIZERS_PARALLELISM': 'false',
            'NCCL_IB_DISABLE': '1', 'NCCL_P2P_DISABLE': '1',
            'CUDA_VISIBLE_DEVICES': ','.join(map(str, gpus))}


def stage_plan():
    plan = []
    for epoch in (1, 2, 3, 4):
        for arm in ARMS:
            for kind in ('rating', 'usersim'):
                plan.append({'arm': arm, 'epoch': epoch, 'protocol': 'ood', 'kind': kind})
            for domain in DOMAINS:
                for variant in ('A', 'C'):
                    for split in ('validation', 'test'):
                        plan.append({'arm': arm, 'epoch': epoch, 'protocol': 'tiger_sid',
                                     'domain': domain, 'variant': variant, 'split': split})
    require(len(plan) == 224 and len({fingerprint(s) for s in plan}) == 224, 'Fixed coverage changed')
    return plan


def arm_root(out, arm):
    require(arm in ARMS, 'Unknown ablation')
    return Path(out) / 'runs' / arm


def location(out, stage):
    root = arm_root(out, stage['arm'])
    if stage['protocol'] == 'ood': return root / 'ood' / f"epoch{stage['epoch']}" / stage['kind']
    return root / 'eval' / f"epoch{stage['epoch']}" / 'tiger_sid' / stage['domain'] / stage['variant'] / stage['split']


def native_and_labels(stage):
    domain, variant, split = (stage[k] for k in ('domain', 'variant', 'split'))
    native = CANONICAL / 'data/processed/sidreasoner_domain_rl_rank_curriculum_20261018/eval' / variant / split / domain
    # Same independent label directories as previous.labels; use the migrated
    # canonical root rather than pretending project/runs contains old outputs.
    labels = (CANONICAL / 'runs/sidreasoner_tiger_decider_20261015/labels/test' / domain
              if split == 'test' else CANONICAL / 'data/processed/sidreasoner_domain_rl_var_k_20261016/labels/validation' / domain)
    return native, labels


def train_args(out, arm, epoch, *, smoke=False, updates=0, resume=False):
    command = [str(PYTHON), '-B', str(PROJECT / 'scripts/train_decider_component_ablation.py'),
        '--model', str(MODEL), '--model-lock', str(MODEL_LOCK), '--init-adapter', str(SFT),
        '--data', str(PURE_C if arm == 'no_rhfc' else DATA), '--out', str(out),
        '--ablation', arm, '--world-size', '2', '--stop-after-epoch', str(epoch)]
    if smoke: command += ['--smoke', '--stop-after-updates', str(updates)]
    if resume: command += ['--resume', 'latest']
    return command


def distributed(command):
    return [str(PYTHON), '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
            '--nproc-per-node=2', *command[2:]]


def sealed(directory):
    directory = Path(directory); receipt = read(directory / 'COMPLETE')
    require(receipt.get('status') == 'PASS' and receipt.get('files_sha256'), 'Incomplete output: ' + str(directory))
    for name, expected in receipt['files_sha256'].items():
        path = (directory / name).resolve()
        require(path.is_relative_to(directory.resolve()) and sha(path) == expected, 'Changed sealed output: ' + str(path))
    return receipt


def natural_exit(path):
    receipt = read(path)
    require(receipt.get('status') == 'PASS' and receipt.get('exit_code') == 0
            and receipt.get('natural_child_exit_observed') is True,
            'Missing successful natural EXIT0: ' + str(path))
    return receipt


def parse_admission_xml(text, requested):
    found = {}
    for gpu in ET.fromstring(text).findall('gpu'):
        uuid = gpu.findtext('uuid')
        expected = {GPUS[index]: index for index in requested}
        require(uuid in expected, 'Unexpected GPU UUID in exact-device admission')
        index = expected[uuid]
        used = gpu.findtext('fb_memory_usage/used') or ''
        amount = float(used.split()[0])
        unit = used.split()[1]
        mib = amount if unit == 'MiB' else amount * 1024 if unit == 'GiB' else math_nan()
        processes = gpu.findall('processes/process_info')
        # The root one-time resource audit explicitly authorized only this tiny
        # graphics process on L40. Never allow any C/C+G or unknown client.
        graphics = []
        for process in processes:
            memory = process.findtext('used_memory') or process.findtext('used_gpu_memory') or ''
            parts = memory.split()
            used = float(parts[0]) if len(parts) == 2 and parts[1] == 'MiB' else float('inf')
            require(process.findtext('type', '').strip() == 'G'
                    and process.findtext('pid', '').strip() == '2043'
                    and process.findtext('process_name', '').strip() == '/usr/lib/xorg/Xorg'
                    and 0 <= used <= 32, 'Assigned GPU has an unapproved client: ' + str(index))
            graphics.append({'pid': 2043, 'type': 'G', 'name': '/usr/lib/xorg/Xorg', 'memory_MiB': used})
        require(len(processes) <= 1 and 0 <= mib < 256, 'Assigned GPU is occupied: ' + str(index))
        found[index] = {'UUID': uuid, 'memory_used_MiB': mib, 'process_count': len(processes),
                        'allowed_graphics': graphics,
                        'utilization_observation': gpu.findtext('utilization/gpu_util')}
    require(set(found) == set(requested), 'Admission omitted assigned GPU')
    return found


def math_nan(): return float('nan')


def runtime_sources():
    source = dict(evaluation.source_identity())
    source['scripts/run_decider_component_ablations.py'] = sha(__file__)
    return source


def prepare(out):
    out = Path(out).resolve()
    require(out == CAMPAIGN.resolve(), 'Use the declared isolated campaign root')
    require(set(training.ABLATIONS) == set(ARMS), 'Trainer arm contract changed')
    source = runtime_sources()
    inputs = {}
    for directory in (DATA, PURE_C):
        marker = 'COMPLETE' if (directory / 'COMPLETE').exists() else 'COMPLETE.json'
        inputs[str(directory)] = {name: sha(directory / name) for name in ('manifest.json', marker)}
    for stage in stage_plan():
        if stage['protocol'] == 'ood': continue
        for directory in native_and_labels(stage):
            inputs[str(directory)] = {name: sha(directory / name) for name in ('manifest.json', 'COMPLETE')}
        ref = PRIOR / 'eval' / stage['domain'] / 'sft' / stage['variant'] / 'epoch0' / stage['split']
        inputs[str(ref)] = {'COMPLETE': sha(ref / 'COMPLETE')}
    for directory in evaluation.ood.CACHE_PATHS.values():
        inputs[str(directory)] = {name: sha(directory / name) for name in ('manifest.json', 'COMPLETE')}
    cfg = {'schema': SCHEMA, 'out': str(out), 'canonical_root': str(CANONICAL),
        'python': str(PYTHON), 'arms': list(ARMS), 'epochs': 4, 'round_robin': 'epoch_then_declared_arm',
        'physical_gpus': {str(k): v for k, v in GPUS.items()}, 'world_size': 2, 'control_world_size': 4,
        'global_batch': 48, 'updates_per_epoch': 2590, 'rows_per_epoch': 124316,
        'eval_gpu_workers': 2, 'metric_cpu_workers': 2,
        'model': str(MODEL), 'model_lock': str(MODEL_LOCK), 'SFT4375': str(SFT),
        'sources_sha256': source, 'inputs': inputs, 'inference_stages': stage_plan(),
        'n_inference_stages': 224, 'n_native_metric_stages': 192,
        'selection': 'All four fixed epoch endpoints; no outcome-based arm/data/checkpoint selection',
        'no_periodic_GPU_scan': True, 'busy_gpu_action': 'Fail once; no reservation or automatic retry',
        'smoke': 'On each arm first epoch1 visit:2 updates + exact resume to4, then production; never reuse smoke optimizer/weights'}
    path = out / 'experiment_config.json'
    if path.exists(): require(read(path) == cfg, 'Immutable campaign configuration differs')
    else:
        atomic(path, cfg)
        for name, digest in source.items():
            target = out / 'queue/provenance' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            require(sha(PROJECT / name) == digest, 'Source changed while preparing')
            target.write_bytes((PROJECT / name).read_bytes())
    atomic(out / 'PREPARED.json', {'status': 'PASS', 'at': now(), 'gpu_started': False,
                                   'config_sha256': sha(path), 'inference_stages': 224})
    return cfg


def verify(cfg):
    out = Path(cfg['out'])
    require(cfg == read(out / 'experiment_config.json'), 'Campaign configuration changed')
    require(runtime_sources() == cfg['sources_sha256'], 'Campaign source closure changed')
    for directory, files in cfg['inputs'].items():
        for name, expected in files.items():
            require(sha(Path(directory) / name) == expected, 'Campaign input changed: ' + directory + '/' + name)


class Controller:
    def __init__(self, cfg, *, resume=False):
        self.cfg, self.out, self.resume = cfg, Path(cfg['out']), resume
        self.stop = threading.Event(); self.lock = threading.RLock(); self.children = {}
        self.gpus = queue.Queue()
        for gpu in GPUS: self.gpus.put(gpu)
        self.state = {'schema': SCHEMA + '_status', **process_identity(os.getpid()),
                      'state': 'starting', 'active': {}, 'inference_stages_total': 224}

    def status(self, **fields):
        with self.lock:
            self.state.update(fields, at=now())
            atomic(self.out / 'status.json', self.state)

    def admit(self, devices, attempt):
        require(not self.stop.is_set(), 'Campaign stopped before GPU child')
        try:
            result = subprocess.run(['nvidia-smi', '-q', '-x', '-i', ','.join(map(str, devices))],
                                    text=True, capture_output=True, timeout=30, check=True)
            evidence = parse_admission_xml(result.stdout, devices)
        except BaseException as error:
            atomic(attempt / 'GPU_ADMISSION.json', {'status': 'FAIL', 'at': now(),
                      'exact_requested_devices': list(devices), 'error': repr(error),
                      'one_shot_only': True, 'periodic_scan': False})
            raise
        atomic(attempt / 'GPU_ADMISSION.json', {'status': 'PASS', 'at': now(),
                  'exact_requested_devices': list(devices), 'devices': evidence,
                  'xml_sha256': hashlib.sha256(result.stdout.encode()).hexdigest(),
                  'one_shot_only': True, 'periodic_scan': False})

    def receipt(self, name, identity):
        stage = self.out / 'queue/stages' / name
        current = read(stage / 'CURRENT.json')
        attempt = Path(current['attempt'])
        request = read(attempt / 'REQUEST.json')
        require(request['stage_identity'] == identity and request['campaign_config_sha256'] == sha(self.out / 'experiment_config.json'),
                'Stage receipt belongs to another arm/config')
        require(fingerprint(request['command']) == request['command_sha256'], 'Recorded command changed')
        result = natural_exit(attempt / 'EXIT.json')
        require(result.get('request_sha256') == sha(attempt / 'REQUEST.json')
                and result.get('command_sha256') == request['command_sha256']
                and result.get('stage_identity') == identity, 'Natural receipt binding differs')
        return attempt / 'EXIT.json'

    def assert_previous_not_running(self, name):
        stage = self.out / 'queue/stages' / name
        if not (stage / 'CURRENT.json').exists(): return
        previous = Path(read(stage / 'CURRENT.json')['attempt'])
        if (previous / 'EXIT.json').exists(): return
        known = [read(previous / file) for file in ('WRAPPER_STARTED.json', 'TARGET_STARTED.json') if (previous / file).exists()]
        require(known, 'An interrupted launch has no provable process identity; refuse duplicate: ' + name)
        for identity in known:
            require(not same_process_alive(identity), 'Owned stage is still alive; refuse duplicate or output rename: ' + name)

    def command(self, command, name, identity, devices=()):
        require(not self.stop.is_set(), 'Campaign stopped')
        stage = self.out / 'queue/stages' / name
        if (stage / 'CURRENT.json').exists():
            previous = Path(read(stage / 'CURRENT.json')['attempt'])
            if (previous / 'EXIT.json').exists() and read(previous / 'EXIT.json').get('status') == 'PASS':
                return self.receipt(name, identity)
            self.assert_previous_not_running(name)
            require(self.resume, 'Previous interrupted/failed stage requires explicit --resume: ' + name)
        attempt = stage / f'attempt_{len(list(stage.glob("attempt_*"))) + 1:04d}'
        attempt.mkdir(parents=True)
        request = {'command': command, 'command_sha256': fingerprint(command),
                   'environment_override': overrides(devices), 'environment_remove': list(SCRUB_ENV),
                   'cwd': str(PROJECT), 'stage_identity': identity,
                   'campaign_config_sha256': sha(self.out / 'experiment_config.json'),
                   'wrapper_source_sha256': sha(__file__)}
        atomic(attempt / 'REQUEST.json', request)
        if devices: self.admit(tuple(devices), attempt)
        atomic(stage / 'CURRENT.json', {'attempt': str(attempt), 'stage_identity': identity})
        with (attempt / 'wrapper.log').open('ab', buffering=0) as stream:
            child = subprocess.Popen([str(PYTHON), '-B', str(Path(__file__).resolve()),
                    '--internal-run-stage', str(attempt / 'REQUEST.json')], cwd=PROJECT,
                    env={**os.environ, **overrides(())}, stdout=stream, stderr=subprocess.STDOUT,
                    start_new_session=True)
            observed = process_identity(child.pid)
            atomic(attempt / 'WRAPPER_STARTED.json', {'status': 'RUNNING', 'at': now(), **observed})
            with self.lock:
                self.children[child.pid] = child
                self.state['active'][name] = {'wrapper': observed, 'GPUs': list(devices), 'log': str(attempt / 'child.log')}
                self.status()
            signalled = False
            try:
                while child.poll() is None:
                    if self.stop.is_set() and not signalled:
                        actual = process_identity(child.pid)
                        require(actual['uid'] == observed['uid'] and actual['start_ticks'] == observed['start_ticks'],
                                'Owned child process identity changed; refuse signal')
                        os.killpg(child.pid, signal.SIGTERM); signalled = True
                    time.sleep(.5)
            finally:
                with self.lock:
                    self.children.pop(child.pid, None)
                    self.state['active'].pop(name, None)
                    self.status()
        if child.returncode != 0:
            self.stop.set()
            raise RuntimeError(name + ' failed; see ' + str(attempt))
        return self.receipt(name, identity)

    def verify_arm_adapter(self, path, arm, epoch=None, smoke=False):
        proof = training.verify_ablation_adapter(path, epoch=epoch, require_production=not smoke)
        cfg = proof['config']
        require(cfg['ablation'] == arm and cfg['world_size'] == 2 and bool(cfg['smoke']) == smoke,
                'Wrong ablation/topology/smoke identity')
        if epoch is not None:
            progress = proof['progress']
            require(progress.get('epoch') == epoch and progress.get('epoch_endpoint') is True
                    and progress.get('next_batch') == 0 and progress.get('update') == epoch * 2590
                    and progress.get('questions_seen') == epoch * 124316,
                    'Refuse partial or wrong fixed production epoch cursor')
        return proof

    def smoke(self, arm):
        root = arm_root(self.out, arm); out = root / 'smoke'; marker = root / 'SMOKE_COMPLETE.json'
        if marker.exists():
            sealed_smoke = read(marker)
            self.verify_arm_adapter(sealed_smoke['checkpoint'], arm, smoke=True)
            for path, digest in sealed_smoke['evidence_sha256'].items(): require(sha(path) == digest, 'Smoke evidence changed')
            return
        prevalid = next((p for p in (root / 'SMOKE_PREVALIDATED.json', out / 'SMOKE_PREVALIDATED.json') if p.exists()), None)
        receipts = []
        if prevalid:
            record = read(prevalid)
            require(record.get('status') == 'PASS' and record.get('ablation') == arm, 'Invalid manual smoke admission')
            receipts = [Path(p) for p in record['natural_exit_receipts']]
            require(len(receipts) == 2, 'Manual smoke needs first2/resume4 natural exit receipts')
            for p in receipts: natural_exit(p)
        else:
            for count in (2, 4):
                name = arm + '.smoke.' + str(count)
                expected = out / 'checkpoints' / f'step_{count:08d}'
                identity = {'arm': arm, 'kind': 'smoke', 'updates': count}
                if not expected.exists():
                    receipts.append(self.command(distributed(train_args(out, arm, 1, smoke=True, updates=count,
                          resume=(out / 'run_config.json').exists())), name, identity, tuple(GPUS)))
                else: receipts.append(self.receipt(name, identity))
                proof = self.verify_arm_adapter(expected, arm, smoke=True)
                require(proof['progress']['update'] == count and proof['progress']['questions_seen'] == count * 48,
                        'Smoke is partial or wrong global-batch cursor')
        latest = Path((out / 'latest_checkpoint.txt').read_text().strip())
        proof = self.verify_arm_adapter(latest, arm, smoke=True)
        require(proof['progress']['update'] == 4 and proof['progress']['questions_seen'] == 192
                and proof['adapter_sha256'] != training.parent.INIT_PINS['adapter_model.safetensors'], 'Smoke did not commit4 updates')
        if prevalid:
            require(Path(record['checkpoint']).resolve() == latest.resolve(), 'Manual smoke checkpoint pointer changed')
        evidence = {str(p): sha(p) for p in receipts}
        if prevalid: evidence[str(prevalid)] = sha(prevalid)
        for rank in range(2):
            for name in (f'initialization_rank{rank}_step00000000.json', f'resume_rank{rank}_step00000002.json',
                         f'first_backward_rank{rank}.json', f'reference_rank{rank}.json'):
                p = out / name
                require(read(p).get('status') == 'PASS', 'Missing actual smoke loading/backward/resume proof')
                evidence[str(p)] = sha(p)
        atomic(marker, {'status': 'PASS', 'at': now(), 'ablation': arm, 'checkpoint': str(latest),
                        'production_weights_reused': False, 'evidence_sha256': evidence})

    def train(self, arm, epoch):
        out = arm_root(self.out, arm) / 'train'
        adapter = out / 'checkpoints' / f'step_{2590 * epoch:08d}'
        identity = {'arm': arm, 'epoch': epoch, 'kind': 'production_training'}
        name = arm + f'.epoch{epoch}.train'
        if not adapter.exists():
            verify(self.cfg)
            if (out / 'run_config.json').exists():
                latest = Path((out / 'latest_checkpoint.txt').read_text().strip())
                self.verify_arm_adapter(latest, arm)
            self.status(state='training', ablation=arm, epoch=epoch)
            self.command(distributed(train_args(out, arm, epoch, resume=(out / 'run_config.json').exists())), name, identity, tuple(GPUS))
        else: self.receipt(name, identity)
        proof = self.verify_arm_adapter(adapter, arm, epoch=epoch)
        require(proof['progress']['questions_seen'] == epoch * 124316, 'Wrong training data coverage')
        return adapter

    def inference(self, stage, adapter):
        out = location(self.out, stage); name = fingerprint(stage)[:20] + '.infer'
        gpu = self.gpus.get()
        try:
            if not (out / 'COMPLETE').exists():
                command = [str(PYTHON), '-B', str(PROJECT / 'scripts/evaluate_decider_component_ablation.py'),
                    'ood' if stage['protocol'] == 'ood' else 'infer', '--model', str(MODEL),
                    '--model-lock', str(MODEL_LOCK), '--adapter', str(adapter), '--epoch', str(stage['epoch']),
                    '--out', str(out), '--device', str(gpu)]
                if stage['protocol'] == 'ood': command += ['--kind', stage['kind']]
                else:
                    native, _ = native_and_labels(stage)
                    command += ['--data', str(native), '--domain', stage['domain'], '--variant', stage['variant'], '--protocol', 'tiger_sid']
                if (out / 'run_config.json').exists():
                    require(self.resume, 'Partial inference requires explicit controller resume')
                    command.append('--resume')
                self.command(command, name, {'kind': 'inference', **stage}, (gpu,))
            else: self.receipt(name, {'kind': 'inference', **stage})
        except BaseException:
            self.stop.set(); raise
        finally: self.gpus.put(gpu)
        return stage

    def score(self, stage, adapter):
        out = location(self.out, stage)
        if stage['protocol'] == 'ood':
            observed, _ = evaluation.audit_ood(out)
            require(observed['kind'] == stage['kind'], 'Wrong OOD cohort')
        else:
            observed, _ = evaluation.audit_evaluation(out)
            native, labels = native_and_labels(stage)
            require(observed['protocol'] == 'tiger_sid' and observed['evaluation_domain'] == stage['domain']
                    and observed['rank_hint_variant'] == stage['variant'] and observed['split'] == stage['split']
                    and Path(observed['data']).resolve() == native.resolve(), 'Wrong native inference stage')
            metrics = out / 'metrics'; name = fingerprint(stage)[:20] + '.metrics'
            identity = {'kind': 'CPU_metrics', **stage}
            if not (metrics / 'COMPLETE').exists():
                if metrics.exists():
                    require(self.resume, 'Partial metrics require explicit resume; do not overwrite')
                    self.assert_previous_not_running(name)
                    metrics.rename(metrics.with_name('metrics.partial.' + str(time.time_ns())))
                ref = PRIOR / 'eval' / stage['domain'] / 'sft' / stage['variant'] / 'epoch0' / stage['split']
                command = [str(PYTHON), '-B', str(PROJECT / 'scripts/evaluate_decider_component_ablation.py'),
                           'metrics', '--evaluation', str(out), '--labels', str(labels), '--out', str(metrics),
                           '--reference-evaluation', str(ref)]
                self.command(command, name, identity)
            else: self.receipt(name, identity)
            sealed(metrics)
            result = read(metrics / 'metrics.json')
            require(result['evaluation_complete_sha256'] == sha(out / 'COMPLETE')
                    and result['labels_manifest_sha256'] == sha(labels / 'manifest.json')
                    and result['epoch'] == stage['epoch'], 'Metrics bind different predictions/labels')
        require(observed['epoch'] == stage['epoch']
                and Path(observed['adapter']['path']).resolve() == Path(adapter).resolve()
                and observed['training_policy']['ablation'] == stage['arm'], 'Wrong evaluated checkpoint/arm')
        self.status(last_completed_stage=stage)
        return stage

    def evaluate(self, arm, epoch, adapter):
        stages = [s for s in self.cfg['inference_stages'] if s['arm'] == arm and s['epoch'] == epoch]
        require(len(stages) == 14, 'Expected2 OOD +12 A/C natural inference jobs')
        self.status(state='evaluating', ablation=arm, epoch=epoch)
        with ThreadPoolExecutor(max_workers=2) as cpu, ThreadPoolExecutor(max_workers=2) as gpu:
            futures = [gpu.submit(self.inference, s, adapter) for s in stages]
            scores = []
            try:
                for future in as_completed(futures):
                    scored = cpu.submit(self.score, future.result(), adapter)
                    scored.add_done_callback(lambda f: self.stop.set() if not f.cancelled() and f.exception() is not None else None)
                    scores.append(scored)
                for future in as_completed(scores): future.result()
            except BaseException:
                self.stop.set()
                for future in futures + scores: future.cancel()
                raise

    def report(self, arm, epoch):
        entries, evidence, flat = [], {}, []
        for stage in self.cfg['inference_stages']:
            if stage['arm'] != arm or stage['epoch'] != epoch: continue
            out = location(self.out, stage)
            metric = out / 'metrics.json' if stage['protocol'] == 'ood' else out / 'metrics/metrics.json'
            marker = out / 'COMPLETE' if stage['protocol'] == 'ood' else out / 'metrics/COMPLETE'
            sealed(marker.parent)
            result = read(metric); entries.append({'stage': stage, 'metrics': result})
            evidence[str(marker)] = sha(marker)
            if stage['protocol'] == 'ood':
                for domain, m in result['domains'].items():
                    flat.append({'arm': arm, 'epoch': epoch, 'panel': 'ood_domain', 'domain': domain,
                                 'n': m['n_questions'], 'accuracy': m['accuracy'], 'macro_f1': m['task_mean_macro_f1']})
                for key, m in result['tasks'].items():
                    flat.append({'arm': arm, 'epoch': epoch, 'panel': 'ood_task', 'domain': m['domain'], 'task': m['task'],
                        'n': m['n_questions'], **{k: m.get(k) for k in ('accuracy', 'macro_f1', 'hard_pearson', 'hard_spearman', 'expected_pearson', 'expected_spearman', 'nll', 'brier_multiclass_sum')}})
            else:
                m = result['overall']['models']['decider']
                flat.append({'arm': arm, 'epoch': epoch, 'panel': 'native_tiger_sid', 'domain': stage['domain'],
                    'variant': stage['variant'], 'split': stage['split'], 'n': result['n_questions'],
                    **{k: m.get(k) for k in ('recall_at_1', 'recall_at_5', 'recall_at_10', 'ndcg_at_5', 'ndcg_at_10', 'mrr_at_10')}})
        require(len(entries) == 14 and sum(x['n'] for x in flat if x['panel'] == 'ood_domain') == 31695, 'Incomplete fixed evaluation')
        output = arm_root(self.out, arm) / 'reports' / f'epoch{epoch}'
        payload = {'status': 'PASS', 'arm': arm, 'epoch': epoch, 'n_inference_stages': 14,
                   'selection': 'fixed epoch, no test selection', 'results': entries, 'evidence_sha256': evidence}
        if (output / 'COMPLETE').exists():
            sealed(output); require(read(output / 'comparison.json') == payload, 'Fixed report changed on resume'); return
        if output.exists():
            require(self.resume, 'Unsealed partial report requires explicit resume')
            output.rename(output.with_name(output.name + '.partial.' + str(time.time_ns())))
        output.mkdir(parents=True)
        atomic(output / 'comparison.json', payload)
        fields = ['arm', 'epoch', 'panel', 'domain', 'task', 'variant', 'split', 'n', 'accuracy', 'macro_f1',
                  'hard_pearson', 'hard_spearman', 'expected_pearson', 'expected_spearman', 'nll', 'brier_multiclass_sum', 'recall_at_1', 'recall_at_5',
                  'recall_at_10', 'ndcg_at_5', 'ndcg_at_10', 'mrr_at_10']
        with (output / 'metrics.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
            for row in flat:
                writer.writerow({field: ('NA' if field in fields[8:] and row.get(field) is None else row.get(field, '')) for field in fields})
        lines = [f'# {arm} · epoch {epoch}', '', '原始比例指标；Acc/F1等乘100即百分数。相关系数只逐数值任务计算。',
                 '七域31,695题；三域自然Top10的A/C×validation/test均完整保留，不补GT、不丢miss。', '',
                 '| Panel | Domain/task | Input | Split | N | Acc | Macro-F1 | Pearson H | Spearman H | Pearson E | Spearman E | NDCG@10 |',
                 '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        def fmt(v): return 'NA' if v is None else f'{v:.6f}'
        for row in flat:
            lines.append('| ' + ' | '.join([row['panel'], row['domain'] + ('/' + row['task'] if row.get('task') else ''),
                 row.get('variant', ''), row.get('split', ''), str(row['n']),
                 *(fmt(row.get(key)) for key in ('accuracy', 'macro_f1', 'hard_pearson', 'hard_spearman', 'expected_pearson', 'expected_spearman', 'ndcg_at_10'))]) + ' |')
        lines += ['', '这是固定端点单组件消融；硬件由原控制4rank改为2rank，global batch和优化步数不变。',
                  '保留全部原始指标JSON与完整逐题输出；无真实概率/未定义指标记NA，不填0。', '']
        (output / 'report.md').write_text('\n'.join(lines))
        receipts = {}
        training_receipt = self.receipt(arm + f'.epoch{epoch}.train', {'arm': arm, 'epoch': epoch, 'kind': 'production_training'})
        receipts[str(training_receipt)] = sha(training_receipt)
        for stage in self.cfg['inference_stages']:
            if stage['arm'] != arm or stage['epoch'] != epoch: continue
            p = self.receipt(fingerprint(stage)[:20] + '.infer', {'kind': 'inference', **stage})
            receipts[str(p)] = sha(p)
            if stage['protocol'] != 'ood':
                p = self.receipt(fingerprint(stage)[:20] + '.metrics', {'kind': 'CPU_metrics', **stage})
                receipts[str(p)] = sha(p)
        checkpoint = arm_root(self.out, arm) / 'train/checkpoints' / f'step_{2590 * epoch:08d}'
        atomic(output / 'COMPLETE', {'status': 'PASS', 'arm': arm, 'epoch': epoch,
                'files_sha256': {p: sha(output / p) for p in ('comparison.json', 'metrics.csv', 'report.md')},
                'campaign_config_sha256': sha(self.out / 'experiment_config.json'),
                'training_checkpoint_complete_sha256': sha(checkpoint / 'COMPLETE'),
                'natural_exit_receipts_sha256': receipts})

    def epoch_summary(self, epoch):
        reports = {arm: str(arm_root(self.out, arm) / 'reports' / f'epoch{epoch}') for arm in ARMS}
        for directory in reports.values(): sealed(directory)
        output = self.out / 'results' / f'epoch{epoch}'
        entries = {arm: read(Path(directory) / 'comparison.json') for arm, directory in reports.items()}
        if (output / 'COMPLETE').exists():
            sealed(output); require(read(output / 'comparison.json') == entries, 'Epoch summary differs'); return
        if output.exists():
            require(self.resume, 'Unsealed partial epoch summary requires explicit resume')
            output.rename(output.with_name(output.name + '.partial.' + str(time.time_ns())))
        output.mkdir(parents=True); atomic(output / 'comparison.json', entries)
        with (output / 'metrics.csv').open('w', newline='') as stream:
            writer = None
            for directory in reports.values():
                with (Path(directory) / 'metrics.csv').open() as source:
                    reader = csv.DictReader(source)
                    if writer is None: writer = csv.DictWriter(stream, fieldnames=reader.fieldnames); writer.writeheader()
                    writer.writerows(reader)
        text = [f'# 四组消融 · 固定epoch{epoch}', '', '各组仅改变预声明组件，训练与评测覆盖相同；不按结果挑选端点。', '']
        for arm, directory in reports.items(): text += [f'## {arm}', '', (Path(directory) / 'report.md').read_text(), '']
        (output / 'report.md').write_text('\n'.join(text))
        atomic(output / 'COMPLETE', {'status': 'PASS', 'epoch': epoch,
                   'files_sha256': {p: sha(output / p) for p in ('comparison.json', 'metrics.csv', 'report.md')},
                   'arm_report_seals': {arm: sha(Path(directory) / 'COMPLETE') for arm, directory in reports.items()}})
        atomic(self.out / 'LATEST_RESULTS.json', {'epoch': epoch, 'report': str(output / 'report.md'), 'seal_sha256': sha(output / 'COMPLETE')})

    def run(self):
        verify(self.cfg)
        for epoch in (1, 2, 3, 4):
            for arm in ARMS:
                if epoch == 1:
                    self.status(state='smoke', ablation=arm); self.smoke(arm)
                adapter = self.train(arm, epoch)
                self.evaluate(arm, epoch, adapter)
                self.report(arm, epoch)
            self.epoch_summary(epoch)
        markers = {str(self.out / 'results' / f'epoch{e}' / 'COMPLETE'):
                   sha(self.out / 'results' / f'epoch{e}' / 'COMPLETE') for e in (1, 2, 3, 4)}
        atomic(self.out / 'COMPLETE.json', {'status': 'PASS', 'at': now(), 'arms': list(ARMS),
               'epochs': 4, 'n_inference_stages': 224, 'n_native_metric_stages': 192,
               'config_sha256': sha(self.out / 'experiment_config.json'), 'epoch_seals': markers})
        self.status(state='complete', all_declared_training_and_evaluation_complete=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=str(CAMPAIGN))
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.prepare_only:
        prepare(args.out); return
    out = Path(args.out).resolve(); cfg = read(out / 'experiment_config.json')
    require(str(out) == cfg['out'] == str(CAMPAIGN.resolve()), 'Campaign output identity differs')
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(args.resume or not (out / 'CONTROLLER_STARTED.json').exists(), 'Existing campaign requires explicit --resume')
        controller = Controller(cfg, resume=args.resume)
        for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, lambda *_: controller.stop.set())
        atomic(out / 'CONTROLLER_STARTED.json', {'status': 'RUNNING', 'at': now(), **process_identity(os.getpid()),
                       'config_sha256': sha(out / 'experiment_config.json')})
        try: controller.run()
        except BaseException as exc:
            controller.stop.set(); controller.status(state='failed_or_stopped', error=repr(exc))
            atomic(out / 'FAILED.json', {'status': 'FAIL', 'at': now(), 'error': repr(exc), 'traceback': traceback.format_exc()})
            raise


if __name__ == '__main__': main()
