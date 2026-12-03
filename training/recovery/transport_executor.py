#!/usr/bin/env python3
"""Explicit GPU/host transport bridge around the frozen scientific executor.

This file never rewrites the original project, experiment config, checkpoint
config, model, data, or metric kernels. All resourcing changes are separately
declared and sealed. Default mode only completes the existing epoch1 endpoint.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import traceback
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
ORIGINAL_PATH = CAMPAIGN / 'project/scripts/run_decider_component_ablations.py'
ORIGINAL_SOURCE_SHA = 'edc67031ad3674f814f0644cdf34af382fe39da5e33a728b1531b54d16a5087d'
SCHEMA = 'decider_component_ablation_transport_bridge_v1'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def now(): return datetime.now().astimezone().isoformat()
def require(value, message):
    if not value: raise ValueError(message)
def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


require(sha(ORIGINAL_PATH) == ORIGINAL_SOURCE_SHA, 'Frozen original executor source differs')
spec = importlib.util.spec_from_file_location('frozen_component_executor_20261201', ORIGINAL_PATH)
original = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = original
spec.loader.exec_module(original)


class TrainingTransportMigrationRequired(RuntimeError): pass


def validate_bindings(bindings, mode='endpoint-only'):
    require(len(bindings) in ((2,) if mode == 'safe-queue' else (1, 2)),
            'Endpoint-only needs one/two actual GPUs; safe-queue needs exactly two')
    require(all(type(b['index']) is int and b['index'] >= 0 and isinstance(b['uuid'], str)
                and b['uuid'].startswith('GPU-') for b in bindings), 'Invalid actual GPU bindings')
    require(len({b['index'] for b in bindings}) == len({b['uuid'] for b in bindings}) == len(bindings),
            'Actual GPUs must be distinct')


def memory_mib(value):
    pieces = value.split()
    require(len(pieces) == 2, 'Missing GPU memory observation')
    amount = float(pieces[0])
    result = amount if pieces[1] == 'MiB' else amount * 1024 if pieces[1] == 'GiB' else float('nan')
    require(0 <= result < float('inf'), 'Invalid GPU memory observation')
    return result


def admission_xml(text, requested, bindings, graphics_allowlist=()):
    by_uuid = {b['uuid']: b['index'] for b in bindings if b['index'] in requested}
    observed = {}
    for gpu in ET.fromstring(text).findall('gpu'):
        uuid = gpu.findtext('uuid', '').strip()
        require(uuid in by_uuid, 'GPU UUID differs from the declared actual binding')
        index = by_uuid[uuid]
        require(index not in observed, 'Duplicate GPU in admission response')
        used = memory_mib(gpu.findtext('fb_memory_usage/used', ''))
        require(used < 256, 'Actual GPU is occupied: ' + str(index))
        clients = []
        for client in gpu.findall('processes/process_info'):
            kind = client.findtext('type', '').strip()
            # Foreign compute is never allowed, even if it currently uses0MiB.
            require(kind == 'G', 'Actual GPU has a compute or unknown client: ' + str(index))
            pid = int(client.findtext('pid', '-1')); name = client.findtext('process_name', '').strip()
            amount = memory_mib(client.findtext('used_memory') or client.findtext('used_gpu_memory') or '')
            approved = [rule for rule in graphics_allowlist if rule['index'] == index
                        and rule['pid'] == pid and rule['name'] == name]
            require(len(approved) == 1 and amount <= min(32., approved[0]['max_mib']),
                    'Actual GPU has an unapproved graphics client: ' + str(index))
            clients.append({'pid': pid, 'type': kind, 'name': name, 'memory_MiB': amount})
        require(len(clients) <= 1, 'Unexpected multiple graphics clients')
        observed[index] = {'UUID': uuid, 'used_MiB': used, 'clients': clients,
                           'product_name': gpu.findtext('product_name'),
                           'pci_bus_id': gpu.findtext('pci/pci_bus_id')}
    require(set(observed) == set(requested), 'Admission omitted an actual assigned GPU')
    return observed


def build_contract(bindings, mode='endpoint-only', graphics_allowlist=()):
    validate_bindings(bindings, mode)
    require(mode in ('endpoint-only', 'safe-queue'), 'Unknown transport execution mode')
    cfg = read(CAMPAIGN / 'experiment_config.json')
    original.verify(cfg)
    value = {'schema': SCHEMA, 'mode': mode, 'campaign': str(CAMPAIGN),
        'original_config_sha256': sha(CAMPAIGN / 'experiment_config.json'),
        'original_source_sha256': ORIGINAL_SOURCE_SHA,
        'original_scientific_sources_sha256': cfg['sources_sha256'],
        'transport_source_sha256': sha(__file__), 'host': socket.gethostname(),
        'logical_gpu_order': list(original.GPUS)[:len(bindings)], 'actual_bindings': bindings,
        'actual_eval_gpu_workers': len(bindings),
        'graphics_allowlist': list(graphics_allowlist),
        'public_environment_override': {'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'},
        'scope': 'Only execution resources; original scientific config/source/checkpoints remain immutable',
        'existing_training_migration': 'Refuse resume when actual numeric device order differs from saved physical_gpus',
        'selection': 'Original predeclared epochs/arms/cohorts; no test-based checkpoint selection',
        'collection_full_campaign': mode == 'safe-queue'}
    value['transport_id'] = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]
    return value


def session_directory(contract): return HERE / 'sessions' / contract['transport_id']


def prepare_contract(contract):
    directory = session_directory(contract); directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'TRANSPORT_CONFIG.json'
    if path.exists(): require(read(path) == contract, 'Immutable transport contract differs')
    else: atomic(path, contract)
    atomic(directory / 'PREPARED.json', {'status': 'PASS', 'at': now(), 'source_changed': False,
               'config_sha256': sha(path), 'GPU_queries': 0, 'training_started': False})
    return directory


def verify_contract(contract):
    validate_bindings(contract['actual_bindings'], contract['mode'])
    require(contract == read(session_directory(contract) / 'TRANSPORT_CONFIG.json'), 'Transport contract changed')
    require(sha(__file__) == contract['transport_source_sha256'] and socket.gethostname() == contract['host'],
            'Transport source/host changed; declare a new bridge')
    require(sha(ORIGINAL_PATH) == contract['original_source_sha256'] == ORIGINAL_SOURCE_SHA,
            'Original frozen executor changed')
    require(sha(CAMPAIGN / 'experiment_config.json') == contract['original_config_sha256'],
            'Original experiment config changed')
    original.verify(read(CAMPAIGN / 'experiment_config.json'))


def archive_previous_active_markers(campaign, directory):
    """Only run under the original controller lock, before a new identity starts."""
    receipt = campaign / 'CONTROLLER_STARTED.json'
    if receipt.exists():
        require(not original.same_process_alive(read(receipt)), 'Previous controller is still alive')
    archived = {}
    for name in ('FAILED.json', 'CONTROLLER_STARTED.json', 'status.json'):
        path = campaign / name
        if not path.exists(): continue
        digest = sha(path); target = directory / 'archive' / (name + '.' + digest[:16])
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            require(sha(target) == digest, 'Previous failure archive differs')
            path.unlink()
        else: path.rename(target)
        archived[name] = {'archive': str(target), 'sha256': digest}
    atomic(directory / 'PREVIOUS_STATE_ARCHIVE.json', {'status': 'PASS', 'at': now(), 'files': archived})
    return archived


class TransportController(original.Controller):
    def __init__(self, cfg, contract):
        super().__init__(cfg, resume=True)
        self.transport = contract; self.transport_out = session_directory(contract)
        self.transport_sha = sha(self.transport_out / 'TRANSPORT_CONFIG.json')
        self.mapping = {logical: actual['index'] for logical, actual in zip(original.GPUS, contract['actual_bindings'])}
        self.actual_devices = list(self.mapping.values())
        self.lease_condition = threading.Condition()
        self.free_logical_devices = set(self.mapping)
        # The original stdlib child wrapper inherits this public override. Actual
        # numeric CVD/--device are recorded truthfully by the old REQUEST writer.
        os.environ.update(contract['public_environment_override'])
        self.state.update(transport_id=contract['transport_id'], transport_mode=contract['mode'],
             transport_config_sha256=self.transport_sha, transport_source_sha256=contract['transport_source_sha256'],
             actual_bindings=contract['actual_bindings'], collection_full_campaign=contract['collection_full_campaign'])

    def receipt(self, name, identity):
        path = super().receipt(name, identity)
        request = read(path.parent / 'REQUEST.json')
        artifact = self.transport_out / 'adopted_receipts' / (original.fingerprint({'name': name, 'sha': sha(path)}) + '.json')
        value = {'status': 'PASS', 'receipt': str(path), 'receipt_sha256': sha(path), 'stage_identity': identity,
                 'recorded_CUDA_VISIBLE_DEVICES': request['environment_override']['CUDA_VISIBLE_DEVICES'],
                 'transport_config_sha256': self.transport_sha,
                 'note': 'Successful original-format receipt retained verbatim; no device labels or exit status rewritten'}
        if artifact.exists(): require(read(artifact) == value, 'Adopted receipt changed')
        else: atomic(artifact, value)
        return path

    def admit(self, devices, attempt):
        require(not self.stop.is_set(), 'Transport controller stopped before child admission')
        require(set(devices) <= set(self.actual_devices), 'Undeclared actual GPU requested')
        request = read(attempt / 'REQUEST.json')
        require(request['environment_override']['CUDA_VISIBLE_DEVICES'] == ','.join(map(str, devices)),
                'REQUEST must record actual, not logical, GPU indices')
        atomic(attempt / 'TRANSPORT_BINDING.json', {'schema': SCHEMA, 'transport_config_sha256': self.transport_sha,
              'transport_source_sha256': self.transport['transport_source_sha256'],
              'original_config_sha256': self.transport['original_config_sha256'],
              'request_sha256': sha(attempt / 'REQUEST.json'), 'actual_devices': list(devices),
              'host': self.transport['host'],
              'actual_bindings': [b for b in self.transport['actual_bindings'] if b['index'] in devices],
              'public_environment_override': self.transport['public_environment_override']})
        try:
            result = subprocess.run(['nvidia-smi', '-q', '-x', '-i', ','.join(map(str, devices))],
                                    text=True, capture_output=True, timeout=30)
        except BaseException as error:
            stdout = getattr(error, 'stdout', '') or ''
            stderr = getattr(error, 'stderr', '') or ''
            if isinstance(stdout, bytes): stdout = stdout.decode(errors='replace')
            if isinstance(stderr, bytes): stderr = stderr.decode(errors='replace')
            (attempt / 'GPU_ADMISSION.raw.xml').write_text(stdout)
            (attempt / 'GPU_ADMISSION.stderr.txt').write_text(stderr)
            atomic(attempt / 'GPU_ADMISSION.json', {'status': 'FAIL', 'at': now(),
                 'actual_requested_devices': list(devices), 'error': repr(error),
                 'raw_xml_sha256': sha(attempt / 'GPU_ADMISSION.raw.xml'),
                 'transport_config_sha256': self.transport_sha, 'one_shot_only': True})
            raise
        # Preserve observations for BOTH successful and rejected handoffs.
        (attempt / 'GPU_ADMISSION.raw.xml').write_text(result.stdout or '')
        (attempt / 'GPU_ADMISSION.stderr.txt').write_text(result.stderr or '')
        try:
            require(result.returncode == 0, 'Exact-device nvidia-smi failed')
            found = admission_xml(result.stdout, devices, self.transport['actual_bindings'], self.transport['graphics_allowlist'])
        except BaseException as error:
            atomic(attempt / 'GPU_ADMISSION.json', {'status': 'FAIL', 'at': now(), 'actual_requested_devices': list(devices),
                 'error': repr(error), 'raw_xml_sha256': sha(attempt / 'GPU_ADMISSION.raw.xml'),
                 'transport_config_sha256': self.transport_sha, 'one_shot_only': True})
            raise
        atomic(attempt / 'GPU_ADMISSION.json', {'status': 'PASS', 'at': now(), 'actual_requested_devices': list(devices),
             'devices': found, 'raw_xml_sha256': sha(attempt / 'GPU_ADMISSION.raw.xml'),
             'transport_config_sha256': self.transport_sha, 'one_shot_only': True})

    def command(self, command, name, identity, devices=()):
        actual = tuple(self.mapping[index] for index in devices)
        mapped = list(command)
        if '--device' in mapped:
            position = mapped.index('--device') + 1
            require(len(devices) == 1 and mapped[position] == str(devices[0]), 'Unknown logical inference device')
            mapped[position] = str(actual[0])
        return super().command(mapped, name, identity, actual)

    def migration_required(self, arm, epoch, saved, checkpoint=None):
        plan = {'status': 'TRANSPORT_TRAINING_MIGRATION_REQUIRED', 'implemented': False,
                'arm': arm, 'requested_epoch': epoch, 'saved_physical_gpus': saved['physical_gpus'],
                'actual_devices': self.actual_devices, 'transport_config_sha256': self.transport_sha,
                'saved_run_config_sha256': sha(original.arm_root(self.out, arm) / 'train/run_config.json'),
                'checkpoint': str(checkpoint) if checkpoint else None,
                'required_future_protocol': 'New versioned continuation must bind old checkpoint, optimizer/scheduler/RNG/cursor and original scientific source; only explicit transport metadata may change',
                'forbidden': ['editing prior run_config/checkpoints', 'resetting optimizer or RNG', 'changing data/order/objective/LR budget', 'pretending actual GPU indices equal saved indices']}
        atomic(self.transport_out / f'MIGRATION_REQUIRED_{arm}_epoch{epoch}.json', plan)
        raise TrainingTransportMigrationRequired(json.dumps(plan, ensure_ascii=False))

    def train(self, arm, epoch):
        root = original.arm_root(self.out, arm) / 'train'
        endpoint = root / 'checkpoints' / f'step_{2590 * epoch:08d}'
        if not (endpoint / 'COMPLETE').exists() and (root / 'run_config.json').exists():
            saved = read(root / 'run_config.json')
            if saved['physical_gpus'] != self.actual_devices:
                latest = Path((root / 'latest_checkpoint.txt').read_text().strip())
                self.verify_arm_adapter(latest, arm)
                self.migration_required(arm, epoch, saved, latest)
        return super().train(arm, epoch)

    def inference(self, stage, adapter):
        out = original.location(self.out, stage)
        name = original.fingerprint(stage)[:20] + '.infer'
        if (out / 'COMPLETE').exists():
            self.receipt(name, {'kind': 'inference', **stage})
            return stage
        desired = None
        if (out / 'run_config.json').exists() and not (out / 'COMPLETE').exists():
            saved = read(out / 'run_config.json')
            self.assert_previous_not_running(name)
            current = self.out / 'queue/stages' / name / 'CURRENT.json'
            require(current.exists(), 'Partial inference lacks a bound prior producer; preserve it rather than impersonate a resume')
            attempt = Path(read(current)['attempt'])
            request = read(attempt / 'REQUEST.json')
            visible = request['environment_override']['CUDA_VISIBLE_DEVICES'].split(',')
            require(len(visible) == 1 and visible[0].isdecimal(), 'Partial producer has no exact numeric device binding')
            old_index = int(visible[0])
            require(saved.get('physical_devices', [old_index]) == [old_index], 'Partial producer/cfg device differs')
            prior = read(attempt / 'GPU_ADMISSION.json')
            observed = prior.get('devices', {}).get(str(old_index), {})
            uuid = observed.get('UUID')
            require(prior.get('status') == 'PASS' and any(b['index'] == old_index and b['uuid'] == uuid
                    for b in self.transport['actual_bindings']),
                    'Partial inference is bound to another physical GPU/UUID; explicit preserved retry is required')
            desired = next(logical for logical, actual in self.mapping.items() if actual == old_index)
        with self.lease_condition:
            while not self.free_logical_devices or (desired is not None and desired not in self.free_logical_devices):
                require(not self.stop.is_set(), 'Transport stopped while waiting for its own leased device')
                self.lease_condition.wait(.5)
            logical = desired if desired is not None else min(self.free_logical_devices)
            self.free_logical_devices.remove(logical)
        try:
            command = [str(original.PYTHON), '-B', str(original.PROJECT / 'scripts/evaluate_decider_component_ablation.py'),
                'ood' if stage['protocol'] == 'ood' else 'infer', '--model', str(original.MODEL),
                '--model-lock', str(original.MODEL_LOCK), '--adapter', str(adapter), '--epoch', str(stage['epoch']),
                '--out', str(out), '--device', str(logical)]
            if stage['protocol'] == 'ood': command += ['--kind', stage['kind']]
            else:
                native, _ = original.native_and_labels(stage)
                command += ['--data', str(native), '--domain', stage['domain'], '--variant', stage['variant'], '--protocol', 'tiger_sid']
            if (out / 'run_config.json').exists(): command.append('--resume')
            self.command(command, name, {'kind': 'inference', **stage}, (logical,))
        except BaseException:
            self.stop.set(); raise
        finally:
            with self.lease_condition:
                self.free_logical_devices.add(logical)
                self.lease_condition.notify_all()
        return stage

    def evaluate(self, arm, epoch, adapter):
        stages = [s for s in self.cfg['inference_stages'] if s['arm'] == arm and s['epoch'] == epoch]
        require(len(stages) == 14, 'Fixed endpoint coverage must be2 OOD+12 A/C jobs')
        self.status(state='evaluating', ablation=arm, epoch=epoch)
        with ThreadPoolExecutor(max_workers=2) as cpu, ThreadPoolExecutor(max_workers=len(self.actual_devices)) as gpu:
            futures = [gpu.submit(self.inference, stage, adapter) for stage in stages]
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

    def endpoint_only(self):
        arm, epoch = 'no_rhfc', 1
        endpoint = original.arm_root(self.out, arm) / 'train/checkpoints/step_00002590'
        require((endpoint / 'COMPLETE').exists(), 'Endpoint-only mode refuses to start or repeat training')
        adapter = self.train(arm, epoch)  # Existing endpoint + original natural EXIT0 is fully reverified.
        self.evaluate(arm, epoch, adapter)
        self.report(arm, epoch)
        seal = original.arm_root(self.out, arm) / 'reports/epoch1/COMPLETE'
        atomic(self.transport_out / 'ENDPOINT_ONLY_COMPLETE.json', {'status': 'PASS', 'arm': arm, 'epoch': 1,
               'n_inference_stages': 14, 'arm_epoch_seal': str(seal), 'arm_epoch_seal_sha256': sha(seal),
               'transport_config_sha256': self.transport_sha, 'full_campaign_complete': False})
        self.status(state='endpoint_only_complete', full_campaign_complete=False)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run'))
    parser.add_argument('--gpu', action='append', required=True, help='Actual index=GPU-UUID; declare two in rank order')
    parser.add_argument('--mode', choices=('endpoint-only', 'safe-queue'), default='endpoint-only')
    parser.add_argument('--graphics-allowlist', help='Explicit public JSON list of index,pid,name,max_mib rules; compute is never allowed')
    args = parser.parse_args(argv)
    bindings = []
    for value in args.gpu:
        index, uuid = value.split('=', 1); bindings.append({'index': int(index), 'uuid': uuid})
    validate_bindings(bindings, args.mode)
    graphics = read(args.graphics_allowlist) if args.graphics_allowlist else []
    for rule in graphics:
        require(set(rule) == {'index', 'pid', 'name', 'max_mib'} and rule['index'] in {b['index'] for b in bindings}
                and type(rule['pid']) is int and rule['pid'] > 0 and isinstance(rule['name'], str)
                and 0 <= rule['max_mib'] <= 32, 'Invalid explicit graphics allowance')
    return args, bindings, graphics


def main(argv=None):
    args, bindings, graphics = parse_args(argv)
    contract = build_contract(bindings, args.mode, graphics)
    directory = prepare_contract(contract)
    if args.action == 'prepare':
        print(json.dumps({'status': 'PASS', 'transport_id': contract['transport_id'], 'session': str(directory), 'GPU_started': False})); return
    verify_contract(contract)
    with (CAMPAIGN / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        archive_previous_active_markers(CAMPAIGN, directory)
        controller = TransportController(read(CAMPAIGN / 'experiment_config.json'), contract)
        for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, lambda *_: controller.stop.set())
        receipt = {'status': 'RUNNING', 'at': now(), **original.process_identity(os.getpid()),
                   'config_sha256': contract['original_config_sha256'], 'transport_id': contract['transport_id'],
                   'transport_mode': contract['mode'], 'transport_config_sha256': controller.transport_sha,
                   'transport_source_sha256': contract['transport_source_sha256'],
                   'collection_full_campaign': contract['collection_full_campaign']}
        atomic(CAMPAIGN / 'CONTROLLER_STARTED.json', receipt); atomic(directory / 'ACTIVE.json', receipt)
        try:
            controller.endpoint_only() if contract['mode'] == 'endpoint-only' else controller.run()
            atomic(directory / 'COMPLETE.json', {'status': 'PASS', 'at': now(), 'mode': contract['mode'],
                      'transport_config_sha256': controller.transport_sha,
                      'full_campaign_complete': contract['mode'] == 'safe-queue'})
        except BaseException as error:
            controller.stop.set(); controller.status(state='transport_failed_or_stopped', error=repr(error))
            failure = {'status': 'FAIL', 'at': now(), 'error': repr(error), 'traceback': traceback.format_exc(),
                       'transport_id': contract['transport_id'], 'transport_config_sha256': controller.transport_sha,
                       'original_config_sha256': contract['original_config_sha256']}
            atomic(directory / 'FAILED.json', failure); atomic(CAMPAIGN / 'FAILED.json', failure)
            raise


if __name__ == '__main__': main()
