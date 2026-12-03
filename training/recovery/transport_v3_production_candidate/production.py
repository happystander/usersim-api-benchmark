#!/usr/bin/env python3
"""Unreleased, source-bound production continuation candidate.

There is no controller launch command. The rank entry and opt-in handler reject
until the separately reviewed real diagnostics and root handover are registered.
Original scientific code, optimizer, scheduler, data and rank RNG are unchanged.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import copy
from datetime import datetime
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import types

HERE = Path(__file__).resolve().parent
RECOVERY = HERE.parent
CAMPAIGN = RECOVERY.parent
PROJECT = CAMPAIGN / 'project'
PYTHON = Path('/data2/lyq/laya_usersim/laya_usersim/.venv-decider/bin/python')
SCHEMA = 'decider_component_production_continuation_candidate_v1'
ALLOWED = ('out', 'physical_gpus', 'transport_execution')
ORIGIN = CAMPAIGN / 'runs/no_rhfc/train/checkpoints/step_00002590'
ORIGIN_SEAL = '95d45d3b94855d7ce42c17ad44715b62446131bce8ec8e1b42f88326007ebfa8'
ALLOCATION = '2d45bfdfe342e8434ccd4993'
CLAIM_SHA = '96f50a141c166036c478a19b379cabca29cc34882355e171b49deac95acd4ade'
BINDINGS = [{'index': 4, 'uuid': 'GPU-8d60af44-36ce-89f9-57bb-28e79e8d6773'},
            {'index': 5, 'uuid': 'GPU-6ebb6041-cc30-5643-e61a-5ef7844858c7'}]
OWNED_DIAGNOSTIC = RECOVERY / 'transport_v3_owned_handover_candidate/diagnostic.py'
PINS = {
    'prototype': (RECOVERY / 'transport_v3_prepare/transport_resume_driver.py', '97173df4c0545d705e84f740a7af02da5c4e21c3042ede601c703aabbe91f3df'),
    'trainer': (PROJECT / 'scripts/train_decider_component_ablation.py', '43e2d40b910ac763c7d0032b9c6a4b4102274318b684885c45a77a4803575cf3'),
    'transport_executor': (RECOVERY / 'transport_executor.py', 'b031e8cda78c2f2aa9ce63ca6b9fd6b6085fc4ce63809d50298dad5d8a06f9ee'),
    'uuid_guard': (RECOVERY / 'probe_cuda_uuid.py', 'e321080a55820e9ca1b6e3ac7ccd50ab218160d414a3421eb699f7da0f27ce6d')}

def require(value, message):
    if not value: raise ValueError(message)
def read(path): return json.loads(Path(path).read_text())
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''): h.update(block)
    return h.hexdigest()
def fingerprint(value): return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
def now(): return datetime.now().astimezone().isoformat()
def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    tmp.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + '\n'); tmp.replace(path)
def immutable(path, value):
    path = Path(path)
    if path.exists(): require(read(path) == value, 'Refuse changing sealed candidate evidence: ' + str(path))
    else: atomic(path, value)
def load(name):
    path, pin = PINS[name]; require(sha(path) == pin, 'Frozen source changed: ' + name)
    spec = importlib.util.spec_from_file_location('production_candidate_' + name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    return module
def gates():
    spec = importlib.util.spec_from_file_location('production_candidate_gates', HERE / 'gates.py')
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    return module
def trainer(): return load('prototype').load_trainer()
def projection(cfg): return {k: v for k, v in cfg.items() if k not in ALLOWED}

def build_plan(target_out):
    """CPU-only declaration, never a real-GPU registration or launch."""
    cpu = load('prototype'); training = cpu.load_trainer()
    require(sha(ORIGIN / 'COMPLETE') == ORIGIN_SEAL, 'Only original sealed production2590 may initialize')
    proof = training.validate_checkpoint(ORIGIN, epoch=1, require_production=True); cfg = proof['config']
    require(cfg['physical_gpus'] == [6, 7] and cfg['world_size'] == 2 and cfg['global_batch'] == 48
            and cfg['ablation'] == 'no_rhfc' and 'transport_execution' not in cfg, 'Wrong immutable origin')
    out = Path(target_out).resolve(); old = Path(cfg['out']).resolve()
    require(out != old and old not in out.parents and out not in old.parents and not out.exists(), 'New independent actual output root required')
    sources = {name: {'path': str(path), 'sha256': pin} for name, (path, pin) in PINS.items()}
    sources.update(driver={'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)},
                   gates={'path': str(HERE / 'gates.py'), 'sha256': sha(HERE / 'gates.py')},
                   owned_diagnostic={'path': str(OWNED_DIAGNOSTIC), 'sha256': sha(OWNED_DIAGNOSTIC)})
    return {'schema': SCHEMA, 'production_origin_only': True, 'comparison_allowlist': list(ALLOWED),
        'origin': {'checkpoint': str(ORIGIN), 'checkpoint_complete_sha256': ORIGIN_SEAL,
            'config_sha256': sha(ORIGIN / 'run_config.json'), 'config_content_sha256': fingerprint(cfg),
            'trainer_state_sha256': sha(ORIGIN / 'trainer_state.pt'), 'adapter_sha256': sha(ORIGIN / 'adapter_model.safetensors'),
            'progress': proof['progress'], 'checkpoint_tree_manifest': cpu.tree_manifest(ORIGIN)},
        'target': {'out': str(out), 'physical_gpus': [4, 5], 'rank_to_UUID': copy.deepcopy(BINDINGS),
            'allocation_id': ALLOCATION, 'origin_611_claim_sha256': CLAIM_SHA},
        'source_pins': sources, 'scientific_projection_sha256': fingerprint(projection(cfg)),
        'static_identity': {'hostname': socket.gethostname(), 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'world_size': 2, 'global_batch': 48, 'packages': cfg['packages'], 'original_source_sha256': cfg['source_sha256']}}

def validate_plan(plan):
    require(plan.get('schema') == SCHEMA and plan.get('production_origin_only') is True
            and plan.get('comparison_allowlist') == list(ALLOWED), 'Not a production-origin continuation candidate')
    require(plan['target']['physical_gpus'] == [4, 5] and plan['target']['rank_to_UUID'] == BINDINGS
        and plan['target']['allocation_id'] == ALLOCATION and plan['target']['origin_611_claim_sha256'] == CLAIM_SHA,
        'Only the originally claimed ordered4/5 allocation is supported')
    require(set(plan['source_pins']) == {*PINS, 'driver', 'gates', 'owned_diagnostic'}, 'Candidate source closure differs')
    for name, (path, pin) in PINS.items():
        require(plan['source_pins'][name] == {'path': str(path), 'sha256': pin}, 'Pinned dependency substituted: ' + name)
    for name, item in plan['source_pins'].items(): require(sha(item['path']) == item['sha256'], 'Candidate source changed: ' + name)
    require(plan['source_pins']['driver'] == {'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)}
        and plan['source_pins']['gates'] == {'path': str(HERE / 'gates.py'), 'sha256': sha(HERE / 'gates.py')}
        and plan['source_pins']['owned_diagnostic']['path'] == str(OWNED_DIAGNOSTIC), 'Source substitution')
    origin = plan['origin']; require(Path(origin['checkpoint']) == ORIGIN and origin['checkpoint_complete_sha256'] == ORIGIN_SEAL, 'Wrong production origin')
    for file, key in [('COMPLETE', 'checkpoint_complete_sha256'), ('run_config.json', 'config_sha256'),
        ('trainer_state.pt', 'trainer_state_sha256'), ('adapter_model.safetensors', 'adapter_sha256')]:
        require(sha(ORIGIN / file) == origin[key], 'Original bytes changed: ' + file)
    cfg = read(ORIGIN / 'run_config.json'); require(fingerprint(cfg) == origin['config_content_sha256']
        and fingerprint(projection(cfg)) == plan['scientific_projection_sha256']
        and read(ORIGIN / 'progress.json') == origin['progress'], 'Origin config/cursor changed')
    require(cfg['ablation'] == 'no_rhfc' and cfg['world_size'] == 2 and cfg['global_batch'] == 48 and not cfg['smoke'], 'Scientific origin differs')
    out = Path(plan['target']['out']); old = Path(cfg['out'])
    require(out.is_absolute() and out.resolve() == out and old != out and old not in out.parents and out not in old.parents, 'Actual output overlaps origin')
    identity = plan['static_identity']
    require(identity['hostname'] == socket.gethostname() and identity['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip(), 'Host/boot changed')
    require(identity['packages'] == {k: importlib.metadata.version(k) for k in cfg['packages']}
        and identity['original_source_sha256'] == cfg['source_sha256'], 'Package/scientific source changed')
    return cfg

def expected_config(plan, registry_path):
    cfg = copy.deepcopy(validate_plan(plan))
    cfg.update(out=plan['target']['out'], physical_gpus=[4, 5], transport_execution={
        'schema': SCHEMA, 'mode': 'production_continuation_after_registered_real_diagnostics',
        'plan_content_sha256': fingerprint(plan), 'diagnostic_registry_sha256': sha(registry_path),
        'source_pins': copy.deepcopy(plan['source_pins']), 'origin_complete_sha256': ORIGIN_SEAL,
        'allocation_id': ALLOCATION, 'rank_to_UUID': copy.deepcopy(BINDINGS),
        'comparison_allowlist': list(ALLOWED), 'scientific_projection_sha256': plan['scientific_projection_sha256'],
        'logical_rank_mapping_preserved': True, 'original_main_and_math_unchanged': True,
        'live_admission_policy': 'Same continuous owned controller/locks; fresh NVML and CUDA UUID within240s for every epoch',
        'endpoint_policy': 'Original production seal and natural EXIT0; original logical path is whole-directory alias only'})
    return cfg

class Comparison:
    def __init__(self, plan, current):
        self.origin = validate_plan(plan); self.current = copy.deepcopy(current)
        require(projection(self.origin) == projection(current), 'Scientific config changed')
        require({k for k in self.origin.keys() | current.keys() if self.origin.get(k) != current.get(k)} == set(ALLOWED), 'Exactly3 operational config differences required')
    def __call__(self, saved, current):
        require(current == self.current and saved in (self.origin, self.current), 'Only exact origin/current configs may compare')
        require(projection(saved) == projection(current), 'Scientific configuration differs')

@contextmanager
def comparison_driver(plan, current):
    training = trainer(); cpu = load('prototype'); old_parent, old_prepare = training.parent, training.prepare
    comparison = Comparison(plan, current)
    def prepare(args):
        base = old_prepare(args)
        require(base == {k: v for k, v in current.items() if k != 'transport_execution'}, 'Actual unmodified prepare/physical labels differ')
        return {**base, 'transport_execution': copy.deepcopy(current['transport_execution'])}
    training.parent = cpu.ParentProxy(old_parent, comparison); training.prepare = prepare
    try: yield training
    finally: training.parent, training.prepare = old_parent, old_prepare

def bootstrap_adopted(plan, current):
    """Physical full-tree copy of original input. No training or new checkpoint."""
    origin_cfg = validate_plan(plan); Comparison(plan, current)
    out = Path(plan['target']['out']); adopted = out / 'checkpoints' / ORIGIN.name
    cpu = load('prototype'); require(not out.exists(), 'Never overwrite a continuation root')
    out.mkdir(parents=True); adopted.parent.mkdir()
    shutil.copytree(ORIGIN, adopted, symlinks=True)
    require(cpu.tree_manifest(adopted) == plan['origin']['checkpoint_tree_manifest'], 'Full adopted checkpoint tree changed')
    atomic(out / 'run_config.json', current)
    for name, pin in current['source_sha256'].items():
        source = PROJECT / name; require(sha(source) == pin, 'Frozen source changed')
        target = out / 'provenance' / name; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
    archive = out / 'transport_provenance'; archive.mkdir()
    atomic(archive / 'plan.json', plan); shutil.copyfile(__file__, archive / 'production.py')
    (out / 'latest_checkpoint.txt').write_text(str(adopted) + '\n')
    with comparison_driver(plan, current): proof = trainer().validate_checkpoint(adopted, current, require_production=False)
    state = trainer().torch.load(adopted / 'trainer_state.pt', map_location='cpu', weights_only=False)
    Comparison(plan, current)(state['config'], current)
    require(state['progress'] == proof['progress'] == plan['origin']['progress'] and len(state['rng_by_rank']) == 2, 'Full cursor/two-rank RNG missing')
    result = {'status': 'PASS_ADOPTED_ORIGINAL_INPUT_ONLY', 'training_started': False,
        'not_a_new_model': True, 'origin_complete_sha256': ORIGIN_SEAL,
        'tree_manifest_sha256': fingerprint(cpu.tree_manifest(adopted)), 'plan_content_sha256': fingerprint(plan),
        'changed_config_keys': sorted(k for k in origin_cfg.keys() | current.keys() if origin_cfg.get(k) != current.get(k)),
        'state_digests': {k: trainer().state_digest(state[k]) for k in ('optimizer', 'scheduler', 'progress', 'rng_by_rank')}}
    atomic(archive / 'ADOPTION.json', result); return result

def training_argv(plan, epoch):
    require(epoch in (2, 3, 4), 'Only fixed noRHFC epochs2..4 are supported')
    cfg = validate_plan(plan); out = Path(plan['target']['out'])
    previous = out / 'checkpoints' / f'step_{2590 * (epoch - 1):08d}'
    args = load('prototype').arguments_from_origin(cfg, out, previous)
    argv = []
    for key, value in vars(args).items():
        if key in ('stop_after_epoch', 'stop_after_updates', 'prepare_only'): continue
        if key == 'smoke':
            require(value is False, 'Production cannot be smoke'); continue
        if value is not None: argv += ['--' + key.replace('_', '-'), str(value)]
    argv += ['--stop-after-epoch', str(epoch)]
    return argv

def rank_command(plan_path, registry_path, admission_path, epoch):
    require(epoch in (2, 3, 4), 'Only exact production epochs2..4')
    return [str(PYTHON), '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc-per-node=2',
        str(Path(__file__).resolve()), 'rank', '--plan', str(Path(plan_path).resolve()),
        '--registry', str(Path(registry_path).resolve()), '--admission', str(Path(admission_path).resolve()), '--epoch', str(epoch)]

def rank_main(plan_path, registry_path, admission_path, epoch):
    plan = read(plan_path); validate_plan(plan)
    gates().validate_registered_diagnostics(plan, registry_path)
    gates().validate_dynamic_admission(plan, registry_path, admission_path)
    gates().validate_launch_request(plan, registry_path, admission_path, expected_epoch=epoch, expected_plan_path=plan_path)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '4,5' and os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID'
        and os.environ.get('WORLD_SIZE') == '2' and os.environ.get('RANK') in ('0', '1'), 'Exact real two-rank visibility required')
    current = expected_config(plan, registry_path); out = Path(plan['target']['out'])
    require(read(out / 'run_config.json') == current, 'Actual continuation config differs')
    argv = training_argv(plan, epoch)
    # No patched RNG, model, optimizer, scheduler, loss, batch, LR or main.
    with comparison_driver(plan, current): trainer().main(argv)
    endpoint = out / 'checkpoints' / f'step_{2590 * epoch:08d}'
    validate_endpoint(plan, registry_path, endpoint, epoch)
    identity = load('transport_executor').original.process_identity(os.getpid())
    atomic(out / f'PRODUCTION_RANK{os.environ["RANK"]}_EPOCH{epoch}.json', {
        'status': 'PASS_NATURAL_PRODUCTION_RANK_RETURN', 'at': now(), 'epoch': epoch,
        'rank': int(os.environ['RANK']), 'plan_content_sha256': fingerprint(plan),
        'admission_sha256': sha(admission_path), 'registry_sha256': sha(registry_path),
        'checkpoint_complete_sha256': sha(endpoint / 'COMPLETE'), 'producer_identity': identity})

def validate_endpoint(plan, registry_path, endpoint, epoch):
    gates().validate_registered_diagnostics(plan, registry_path)
    current = expected_config(plan, registry_path); endpoint = Path(endpoint).resolve()
    require(endpoint == Path(plan['target']['out']) / 'checkpoints' / f'step_{2590 * epoch:08d}', 'Wrong actual endpoint path')
    with comparison_driver(plan, current): proof = trainer().validate_checkpoint(endpoint, current, epoch=epoch, require_production=True)
    require(proof['config'] == current and proof['progress']['questions_seen'] == epoch * 124316, 'Incomplete scientific endpoint')
    return proof

def publish_endpoint(plan, registry_path, endpoint, epoch, exit_path, admission_path):
    gates().validate_launch_request(plan, registry_path, admission_path, expected_epoch=epoch)
    proof = validate_endpoint(plan, registry_path, endpoint, epoch)
    transport = load('transport_executor'); natural = transport.original.natural_exit(exit_path)
    require(natural['returncode'] == 0, 'Production must naturally EXIT0')
    admission = read(admission_path); request_path = Path(exit_path).parent / 'REQUEST.json'; request = read(request_path)
    require(natural['request_sha256'] == sha(request_path) and admission['request']['sha256'] == sha(request_path)
        and natural['command_sha256'] == request['command_sha256']
        and natural['stage_identity'] == request['stage_identity'] == admission['stage_identity'], 'Natural producer/request/admission binding differs')
    out = Path(plan['target']['out'])
    for rank in (0, 1):
        record = read(out / f'PRODUCTION_RANK{rank}_EPOCH{epoch}.json')
        require(record['status'] == 'PASS_NATURAL_PRODUCTION_RANK_RETURN' and record['epoch'] == epoch
            and record['plan_content_sha256'] == fingerprint(plan) and record['admission_sha256'] == sha(admission_path)
            and record['checkpoint_complete_sha256'] == sha(Path(endpoint) / 'COMPLETE') and record.get('producer_identity'), 'Missing true production rank return')
    logical = ORIGIN.parent / Path(endpoint).name
    sidecar = ORIGIN.parent.parent / 'transport_endpoint_seals' / (logical.name + '.json')
    lineage = {'schema': SCHEMA, 'status': 'PASS_PRODUCTION_ENDPOINT_LINEAGE', 'epoch': epoch,
        'logical_checkpoint': str(logical), 'actual_checkpoint': str(Path(endpoint).resolve()),
        'checkpoint_complete_sha256': sha(Path(endpoint) / 'COMPLETE'), 'config_sha256': sha(Path(endpoint) / 'run_config.json'),
        'origin_complete_sha256': ORIGIN_SEAL, 'plan_content_sha256': fingerprint(plan),
        'registry_sha256': sha(registry_path), 'natural_exit': {'path': str(exit_path), 'sha256': sha(exit_path)},
        'admission': {'path': str(admission_path), 'sha256': sha(admission_path)}}
    if epoch > 2:
        prior = sidecar.with_name(f'step_{2590 * (epoch - 1):08d}.json'); verify_alias(plan, registry_path, ORIGIN.parent / f'step_{2590 * (epoch - 1):08d}', epoch - 1)
        lineage['previous_lineage_sha256'] = sha(prior)
    immutable(sidecar, lineage)
    if os.path.lexists(logical):
        require(logical.is_symlink() and logical.resolve() == Path(endpoint).resolve(), 'Refuse overwrite of existing logical endpoint')
    else: logical.symlink_to(Path(endpoint).resolve(), target_is_directory=True)
    verify_alias(plan, registry_path, logical, epoch); return logical

def verify_alias(plan, registry_path, logical, epoch):
    logical = Path(logical); require(logical.is_symlink(), 'Continuation endpoint must be a whole-directory alias')
    proof = validate_endpoint(plan, registry_path, logical, epoch)
    sidecar = ORIGIN.parent.parent / 'transport_endpoint_seals' / (logical.name + '.json'); record = read(sidecar)
    require(record['status'] == 'PASS_PRODUCTION_ENDPOINT_LINEAGE' and record['epoch'] == epoch
        and record['logical_checkpoint'] == str(logical) and record['actual_checkpoint'] == str(logical.resolve())
        and record['checkpoint_complete_sha256'] == sha(logical / 'COMPLETE')
        and record['config_sha256'] == sha(logical / 'run_config.json')
        and record['origin_complete_sha256'] == ORIGIN_SEAL
        and record['registry_sha256'] == sha(registry_path) and record['plan_content_sha256'] == fingerprint(plan), 'Alias lineage differs')
    for key in ('natural_exit', 'admission'): require(sha(record[key]['path']) == record[key]['sha256'], 'Producer lineage changed')
    launch = gates().validate_launch_request(plan, registry_path, record['admission']['path'], expected_epoch=epoch)
    natural = load('transport_executor').original.natural_exit(record['natural_exit']['path'])
    require(natural.get('request_sha256') == launch['request_sha256'] and natural.get('command_sha256') == launch['command_sha256']
        and natural.get('stage_identity') == launch['stage_identity'], 'Published endpoint producer/request identity differs')
    if epoch > 2:
        previous = ORIGIN.parent / f'step_{2590 * (epoch - 1):08d}'
        prior = sidecar.with_name(previous.name + '.json')
        require(record.get('previous_lineage_sha256') == sha(prior), 'Previous endpoint lineage changed')
        verify_alias(plan, registry_path, previous, epoch - 1)
    return proof

def bind_locked_controller(plan, registry_path, root_handover_path, directory, lock_fds):
    """Future caller only: bind an already locked foreground controller.

    No locks are acquired here and no task starts. The gate checks the real
    controller's original two FLOCK WRITE descriptors via /proc/fdinfo.
    The caller must keep both FDs open and locked for the entire controller.
    """
    validate_plan(plan); gates().validate_registered_diagnostics(plan, registry_path)
    root_handover_path = Path(root_handover_path).resolve(); handover = read(root_handover_path)
    age = (datetime.now().astimezone() - datetime.fromisoformat(handover['at'])).total_seconds()
    require(handover.get('status') == 'PASS_OWNED_PRODUCTION_HANDOVER' and handover.get('root_approved') is True
        and 0 <= age <= 240, 'Initial real root handover must be fresh')
    directory = Path(directory).resolve(); require(not directory.exists(), 'Never reuse a controller activation directory')
    identity = load('transport_executor').original.process_identity(os.getpid())
    identity.update(hostname=socket.gethostname(), boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    locks = []
    for path, fd in lock_fds.items():
        info = os.fstat(fd); locks.append({'path': str(Path(path).resolve()), 'device': info.st_dev, 'inode': info.st_ino, 'fd': fd})
    common = {'allocation_id': ALLOCATION, 'plan_content_sha256': fingerprint(plan), 'registry_sha256': sha(registry_path),
        'controller_identity': identity, 'shared_locks': locks}
    started = {**common, 'status': 'PASS_OWNED_PRODUCTION_CONTROLLER_BINDING', 'at': now(), 'root_handover_sha256': sha(root_handover_path)}
    atomic(directory / 'STARTED.json', started)
    original_request = RECOVERY / 'auto_handoff_v2/node_claims' / ALLOCATION / 'REQUEST.json'
    require(sha(original_request) == CLAIM_SHA, 'Original owned allocation request changed')
    continuity = {**common, 'schema': SCHEMA, 'rank_to_UUID': copy.deepcopy(BINDINGS), 'locks_held': True,
        'root_handover': {'path': str(root_handover_path), 'sha256': sha(root_handover_path)},
        'origin_allocation_request': {'path': str(original_request), 'sha256': CLAIM_SHA},
        'controller_started': {'path': str(directory / 'STARTED.json'), 'sha256': sha(directory / 'STARTED.json')}}
    atomic(directory / 'CONTINUITY.json', continuity)
    gates().validate_controller_binding(plan, registry_path, directory / 'CONTINUITY.json')
    return directory / 'CONTINUITY.json'

class ProductionContinuation:
    """Opt-in train handler; attaching is reserved for future root-reviewed CLI.

    Caller must hold the original controller/global handover locks and provide
    its newly sealed continuous-controller receipt. This file starts nothing on
    import, prepare, or test. Other arms/evaluations/reports delegate unchanged.
    """
    def __init__(self, controller, plan_path, registry_path, controller_binding_path):
        self.controller = controller; self.plan_path = Path(plan_path).resolve(); self.plan = read(self.plan_path)
        self.registry = Path(registry_path).resolve(); self.binding = Path(controller_binding_path).resolve()
        validate_plan(self.plan); gates().validate_registered_diagnostics(self.plan, self.registry)
        self.original_train, self.original_admit = controller.train, controller.admit
        self.original_verify, self.original_report = controller.verify_arm_adapter, controller.report
        self.active = None

    def admit(self, devices, attempt):
        if self.active is None: return self.original_admit(devices, attempt)
        require(list(devices) == [4, 5], 'Continuation cannot remap allocation')
        epoch, admission_path = self.active; guard = RECOVERY / 'probe_cuda_uuid.py'
        request_path = Path(attempt) / 'REQUEST.json'; request = read(request_path)
        require(request['command'] == rank_command(self.plan_path, self.registry, admission_path, epoch)
            and request['command_sha256'] == fingerprint(request['command'])
            and request['stage_identity'] == {'arm': 'no_rhfc', 'epoch': epoch, 'kind': 'production_training'}
            and request['environment_override'].get('CUDA_VISIBLE_DEVICES') == '4,5', 'Wrong continuation request before GPU admission')
        # The original wrapper has not been launched; declare the exact process
        # environment here, before request hashing/admission and CURRENT publish.
        request['environment_override']['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        atomic(request_path, request)
        # Seal original TRANSPORT_BINDING only after REQUEST has its final bytes.
        self.original_admit(devices, attempt)
        command = [str(PYTHON), '-B', str(guard)]
        for row in BINDINGS: command += ['--gpu', f'{row["index"]}={row["uuid"]}']
        result = subprocess.run(command, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '4,5', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'},
            capture_output=True, text=True, timeout=30, check=False)
        require(result.returncode == 0, 'Fresh real CUDA identity guard failed')
        uuid_path = Path(attempt) / 'PRODUCTION_UUID.json'; uuid_path.write_text(result.stdout)
        require(read(uuid_path)['status'] == 'PASS', 'CUDA mapping did not pass')
        binding = read(self.binding)
        admission = {'schema': 'decider_component_production_dynamic_admission_v1',
            'status': 'PASS_REAL_PRODUCTION_ADMISSION', 'fixture_only': False, 'at': now(), 'epoch': epoch,
            'plan_content_sha256': fingerprint(self.plan), 'registry_sha256': sha(self.registry),
            'allocation_id': ALLOCATION, 'origin_611_claim_sha256': CLAIM_SHA,
            'actual_CVD': '4,5', 'rank_to_UUID': copy.deepcopy(BINDINGS), 'static_identity': self.plan['static_identity'],
            'request': {'path': str(Path(attempt) / 'REQUEST.json'), 'sha256': sha(Path(attempt) / 'REQUEST.json')},
            'plan_file': {'path': str(self.plan_path), 'sha256': sha(self.plan_path)},
            'stage_identity': copy.deepcopy(request['stage_identity']),
            'launch': {'command': copy.deepcopy(request['command']), 'command_sha256': request['command_sha256'],
                'environment_override': copy.deepcopy(request['environment_override'])},
            'transport_binding': {'path': str(Path(attempt) / 'TRANSPORT_BINDING.json'), 'sha256': sha(Path(attempt) / 'TRANSPORT_BINDING.json')},
            'nvml': {'path': str(Path(attempt) / 'GPU_ADMISSION.json'), 'sha256': sha(Path(attempt) / 'GPU_ADMISSION.json')},
            'nvml_raw': {'path': str(Path(attempt) / 'GPU_ADMISSION.raw.xml'), 'sha256': sha(Path(attempt) / 'GPU_ADMISSION.raw.xml')},
            'uuid': {'path': str(uuid_path), 'sha256': sha(uuid_path)},
            'controller_started': binding['controller_started'],
            'origin_allocation_request': binding['origin_allocation_request'],
            'root_handover': binding['root_handover'], 'controller_identity': binding['controller_identity'],
            'shared_locks': binding['shared_locks'], 'locks_held': True}
        immutable(admission_path, admission); gates().validate_dynamic_admission(self.plan, self.registry, admission_path)

    def train(self, arm, epoch):
        if arm != 'no_rhfc' or epoch < 2: return self.original_train(arm, epoch)
        require(epoch in (2, 3, 4), 'Unplanned epoch')
        gates().validate_registered_diagnostics(self.plan, self.registry)
        require((CAMPAIGN / 'results/epoch1/COMPLETE').exists(), 'All four original epoch1 arms must be globally sealed first')
        actual_out = Path(self.plan['target']['out']); current = expected_config(self.plan, self.registry)
        logical = ORIGIN.parent / f'step_{2590 * epoch:08d}'
        identity = {'arm': arm, 'epoch': epoch, 'kind': 'production_training'}; name = arm + f'.epoch{epoch}.train'
        if logical.exists():
            verify_alias(self.plan, self.registry, logical, epoch); self.controller.receipt(name, identity); return logical
        # The parent owns locks; no dynamic GPU query happens until its admit.
        gates().validate_controller_binding(self.plan, self.registry, self.binding)
        if not actual_out.exists(): bootstrap_adopted(self.plan, current)
        require(read(actual_out / 'run_config.json') == current, 'Existing actual segment config changed')
        previous = actual_out / 'checkpoints' / f'step_{2590 * (epoch - 1):08d}'
        if epoch == 2:
            require(load('prototype').tree_manifest(previous) == self.plan['origin']['checkpoint_tree_manifest'], 'Adopted origin bytes changed')
        else: validate_endpoint(self.plan, self.registry, previous, epoch - 1)
        admission = actual_out / 'transport_launch' / f'epoch{epoch}' / 'ADMISSION.json'
        require(not admission.exists(), 'Preserve prior attempt; explicit new root-reviewed retry required')
        command = rank_command(self.plan_path, self.registry, admission, epoch)
        self.active = (epoch, admission)
        try: exit_path = self.controller.command(command, name, identity, (6, 7))
        finally: self.active = None
        actual = actual_out / 'checkpoints' / logical.name
        return publish_endpoint(self.plan, self.registry, actual, epoch, exit_path, admission)

    def verify(self, path, arm, epoch=None, smoke=False):
        proof = self.original_verify(path, arm, epoch=epoch, smoke=smoke)
        if arm == 'no_rhfc' and not smoke and proof['progress']['update'] > 2590:
            verify_alias(self.plan, self.registry, path, proof['progress']['epoch'])
        return proof

    def report(self, arm, epoch):
        if arm == 'no_rhfc' and epoch >= 2: verify_alias(self.plan, self.registry, ORIGIN.parent / f'step_{2590 * epoch:08d}', epoch)
        return self.original_report(arm, epoch)

    def attach(self):
        self.controller.train = self.train; self.controller.admit = self.admit
        self.controller.verify_arm_adapter = self.verify; self.controller.report = self.report
        return self

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    prepare = sub.add_parser('prepare'); prepare.add_argument('--target-out', required=True); prepare.add_argument('--plan', required=True)
    rank = sub.add_parser('rank')
    for field in ('plan', 'registry', 'admission'): rank.add_argument('--' + field, required=True)
    rank.add_argument('--epoch', type=int, choices=(2, 3, 4), required=True)
    args = p.parse_args(argv)
    if args.action == 'prepare':
        require(os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'Preparation must have empty real CVD')
        plan = build_plan(args.target_out); immutable(args.plan, plan)
        print(json.dumps({'status': 'PREPARED_CANDIDATE_NOT_RELEASED', 'plan_sha256': sha(args.plan),
            'training_started': False, 'GPU_queries': 0, 'pending': ['real smoke4-to6', 'real restore2590-only', 'root registry', 'fresh owned-controller handover']}))
    else: rank_main(args.plan, args.registry, args.admission, args.epoch)

if __name__ == '__main__': main()
