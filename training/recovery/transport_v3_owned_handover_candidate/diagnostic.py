#!/usr/bin/env python3
"""Explicit, foreground-only two-rank transport diagnostics; prepare is default.

No production training command exists. GPU execution requires an externally
handed-off current idle claim, then fresh exact NVML and CUDA UUID evidence.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[1]
RECOVERY = HERE.parent
PYTHON = Path('/data2/lyq/laya_usersim/laya_usersim/.venv-decider/bin/python')
SCHEMA = 'decider_two_rank_transport_diagnostic_owned_handover_v1'
CLAIM_SCHEMA = 'decider_exclusive_gpu_diagnostic_claim_v1'
SOURCE_PINS = {
    'prior_idle_candidate': (RECOVERY / 'transport_v3_gpu_candidate/diagnostic.py', 'ec1977f80999d31f892c51fe18a44ab2b9a0e0cebb4c4b463e21a7ce007c71af'),
    'owned_handover': (HERE / 'owned_handover.py', '237d65436b224529a4a4fa8b0afccd0c40cb4b9fc50781dd21e898e67307a752'),
    'cpu_driver': (RECOVERY / 'transport_v3_prepare/transport_resume_driver.py', '97173df4c0545d705e84f740a7af02da5c4e21c3042ede601c703aabbe91f3df'),
    'auto_v2': (RECOVERY / 'auto_handoff_v2.py', '611f0cfb1413eead078db819e042acde7ce04535b33fc01f8397e6308e11d1ec'),
    'transport': (RECOVERY / 'transport_executor.py', 'b031e8cda78c2f2aa9ce63ca6b9fd6b6085fc4ce63809d50298dad5d8a06f9ee'),
    'uuid_guard': (RECOVERY / 'probe_cuda_uuid.py', 'e321080a55820e9ca1b6e3ac7ccd50ab218160d414a3421eb699f7da0f27ce6d'),
    'idle_watcher': (RECOVERY / 'idle_window_watch.py', '1363e6fd5fc50fc8e5eacb8adf19c472fba930a33a559100db3b48c9f0045fa3'),
    'idle_probe': (RECOVERY / 'idle_probe.py', '8c20ac032e88d8fd60e1383872bf001cd008e566092ec93a240d51498d3fd0ff'),
}
MODES = {
    'smoke4-to6': {'origin': CAMPAIGN / 'runs/no_rhfc/smoke/checkpoints/step_00000004',
        'seal': '9df1e7be1280b66bf966fc964cb558e038e3d2de1805e0d7f162b04929fc65b0',
        'config': '422addd648ec5330826fd5e1052f5984c9f33dd4fd11436aabbb149718271ef6', 'update': 4, 'target_update': 6, 'smoke': True},
    'restore2590-only': {'origin': CAMPAIGN / 'runs/no_rhfc/train/checkpoints/step_00002590',
        'seal': '95d45d3b94855d7ce42c17ad44715b62446131bce8ec8e1b42f88326007ebfa8',
        'config': 'ba845b06f1041821b43a5d518cebd8fa32e661c96b00ea1bd7072a22159da616', 'update': 2590, 'target_update': 2590, 'smoke': False},
}
ALLOWED = ('out', 'physical_gpus', 'transport_execution')


def require(value, message):
    if not value: raise ValueError(message)
def now(): return datetime.now().astimezone().isoformat()
def read(path): return json.loads(Path(path).read_text())
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2 ** 20), b''): h.update(block)
    return h.hexdigest()
def fingerprint(value): return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n'); tmp.replace(path)
def load(name):
    path, pin = SOURCE_PINS[name]; require(sha(path) == pin, 'Pinned source differs: ' + name)
    spec = importlib.util.spec_from_file_location('diagnostic_' + name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    return module


def origin_identity(mode):
    require(mode in MODES, 'Only the two declared diagnostic branches exist')
    entry = MODES[mode]; path = entry['origin']; cpu = load('cpu_driver'); trainer = cpu.load_trainer()
    require(sha(path / 'COMPLETE') == entry['seal'] and sha(path / 'run_config.json') == entry['config'], 'Pinned historical origin differs')
    proof = trainer.validate_checkpoint(path, require_production=not entry['smoke'])
    cfg = proof['config']
    require(cfg['smoke'] is entry['smoke'] and cfg['production_result_eligible'] is (not entry['smoke'])
        and cfg['world_size'] == 2 and cfg['global_batch'] == 48 and proof['progress']['update'] == entry['update']
        and 'transport_execution' not in cfg, 'Diagnostic artifacts/other origins cannot initialize this driver')
    return {'mode': mode, 'path': str(path), 'complete_sha256': sha(path / 'COMPLETE'),
        'config_sha256': sha(path / 'run_config.json'), 'state_sha256': sha(path / 'trainer_state.pt'),
        'adapter_sha256': sha(path / 'adapter_model.safetensors'), 'config': cfg, 'progress': proof['progress']}


def training_argv(identity, out, adopted):
    cfg = identity['config']; args = []
    for key in ('model', 'model_lock', 'init_adapter', 'data', 'ablation'):
        args += ['--' + key.replace('_', '-'), str(cfg[key])]
    args += ['--out', str(out), '--resume', str(adopted)]
    for key in ('world_size', 'epochs', 'global_batch', 'micro_max_rows', 'micro_max_tokens', 'max_length',
        'lr', 'warmup', 'seed', 'arm', 'rho', 'reward_scale', 'tiger_temperature', 'extra_kl',
        'natural_sample_weight', 'injected_sample_weight', 'save_every', 'log_every'):
        args += ['--' + key.replace('_', '-'), str(cfg[key])]
    if identity['mode'] == 'smoke4-to6': args += ['--smoke', '--stop-after-updates', '6']
    else: args += ['--stop-after-epoch', '1']
    return args


def prepare_manifest(out):
    """Real Torch/trainer imports and source/origin checks, zero GPU calls."""
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    identities = {mode: origin_identity(mode) for mode in MODES}
    trainer = load('cpu_driver').load_trainer()
    branches = {}
    for mode, identity in identities.items():
        target = Path(out).resolve() / mode
        adopted = target / 'checkpoints' / Path(identity['path']).name
        args = trainer.parse_args(training_argv(identity, target, adopted))
        branches[mode] = {'origin': identity, 'argv': training_argv(identity, target, adopted),
            'runtime_stop_after_updates': args.stop_after_updates, 'runtime_stop_after_epoch': args.stop_after_epoch,
            'target_update': MODES[mode]['target_update']}
    result = {'schema': SCHEMA, 'status': 'PASS_CPU_PREPARE_ONLY', 'at': now(), 'source_sha256': sha(__file__),
        'source_pins': {key: {'path': str(path), 'sha256': pin} for key, (path, pin) in SOURCE_PINS.items()},
        'branches': branches, 'GPU_queries': 0, 'CUDA_initialized': trainer.torch.cuda.is_initialized(),
        'GPU_execution_authorized_by_this_manifest': False, 'production_eligible': False}
    require(not trainer.torch.cuda.is_initialized(), 'CPU preparation initialized CUDA')
    atomic(Path(out) / 'PREPARED.json', result)
    atomic(Path(out) / 'CLAIM_TEMPLATE_NOT_AUTHORIZED.json', {'schema': CLAIM_SCHEMA,
        'purpose': 'two_rank_transport_diagnostic', 'real_idle_claim': False, 'fixture_only': True,
        'candidate_source_sha256': sha(__file__), 'mode': 'FILL_ONE_DECLARED_MODE', 'claim_id': 'FILL_NEW_ID',
        'node': 'FILL_ACTUAL_NODE', 'gpus': [],
        'source_sha256': {key: pin for key, (_, pin) in SOURCE_PINS.items()},
        'watcher_process': {'path': str(RECOVERY / 'idle_watch/PROCESS.json'), 'sha256': 'FILL_VERIFIED_RECEIPT_SHA'},
        'eligibility': {'path': 'FILL_IMMUTABLE_ACTUAL_WATCHER_SNAPSHOT', 'sha256': 'FILL_SHA'},
        'readiness': {'path': str(RECOVERY / 'AUTO_NODE_READINESS_V2.json'), 'sha256': 'FILL_SHA'},
        'exclusive_handoff': {'path': 'FILL_ROOT_CERTIFIED_HANDOFF_RECEIPT', 'sha256': 'FILL_SHA'}})
    return result


def validate_fresh_claim(path, mode, *, metadata_fixture=False):
    claim = read(path); auto = load('auto_v2')
    require(claim.get('schema') == CLAIM_SCHEMA and claim.get('purpose') == 'two_rank_transport_diagnostic'
        and claim.get('real_idle_claim') is (not metadata_fixture) and claim.get('fixture_only') is metadata_fixture,
        'Explicit real diagnostic idle claim required; CPU fixtures cannot execute')
    require(claim.get('candidate_source_sha256') == sha(__file__) and claim.get('mode') == mode, 'Claim source/mode differs')
    require(set(claim['source_sha256']) == set(SOURCE_PINS)
        and all(claim['source_sha256'][key] == pin and sha(path_) == pin for key, (path_, pin) in SOURCE_PINS.items()),
        'Complete source proof pins are required')
    snapshot = Path(claim['eligibility']['path']); require(sha(snapshot) == claim['eligibility']['sha256'], 'Eligibility snapshot differs')
    eligible = read(snapshot); rows = claim['gpus']
    watcher = Path(claim['watcher_process']['path'])
    require(sha(watcher) == claim['watcher_process']['sha256'], 'Registered watcher receipt differs')
    process = read(watcher)
    require(process.get('minimum_sampled_idle_seconds', 0) >= 600 and process.get('minimum_idle_observations', 0) >= 6
        and process.get('interval_seconds', 0) >= 120 and process.get('maximum_sample_gap_seconds') == 240
        and process.get('source_sha256') == {'watcher': SOURCE_PINS['idle_watcher'][1], 'probe': SOURCE_PINS['idle_probe'][1]},
        'Registered watcher does not establish the authorized idle protocol')
    require(len(rows) == 2 and len({row['index'] for row in rows}) == len({row['uuid'] for row in rows}) == 2,
            'Two distinct exact physical GPUs are required')
    require(all(auto.fresh_candidate(row, set()) and row['node'] == claim['node'] and row in eligible['gpus'] for row in rows),
            'Claim is not a current >=600s/six-observation eligible window')
    ready_path = Path(claim['readiness']['path']); require(sha(ready_path) == claim['readiness']['sha256'], 'Node readiness snapshot differs')
    ready = auto.validate_readiness(read(ready_path)); row = ready['nodes'][claim['node']]
    require(row['ready'] is True and all(item['connection'] == row['connection'] for item in rows), 'Node is not accepted')
    request = {'node': claim['node'], 'node_readiness': row}
    context = auto.execution_context(request)
    for proof in row['cpu_proofs']:
        require(sha(proof['path']) == proof['sha256'] and str(read(proof['path']).get('status', '')).startswith('PASS'), 'CPU mirror proof differs')
    handoff = Path(claim['exclusive_handoff']['path']); require(sha(handoff) == claim['exclusive_handoff']['sha256'], 'Exclusive handoff proof differs')
    proof = read(handoff)
    require(proof.get('status') == ('CPU_FIXTURE_HANDOFF_NOT_EXECUTABLE' if metadata_fixture else 'PASS_DIAGNOSTIC_EXCLUSIVE_HANDOFF')
        and proof.get('V2_consumer_suspended') is True
        and proof.get('owned_GPU_job_active') is False and proof.get('claim_id') == claim['claim_id'], 'V2 must explicitly hand this idle window to diagnostics')
    require(proof.get('registered_watcher_sha256') == claim['watcher_process']['sha256']
        and proof.get('certified_eligibility_sha256') == claim['eligibility']['sha256']
        and proof.get('certified_window_ids') == [row['window_id'] for row in rows]
        and proof.get('actual_watcher_snapshot_certified') is (not metadata_fixture),
        'Root handoff must explicitly certify this registered watcher snapshot and its windows')
    age = (datetime.now().astimezone() - datetime.fromisoformat(proof['at'])).total_seconds()
    require(0 <= age <= 240, 'Exclusive handoff proof expired')
    if proof.get('consumer_hostname') == context['hostname']:
        require(auto.process_state(proof['consumer_identity']) in ('EXITED', 'EXITED_IDENTITY_CHANGED'), 'V2 consumer is active or unreadable')
    return claim, row, context


def validate_claim(path, mode, *, metadata_fixture=False):
    if read(path).get('acquisition_kind') == 'continuous_owned_allocation':
        require(not metadata_fixture, 'Owned allocation branch is never a CPU execution fixture')
        return load('owned_handover').validate(path, mode, load('auto_v2'), load('transport'), sha(__file__), SOURCE_PINS)
    require(metadata_fixture, 'This execution candidate is restricted to the fixed local owned allocation; original ec197 retains fresh-idle execution')
    return validate_fresh_claim(path, mode, metadata_fixture=metadata_fixture)


def allocation_still_valid(claim):
    if claim.get('acquisition_kind') == 'continuous_owned_allocation':
        load('owned_handover').fresh(read(claim['exclusive_handoff']['path'])['at'])
        return True
    return all(load('auto_v2').fresh_candidate(row, set()) for row in claim['gpus'])


@contextmanager
def exclusive_locks():
    # The original controller and V2 node-launcher take these same locks.
    # Root must also suspend its master consumer as declared by the handoff.
    with ExitStack() as stack:
        descriptors = []
        for path in (RECOVERY / 'auto_handoff/claim.lock', CAMPAIGN / 'controller.lock', RECOVERY / 'auto_handoff_v2/node_claim.lock'):
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context(path.open('a'))
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            descriptors.append(handle.fileno())
        controller = CAMPAIGN / 'CONTROLLER_STARTED.json'
        auto = load('auto_v2')
        if controller.exists(): require(auto.process_state(read(controller)) in ('EXITED', 'EXITED_IDENTITY_CHANGED'), 'Existing GPU controller is active or unknown')
        for name in ('auto_handoff', 'auto_handoff_v2'):
            owner = RECOVERY / name / 'OWNED_JOB.json'
            if owner.exists():
                value = read(owner); folder = RECOVERY / name / 'node_claims' / value['request']['claim_id']
                require((folder / 'EXIT.json').exists() and read(folder / 'EXIT.json').get('natural_exit') is True,
                        'An existing node-owned GPU job has no proven natural exit')
        active = HERE / 'ACTIVE_JOB.json'
        if active.exists():
            owned = read(active)
            require(owned.get('state') == 'COMPLETE' and Path(owned['complete']).exists()
                and sha(owned['complete']) == owned.get('complete_sha256'),
                'Prior diagnostic has no proven complete terminal state; manual identity review required')
        yield tuple(descriptors)


def stop_owned_group(child, identity):
    """Terminate only a verified new-session owned group; uncertainty stays open."""
    auto = load('auto_v2')
    try:
        require(identity['uid'] == os.getuid() and auto.process_state(identity) == 'ACTIVE'
            and os.getpgid(child.pid) == child.pid and os.getsid(child.pid) == child.pid,
            'Owned supervisor/group identity cannot be proven')
        os.killpg(child.pid, signal.SIGTERM)
        try:
            code = child.wait(timeout=30)
            return {'status': 'OWNED_SUPERVISOR_EXITED_AFTER_SIGTERM', 'returncode': code,
                    'rank_termination_independently_proven': False, 'new_execution_permitted': False}
        except subprocess.TimeoutExpired:
            return {'status': 'UNKNOWN_STILL_WAITING_FOR_OWNED_EXIT', 'new_execution_permitted': False}
    except (OSError, ValueError) as error:
        return {'status': 'UNKNOWN_NO_SIGNAL_WITHOUT_OWN_IDENTITY', 'error': repr(error), 'new_execution_permitted': False}


def adopt_input(identity, out):
    out = Path(out).resolve(); old = Path(identity['config']['out'])
    require(not out.exists() and old not in out.parents and out not in old.parents and out != old
        and CAMPAIGN in out.parents and not (CAMPAIGN / 'project') in out.parents, 'New independent diagnostic root required')
    out.mkdir(parents=True); adopted = out / 'checkpoints' / Path(identity['path']).name; adopted.parent.mkdir()
    cpu = load('cpu_driver'); shutil.copytree(identity['path'], adopted, symlinks=True)
    require(cpu.tree_manifest(adopted) == cpu.tree_manifest(identity['path']), 'Adopted historical input differs')
    for name, pin in identity['config']['source_sha256'].items():
        src = CAMPAIGN / 'project' / name; require(sha(src) == pin, 'Original source differs')
        dest = out / 'provenance' / name; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, dest)
    (out / 'latest_checkpoint.txt').write_text(str(adopted) + '\n')
    return adopted


def binding_gate(claim, readiness, context, out):
    """Called only by explicit run-diagnostic, never by prepare or imports."""
    auto = load('auto_v2'); bridge = load('transport'); indices = [r['index'] for r in claim['gpus']]
    bindings = [{'index': r['index'], 'uuid': r['uuid']} for r in claim['gpus']]
    rules = auto.graphics_rules(claim['gpus'], readiness)
    # The exact current disk budget is checked before any driver/GPU operation.
    budget_request = {'node_readiness': readiness}; atomic(out / 'REQUEST.json', claim)
    auto.disk_admission(budget_request, out)
    try:
        xml = subprocess.run(['nvidia-smi', '-q', '-x', '-i', ','.join(map(str, indices))], text=True, capture_output=True, timeout=30)
    except subprocess.TimeoutExpired as error:
        for name, value in [('NVML.raw.xml', error.stdout), ('NVML.stderr.txt', error.stderr)]:
            value = value or ''; (out / name).write_text(value.decode(errors='replace') if isinstance(value, bytes) else value)
        raise
    (out / 'NVML.raw.xml').write_text(xml.stdout or ''); (out / 'NVML.stderr.txt').write_text(xml.stderr or '')
    require(xml.returncode == 0, 'Exact-device NVML admission failed')
    require(all(gpu.find('processes') is not None for gpu in ET.fromstring(xml.stdout).findall('gpu')),
            'NVML process visibility is unknown')
    found = bridge.admission_xml(xml.stdout, indices, bindings, rules)
    atomic(out / 'NVML.json', {'status': 'PASS', 'at': now(), 'devices': found, 'raw_sha256': sha(out / 'NVML.raw.xml')})
    argv = [str(PYTHON), '-B', str(SOURCE_PINS['uuid_guard'][0])]
    for row in bindings: argv += ['--gpu', str(row['index']) + '=' + row['uuid']]
    env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES=','.join(map(str, indices)), CUDA_DEVICE_ORDER='PCI_BUS_ID')
    result = subprocess.run(argv, text=True, capture_output=True, timeout=60, env=env)
    (out / 'UUID.stdout.json').write_text(result.stdout or ''); (out / 'UUID.stderr.txt').write_text(result.stderr or '')
    require(result.returncode == 0, 'Context-free CUDA UUID guard failed')
    mapping = json.loads(result.stdout); auto.validate_mapping_proof(mapping, bindings)
    proof = {'status': 'PASS_REAL_BINDING_ONLY', 'at': now(), 'bindings': bindings,
        'namespace_context': context, 'nvml_sha256': sha(out / 'NVML.json'),
        'uuid_stdout_sha256': sha(out / 'UUID.stdout.json'), 'guard_source_sha256': SOURCE_PINS['uuid_guard'][1]}
    atomic(out / 'BINDING.json', proof); return proof


def metadata(spec):
    return {'schema': SCHEMA, 'mode': spec['mode'], 'nonpaper': True, 'production_eligible': False,
        'production_continuation_forbidden': True, 'candidate_source_sha256': sha(__file__),
        'origin': spec['origin'], 'target': {'out': spec['out'], 'physical_gpus': spec['physical_gpus'],
            'rank_to_UUID': spec['binding']['bindings'], 'context': spec['binding']['namespace_context']},
        'binding_sha256': spec['binding_sha256'], 'claim_sha256': spec['claim_sha256'],
        'comparison_allowlist': list(ALLOWED), 'diagnostic_only': True}


def prepared_config(spec, args):
    trainer = load('cpu_driver').load_trainer(); cfg = trainer.prepare(args)
    origin = spec['origin']['config']
    require({k: v for k, v in cfg.items() if k not in ALLOWED} == {k: v for k, v in origin.items() if k not in ALLOWED},
            'Any non-operational config difference is forbidden')
    require(cfg['out'] == spec['out'] and cfg['physical_gpus'] == spec['physical_gpus']
        and len(cfg['physical_gpus']) == 2, 'Actual CVD/out differ from the real admitted target')
    cfg['transport_execution'] = metadata(spec)
    return cfg


def compare(saved, current, origin, target):
    require(current == target and (saved == current or saved == origin), 'Exact origin/current identities are required')
    require({k: v for k, v in saved.items() if k not in ALLOWED} == {k: v for k, v in current.items() if k not in ALLOWED},
            'Unlisted config difference')


@contextmanager
def trainer_driver(spec, current):
    trainer = load('cpu_driver').load_trainer(); parent, prepare = trainer.parent, trainer.prepare
    expected = {**spec['origin']['config'], 'out': spec['out'], 'physical_gpus': spec['physical_gpus'],
                'transport_execution': metadata(spec)}
    require(current == expected, 'The driver target is not the exact spec-bound operational config')
    class Proxy:
        def __getattr__(self, key):
            if key == 'frozen_config': return lambda saved, cfg: compare(saved, cfg, spec['origin']['config'], current)
            return getattr(parent, key)
    def current_prepare(args):
        base = prepare(args)
        expected = {key: value for key, value in current.items() if key != 'transport_execution'}
        require(base == expected, 'Actual original prepare no longer matches this exact diagnostic target')
        return {**base, 'transport_execution': metadata(spec)}
    trainer.parent = Proxy(); trainer.prepare = current_prepare
    try: yield trainer
    finally: trainer.parent = parent; trainer.prepare = prepare


def record_return_state(spec, frame):
    """Read-only observer of original main's return frame; no numerical override."""
    trainer = load('cpu_driver').load_trainer(); values = frame.f_locals; rank = int(os.environ['RANK'])
    saved = trainer.torch.load(Path(spec['adopted']) / 'trainer_state.pt', map_location='cpu', weights_only=False)
    require(all(key in values for key in ('optimizer', 'scheduler', 'progress', 'rank_rng')), 'Original main returned before full state restoration')
    progress = dict(values['progress']); optimizer = trainer.state_digest(values['optimizer'].state_dict())
    scheduler = trainer.state_digest(values['scheduler'].state_dict()); rng = trainer.capture_rng()
    require(progress['update'] == MODES[spec['mode']]['target_update'], 'Unexpected diagnostic update boundary')
    if spec['mode'] == 'restore2590-only':
        require(progress == saved['progress'] and optimizer == trainer.state_digest(saved['optimizer'])
            and scheduler == trainer.state_digest(saved['scheduler'])
            and trainer.state_digest(rng) == trainer.state_digest(saved['rng_by_rank'][rank]),
            'Production restore-only changed optimizer, scheduler, cursor or logical-rank RNG')
    else:
        require(progress['questions_seen'] == 288 and progress['next_batch'] == 6 and progress['epoch'] == 0, 'Smoke must commit exactly two further global updates')
    result = {'status': 'PASS_REAL_GPU_DIAGNOSTIC_RETURN', 'mode': spec['mode'], 'rank': rank,
        'progress': progress, 'optimizer_sha256': optimizer, 'scheduler_sha256': scheduler,
        'actual_rank_rng_sha256': trainer.state_digest(rng),
        'restored_input_rank_rng_sha256': trainer.state_digest(values['rank_rng']),
        'expected_input_rank_rng_sha256': trainer.state_digest(saved['rng_by_rank'][rank]),
        'actual_CVD': os.environ['CUDA_VISIBLE_DEVICES'], 'candidate_source_sha256': sha(__file__),
        'nonpaper': True, 'production_continuation_forbidden': True,
        'producer_identity': load('auto_v2').process_identity(os.getpid())}
    require(result['restored_input_rank_rng_sha256'] == result['expected_input_rank_rng_sha256'], 'Logical-rank RNG input changed')
    atomic(Path(spec['out']) / f'DIAGNOSTIC_RANK{rank}.json', result)


def rank_main(spec_path):
    spec = read(spec_path); auto = load('auto_v2')
    require(spec['schema'] == SCHEMA and spec['candidate_source_sha256'] == sha(__file__)
        and spec.get('fixture_only') is False, 'A real immutable diagnostic launch specification is required')
    require(auto.process_state(spec['launch_parent']) == 'ACTIVE', 'Diagnostic launch parent is no longer active')
    binding_path = Path(spec['out']) / 'BINDING.json'
    require(sha(binding_path) == spec['binding_sha256'] and read(binding_path) == spec['binding'], 'Real binding receipt differs')
    require(spec['binding']['status'] == 'PASS_REAL_BINDING_ONLY' and sha(spec['claim_path']) == spec['claim_sha256'], 'Claim/binding identity differs')
    claim, readiness, context = validate_claim(spec['claim_path'], spec['mode'])
    expected_bindings = [{'index': row['index'], 'uuid': row['uuid']} for row in claim['gpus']]
    require(spec['binding']['bindings'] == expected_bindings
        and spec['physical_gpus'] == [row['index'] for row in claim['gpus']]
        and spec['binding']['namespace_context'] == context, 'Spec/binding/claim physical or namespace identities differ')
    out = Path(spec['out']); nvml = read(out / 'NVML.json')
    require(sha(out / 'NVML.json') == spec['binding']['nvml_sha256']
        and sha(out / 'NVML.raw.xml') == nvml['raw_sha256']
        and nvml['status'] == 'PASS', 'Bound fresh NVML evidence differs')
    require(sha(out / 'UUID.stdout.json') == spec['binding']['uuid_stdout_sha256'], 'CUDA UUID evidence differs')
    auto.validate_mapping_proof(read(out / 'UUID.stdout.json'), expected_bindings)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == ','.join(map(str, spec['physical_gpus']))
        and int(os.environ.get('WORLD_SIZE', 0)) == 2, 'Exact two-rank actual GPU visibility required')
    age = (datetime.now().astimezone() - datetime.fromisoformat(spec['binding']['at'])).total_seconds()
    require(0 <= age <= 120, 'GPU binding evidence expired before diagnostic startup')
    identity = origin_identity(spec['mode']); require(identity == spec['origin'], 'Pinned origin identity changed')
    trainer = load('cpu_driver').load_trainer(); args = trainer.parse_args(training_argv(identity, spec['out'], spec['adopted']))
    current = prepared_config(spec, args)
    with trainer_driver(spec, current):
        require(sys.getprofile() is None, 'Unexpected existing profiler')
        def observe(frame, event, arg):
            if event == 'return' and frame.f_code is trainer.main.__code__: record_return_state(spec, frame)
        sys.setprofile(observe)
        try: trainer.main(training_argv(identity, spec['out'], spec['adopted']))
        finally: sys.setprofile(None)
    atomic(Path(spec['out']) / f'RANK_EXIT{os.environ["RANK"]}.json', {'status': 'PASS_NATURAL_RETURN', 'nonpaper': True, 'at': now(),
        'producer_identity': load('auto_v2').process_identity(os.getpid())})


def verify_result(spec):
    trainer = load('cpu_driver').load_trainer(); out = Path(spec['out']); reports = []
    for rank in range(2):
        require(read(out / f'RANK_EXIT{rank}.json')['status'] == 'PASS_NATURAL_RETURN', 'Missing natural rank return')
        report = read(out / f'DIAGNOSTIC_RANK{rank}.json'); require(report['status'] == 'PASS_REAL_GPU_DIAGNOSTIC_RETURN', 'Missing real return-state audit'); reports.append(report)
        require(read(out / f'resume_rank{rank}_step{MODES[spec["mode"]]["update"]:08d}.json')['fresh_optimizer'] is False,
                'Diagnostic must restore the historical optimizer')
    if spec['mode'] == 'smoke4-to6':
        checkpoint = out / 'checkpoints/step_00000006'; proof = trainer.validate_checkpoint(checkpoint, require_production=False)
        require(proof['config']['transport_execution'] == metadata(spec) and proof['progress']['update'] == 6
            and proof['adapter_sha256'] != spec['origin']['adapter_sha256'], 'Smoke did not produce the exact two-update diagnostic endpoint')
        for rank in range(2): require((out / f'first_backward_rank{rank}.json').exists(), 'Smoke lacks actual backward evidence')
    else:
        cpu = load('cpu_driver'); require(cpu.tree_manifest(spec['adopted']) == cpu.tree_manifest(spec['origin']['path']), 'Restore-only mutated adopted historical bytes')
        require([path.name for path in (out / 'checkpoints').iterdir()] == [Path(spec['adopted']).name], 'Restore-only created a new update checkpoint')
        require(all(not (out / f'first_backward_rank{rank}.json').exists() for rank in range(2)), 'Restore-only unexpectedly trained')
    result = {'schema': SCHEMA, 'status': 'PASS_NONPAPER_DIAGNOSTIC_ONLY', 'mode': spec['mode'], 'rank_reports': reports,
        'nonpaper': True, 'production_continuation_forbidden': True, 'source_sha256': sha(__file__), 'claim_sha256': spec['claim_sha256'],
        'requires_root_tree_terminal': True, 'owned_tree_terminal_proven': False}
    claim = read(spec['claim_path']); context = spec['binding']['namespace_context']
    if claim.get('acquisition_kind') == 'continuous_owned_allocation':
        result.update(allocation_id=claim['allocation_id'], origin_611_claim_sha256=claim['origin_611_claim_sha256'],
            owned_handover_sha256=claim['exclusive_handoff']['sha256'], actual_CVD=','.join(map(str,spec['physical_gpus'])),
            rank_to_UUID=spec['binding']['bindings'], origin={key: spec['origin'][key] for key in ('path','complete_sha256','config_sha256','state_sha256','adapter_sha256')},
            global_epoch1_seal_sha256=claim['global_epoch1_seal_sha256'],
            natural_torchrun_EXIT_sha256=sha(out/'EXIT.json'),
            rank_returns_sha256={name:sha(out/name) for name in ('RANK_EXIT0.json','RANK_EXIT1.json','DIAGNOSTIC_RANK0.json','DIAGNOSTIC_RANK1.json')},
            static_identity={'node':'local','hostname':context['hostname'],'boot_id':context['boot_id'],'world_size':2,'global_batch':48,
                'packages':spec['origin']['config']['packages'],'original_source_sha256':spec['origin']['config']['source_sha256'],
                'driver_source_pins':{**{key:{'path':str(path),'sha256':pin} for key,(path,pin) in SOURCE_PINS.items()},
                    'candidate':{'path':str(Path(__file__).resolve()),'sha256':sha(__file__)}}})
    result['files_sha256']={name:sha(out/name) for name in ('LAUNCH_SPEC.json','run_config.json','REQUEST.json','BINDING.json','NVML.json','NVML.raw.xml','UUID.stdout.json','EXIT.json','RANK_EXIT0.json','RANK_EXIT1.json','DIAGNOSTIC_RANK0.json','DIAGNOSTIC_RANK1.json','DIAGNOSTIC_SOURCE.py')}
    return result


def run_diagnostic(mode, claim_path, out):
    require(sys.executable == str(PYTHON), 'Use the canonical scientific venv for diagnostics')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    identity = origin_identity(mode); claim, readiness, context = validate_claim(claim_path, mode)
    with exclusive_locks() as lock_descriptors:
        out = Path(out).resolve(); adopted = adopt_input(identity, out)
        child = None; child_identity = None; natural_exit = False
        try:
            binding = binding_gate(claim, readiness, context, out)
            require(allocation_still_valid(claim), 'Allocation evidence expired during preparation')
            spec = {'schema': SCHEMA, 'mode': mode, 'fixture_only': False, 'candidate_source_sha256': sha(__file__),
                'origin': identity, 'out': str(out), 'adopted': str(adopted),
                'physical_gpus': [row['index'] for row in claim['gpus']], 'binding': binding,
                'binding_sha256': sha(out / 'BINDING.json'), 'claim_path': str(Path(claim_path).resolve()),
                'claim_sha256': sha(claim_path), 'launch_parent': load('auto_v2').process_identity(os.getpid())}
            atomic(out / 'LAUNCH_SPEC.json', spec)
            shutil.copyfile(__file__, out / 'DIAGNOSTIC_SOURCE.py')
            # Seed the new root honestly so original main can resume without
            # changing its existing-run/adopted-checkpoint rules.
            previous = os.environ.get('CUDA_VISIBLE_DEVICES', '')
            os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, spec['physical_gpus']))
            try:
                trainer = load('cpu_driver').load_trainer()
                args = trainer.parse_args(training_argv(identity, out, adopted))
                current = prepared_config(spec, args)
                require(not trainer.torch.cuda.is_initialized(), 'Parent CPU config preparation initialized CUDA')
                atomic(out / 'run_config.json', current)
            finally: os.environ['CUDA_VISIBLE_DEVICES'] = previous
            command = [str(PYTHON), '-B', '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc-per-node=2',
                str(Path(__file__).resolve()), '_rank', '--spec', str(out / 'LAUNCH_SPEC.json')]
            environment = os.environ.copy(); environment.update(CUDA_VISIBLE_DEVICES=','.join(map(str, spec['physical_gpus'])),
                CUDA_DEVICE_ORDER='PCI_BUS_ID', PYTHONNOUSERSITE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', NCCL_IB_DISABLE='1', NCCL_P2P_DISABLE='1',
                TRITON_CACHE_DIR=str(CAMPAIGN / 'cache/triton'), TORCHINDUCTOR_CACHE_DIR=str(CAMPAIGN / 'cache/inductor'))
            with (out / 'torchrun.log').open('w') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=environment,
                    start_new_session=True, pass_fds=lock_descriptors)
                child_identity = load('auto_v2').process_identity(child.pid)
                atomic(out / 'TARGET_STARTED.json', {'at': now(), **child_identity,
                    'command': command, 'actual_CVD': environment['CUDA_VISIBLE_DEVICES'], 'nonpaper': True})
                atomic(HERE / 'ACTIVE_JOB.json', {'state': 'ACTIVE', 'out': str(out), 'supervisor': child_identity,
                    'source_sha256': sha(__file__), 'locks_inherited_by_supervisor': True})
                code = child.wait()
                natural_exit = True
            atomic(out / 'EXIT.json', {'at': now(), 'natural_exit': True, 'returncode': code, 'nonpaper': True})
            require(code == 0, 'Owned two-rank diagnostic did not exit naturally with0')
            result = verify_result(spec); atomic(out / 'DIAGNOSTIC_COMPLETE.json', result)
            atomic(HERE / 'ACTIVE_JOB.json', {'state': 'COMPLETE', 'out': str(out), 'supervisor': child_identity,
                'complete': str(out / 'DIAGNOSTIC_COMPLETE.json'), 'complete_sha256': sha(out / 'DIAGNOSTIC_COMPLETE.json')})
            return result
        except BaseException as error:
            if child is not None:
                cleanup = stop_owned_group(child, child_identity) if not natural_exit and child_identity else {
                    'status': 'SUPERVISOR_EXIT_OR_IDENTITY_UNPROVEN', 'rank_termination_independently_proven': False}
                failure = {'at': now(), 'error': repr(error), 'nonpaper': True, 'supervisor': child_identity,
                    'cleanup': cleanup, 'no_automatic_retry': True, 'owned_job_exit_must_not_be_inferred': True}
                atomic(out / 'DIAGNOSTIC_UNCERTAIN.json', failure)
                atomic(HERE / 'ACTIVE_JOB.json', {'state': 'UNCERTAIN_MANUAL_REVIEW_REQUIRED', 'out': str(out),
                    'supervisor': child_identity, 'source_sha256': sha(__file__)})
            else:
                atomic(out / 'DIAGNOSTIC_FAILED.json', {'at': now(), 'error': repr(error), 'nonpaper': True,
                    'no_GPU_child_started': True, 'no_production_use_permitted': True, 'no_automatic_retry': True})
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', choices=('prepare', 'run-diagnostic', '_rank'), default='prepare')
    parser.add_argument('--out', default=str(HERE / 'cpu_prepare'))
    parser.add_argument('--mode', choices=tuple(MODES)); parser.add_argument('--claim'); parser.add_argument('--spec')
    args = parser.parse_args(argv)
    if args.action == '_rank': require(args.spec, 'Internal rank needs launch spec'); rank_main(args.spec); return
    if args.action == 'prepare': result = prepare_manifest(args.out)
    else:
        require(args.mode and args.claim, 'run-diagnostic requires explicit mode and current exclusive real claim')
        result = run_diagnostic(args.mode, args.claim, args.out)
    if args.action == 'prepare':
        print(json.dumps({'status': result['status'], 'source_sha256': result['source_sha256'],
            'manifest': str(Path(args.out) / 'PREPARED.json'), 'GPU_queries': 0}))
    else: print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__': main()
