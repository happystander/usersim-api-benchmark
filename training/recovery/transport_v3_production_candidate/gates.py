"""CPU-only admission checks for one explicitly registered continuation.

These checks do not manufacture GPU or root-approval evidence.  The registry is
an operator-controlled trust anchor which the production config must pin by
byte SHA256.  No CUDA, NVML, SSH, signal, lock acquisition or training occurs.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path

ORIGINAL_WRAPPER_PINS = {
    'prototype': '97173df4c0545d705e84f740a7af02da5c4e21c3042ede601c703aabbe91f3df',
    'trainer': '43e2d40b910ac763c7d0032b9c6a4b4102274318b684885c45a77a4803575cf3',
    'transport_executor': 'b031e8cda78c2f2aa9ce63ca6b9fd6b6085fc4ce63809d50298dad5d8a06f9ee',
    'uuid_guard': 'e321080a55820e9ca1b6e3ac7ccd50ab218160d414a3421eb699f7da0f27ce6d',
}

PLAN_SCHEMA = 'decider_component_production_continuation_candidate_v1'
REGISTRY_SCHEMA = 'decider_component_production_diagnostic_registry_v1'
DYNAMIC_SCHEMA = 'decider_component_production_dynamic_admission_v1'
DIAGNOSTIC_SCHEMA = 'decider_two_rank_transport_diagnostic_owned_handover_v1'
CAMPAIGN = Path('/data3/lyq/decider_component_ablations_20261201')
ORIGINS = {
    'smoke4-to6': {
        'path': str(CAMPAIGN / 'runs/no_rhfc/smoke/checkpoints/step_00000004'),
        'complete_sha256': '9df1e7be1280b66bf966fc964cb558e038e3d2de1805e0d7f162b04929fc65b0',
        'config_sha256': '422addd648ec5330826fd5e1052f5984c9f33dd4fd11436aabbb149718271ef6'},
    'restore2590-only': {
        'path': str(CAMPAIGN / 'runs/no_rhfc/train/checkpoints/step_00002590'),
        'complete_sha256': '95d45d3b94855d7ce42c17ad44715b62446131bce8ec8e1b42f88326007ebfa8',
        'config_sha256': 'ba845b06f1041821b43a5d518cebd8fa32e661c96b00ea1bd7072a22159da616'},
}


class GateFailure(ValueError):
    """A missing, inconsistent or unapproved item never grants admission."""


def require(condition, message):
    if not condition:
        raise GateFailure(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def content_sha256(value):
    # Match the original controller/prototype fingerprint byte convention.
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _read(path):
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise GateFailure('Missing/invalid JSON: ' + str(path)) from error
    require(isinstance(value, dict), 'Object JSON required: ' + str(path))
    require(value.get('fixture_only') is not True and value.get('CPU_only') is not True
            and value.get('cpu_only') is not True, 'CPU/fixture evidence is forbidden')
    return value


def _ref(reference, label):
    require(isinstance(reference, dict) and set(reference) >= {'path', 'sha256'},
            label + ': a path and byte SHA256 are required')
    path = Path(reference['path'])
    require(path.is_absolute() and path.is_file(), label + ': file unavailable')
    require(sha256(path) == reference['sha256'], label + ': byte SHA256 differs')
    return path, _read(path)


def _source_pins(plan):
    pins = plan.get('source_pins')
    require(isinstance(pins, dict) and set(pins) >=
            {'driver', 'gates', 'prototype', 'trainer', 'transport_executor', 'owned_diagnostic', 'uuid_guard'},
            'Complete production and diagnostic source pins required')
    for name, reference in pins.items():
        require(isinstance(reference, dict) and set(reference) == {'path', 'sha256'}, 'Malformed source pin: ' + name)
        require(Path(reference['path']).is_absolute() and Path(reference['path']).is_file()
                and sha256(reference['path']) == reference['sha256'],
                'Source changed: ' + name)
    require(Path(pins['gates']['path']).resolve() == Path(__file__).resolve()
            and pins['gates']['sha256'] == sha256(__file__), 'This gate is not the approved source')
    require(all(pins[key]['sha256'] == pin for key, pin in ORIGINAL_WRAPPER_PINS.items()),
            'A frozen original numerical/transport source was replaced')
    return pins


def _bindings(plan):
    rows = plan['target']['rank_to_UUID']
    require(isinstance(rows, list) and len(rows) == 2
            and all(set(row) == {'index', 'uuid'} and isinstance(row['index'], int)
                    and isinstance(row['uuid'], str) and row['uuid'].startswith('GPU-') for row in rows),
            'Two ordered index/UUID bindings required')
    require(len({row['index'] for row in rows}) == 2 and len({row['uuid'] for row in rows}) == 2,
            'Duplicate device binding')
    require(plan['target']['physical_gpus'] == [row['index'] for row in rows], 'Physical GPU order differs')
    return rows


def _indexed(complete_path, complete):
    index = complete.get('files_sha256')
    required = {'LAUNCH_SPEC.json', 'run_config.json', 'REQUEST.json', 'BINDING.json',
                'NVML.json', 'NVML.raw.xml', 'UUID.stdout.json', 'EXIT.json',
                'RANK_EXIT0.json', 'RANK_EXIT1.json', 'DIAGNOSTIC_RANK0.json', 'DIAGNOSTIC_RANK1.json'}
    require(isinstance(index, dict) and required <= set(index), 'Incomplete diagnostic file index')
    parent = complete_path.parent.resolve()
    for name, pin in index.items():
        path = Path(name)
        require(not path.is_absolute() and '..' not in path.parts, 'Diagnostic index must use contained relative paths')
        resolved = (parent / path).resolve()
        require(resolved.is_relative_to(parent) and resolved.is_file() and sha256(resolved) == pin,
                'Diagnostic indexed artifact changed: ' + name)
    return index


def _identity(identity, expected):
    require(identity == expected and identity.get('world_size') == 2
            and identity.get('global_batch') == 48, 'Static source/environment/host/boot identity differs')
    require(all(identity.get(key) for key in ('hostname', 'boot_id', 'packages', 'original_source_sha256')),
            'Incomplete static identity')


def validate_registered_diagnostics(plan, registry_path):
    """Validate root-registered *static* real-GPU evidence, with no age TTL.

    The caller must seal the returned registry SHA into its immutable config.
    Only the historical production step2590 is a permitted initializer.
    """
    require(plan.get('schema') == PLAN_SCHEMA and plan.get('production_origin_only') is True,
            'Unrecognized production-only plan')
    pins = _source_pins(plan)
    rows = _bindings(plan)
    _identity(plan['static_identity'], plan['static_identity'])
    origin = plan['origin']
    pinned = ORIGINS['restore2590-only']
    require(origin.get('checkpoint') == pinned['path']
            and origin.get('checkpoint_complete_sha256') == pinned['complete_sha256']
            and origin.get('config_sha256') == pinned['config_sha256'], 'Only original production step2590 may initialize')
    registry = _read(registry_path)
    require(registry.get('schema') == REGISTRY_SCHEMA
            and registry.get('status') == 'PASS_ROOT_REGISTERED_REAL_GPU_DIAGNOSTICS'
            and registry.get('root_approved') is True and registry.get('fixture_only') is False,
            'A root-approved real-GPU diagnostic registry is required')
    fingerprint = content_sha256(plan)
    require(registry.get('plan_content_sha256') == fingerprint
            and registry.get('approved_source_pins') == pins, 'Registry does not approve this exact plan/source')
    require(registry.get('target') == plan['target'] and registry.get('production_origin') == origin,
            'Registry allocation or production origin differs')
    _identity(registry.get('static_identity'), plan['static_identity'])
    global_path, global_seal = _ref(registry.get('global_epoch1_seal'), 'Global epoch1 seal')
    require(global_seal.get('status') == 'PASS' and global_seal.get('epoch') == 1,
            'All-arm global epoch1 PASS seal required')
    require(set(global_seal.get('arm_report_seals', {})) == {'no_rhfc', 'no_tiger_soft_prior', 'no_extra_kl', 'injected_weight_1'},
            'Global epoch1 must seal all four arms')
    require(set(registry.get('diagnostics', {})) == set(ORIGINS), 'Both real diagnostic modes required')
    evidence = {}
    for mode in ORIGINS:
        entry = registry['diagnostics'][mode]
        complete_path, complete = _ref(entry.get('complete'), mode + ' completion')
        terminal_path, terminal = _ref(entry.get('owned_tree_terminal'), mode + ' tree terminal')
        require(complete.get('schema') == DIAGNOSTIC_SCHEMA
                and complete.get('status') == 'PASS_NONPAPER_DIAGNOSTIC_ONLY'
                and complete.get('mode') == mode and complete.get('production_continuation_forbidden') is True,
                mode + ': genuine diagnostic completion required')
        require(complete.get('source_sha256') == pins['owned_diagnostic']['sha256'], 'Diagnostic source not approved')
        require(complete.get('allocation_id') == plan['target']['allocation_id']
                and complete.get('origin_611_claim_sha256') == plan['target']['origin_611_claim_sha256']
                and complete.get('actual_CVD') == ','.join(str(row['index']) for row in rows)
                and complete.get('rank_to_UUID') == rows, 'Diagnostic allocation binding differs')
        diagnostic_identity = complete.get('static_identity', {})
        _identity({key: diagnostic_identity.get(key) for key in plan['static_identity']}, plan['static_identity'])
        expected_origin = ORIGINS[mode]
        require(all(complete.get('origin', {}).get(key) == value for key, value in expected_origin.items()),
                'Diagnostic did not restore the exact historical origin')
        if mode == 'restore2590-only':
            require(complete['origin'].get('state_sha256') == origin['trainer_state_sha256']
                    and complete['origin'].get('adapter_sha256') == origin['adapter_sha256'],
                    'Original state/adapter identity differs')
        require(complete.get('global_epoch1_seal_sha256') == sha256(global_path), 'Global epoch1 lineage differs')
        index = _indexed(complete_path, complete)
        require(pins['owned_diagnostic']['sha256'] in index.values(), 'Diagnostic source bytes absent from sealed index')
        exit_receipt = _read(complete_path.parent / 'EXIT.json')
        require(exit_receipt.get('natural_exit') is True and exit_receipt.get('returncode') == 0
                and complete.get('natural_torchrun_EXIT_sha256') == index['EXIT.json'], 'Diagnostic must naturally exit 0')
        require(complete.get('rank_returns_sha256') == {name: index[name] for name in (
                    'RANK_EXIT0.json', 'RANK_EXIT1.json', 'DIAGNOSTIC_RANK0.json', 'DIAGNOSTIC_RANK1.json')},
                'Both real rank-return hashes required')
        for rank in range(2):
            report = _read(complete_path.parent / f'DIAGNOSTIC_RANK{rank}.json')
            rank_exit = _read(complete_path.parent / f'RANK_EXIT{rank}.json')
            require(rank_exit.get('status') == 'PASS_NATURAL_RETURN'
                    and report.get('status') == 'PASS_REAL_GPU_DIAGNOSTIC_RETURN'
                    and report.get('rank') == rank and report.get('mode') == mode
                    and report.get('candidate_source_sha256') == pins['owned_diagnostic']['sha256']
                    and report.get('actual_CVD') == complete['actual_CVD']
                    and report.get('restored_input_rank_rng_sha256') == report.get('expected_input_rank_rng_sha256')
                    and isinstance(report.get('expected_input_rank_rng_sha256'), str)
                    and report.get('producer_identity'), 'Invalid natural two-rank restoration evidence')
            update = 6 if mode == 'smoke4-to6' else 2590
            require(report.get('progress', {}).get('update') == update, 'Wrong diagnostic update')
        require(terminal.get('schema') == 'decider_owned_gpu_tree_terminal_v1'
                and terminal.get('status') == 'PASS_OWNED_TREE_TERMINAL'
                and terminal.get('allocation_id') == plan['target']['allocation_id']
                and terminal.get('hostname') == plan['static_identity']['hostname']
                and terminal.get('boot_id') == plan['static_identity']['boot_id']
                and terminal.get('source_sha256') == pins['owned_diagnostic']['sha256']
                and terminal.get('all_owned_descendants_enumerated') is True
                and terminal.get('supervisor_and_ranks_exited') is True
                and terminal.get('root_verified') is True and terminal.get('fixture_only') is False
                and terminal.get('processes'), 'Root must prove entire diagnostic subtree terminal')
        terminal_index = terminal.get('files_sha256', {})
        require(terminal_index.get(str(complete_path)) == sha256(complete_path), 'Tree terminal must bind this diagnostic completion')
        for path, pin in terminal_index.items():
            require(Path(path).is_absolute() and sha256(path) == pin, 'Tree terminal evidence changed')
        evidence[mode] = {'complete_sha256': sha256(complete_path), 'owned_tree_terminal_sha256': sha256(terminal_path)}
    return {'status': 'PASS_REGISTERED_REAL_DIAGNOSTICS', 'plan_content_sha256': fingerprint,
            'registry_sha256': sha256(registry_path), 'diagnostics': evidence,
            'global_epoch1_seal_sha256': sha256(global_path), 'static_evidence_has_no_age_TTL': True}


def _age(document, now, label):
    try:
        timestamp = datetime.fromisoformat(document['at'])
        require(timestamp.tzinfo is not None, label + ': timezone required')
        seconds = (now - timestamp).total_seconds()
    except (KeyError, TypeError, ValueError) as error:
        raise GateFailure(label + ': invalid timestamp') from error
    require(math.isfinite(seconds) and 0 <= seconds <= 240, label + ': evidence is future-dated or older than 240s')


def _process_and_locks(identity, locks):
    """Check identity and its actual open lock-file descriptors, without signals.

    Linux /proc proves file identity, not ownership of flock by itself.  The
    controller must keep the shared locks continuously held; the admission
    explicitly attests that invariant and records the exact FDs/inodes.
    """
    require(identity.get('hostname') == __import__('socket').gethostname(), 'Controller must be local to admission validator')
    pid = identity.get('pid')
    require(isinstance(pid, int) and pid > 0, 'Invalid controller PID')
    try:
        status = Path(f'/proc/{pid}/status').read_text()
        uid = int(next(line for line in status.splitlines() if line.startswith('Uid:')).split()[1])
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        require(fields[0] not in {'Z', 'X'} and uid == identity['uid']
                and int(fields[19]) == identity['start_ticks'] and boot == identity['boot_id'], 'Controller process identity changed')
        expected = {str(CAMPAIGN / 'controller.lock'), str(CAMPAIGN / 'recovery_20261202/auto_handoff_v2/node_claim.lock')}
        require(isinstance(locks, list) and {row.get('path') for row in locks} == expected, 'Both original shared locks required')
        for row in locks:
            fd_stat = Path(f'/proc/{pid}/fd/{row["fd"]}').stat()
            lock_stat = Path(row['path']).stat()
            require((fd_stat.st_dev, fd_stat.st_ino) == (lock_stat.st_dev, lock_stat.st_ino)
                    == (row['device'], row['inode']), 'Shared lock FD/inode differs')
            info = Path(f'/proc/{pid}/fdinfo/{row["fd"]}').read_text()
            require(any('FLOCK' in line and 'WRITE' in line for line in info.splitlines() if line.startswith('lock:')),
                    'Shared lock FD has no exclusive flock')
    except (OSError, ValueError, KeyError, StopIteration) as error:
        raise GateFailure('Cannot prove live controller and original shared lock FDs') from error


def validate_controller_binding(plan, registry_path, binding_path):
    """Validate initial root handover and the currently locked controller.

    The binding document has the same persistent fields as an admission, but
    does not need GPU proofs.  No freshness TTL is imposed after initial bind.
    """
    static = validate_registered_diagnostics(plan, registry_path)
    document = _read(binding_path)
    require(document.get('plan_content_sha256') == static['plan_content_sha256']
            and document.get('registry_sha256') == static['registry_sha256']
            and document.get('allocation_id') == plan['target']['allocation_id']
            and document.get('rank_to_UUID') == _bindings(plan), 'Admission plan/registry/allocation changed')
    _ref(document.get('origin_allocation_request'), 'Original allocation request')
    require(document['origin_allocation_request']['sha256'] == plan['target']['origin_611_claim_sha256'], 'Origin611 request changed')
    _, handover = _ref(document.get('root_handover'), 'Initial root handover')
    _, started = _ref(document.get('controller_started'), 'Controller initial binding')
    require(handover.get('status') == 'PASS_OWNED_PRODUCTION_HANDOVER' and handover.get('root_approved') is True
            and started.get('status') == 'PASS_OWNED_PRODUCTION_CONTROLLER_BINDING'
            and started.get('root_handover_sha256') == document['root_handover']['sha256'], 'Root handover/binding not approved')
    _age(handover, datetime.fromisoformat(started['at']), 'Initial root handover')
    for proof in (handover, started):
        require(proof.get('allocation_id') == plan['target']['allocation_id']
                and proof.get('plan_content_sha256') == static['plan_content_sha256']
                and proof.get('registry_sha256') == static['registry_sha256'], 'Persistent handover lineage differs')
    identity = document.get('controller_identity')
    require(isinstance(identity, dict) and identity == started.get('controller_identity')
            and document.get('locks_held') is True
            and document.get('shared_locks') == started.get('shared_locks'), 'Controller lifecycle or shared lock continuity changed')
    require(identity.get('hostname') == plan['static_identity']['hostname']
            and identity.get('boot_id') == plan['static_identity']['boot_id'], 'Controller host/boot changed')
    _process_and_locks(identity, document['shared_locks'])
    return {**static, 'status': 'PASS_LOCKED_PRODUCTION_CONTROLLER_BINDING',
            'controller_identity': identity,
            'root_handover_sha256': document['root_handover']['sha256'],
            'controller_started_sha256': document['controller_started']['sha256']}


def validate_launch_request(plan, registry_path, admission_path, *, expected_epoch=None, expected_plan_path=None):
    """Exact immutable request binding; reusable after a long natural epoch.

    This is separate from the current-admission freshness checks. Publication
    checks these bytes again without pretending the old admission is fresh.
    """
    document = _read(admission_path)
    epoch = document.get('epoch')
    require(type(epoch) is int and epoch in (2, 3, 4)
            and (expected_epoch is None or epoch == expected_epoch), 'Admission epoch differs from this launch')
    require(document.get('plan_content_sha256') == content_sha256(plan)
            and document.get('registry_sha256') == sha256(registry_path), 'Launch plan/registry differs')
    plan_path, saved_plan = _ref(document.get('plan_file'), 'Exact launch plan file')
    require(saved_plan == plan and (expected_plan_path is None or plan_path.resolve() == Path(expected_plan_path).resolve()),
            'Launch plan file differs from this entry')
    request_path, request = _ref(document.get('request'), 'Current production attempt request')
    identity = {'arm': 'no_rhfc', 'epoch': epoch, 'kind': 'production_training'}
    require(document.get('stage_identity') == request.get('stage_identity') == identity, 'Wrong production arm/epoch/stage')
    command = ['/data2/lyq/laya_usersim/laya_usersim/.venv-decider/bin/python', '-m', 'torch.distributed.run',
        '--standalone', '--nnodes=1', '--nproc-per-node=2', plan['source_pins']['driver']['path'],
        'rank', '--plan', str(plan_path.resolve()), '--registry', str(Path(registry_path).resolve()),
        '--admission', str(Path(admission_path).resolve()), '--epoch', str(epoch)]
    launch = document.get('launch', {})
    require(request.get('command') == launch.get('command') == command
            and request.get('command_sha256') == launch.get('command_sha256') == content_sha256(command),
            'Exact two-rank production launch argv differs')
    environment = request.get('environment_override')
    require(isinstance(environment, dict) and environment == launch.get('environment_override')
            and environment.get('CUDA_VISIBLE_DEVICES') == document.get('actual_CVD') == '4,5'
            and environment.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID', 'Actual request environment differs')
    _, transport = _ref(document.get('transport_binding'), 'Final request transport binding')
    require(transport.get('request_sha256') == document['request']['sha256'] == sha256(request_path)
            and transport.get('actual_devices') == plan['target']['physical_gpus']
            and transport.get('actual_bindings') == _bindings(plan)
            and transport.get('transport_source_sha256') == plan['source_pins']['transport_executor']['sha256'],
            'Transport binding was sealed before final request bytes or bound another allocation')
    return {'status': 'PASS_EXACT_PRODUCTION_LAUNCH_REQUEST', 'epoch': epoch,
            'stage_identity': identity, 'request_sha256': sha256(request_path), 'command_sha256': content_sha256(command)}


def validate_dynamic_admission(plan, registry_path, admission_path, now=None):
    """Fresh GPU proofs; the same controller retains its initial root handover."""
    static = validate_controller_binding(plan, registry_path, admission_path)
    now = datetime.now(timezone.utc) if now is None else now
    if isinstance(now, str):
        now = datetime.fromisoformat(now)
    require(now.tzinfo is not None, 'Validation time must be timezone-aware')
    document = _read(admission_path)
    require(document.get('schema') == DYNAMIC_SCHEMA and document.get('status') == 'PASS_REAL_PRODUCTION_ADMISSION'
            and document.get('fixture_only') is False, 'Real production admission required')
    _age(document, now, 'Admission')
    validate_launch_request(plan, registry_path, admission_path)
    _, nvml = _ref(document.get('nvml'), 'Fresh NVML')
    _, uuid = _ref(document.get('uuid'), 'Fresh CUDA ordinal UUID proof')
    for label, proof in (('NVML', nvml), ('UUID', uuid)):
        _age(proof, now, label)
        require(proof.get('status') == 'PASS', label + ' failed')
    require(nvml.get('actual_requested_devices') == plan['target']['physical_gpus']
            and nvml.get('one_shot_only') is True
            and isinstance(nvml.get('devices'), dict), 'Original NVML admission schema/device order differs')
    for row in _bindings(plan):
        require(nvml['devices'].get(str(row['index']), {}).get('UUID') == row['uuid'], 'NVML admitted UUID differs')
    require(nvml.get('raw_xml_sha256') and document.get('nvml_raw'), 'Raw NVML evidence required')
    require(sha256(document['nvml_raw']['path']) == document['nvml_raw']['sha256'] == nvml['raw_xml_sha256'], 'Raw NVML changed')
    require(uuid.get('source_sha256') == plan['source_pins']['uuid_guard']['sha256']
            and uuid.get('hostname') == plan['static_identity']['hostname']
            and uuid.get('boot_id') == plan['static_identity']['boot_id']
            and uuid.get('visible_device_count') == 2
            and uuid.get('environment') == {'CUDA_VISIBLE_DEVICES': ','.join(str(row['index']) for row in _bindings(plan)),
                                           'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}
            and uuid.get('CUDA_context_created') is False and uuid.get('environment_modified') is False,
            'CUDA guard source/environment/host/count differs')
    require(len(uuid.get('bindings', [])) == 2, 'Two CUDA ordinal identities required')
    for rank, (actual, expected) in enumerate(zip(uuid['bindings'], _bindings(plan))):
        require(actual.get('rank') == rank and actual.get('nvml_index') == expected['index']
                and actual.get('expected_uuid') == expected['uuid'] and actual.get('actual_uuid') == expected['uuid'],
                'CUDA ordinal maps to a different physical GPU')
    require(uuid.get('API_calls') and all(call.get('return_code') == 0 for call in uuid['API_calls']), 'CUDA identity API failure')
    return {**static, 'status': 'PASS_REAL_DYNAMIC_PRODUCTION_ADMISSION',
            'admission_sha256': sha256(admission_path), 'controller_identity': static['controller_identity'],
            'root_handover_sha256': document['root_handover']['sha256'],
            'controller_started_sha256': document['controller_started']['sha256']}
