#!/usr/bin/env python3
"""Recover only the CE priority gate and four epoch metadata plan routes.

All train/inference/scoring recipes remain the sealed V2 recipes.  No metric
value, heldout label, model parameter or data example participates in routing.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/baselines'))
import run_campaign_v2 as scheduler

BASE = scheduler.SHARED
OUT = BASE / 'runs/joint_ce_control'
OLD_PLAN = BASE / 'runs/campaign/joint_ce_control_plan_v2.json'
OLD_PLAN_SHA = '87573c119f7a83a909a94a1b601c35a0fa477d99e1af60bb6db74137df2197af'
PLAN = BASE / 'runs/campaign/joint_ce_control_plan_v3.json'
OLD_EXECUTION = BASE / 'runs/campaign/joint_ce_control_execution_v2'
EXECUTION = BASE / 'runs/campaign/joint_ce_control_execution_v3'
REGISTRATION = OUT / 'CE_V3_RECOVERY_REGISTRATION.json'
STOP = BASE / 'runs/native_config_alias_recovery/STOPPED_CPU_CONSUMERS.json'
STOP_SHA = '5514c9eedd4c399de7c14cad3a2ea7826d99fe680c6c6ffbd13c954460c6ff40'
OWN = Path(__file__).resolve()
SOURCE = BASE / 'runs/source_main_supplement_recovery_v3'
MAPPING = BASE / 'runs/source_native_v3/producer_mapping.json'
SCHEMA = 'matched_ce_source_gate_and_metadata_route_recovery_v3'
CHANGED = ('verify_core_terminal', *(f'epoch{e}_evaluated' for e in range(1, 5)))
SOURCE_SCHEMA = 'usersim_source_matched_supplement_v1'
RECOVERY_SCHEMA = 'usersim_source_post_gpu_config_alias_recovery_v3_complete'
REVISION = 'post_gpu_native_config_alias_recovery_v3'


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    path = Path(path)
    require(path.name not in {'labels.jsonl', 'metrics.json', 'golds.bin'},
            'Gate may not parse heldout labels or metric values')
    return scheduler.read(path)


def sha(path):
    path = Path(path)
    require(path.name not in {'labels.jsonl', 'golds.bin'}, 'Gate must not open heldout GT')
    return scheduler.digest(path)


def pin(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def locked_json(path, payload):
    path = Path(path)
    if path.exists():
        require(read(path) == payload, 'Immutable CE recovery artifact changed: ' + str(path))
    else:
        scheduler.atomic_json(path, payload)


def transformed_plan(old, plan_path=PLAN):
    """Five CPU metadata routes differ; the other 267 stage dictionaries do not."""
    plan = copy.deepcopy(old)
    require(len(plan['stages']) == 272, 'Unexpected sealed CE scope')
    for stage in plan['stages']:
        if stage['key'] == 'verify_core_terminal':
            require(stage['resource'] == 'cpu' and stage['argv'][3] == 'verify-core',
                    'Old first gate does not have its registered CLI shape')
            stage['argv'][2] = str(OWN)
            stage['ready_files'] = [
                str(BASE / 'runs/proper_score_external/COMPLETE.json'),
                str(SOURCE / 'COMPLETE.json'), str(SOURCE / 'RECOVERY_COMPLETE.json'),
                str(BASE / 'runs/reranker_controls/execution/COMPLETE.json')]
        elif stage['key'] in CHANGED[1:]:
            require(stage['resource'] == 'cpu' and 'seal-epoch' in stage['argv'],
                    'Epoch metadata route is not a CPU seal-epoch')
            stage['argv'][stage['argv'].index('--plan') + 1] = str(Path(plan_path).resolve())
    plan['source_sha256'][str(OWN)] = sha(OWN)
    scheduler.validate_plan(plan)
    validate_plan_changes(old, plan, plan_path)
    return plan


def validate_plan_changes(old, new, plan_path=PLAN):
    require(set(old) == set(new) and new['schema'] == old['schema'] and
            new['source_root'] == old['source_root'] and new['gpu_ids'] == old['gpu_ids'] and
            new['protocol'] == old['protocol'], 'CE scientific protocol or resources changed')
    require(len(old['stages']) == len(new['stages']) == 272, 'CE stage scope changed')
    require(new['source_sha256'] == {**old['source_sha256'], str(OWN): sha(OWN)},
            'Recovery source closure changes more than the new technical helper')
    old_stages = {s['key']: s for s in old['stages']}
    require(list(old_stages) == [s['key'] for s in new['stages']], 'CE stage order changed')
    changed = []
    for actual in new['stages']:
        previous = old_stages[actual['key']]
        expected = copy.deepcopy(previous)
        if actual['key'] == CHANGED[0]:
            expected['argv'][2] = str(OWN)
            expected['ready_files'] = [
                str(BASE / 'runs/proper_score_external/COMPLETE.json'),
                str(SOURCE / 'COMPLETE.json'), str(SOURCE / 'RECOVERY_COMPLETE.json'),
                str(BASE / 'runs/reranker_controls/execution/COMPLETE.json')]
        elif actual['key'] in CHANGED[1:]:
            expected['argv'][expected['argv'].index('--plan') + 1] = str(Path(plan_path).resolve())
        require(actual == expected, 'Unregistered CE computational change: ' + actual['key'])
        if actual != previous:
            require(actual['resource'] == 'cpu', 'Recovery may not change a GPU stage')
            changed.append(actual['key'])
    require(set(changed) == set(CHANGED), 'Exactly five registered CPU routes must change')
    return {'changed_cpu_stages': changed, 'unchanged_stage_count': 267,
            'all_gpu_recipes_unchanged': True, 'technical_gate_and_metadata_routes_only': True}


def verify_old_sources(plan):
    require(sha(OLD_PLAN) == OLD_PLAN_SHA, 'Sealed CE V2 plan changed')
    for name, expected in plan['source_sha256'].items():
        require(sha(name) == expected, 'Sealed CE dependency changed: ' + name)


def validate_unstarted_state(plan, state):
    require(state['plan_sha256'] == OLD_PLAN_SHA and len(state['stages']) == 272 and
            set(state['stages']) == {s['key'] for s in plan['stages']}, 'Old CE state is not the sealed plan')
    for stage in plan['stages']:
        value = state['stages'][stage['key']]
        require(value['key'] == stage['key'] and value['status'] == 'PENDING' and
                value['attempts'] == [] and value['plan_sha256'] == OLD_PLAN_SHA and
                value['stage_sha256'] == scheduler.json_hash(stage),
                'Old CE has an attempted or altered stage: ' + stage['key'])


def old_stop_evidence(plan):
    require(sha(STOP) == STOP_SHA, 'Root stop proof changed')
    stop = read(STOP)
    require(stop['schema'] == 'native_config_alias_recovery_stopped_cpu_consumers_v1' and
            stop['status'] == 'PASS' and stop['all_original_gpu_workers_left_running'] is True and
            stop['no_frozen_files_modified'] is True, 'Missing explicit CPU-only stop proof')
    records = [r for r in stop['records'] if Path(r['directory']) == OLD_EXECUTION]
    require(len(records) == 1, 'Missing unique CE V2 stop record')
    record = records[0]
    require(record['status'] == 'STOPPED_FOR_EXPLICIT_RECOVERY' and record['terminal_observed'] is True and
            record['all_ce_stages_pending_without_attempts'] is True and
            record['complete_existed_before_stop'] is False and record['gpu_workers_signalled'] is False,
            'CE V2 already attempted work or GPU tasks were stopped')
    proof = Path(record['stop_proof_path'])
    require(sha(proof) == record['stop_proof_sha256'] and read(proof) == {
        k: v for k, v in record.items() if k not in ('stop_proof_path', 'stop_proof_sha256')},
        'CE individual stop proof differs')
    current = scheduler.process_identity(record['pid'])
    require(current is None or current['start_ticks'] != record['start_ticks'],
            'Stopped CE V2 controller is still alive')
    state_path = OLD_EXECUTION / 'status.json'
    validate_unstarted_state(plan, read(state_path))
    # This status is permanently stopped, unlike the live native V2 producer.
    evidence = {str(STOP): sha(STOP), str(proof): sha(proof), str(state_path): sha(state_path)}
    require(not (OUT / 'core_terminal_gate/COMPLETE.json').exists(),
            'CE priority gate already completed; cannot rewrite its dependency registration')
    for directory in (OUT / 'train', OUT / 'smoke'):
        require(not directory.exists(), 'CE training/smoke namespace already has output')
    return evidence


def prepare(out=OUT, plan_path=PLAN):
    out, plan_path = Path(out).resolve(), Path(plan_path).resolve()
    require(out == OUT and plan_path == PLAN, 'Recovery has fixed new plan and retained scientific output paths')
    old = read(OLD_PLAN)
    verify_old_sources(old)
    evidence = old_stop_evidence(old)
    new = transformed_plan(old, plan_path)
    changes = validate_plan_changes(old, new, plan_path)
    locked_json(plan_path, new)
    registration = {'schema': SCHEMA, 'status': 'PASS',
        'old_plan_path': str(OLD_PLAN), 'old_plan_sha256': sha(OLD_PLAN),
        'new_plan_path': str(plan_path), 'new_plan_sha256': sha(plan_path),
        'old_execution': str(OLD_EXECUTION), 'new_execution': str(EXECUTION),
        'old_ce_attempts': 0, **changes,
        'allowed_changes': {'verify_core_terminal': 'new technical gate helper plus source V3 dual seals',
            **{k: 'CPU --plan path V2 to V3 only' for k in CHANGED[1:]}},
        'source_gate': {'aggregate': str(SOURCE / 'COMPLETE.json'),
            'technical': str(SOURCE / 'RECOVERY_COMPLETE.json'), 'eligible_models': 7, 'registry_entries': 10},
        'scientific_protocol_unchanged': True, 'budget_model_data_optimizer_evaluation_unchanged': True,
        'four_epoch_indices_bind_actual_controller_plan': True,
        'gpu_started': False, 'test_scores_inspected': False,
        'source_sha256': new['source_sha256'], 'evidence_sha256': evidence}
    locked_json(REGISTRATION, registration)
    result = {'schema': SCHEMA + '_prepared', 'status': 'PASS', 'plan_sha256': sha(plan_path),
        'registration_sha256': sha(REGISTRATION), 'n_stages': 272, 'gpu_started': False,
        **changes, 'source_sha256': new['source_sha256']}
    locked_json(plan_path.with_suffix('.COMPLETE.json'), result)
    return result


def verify_registration():
    registration = read(REGISTRATION)
    old, new = read(OLD_PLAN), read(PLAN)
    verify_old_sources(old)
    validate_plan_changes(old, new, PLAN)
    require(registration['schema'] == SCHEMA and registration['status'] == 'PASS' and
            registration['old_plan_sha256'] == sha(OLD_PLAN) and
            registration['new_plan_sha256'] == sha(PLAN) and
            registration['old_ce_attempts'] == 0 and
            registration['technical_gate_and_metadata_routes_only'] is True and
            registration['all_gpu_recipes_unchanged'] is True and
            registration['source_sha256'] == new['source_sha256'], 'Invalid CE V3 recovery registration')
    for name, expected in registration['evidence_sha256'].items():
        require(sha(name) == expected, 'CE recovery stop evidence changed')
    for name, expected in new['source_sha256'].items():
        require(sha(name) == expected, 'CE V3 runtime dependency changed')
    prepared = read(PLAN.with_suffix('.COMPLETE.json'))
    require(prepared['status'] == 'PASS' and prepared['plan_sha256'] == sha(PLAN) and
            prepared['registration_sha256'] == sha(REGISTRATION), 'Unsealed CE V3 plan')
    return {str(REGISTRATION): sha(REGISTRATION), str(PLAN): sha(PLAN),
            str(PLAN.with_suffix('.COMPLETE.json')): sha(PLAN.with_suffix('.COMPLETE.json')),
            **registration['evidence_sha256']}


def sealed_relative_files(marker_path, marker, evidence):
    require(isinstance(marker.get('files_sha256'), dict) and marker['files_sha256'],
            'Terminal marker does not bind any payload')
    for name, expected in marker['files_sha256'].items():
        path = (marker_path.parent / name).resolve()
        require(not Path(name).is_absolute() and path.is_relative_to(marker_path.parent) and
                sha(path) == expected, 'Changed/escaping terminal payload')
        evidence[str(path)] = expected


def strict_source_terminal(directory=SOURCE, mapping_path=MAPPING):
    directory, mapping_path = Path(directory).resolve(), Path(mapping_path).resolve()
    path, wrapper = directory / 'COMPLETE.json', directory / 'RECOVERY_COMPLETE.json'
    marker, recovery = read(path), read(wrapper)
    require(marker['schema'] == SOURCE_SCHEMA and marker['status'] == 'PASS' and
            marker['registered_models'] == marker['eligible_models'] == 7 and
            marker['registry_entries'] == 10 and marker['source_questions'] == 30000,
            'Recovered source benchmark is not the complete seven-model/ten-entry scope')
    require(recovery['schema'] == RECOVERY_SCHEMA and recovery['status'] == 'PASS' and
            recovery['implementation_revision'] == REVISION and recovery['eligible_models'] == 7 and
            recovery['registry_entries'] == 10 and recovery['aggregate_complete_sha256'] == sha(path) and
            recovery['registration_sha256'] == sha(directory / 'recovery_registration.json') and
            recovery['mapping_sha256'] == sha(mapping_path), 'Source V3 dual seals are missing or disagree')
    registration = read(directory / 'recovery_registration.json')
    require(registration['schema'] == 'usersim_source_post_gpu_config_alias_recovery_v3' and
            registration['status'] == 'PASS' and registration['implementation_revision'] == REVISION and
            registration['full_original_scientific_scope_required'] is True and
            registration['failed_models_may_not_be_silently_na'] is True and
            registration['scientific_protocol_unchanged'] is True,
            'Source recovery registration does not require the full unchanged scope')
    evidence = {str(path): sha(path), str(wrapper): sha(wrapper)}
    sealed_relative_files(path, marker, evidence)
    expected_wrapper_files = {'COMPLETE.json': sha(path),
        'recovery_registration.json': sha(directory / 'recovery_registration.json'),
        str(mapping_path): sha(mapping_path), str(mapping_path.parent / 'COMPLETE.json'): sha(mapping_path.parent / 'COMPLETE.json')}
    require(recovery['files_sha256'] == expected_wrapper_files, 'Source wrapper payload set changed')
    for name, expected in recovery['files_sha256'].items():
        payload = Path(name) if Path(name).is_absolute() else directory / name
        require(sha(payload) == expected, 'Changed recovered source technical payload')
        evidence[str(payload)] = expected
    mapping, mapping_seal = read(mapping_path), read(mapping_path.parent / 'COMPLETE.json')
    require(mapping['schema'] == 'source_native_matched30000_recovery_v3_mapping' and
            mapping['status'] == 'PASS' and set(mapping['models']) == {'decider_v8_zero', 'sft4375', 'joint_rl4'} and
            mapping_seal['status'] == 'PASS' and mapping_seal['files_sha256']['producer_mapping.json'] == sha(mapping_path),
            'Source producer mapping does not match the dual seal')
    return {'path': str(path), 'sha256': sha(path), 'schema': SOURCE_SCHEMA, 'status': 'PASS',
        'technical_path': str(wrapper), 'technical_sha256': sha(wrapper),
        'eligible_models': 7, 'registry_entries': 10, 'partial_or_failed_results_remain_na': False,
        'interpretation': 'complete original source scope; no score-dependent selection'}, evidence


def other_terminal(path, schema):
    path = Path(path).resolve()
    marker = read(path)
    require(marker['schema'] == schema and marker['status'] in ('PASS', 'PARTIAL', 'FAIL'),
            'Existing priority queue is not explicitly terminal')
    evidence = {str(path): sha(path)}
    if schema == scheduler.STATE_SCHEMA:
        state_path = path.parent / 'status.json'
        state = read(state_path)
        require(sha(state_path) == marker['status_sha256'] and
                state['plan_sha256'] == marker['plan_sha256'] and state['stages'] and
                all(value['status'] in ('PASS', 'FAIL') for value in state['stages'].values()),
                'Reranker queue still has pending/active work')
        evidence[str(state_path)] = sha(state_path)
    else:
        sealed_relative_files(path, marker, evidence)
    return {'path': str(path), 'sha256': sha(path), 'schema': schema, 'status': marker['status'],
        'partial_or_failed_results_remain_na': marker['status'] != 'PASS',
        'interpretation': 'terminal producer completion, not a model-quality threshold'}, evidence


def verify_core_terminal(out=OUT):
    out = Path(out).resolve()
    require(out == OUT, 'Wrong retained CE scientific output namespace')
    evidence = verify_registration()
    proper, e1 = other_terminal(BASE / 'runs/proper_score_external/COMPLETE.json',
        'usersim_public_probability_fidelity_supplement_v1')
    source, e2 = strict_source_terminal()
    reranker, e3 = other_terminal(BASE / 'runs/reranker_controls/execution/COMPLETE.json', scheduler.STATE_SCHEMA)
    evidence.update({**e1, **e2, **e3})
    payload = {'schema': 'matched_ce_core_priority_gate_v1', 'status': 'PASS',
        'core_jobs': [proper, source, reranker], 'test_scores_inspected': False,
        'existing_plans_or_processes_modified': False, 'evidence_sha256': evidence,
        'recovery_registration': pin(REGISTRATION)}
    directory = out / 'core_terminal_gate'
    locked_json(directory / 'terminal_jobs.json', payload)
    result = {'schema': 'matched_ce_core_priority_gate_v1', 'status': 'PASS',
        'files_sha256': {'terminal_jobs.json': sha(directory / 'terminal_jobs.json')},
        'evidence_sha256': evidence}
    locked_json(directory / 'COMPLETE.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'verify-core'))
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--plan', type=Path, default=PLAN)
    args = parser.parse_args(argv)
    result = prepare(args.out, args.plan) if args.command == 'prepare' else verify_core_terminal(args.out)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
