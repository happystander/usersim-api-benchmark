#!/usr/bin/env python3
"""Register exact-config CE evaluation recovery without changing training.

208 inference, 48 TIGER scorer, four seal routes and one priority gate receive
explicit new technical implementations. The remaining 11 stages and every
scientific argument remain exactly the already prepared V3 declarations.
"""
from __future__ import annotations
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/baselines'))
import run_campaign_v2 as scheduler
import prepare_ce_control_campaign_v3 as previous
import ce_decider_adapter_v2 as evaluator

BASE = scheduler.SHARED
OUT = BASE / 'runs/joint_ce_control'
OLD_PLAN = BASE / 'runs/campaign/joint_ce_control_plan_v3.json'
OLD_PLAN_SHA = 'ca477e4032c769b0fa56fca2f927eb179ff8cde8b02027f903da2f540ff40a31'
OLD_EXECUTION = BASE / 'runs/campaign/joint_ce_control_execution_v3'
PLAN = BASE / 'runs/campaign/joint_ce_control_plan_v4.json'
EXECUTION = BASE / 'runs/campaign/joint_ce_control_execution_v4'
REGISTRATION = OUT / 'CE_V4_RECOVERY_REGISTRATION.json'
OWN = Path(__file__).resolve()
SCHEMA = 'matched_ce_evaluator_config_alias_recovery_v4'
DIAGNOSIS = BASE / 'runs/audits/ce_evaluator_legacy_config_guard.json'
DIAGNOSIS_SHA = '1887b00f5c5d59fd551cccd2859c2964a21f47892fa1a8b43ce4a50e309f6bc1'
SEALER = ROOT / 'scripts/baselines/prepare_ce_control_campaign_v2.py'
SOURCE_ADDITIONS = ('scripts/baselines/native_decider_adapter_v2.py',
    'scripts/baselines/native_decider_adapter_v3.py', 'scripts/baselines/ce_decider_adapter_v2.py',
    'scripts/baselines/score_ce_tiger_v2.py', 'scripts/baselines/prepare_ce_control_campaign_v4.py')
read = previous.read
sha = previous.sha
require = previous.require
locked_json = previous.locked_json
pin = previous.pin


def source_pins(old):
    return {**old['source_sha256'], **{str(ROOT / p): sha(ROOT / p) for p in SOURCE_ADDITIONS}}


def transformed_plan(old, plan_path=None):
    plan_path = Path(plan_path or PLAN).resolve()
    new = copy.deepcopy(old)
    for stage in new['stages']:
        argv = stage['argv']
        if stage['resource'] == 'gpu':
            require(Path(argv[2]).name == 'ce_decider_adapter.py', 'Unrecognized CE GPU command')
            argv[2] = str(ROOT / 'scripts/baselines/ce_decider_adapter_v2.py')
        elif Path(argv[2]).name == 'score_ce_tiger.py':
            argv[2] = str(ROOT / 'scripts/baselines/score_ce_tiger_v2.py')
        elif stage['key'] == 'verify_core_terminal':
            argv[2] = str(OWN)
        elif stage['key'] in {f'epoch{e}_evaluated' for e in range(1, 5)}:
            require('seal-epoch' in argv, 'Wrong CE epoch metadata route')
            argv[2] = str(OWN)
            argv[argv.index('--plan') + 1] = str(plan_path)
    new['source_sha256'] = source_pins(old)
    scheduler.validate_plan(new)
    validate_plan_changes(old, new, plan_path)
    return new


def validate_plan_changes(old, new, plan_path=None):
    plan_path = Path(plan_path or PLAN).resolve()
    require(set(old) == set(new) and
            {k: v for k, v in old.items() if k not in ('stages', 'source_sha256')} ==
            {k: v for k, v in new.items() if k not in ('stages', 'source_sha256')},
            'CE scientific protocol/resources changed')
    require(new['source_sha256'] == source_pins(old), 'Unexpected CE recovery source closure')
    require(len(old['stages']) == len(new['stages']) == 272 and
            [s['key'] for s in old['stages']] == [s['key'] for s in new['stages']],
            'CE scope or stage order changed')
    changed, counts = [], {'inference': 0, 'tiger_scorer': 0, 'epoch_seal': 0, 'core_gate': 0}
    for before, actual in zip(old['stages'], new['stages']):
        expected = copy.deepcopy(before)
        argv = expected['argv']
        if before['resource'] == 'gpu':
            require(Path(argv[2]).name == 'ce_decider_adapter.py', 'Unrecognized sealed inference')
            argv[2] = str(ROOT / 'scripts/baselines/ce_decider_adapter_v2.py')
            counts['inference'] += 1
        elif Path(argv[2]).name == 'score_ce_tiger.py':
            argv[2] = str(ROOT / 'scripts/baselines/score_ce_tiger_v2.py')
            counts['tiger_scorer'] += 1
        elif before['key'] == 'verify_core_terminal':
            argv[2] = str(OWN)
            counts['core_gate'] += 1
        elif before['key'] in {f'epoch{e}_evaluated' for e in range(1, 5)}:
            argv[2] = str(OWN)
            argv[argv.index('--plan') + 1] = str(plan_path)
            counts['epoch_seal'] += 1
        require(actual == expected, 'Unregistered CE scientific or stage change: ' + before['key'])
        if actual != before:
            changed.append(before['key'])
    require(counts == {'inference': 208, 'tiger_scorer': 48, 'epoch_seal': 4, 'core_gate': 1} and
            len(changed) == 261, 'CE recovery routing coverage differs')
    return {'changed_stages': changed, 'changed_stage_counts': counts, 'unchanged_stage_count': 11,
        'all_training_stages_unchanged': True, 'all_scientific_arguments_unchanged': True,
        'inference_only_guard_and_provenance_changed': True, 'scientific_protocol_unchanged': True}


def verify_predecessor():
    require(sha(OLD_PLAN) == OLD_PLAN_SHA, 'Prepared CE V3 plan changed')
    evidence = previous.verify_registration()
    require(not OLD_EXECUTION.exists(), 'CE V3 controller was launched; explicit stopped-state recovery is required')
    require(sha(DIAGNOSIS) == DIAGNOSIS_SHA and read(DIAGNOSIS)['status'] == 'CONFIRMED_BLOCKER',
            'Missing independently sealed exact-config diagnosis')
    evidence[str(DIAGNOSIS)] = sha(DIAGNOSIS)
    diagnosis_seal = DIAGNOSIS.with_name(DIAGNOSIS.stem + '.COMPLETE.json')
    marker = read(diagnosis_seal)
    require(marker['status'] == 'PASS' and marker['audit_sha256'] == sha(DIAGNOSIS),
            'CE diagnosis is not sealed')
    evidence[str(diagnosis_seal)] = sha(diagnosis_seal)
    return evidence


def prepare(out=OUT, plan_path=None):
    out, plan_path = Path(out).resolve(), Path(plan_path or PLAN).resolve()
    require(out == OUT and plan_path == PLAN, 'Fixed CE V4 technical namespace required')
    evidence = verify_predecessor()
    require(not any((out / name).exists() for name in ('train', 'smoke', 'core_terminal_gate')),
            'CE execution already began; cannot silently revise its evaluator')
    old = read(OLD_PLAN)
    new = transformed_plan(old, plan_path)
    locked_json(plan_path, new)
    changes = validate_plan_changes(old, new, plan_path)
    registration = {'schema': SCHEMA, 'status': 'PASS',
        'old_plan_path': str(OLD_PLAN), 'old_plan_sha256': sha(OLD_PLAN),
        'new_plan_path': str(plan_path), 'new_plan_sha256': sha(plan_path),
        'old_execution': str(OLD_EXECUTION), 'new_execution': str(EXECUTION),
        'old_ce_attempts': 0, 'old_v3_controller_namespace_absent': True,
        'prior_prepared_registration': pin(previous.REGISTRATION), **changes,
        'runtime_evaluator_schema': evaluator.SCHEMA, 'scientific_metric_schemas_unchanged': True,
        'directly_confirmed_ood_risk_shards': 16, 'tiger_same_failure_claimed': False,
        'guard_change': {'scope': 'current checked base + current checked CE adapter exact files + identical legacy config file',
            'gt_filename_deny_priority': True, 'whole_directory_permission': False,
            'initial_default_gt_and_public_roots_deny': True,
            'explicit_extra_roots_apply': 'after checked training provenance, before inference and CompiledShard',
            'compiler_broad_roots_apply': 'inside CompiledShard, with exact checked metadata permission',
            'native_forward_loader_and_probability_math_unchanged': True},
        'source_additions': list(SOURCE_ADDITIONS), 'source_sha256': new['source_sha256'],
        'evidence_sha256': evidence, 'test_scores_inspected': False, 'gpu_started': False}
    locked_json(REGISTRATION, registration)
    result = {'schema': SCHEMA + '_prepared', 'status': 'PASS', 'n_stages': 272,
        'plan_sha256': sha(plan_path), 'registration_sha256': sha(REGISTRATION),
        'source_sha256': new['source_sha256'], 'gpu_started': False, **changes}
    locked_json(plan_path.with_suffix('.COMPLETE.json'), result)
    return result


def verify_registration():
    verify_predecessor()
    registration, prepared = read(REGISTRATION), read(PLAN.with_suffix('.COMPLETE.json'))
    old, new = read(OLD_PLAN), read(PLAN)
    changes = validate_plan_changes(old, new, PLAN)
    require(registration['schema'] == SCHEMA and registration['status'] == 'PASS' and
            registration['old_plan_sha256'] == sha(OLD_PLAN) and
            registration['new_plan_sha256'] == sha(PLAN) and registration['old_ce_attempts'] == 0 and
            registration['runtime_evaluator_schema'] == evaluator.SCHEMA and
            registration['source_sha256'] == new['source_sha256'] and
            all(registration[k] == v for k, v in changes.items()), 'CE V4 registration differs')
    require(prepared['status'] == 'PASS' and prepared['plan_sha256'] == sha(PLAN) and
            prepared['registration_sha256'] == sha(REGISTRATION), 'Unsealed CE V4 plan')
    for mapping in (registration['evidence_sha256'], new['source_sha256']):
        for name, expected in mapping.items():
            require(sha(name) == expected, 'CE V4 prerequisite changed: ' + name)
    return {**registration['evidence_sha256'], str(REGISTRATION): sha(REGISTRATION),
        str(PLAN): sha(PLAN), str(PLAN.with_suffix('.COMPLETE.json')): sha(PLAN.with_suffix('.COMPLETE.json'))}


def verify_core_terminal(out=OUT):
    out = Path(out).resolve()
    require(out == OUT, 'Wrong retained CE scientific namespace')
    evidence = verify_registration()
    proper, a = previous.other_terminal(BASE / 'runs/proper_score_external/COMPLETE.json',
        'usersim_public_probability_fidelity_supplement_v1')
    source, b = previous.strict_source_terminal()
    reranker, c = previous.other_terminal(BASE / 'runs/reranker_controls/execution/COMPLETE.json', scheduler.STATE_SCHEMA)
    evidence.update({**a, **b, **c})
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


def private_sealer():
    old = read(OLD_PLAN)
    require(sha(SEALER) == old['source_sha256'][str(SEALER)], 'Frozen scientific epoch sealer changed')
    spec = importlib.util.spec_from_file_location('_ce_v4_private_original_sealer', SEALER)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    engine.audit_ood_predictions = audit_ood_predictions
    return engine


def seal_epoch(out, plan_path, epoch):
    require(Path(plan_path).resolve() == PLAN, 'Epoch index must identify the actual V4 controller plan')
    verify_registration()
    return private_sealer().seal_epoch(out, plan_path, epoch)


def audit_ood_predictions(out,epoch,metrics,proof,evidence):
    """Do not infer CE identity merely from a scorer's correct denominator."""
    ce=evaluator;compiled=BASE/'runs/native_ood_test'
    ready=read(compiled/'READY.json');root_sha=sha(compiled/'READY.json')
    require(ready['n_questions']==31695 and len(ready['shards'])==4,'Wrong OOD native cohort')
    expected_paths={}
    for index,assigned in enumerate(ready['shards']):
        directory=out/'ood'/f'epoch{epoch}'/f'shard{index}'
        cfg=read(directory/'run_config.json');seal=read(directory/'COMPLETE')
        model_path,adapter_path,measured_base,measured_adapter,reference=ce.checked_identity(
            proof['path'],epoch,cfg['base']['model_lock_path'])
        measured_model={'policy':f'matched_ce_same_kl_epoch{epoch}',
            'base_model_sha256':measured_base['files_sha256']['model.safetensors'],
            'adapter_sha256':proof['adapter_sha256']}
        require(cfg['schema']==ce.SCHEMA and cfg['policy']==f'matched_ce_same_kl_epoch{epoch}' and
            cfg['source_sha256']==ce.source_identity() and cfg['adapter']['path']==proof['path'] and
            cfg['adapter']['files_sha256']['adapter_model.safetensors']==proof['adapter_sha256'] and
            cfg['base']==measured_base and cfg['adapter']==measured_adapter and cfg['reference']==reference and
            cfg['model']==measured_model and cfg['compiled_root_ready']==ready and
            cfg['temperature']==1. and cfg['calibration']=='none' and cfg['production_result_eligible'] is True and
            cfg['input']['root_ready_sha256']==root_sha and cfg['input']['shard_index']==index and
            cfg['input']['root_complete_sha256']==sha(compiled/'COMPLETE.json') and
            cfg['input']['assigned_rows']==assigned['n_questions'] and cfg['test_labels_read'] is False,
            'OOD predictions do not belong to the exact fixed CE model/cohort')
        ce.verify_guard_config(cfg,(model_path,adapter_path,measured_base,measured_adapter,reference))
        require(seal['status']=='PASS' and seal['n_rows']==assigned['n_questions'] and
            seal['n_failures']==0 and seal['production_result_eligible'] is True and
            set(seal['files_sha256'])=={'run_config.json','predictions.jsonl','loading_info.json','progress.json'} and
            seal['config_sha256']==scheduler.json_hash(cfg) and seal['test_labels_read'] is False,
            'Incomplete OOD CE shard')
        for name,expected in measured_base['files_sha256'].items():evidence[str(model_path/name)]=expected
        evidence[measured_base['model_lock_path']]=measured_base['model_lock_sha256']
        evidence[reference['control_protocol']]=reference['control_protocol_sha256']
        for name,expected in seal['files_sha256'].items():
            path=(directory/name).resolve();require(path.is_relative_to(directory) and sha(path)==expected,'Changed OOD CE prediction evidence')
            evidence[str(path)]=expected
        evidence[str(directory/'COMPLETE')]=sha(directory/'COMPLETE')
        expected_paths[str(directory/'predictions.jsonl')]=sha(directory/'predictions.jsonl')
    require(metrics['sources_sha256']['predictions']==expected_paths and
        metrics['sources_sha256']['inputs']==read(BASE/'runs/data/test/READY.json')['inputs']['sha256'],
        'OOD scorer used another prediction/input cohort')
    evidence[str(compiled/'READY.json')]=root_sha


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('prepare', 'verify-core', 'seal-epoch'):
        p = sub.add_parser(command)
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--plan', type=Path, default=PLAN)
        if command == 'seal-epoch':
            p.add_argument('--epoch', type=int, required=True, choices=range(1, 5))
    args = parser.parse_args(argv)
    result = prepare(args.out, args.plan) if args.command == 'prepare' else (
        verify_core_terminal(args.out) if args.command == 'verify-core' else seal_epoch(args.out, args.plan, args.epoch))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
