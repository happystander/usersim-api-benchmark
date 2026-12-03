#!/usr/bin/env python3
"""Register an isolated guard-only native recovery; preserve all V2 artifacts."""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/baselines'))
import run_campaign_v2 as scheduler

BASE = Path('/data3/lyq/usersim_baselines_20261022')
OUT = BASE / 'runs/source_native_v3'
OLD_OUT = BASE / 'runs/source_native'
OLD_EXECUTION = BASE / 'runs/campaign/source_native_execution_v2'
OLD_PLAN = BASE / 'runs/campaign/source_native_plan_v2.json'
PLAN = BASE / 'runs/campaign/source_native_plan_v3.json'
COMPILED = BASE / 'runs/native_source_test_main30000'
COMPAT = BASE / 'runs/native_validation_compat3_u4le'
CPU_PROOF = BASE / 'runs/source_native_v3/ADAPTER_CPU_READY.json'
CPU_PROOF_SHA = '028bdd26abe7356a0ac2039e03d2710cdd43c78efd64e58fd2d2eabc554b7b30'
OWN = Path(__file__).resolve()
PYTHON = BASE / 'envs/response/bin/python'
SCHEMA = 'source_native_matched30000_config_alias_recovery_v3'
MAPPING_SCHEMA = 'source_native_matched30000_recovery_v3_mapping'
MODELS = {'decider_v8_zero': 'base', 'sft4375': 'sft4375', 'joint_rl4': 'joint_rl4'}
N_SHARDS, ROWS_PER_SHARD, TOTAL = 4, 7500, 30000
BASE_SHA = '49ca58057fd0cc34a70ffdbf5b8353659868a551fdcf1d3c395693041db1d588'
BASE_CONFIG_SHA = '6cb8daca9fb653c61485ff7452fc068bacd5c27cbee659ecd24b47186b0d1b52'
ADAPTER_SHAS = {'base': None,
    'sft4375': '74e66777775fc1b3c811a7564dc46b6481170b6c3075392576d78d5e473051be',
    'joint_rl4': '94cad9a662e6dd5225d3cde8d85d32f3e25a0bb4e28e464be6538681a9d59014'}
FORWARD = ['input_ids', 'attention_mask', 'slot_idx', 'slot_batch', 'nopts']
RUNTIME_V2 = {'scripts/baselines/native_decider_adapter.py', 'scripts/baselines/native_decider_adapter_v2.py',
    'scripts/evaluate_decider_benchmarks.py', 'src/decider_usersim/runtime.py',
    'vendor/decider/decider/model.py', 'vendor/decider/decider/prompt.py'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def locked_json(path, value):
    path = Path(path)
    if path.exists():
        require(read(path) == value, 'Immutable recovery artifact changed: ' + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + '.tmp.' + str(os.getpid()))
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        temporary.replace(path)


def pin(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def no_gt_guard():
    def guard(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            p = Path(os.fsdecode(args[0])).resolve()
            if p.name in {'labels.jsonl', 'golds.bin', 'metrics.json'} or ('gold' in p.name and p.suffix == '.npy'):
                raise PermissionError('Recovery registration/audit forbids GT and performance: ' + str(p))
    sys.addaudithook(guard)


def source_pins():
    native = importlib.import_module('native_decider_adapter_v3')
    names = {*native.SOURCES, 'scripts/baselines/prepare_source_native_campaign_v2.py',
             'scripts/baselines/prepare_source_native_campaign.py',
             'scripts/baselines/compile_native_source_test.py',
             'scripts/baselines/derive_source_test_main_native.py',
             'scripts/baselines/select_source_test_main_cohort.py'}
    paths = {ROOT / n for n in names} | {OWN, Path(scheduler.__file__).resolve()}
    return {str(p): sha(p) for p in sorted(paths)}


def native_args(compiled, index, policy, destination, smoke=False):
    args = [str(PYTHON), '-B', str(ROOT / 'scripts/baselines/native_decider_adapter_v3.py'),
        '--compiled', str(compiled), '--shard-index', str(index), '--policy', policy,
        '--out', str(destination), '--device', 'cuda:0', '--batch-rows', '2',
        '--batch-tokens', '16384', '--resume']
    if smoke:
        args.append('--allow-smoke')
    return args + ['--forbidden-path', str(ROOT / 'data')]


def source_mapping():
    return {key: {'policy': policy,
        'implementation': 'native_v2_reused' if policy == 'base' else 'native_v3',
        'shards': [{'index': i,
            'directory': str((OLD_OUT if policy == 'base' else OUT) / key / f'shard{i}'),
            'controller_stage_complete': str((OLD_EXECUTION if policy == 'base' else BASE / 'runs/campaign/source_native_execution_v3') /
                'stages' / f'infer_{key}_{i}' / 'COMPLETE.json')}
            for i in range(N_SHARDS)]} for key, policy in MODELS.items()}


def previous_failures(old_plan, state):
    require(state['plan_sha256'] == sha(OLD_PLAN), 'Old state does not belong to registered V2')
    result = []
    for key in ('sft4375', 'joint_rl4'):
        for index in range(N_SHARDS):
            name = f'infer_{key}_{index}'
            stage = state['stages'][name]
            require(stage['status'] == 'FAIL' and stage.get('attempts'), 'All eight repaired producers must be terminal FAIL')
            attempt = stage['attempts'][-1]
            require(attempt.get('exit_code_observed') is True and attempt.get('exit_code') != 0,
                    'Old failure was not actually observed')
            directory = OLD_OUT / key / f'shard{index}'
            prediction = directory / 'predictions.jsonl'
            require(not (directory / 'COMPLETE').exists() and (not prediction.exists() or prediction.stat().st_size == 0),
                    'Cannot classify nonempty/successful old prediction as zero-output guard failure')
            stage_dir = OLD_EXECUTION / 'stages' / name
            paths = [stage_dir / 'state.json', Path(attempt['log_path']), directory / 'run_config.json']
            log = Path(attempt['log_path']).read_text(errors='replace')
            require('PermissionError' in log and '/data/models/decider_2b_v8/config.json' in log,
                    'Old failure is not the declared PEFT config alias denial')
            result.append({'key': name, 'status': 'FAIL', 'n_prediction_rows': 0,
                'exit_code': attempt['exit_code'], 'process_identity': attempt['process_identity'],
                'evidence_sha256': {str(p): sha(p) for p in paths}})
    return result


def unchanged_forward_recipes(old_plan, new_plan):
    old = {s['key']: s for s in old_plan['stages']}
    count = 0
    for stage in new_plan['stages']:
        if stage['resource'] != 'gpu':
            continue
        old_stage = old[stage['key']]
        args = list(old_stage['argv'])
        require(Path(args[2]).name == 'native_decider_adapter_v2.py', 'Unexpected old adapter')
        args[2] = str(ROOT / 'scripts/baselines/native_decider_adapter_v3.py')
        args[args.index('--out') + 1] = stage['argv'][stage['argv'].index('--out') + 1]
        args.extend(['--forbidden-path', str(ROOT / 'data')])
        require(args == stage['argv'], 'Recovery changes native inputs/weights/batch/forward/T1 recipe')
        require(stage['workdir'] == old_stage['workdir'], 'Recovery changes working directory')
        count += 1
    require(count == 11, 'Recovery must use three validation smokes and eight adapter shards only')
    return {'status': 'PASS', 'gpu_stages': count, 'new_base_production_stages': 0,
        'allowed_differences': ['V3 exact-config-alias guard wrapper', 'new owned output paths',
                                'explicit identical ROOT/data denial in smoke and production'],
        'weights_data_option_order_forward_T1_batch_budget_unchanged': True}


def build_plan(sources):
    stages = []
    common = {'workdir': str(ROOT), 'env': {'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
        'TOKENIZERS_PARALLELISM': 'false', 'PYTHONDONTWRITEBYTECODE': '1',
        'FLASHINFER_WORKSPACE_BASE': str(BASE / 'cache/flashinfer_workspace'),
        'CUDA_CACHE_PATH': str(BASE / 'cache/cuda')}, 'max_retries': 0}
    def add(key, resource, argv, deps, ready, complete):
        stages.append({**common, 'key': key, 'resource': resource, 'argv': list(map(str, argv)),
            'dependencies': deps, 'ready_files': ready, 'complete_files': list(map(str, complete))})
    audit = OUT / 'registered_inputs'
    add('verify_registered_inputs', 'cpu', [PYTHON, '-B', OWN, 'verify-inputs'], [],
        [str(OUT / 'registration.json'), str(CPU_PROOF), str(COMPILED / 'COMPLETE.json')],
        [audit / 'COMPLETE.json'])
    for key, policy in MODELS.items():
        dest = OUT / 'smoke' / key
        add('smoke_' + key, 'gpu', native_args(COMPAT, 0, policy, dest, True), ['verify_registered_inputs'],
            [str(COMPAT / 'READY.json'), str(COMPAT / 'COMPLETE.json')], [dest / 'COMPLETE', dest / 'predictions.jsonl'])
    base_ready = []
    for row in source_mapping()['decider_v8_zero']['shards']:
        base_ready.extend([str(Path(row['directory']) / 'COMPLETE'), row['controller_stage_complete']])
    add('verify_reused_base', 'cpu', [PYTHON, '-B', OWN, 'verify-base'], ['verify_registered_inputs'],
        base_ready, [OUT / 'REUSED_BASE_COMPLETE.json'])
    production = []
    for key in ('sft4375', 'joint_rl4'):
        for i in range(N_SHARDS):
            dest = OUT / key / f'shard{i}'; name = f'infer_{key}_{i}'; production.append(name)
            add(name, 'gpu', native_args(COMPILED, i, MODELS[key], dest),
                ['verify_registered_inputs', *('smoke_' + k for k in MODELS)],
                [str(audit / 'COMPLETE.json')], [dest / 'COMPLETE', dest / 'predictions.jsonl'])
    add('seal_producer_mapping', 'cpu', [PYTHON, '-B', OWN, 'seal-mapping'],
        ['verify_reused_base', *production], [], [OUT / 'producer_mapping.json', OUT / 'COMPLETE.json'])
    payload = {'schema': scheduler.SCHEMA, 'source_root': str(ROOT), 'source_sha256': sources,
        'gpu_ids': [0, 3, 6, 7], 'stages': stages, 'protocol': {'schema': SCHEMA,
        'n_questions_per_model': TOTAL, 'compiled_shards': N_SHARDS, 'rows_per_shard': ROWS_PER_SHARD,
        'native_temperature': 1.0, 'calibration': 'none', 'old_failures_preserved': True,
        'producer_mapping_schema': MAPPING_SCHEMA, 'producer_mapping': source_mapping(),
        'cohort': str(COMPILED), 'validation_smoke': 'same fixed first3 validation rows per policy; explicit ROOT/data forbidden',
        'no_model_selection_or_tuning': True, 'no_GT_read': True,
        'scheduler': 'Existing V2 shared single-GPU flock on 0/3/6/7; no signals or new base production'}}
    scheduler.validate_plan(payload)
    return payload


def prepare():
    no_gt_guard()
    old_plan, state = read(OLD_PLAN), read(OLD_EXECUTION / 'status.json')
    failures = previous_failures(old_plan, state)
    native = importlib.import_module('native_decider_adapter_v3')
    proof = read(CPU_PROOF)
    require(sha(CPU_PROOF) == CPU_PROOF_SHA and proof['status'] == 'PASS'
            and proof['source_sha256'] == native.source_identity()
            and proof['real_peft_auto_config_query']['old_guard_rejected'] is True
            and proof['real_peft_auto_config_query']['exact_alias_guard_succeeded'] is True
            and proof['GT_filename_deny_has_priority'] is True and proof['no_gpu'] is True,
            'Actual same-source exact-alias CPU proof required')
    compat = read(COMPAT / 'READY.json')
    require(compat['n_questions'] == 3 and compat['production_result_eligible'] is False
            and compat['labels_read'] is False, 'Smoke must be exactly registered validation3')
    sources = source_pins(); plan = build_plan(sources)
    equality = unchanged_forward_recipes(old_plan, plan)
    inputs = [OLD_PLAN, CPU_PROOF, COMPAT / 'READY.json', COMPAT / 'COMPLETE.json',
              BASE / 'runs/native_config_alias_recovery/STOPPED_CPU_CONSUMERS.json',
              BASE / 'runs/native_config_alias_recovery/ADAPTER_ROOT_REVIEW.json',
              BASE / 'runs/source_native/cohort_audit_v2/audit.json', BASE / 'runs/source_native/cohort_audit_v2/COMPLETE.json',
              COMPILED / 'READY.json', COMPILED / 'COMPLETE.json']
    for i in range(N_SHARDS):
        inputs.extend([COMPILED / f'shard{i}' / 'READY.json', COMPILED / f'shard{i}' / 'COMPLETE.json'])
    registration = {'schema': SCHEMA + '_registration', 'status': 'PASS', 'models': MODELS,
        'plan': str(PLAN), 'native_source_sha256': native.source_identity(),
        'previous_failures': failures, 'recipe_equality': equality,
        'old_running_base_work_preserved': True, 'prediction_mapping': source_mapping(),
        'source_sha256': sources, 'input_evidence_sha256': {str(p): sha(p) for p in inputs},
        'no_performance_or_GT_used': True, 'gpu_started': False}
    locked_json(OUT / 'registration.json', registration)
    plan['protocol']['registration'] = pin(OUT / 'registration.json')
    plan['stages'][0]['ready_files'] = [pin(OUT / 'registration.json'), pin(CPU_PROOF), pin(COMPILED / 'COMPLETE.json')]
    locked_json(PLAN, plan)
    seal = {'schema': SCHEMA, 'status': 'PASS', 'plan_sha256': sha(PLAN), 'n_stages': 14,
        'n_gpu_stages': 11, 'n_cpu_stages': 3, 'registration_sha256': sha(OUT / 'registration.json'),
        'source_sha256': sources, 'gpu_started': False}
    locked_json(PLAN.with_suffix('.COMPLETE.json'), seal)
    return seal


def verify_inputs():
    no_gt_guard(); reg = read(OUT / 'registration.json')
    require(reg['status'] == 'PASS' and reg['prediction_mapping'] == source_mapping(), 'Registered producer mapping changed')
    for p, h in {**reg['source_sha256'], **reg['input_evidence_sha256']}.items():
        require(sha(p) == h, 'Changed registered recovery evidence: ' + p)
    old = read(BASE / 'runs/source_native/cohort_audit_v2/audit.json')
    seal = read(BASE / 'runs/source_native/cohort_audit_v2/COMPLETE.json')
    require(old['status'] == 'PASS' and old['n_rows'] == TOTAL and old['test_labels_read'] is False
            and seal['audit_sha256'] == sha(BASE / 'runs/source_native/cohort_audit_v2/audit.json'),
            'Original complete input-only cohort proof changed')
    for path, h in old['evidence_sha256'].items():
        require(sha(path) == h, 'Original compiler metadata changed')
    result = {'schema': SCHEMA + '_inputs', 'status': 'PASS', 'n_rows': TOTAL,
              'registration_sha256': sha(OUT / 'registration.json'), 'test_labels_read': False}
    locked_json(OUT / 'registered_inputs/COMPLETE.json', result)
    return result


def verify_aliases(recorded, expected):
    """Compare runtime helper proof with CPU evidence by fixed semantics."""
    require(set(recorded) == set(expected) == {'sft4375', 'joint_rl4'}, 'Wrong exact alias policy coverage')
    normalized = {}
    keys = {'adapter_config', 'adapter_config_sha256', 'canonical_base_config',
            'legacy_base_config', 'config_sha256', 'scope'}
    for policy in sorted(expected):
        actual, cpu = recorded[policy], expected[policy]
        require(set(actual) == keys and actual['scope'] == 'exact config metadata only; no parent directory permission',
                'Unexpected runtime alias proof shape/scope')
        require(actual['config_sha256'] == cpu['legacy_sha256'] == cpu['resolved_sha256'] == BASE_CONFIG_SHA,
                'Alias/canonical SHA differs from pinned base config')
        pairs = [('adapter_config', 'adapter_config'), ('canonical_base_config', 'resolved_config_path'),
                 ('legacy_base_config', 'legacy_config_path')]
        for runtime_key, cpu_key in pairs:
            require(Path(actual[runtime_key]).resolve() == Path(cpu[cpu_key]).resolve(),
                    'Exact alias/config metadata path differs')
        require(actual['adapter_config_sha256'] == cpu['adapter_config_sha256']
                and sha(actual['adapter_config']) == cpu['adapter_config_sha256']
                and sha(actual['canonical_base_config']) == BASE_CONFIG_SHA
                and sha(actual['legacy_base_config']) == BASE_CONFIG_SHA,
                'Actual alias/adapter/canonical config payload changed')
        normalized[policy] = {k: actual[k] for k in sorted(keys)}
    return normalized


def verify_producer(directory, controller_marker, index, policy, *, smoke=False):
    directory, controller_marker = Path(directory), Path(controller_marker)
    expected_rows, compiled = (3, COMPAT) if smoke else (ROWS_PER_SHARD, COMPILED)
    cfg, seal, stage = read(directory / 'run_config.json'), read(directory / 'COMPLETE'), read(controller_marker)
    require(stage['status'] == 'PASS' and stage['attempt']['exit_code'] == 0
            and stage['attempt']['exit_code_observed'] is True, 'Producer has no observed exit0')
    plan_path = OLD_PLAN if policy == 'base' and not smoke else PLAN
    key = next(k for k, p in MODELS.items() if p == policy)
    stage_key = 'smoke_' + key if smoke else f'infer_{key}_{index}'
    specification = next(s for s in read(plan_path)['stages'] if s['key'] == stage_key)
    require(stage['key'] == stage_key and stage['plan_sha256'] == sha(plan_path)
            and stage['stage_sha256'] == digest(specification)
            and stage['attempt']['argv'] == specification['argv']
            and Path(specification['argv'][specification['argv'].index('--out') + 1]) == directory,
            'Producer stage/argv does not belong to exact registered plan')
    require(seal['status'] == 'PASS' and seal['n_rows'] == expected_rows and seal['n_failures'] == 0
            and seal['test_labels_read'] is False and seal['production_result_eligible'] is (not smoke),
            'Producer is incomplete or not eligible')
    for name, h in seal['files_sha256'].items():
        require(Path(name).name == name and sha(directory / name) == h, 'Producer payload checksum changed')
    for path, item in stage['files_sha256'].items():
        require(sha(path) == item['sha256'] and Path(path).stat().st_size == item['bytes'], 'Controller payload seal changed')
    require(seal['config_sha256'] == digest(cfg) and cfg['policy'] == policy
            and cfg['temperature'] == 1.0 and cfg['calibration'] == 'none'
            and cfg['forward_fields'] == FORWARD and cfg['constant_structural_gold'] == 0
            and cfg['test_labels_read'] is False and cfg['batch_rows'] == 2 and cfg['batch_tokens'] == 16384,
            'Producer changes native forward/probability recipe')
    model = {'policy': policy, 'base_model_sha256': BASE_SHA, 'adapter_sha256': ADAPTER_SHAS[policy]}
    require(cfg['model'] == model and cfg['base']['files_sha256']['model.safetensors'] == BASE_SHA,
            'Wrong fixed base/adapter policy identity')
    new_source = policy != 'base' or smoke
    expected_sources = RUNTIME_V2 | ({'scripts/baselines/native_decider_adapter_v3.py'} if new_source else set())
    require(set(cfg['source_sha256']) == expected_sources, 'Missing or unexpected runtime source identity')
    for name, expected in cfg['source_sha256'].items():
        require(read(plan_path)['source_sha256'][str(ROOT / name)] == expected and sha(ROOT / name) == expected,
                'Producer source closure differs from exact registered implementation')
    if policy == 'base':
        require(cfg['adapter'] is None, 'Base policy has an adapter')
        require(cfg['schema'].startswith('native_decider_input_only_usersim_v3' if smoke else 'native_decider_input_only_usersim_v2'),
                'Base smoke/reuse implementation differs')
    else:
        require(cfg['adapter']['n_lora_tensors'] == 372 and cfg['adapter']['files_sha256']['adapter_model.safetensors'] == ADAPTER_SHAS[policy]
                and cfg['schema'].startswith('native_decider_input_only_usersim_v3'), 'New adapter identity/schema differs')
    if new_source:
        require(str(ROOT / 'data') in cfg['guard_forbidden_paths'], 'V3 loses the production ROOT/data guard')
        aliases = verify_aliases(cfg['peft_legacy_base_config_aliases'], read(CPU_PROOF)['exact_aliases'])
        for entry in aliases.values():
            require(cfg['guard_approved_exact_files_sha256'][entry['legacy_base_config']] == BASE_CONFIG_SHA
                    and str(Path(entry['legacy_base_config']).parent) not in cfg['guard_approved_exact_files_sha256'],
                    'V3 alias is not an exact config-only approval')
    inp = cfg['input']; require(inp['shard_index'] == index and inp['assigned_rows'] == expected_rows
            and inp['cohort_rows'] == (3 if smoke else TOTAL) and inp['compiled_root'] == str(compiled)
            and inp['root_ready_sha256'] == sha(compiled / 'READY.json')
            and inp['root_complete_sha256'] == sha(compiled / 'COMPLETE.json')
            and inp['shard_ready_sha256'] == sha(compiled / f'shard{index}/READY.json'), 'Wrong compiled cohort/shard')
    meta_file = compiled / f'shard{index}/uids.jsonl'
    require(sha(meta_file) == inp['payloads']['uids.jsonl']['sha256'], 'Changed compiled UID metadata')
    metas = [json.loads(line) for line in meta_file.open()]
    rows = [json.loads(line) for line in (directory / 'predictions.jsonl').open()]
    require(len(metas) == len(rows) == expected_rows and len({m['row_uid'] for m in metas}) == expected_rows,
            'Wrong full UID denominator')
    require(digest([m['row_uid'] for m in metas]) == inp['assigned_uids_sha256'] == seal['assigned_uids_sha256'], 'UID sequence differs')
    for p, m in zip(rows, metas):
        require(p['record_sha256'] == digest({k: v for k, v in p.items() if k != 'record_sha256'})
                and p['row_uid'] == m['row_uid'] and p['input_row_sha256'] == m['input_row_sha256']
                and p['config_sha256'] == digest(cfg) and p['model'] == model and p['status'] == 'success'
                and p['source_row_index'] == m['source_row_index']
                and p['context_audit']['native_input_ids_sha256'] == m['native_input_ids_sha256'], 'UID/record/native identity differs')
        probs, logp, logits = p['probabilities'], p['log_probabilities'], p['logits']
        require(len(probs) == len(logp) == len(logits) == m['n_options'] and all(math.isfinite(v) for v in probs + logp + logits), 'Invalid complete K scores')
        require(all(0 <= v <= 1 for v in probs) and abs(math.fsum(probs) - 1) < 1e-5
                and all(abs(math.exp(l) - v) < 2e-6 for l, v in zip(logp, probs))
                and p['prediction_index'] == max(range(len(logits)), key=logits.__getitem__), 'Probability/logp/argmax differs')
        z = max(logits); norm = z + math.log(sum(math.exp(v-z) for v in logits))
        require(all(abs(l - (v-norm)) < 1e-5 for l, v in zip(logp, logits)), 'Raw T1 log-softmax differs')
    return {'index': index, 'directory': str(directory), 'controller_stage_complete': str(controller_marker),
        'n_rows': expected_rows, 'assigned_uids_sha256': inp['assigned_uids_sha256'],
        'source_implementation_schema': cfg['schema'], 'model': model,
        'complete_sha256': sha(directory / 'COMPLETE'),
        'producer_complete_sha256': sha(directory / 'COMPLETE'), 'controller_complete_sha256': sha(controller_marker),
        'prediction_sha256': sha(directory / 'predictions.jsonl'), 'config_sha256': sha(directory / 'run_config.json')}


def verify_base():
    no_gt_guard(); spec = source_mapping()['decider_v8_zero']
    rows = [verify_producer(x['directory'], x['controller_stage_complete'], x['index'], 'base') for x in spec['shards']]
    result = {'schema': SCHEMA + '_reused_base', 'status': 'PASS', 'n_rows': TOTAL,
        'policy': 'base', 'implementation': 'native_v2_reused', 'shards': rows, 'test_labels_read': False}
    locked_json(OUT / 'REUSED_BASE_COMPLETE.json', result)
    return result


def seal_mapping():
    no_gt_guard(); models = {}
    smoke_proofs = {}
    for key, policy in MODELS.items():
        smoke_proofs[key] = verify_producer(OUT / 'smoke' / key,
            BASE / 'runs/campaign/source_native_execution_v3/stages' / ('smoke_' + key) / 'COMPLETE.json',
            0, policy, smoke=True)
    for key, spec in source_mapping().items():
        models[key] = {**spec, 'n_rows': TOTAL, 'shards': [verify_producer(x['directory'],
            x['controller_stage_complete'], x['index'], spec['policy']) for x in spec['shards']]}
    result = {'schema': MAPPING_SCHEMA, 'status': 'PASS', 'n_questions_per_model': TOTAL,
        'models': models, 'source_sha256': read(PLAN)['source_sha256'], 'plan_sha256': sha(PLAN),
        'registration_sha256': sha(OUT / 'registration.json'), 'test_labels_read': False,
        'new_smokes_same_ROOT_data_guard': smoke_proofs,
        'same_compiled_UID_native_options_T1_recipe': True, 'old_V2_failures_not_relabelled': True}
    locked_json(OUT / 'producer_mapping.json', result)
    seal = {'schema': MAPPING_SCHEMA, 'status': 'PASS', 'n_questions_per_model': TOTAL,
        'files_sha256': {'producer_mapping.json': sha(OUT / 'producer_mapping.json'),
                        'REUSED_BASE_COMPLETE.json': sha(OUT / 'REUSED_BASE_COMPLETE.json')},
        'mapping_sha256': sha(OUT / 'producer_mapping.json'), 'test_labels_read': False}
    locked_json(OUT / 'COMPLETE.json', seal)
    return seal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'verify-inputs', 'verify-base', 'seal-mapping'])
    args = parser.parse_args()
    result = {'prepare': prepare, 'verify-inputs': verify_inputs, 'verify-base': verify_base,
              'seal-mapping': seal_mapping}[args.mode]()
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
