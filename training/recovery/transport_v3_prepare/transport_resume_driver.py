#!/usr/bin/env python3
"""CPU-only prototype of an explicitly versioned hardware continuation.

There is deliberately no training CLI. Original trainer arithmetic/main remain
unmodified. A future reviewed GPU-smoke release is required before production.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
from datetime import datetime

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[1]
PROJECT = CAMPAIGN / 'project'
TRAINER_PATH = PROJECT / 'scripts/train_decider_component_ablation.py'
TRAINER_SHA = '43e2d40b910ac763c7d0032b9c6a4b4102274318b684885c45a77a4803575cf3'
SCHEMA = 'decider_component_hardware_continuation_cpu_prototype_v3'
ALLOWED_OPERATIONAL_KEYS = ('out', 'physical_gpus', 'transport_execution')


def require(value, message):
    if not value: raise ValueError(message)
def read(path): return json.loads(Path(path).read_text())
def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2 ** 20), b''): digest.update(block)
    return digest.hexdigest()
def fingerprint(value): return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n'); tmp.replace(path)
def now(): return datetime.now().astimezone().isoformat()


def load_trainer():
    require(sha(TRAINER_PATH) == TRAINER_SHA, 'Frozen trainer source differs')
    sys.path[:0] = [str(PROJECT / p) for p in ('scripts', 'src', 'vendor/decider')]
    return importlib.import_module('train_decider_component_ablation')


def scientific_projection(config):
    return {key: value for key, value in config.items() if key not in ALLOWED_OPERATIONAL_KEYS}


def tree_manifest(root):
    root = Path(root); result = {}
    for path in sorted(root.rglob('*')):
        relative = str(path.relative_to(root))
        if path.is_symlink(): result[relative] = {'symlink': os.readlink(path)}
        elif path.is_file(): result[relative] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
        elif path.is_dir(): result[relative] = {'directory': True}
        else: raise ValueError('Unexpected checkpoint member: ' + str(path))
    return result


def build_cpu_fixture_plan(origin, target_out, target_bindings):
    """Hypothetical target labels are fixtures, not observed GPU assignments."""
    trainer = load_trainer(); origin = Path(origin).resolve(); target_out = Path(target_out).resolve()
    proof = trainer.validate_checkpoint(origin, require_production=True)
    cfg = proof['config']
    require(cfg['world_size'] == 2 and cfg['global_batch'] == 48, 'Prototype retains exact two-rank/global48 topology')
    require(len(target_bindings) == 2 and len({b['index'] for b in target_bindings}) == 2
        and len({b['uuid'] for b in target_bindings}) == 2
        and all(type(b['index']) is int and b['index'] >= 0 and b['uuid'].startswith('GPU-') for b in target_bindings),
        'Two distinct explicit target binding fixtures are required')
    require(target_out != Path(cfg['out']).resolve() and not target_out.exists(), 'A new independent continuation root is required')
    require(origin not in target_out.parents and target_out not in origin.parents, 'Continuation must not overlap the immutable origin checkpoint')
    return {'schema': SCHEMA, 'created_at': now(), 'CPU_fixture_only': True,
        'training_execution_enabled': False, 'driver_source_sha256': sha(__file__),
        'original_trainer_source_sha256': TRAINER_SHA,
        'comparison_allowlist': list(ALLOWED_OPERATIONAL_KEYS),
        'origin': {'checkpoint': str(origin), 'checkpoint_complete_sha256': sha(origin / 'COMPLETE'),
            'config_sha256': sha(origin / 'run_config.json'), 'config_content_sha256': fingerprint(cfg),
            'trainer_state_sha256': sha(origin / 'trainer_state.pt'),
            'adapter_sha256': sha(origin / 'adapter_model.safetensors'), 'progress': proof['progress'],
            'checkpoint_tree_manifest': tree_manifest(origin)},
        'target': {'out': str(target_out), 'physical_gpus': [b['index'] for b in target_bindings],
            'rank_to_UUID_fixture': target_bindings, 'binding_observed_on_hardware': False},
        'scientific_projection_sha256': fingerprint(scientific_projection(cfg)),
        'state_transfer': 'Full adapter, Adam, scheduler, progress and logical-rank RNG; no reset',
        'pending_before_production': ['independent review', 'real fresh NVML+CUDA UUID binding',
            'real GPU two-rank resume/load/RNG/backward smoke', 'lineage-aware evaluator and executor integration']}


def validate_plan(plan):
    require(set(plan) == {'schema', 'created_at', 'CPU_fixture_only', 'training_execution_enabled',
        'driver_source_sha256', 'original_trainer_source_sha256', 'comparison_allowlist', 'origin', 'target',
        'scientific_projection_sha256', 'state_transfer', 'pending_before_production'}, 'Undeclared transport plan field')
    require(plan.get('schema') == SCHEMA and plan.get('CPU_fixture_only') is True
        and plan.get('training_execution_enabled') is False, 'Only the explicitly nonproduction CPU prototype is implemented')
    require(plan['driver_source_sha256'] == sha(__file__) and plan['original_trainer_source_sha256'] == TRAINER_SHA,
            'Continuation driver/source identity differs')
    require(plan['comparison_allowlist'] == list(ALLOWED_OPERATIONAL_KEYS), 'Operational comparison allowlist differs')
    origin = Path(plan['origin']['checkpoint']); cfg = read(origin / 'run_config.json')
    for name, key in [('COMPLETE', 'checkpoint_complete_sha256'), ('run_config.json', 'config_sha256'),
                      ('trainer_state.pt', 'trainer_state_sha256'), ('adapter_model.safetensors', 'adapter_sha256')]:
        require(sha(origin / name) == plan['origin'][key], 'Bound immutable origin differs: ' + name)
    require(fingerprint(cfg) == plan['origin']['config_content_sha256']
        and fingerprint(scientific_projection(cfg)) == plan['scientific_projection_sha256'], 'Origin config/projection differs')
    require(read(origin / 'progress.json') == plan['origin']['progress'], 'Origin progress differs')
    require(cfg['world_size'] == 2 and cfg['global_batch'] == 48, 'World size/global batch must not migrate')
    target = plan['target']; bindings = target['rank_to_UUID_fixture']
    require(set(target) == {'out', 'physical_gpus', 'rank_to_UUID_fixture', 'binding_observed_on_hardware'}
        and all(set(binding) == {'index', 'uuid'} for binding in bindings), 'Undeclared target transport field')
    require(len(bindings) == 2 and target['physical_gpus'] == [b['index'] for b in bindings]
        and len(set(target['physical_gpus'])) == 2 and all(type(i) is int and i >= 0 for i in target['physical_gpus'])
        and len({b['uuid'] for b in bindings}) == 2 and all(re.fullmatch('GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', b['uuid']) for b in bindings)
        and target.get('binding_observed_on_hardware') is False, 'Explicit two-rank target fixture identity differs')
    out = Path(target['out']); old_out = Path(cfg['out'])
    require(out.is_absolute() and out.resolve() == out and out != old_out and old_out not in out.parents
        and out not in old_out.parents, 'Target must be an independent, truthful output root')
    return cfg


def arguments_from_origin(config, target_out, adopted):
    trainer = load_trainer()
    argv = []
    for name in ('model', 'model_lock', 'init_adapter', 'data', 'ablation'):
        argv += ['--' + name.replace('_', '-'), str(config[name])]
    argv += ['--out', str(target_out), '--resume', str(adopted)]
    for name in ('world_size', 'epochs', 'global_batch', 'micro_max_rows', 'micro_max_tokens', 'max_length',
                 'lr', 'warmup', 'seed', 'arm', 'rho', 'reward_scale', 'tiger_temperature', 'extra_kl',
                 'natural_sample_weight', 'injected_sample_weight', 'save_every', 'log_every'):
        argv += ['--' + name.replace('_', '-'), str(config[name])]
    if config['smoke']: argv += ['--smoke']
    return trainer.parse_args(argv)


def transport_metadata(plan):
    return {'schema': SCHEMA, 'mode': 'CPU_fixture_not_GPU_execution',
        'CPU_fixture_only': True, 'production_eligible': False, 'driver_source_sha256': sha(__file__),
        'plan_content_sha256': fingerprint(plan), 'origin': copy.deepcopy(plan['origin']),
        'target': copy.deepcopy(plan['target']), 'comparison_allowlist': list(ALLOWED_OPERATIONAL_KEYS),
        'observed_real_CUDA_VISIBLE_DEVICES': '',
        'logical_rank_mapping_preserved': True, 'original_main_and_math_unchanged': True,
        'scientific_projection_sha256': plan['scientific_projection_sha256']}


def expected_fixture_config(plan):
    """Pure sealed-lineage comparison, independent of evaluation CVD/rank count."""
    origin = validate_plan(plan); result = copy.deepcopy(origin)
    result.update(out=plan['target']['out'], physical_gpus=copy.deepcopy(plan['target']['physical_gpus']),
                  transport_execution=transport_metadata(plan))
    return result


def prepare_fixture_config(plan):
    """Run the real prepare with an explicitly mocked label reader only.

    This method cannot execute training. Hardware labels0/1 here are fixtures;
    empty real CVD and false CUDA initialization are recorded in the metadata.
    A production revision must call the unmocked label reader and bind a real
    admission/UUID proof before accepting the new config.
    """
    cfg = validate_plan(plan); trainer = load_trainer()
    require(os.environ.get('CUDA_VISIBLE_DEVICES', '') == '' and not trainer.torch.cuda.is_initialized(),
            'CPU fixture preparation requires empty real CVD and no initialized CUDA')
    target_out = Path(plan['target']['out']); adopted = target_out / 'checkpoints' / Path(plan['origin']['checkpoint']).name
    args = arguments_from_origin(cfg, target_out, adopted)
    reader = trainer.visible_device_labels
    trainer.visible_device_labels = lambda: list(plan['target']['physical_gpus'])
    try: current = trainer.prepare(args)
    finally: trainer.visible_device_labels = reader
    current['transport_execution'] = transport_metadata(plan)
    require(fingerprint(scientific_projection(current)) == plan['scientific_projection_sha256'],
            'An undeclared scientific/recipe/package/data/source field changed during prepare')
    require(current['physical_gpus'] == plan['target']['physical_gpus']
        and current['out'] == plan['target']['out'], 'Prepared target operational fields differ')
    return current


class ContinuationComparison:
    """Only this exact origin and this exact prepared target may compare."""
    def __init__(self, plan, target_config):
        self.origin = validate_plan(plan); self.target = copy.deepcopy(target_config); self.plan = copy.deepcopy(plan)
        require(self.target == expected_fixture_config(plan), 'Target config differs from the exact source-bound continuation')

    def __call__(self, saved, current):
        require(current == self.target, 'Current config differs from this exact versioned continuation')
        if saved == current: return
        require(saved == self.origin, 'Saved config is neither the bound origin nor the exact current segment')
        differences = {key for key in saved.keys() | current.keys() if saved.get(key) != current.get(key)}
        require(differences <= set(ALLOWED_OPERATIONAL_KEYS), 'Unlisted config difference: ' + ','.join(sorted(differences)))
        require(scientific_projection(saved) == scientific_projection(current), 'Scientific configs must be bit-exact dictionaries')
        require(current['world_size'] == saved['world_size'] == 2 and current['global_batch'] == saved['global_batch'] == 48,
                'Logical topology/global batch changed')


class ParentProxy:
    def __init__(self, original, comparison): self._original = original; self._comparison = comparison
    def __getattr__(self, name):
        if name == 'frozen_config': return self._comparison
        return getattr(self._original, name)


@contextmanager
def comparison_driver(plan, current):
    """Temporary in-process proxy; original files and math function objects stay intact."""
    trainer = load_trainer(); parent = trainer.parent; prepare = trainer.prepare
    comparison = ContinuationComparison(plan, current)
    def transport_prepare(args):
        base = prepare(args)
        expected = {key: value for key, value in current.items() if key != 'transport_execution'}
        require(base == expected, 'Actual unmodified prepare differs from the exact target config/visible devices')
        return {**base, 'transport_execution': copy.deepcopy(current['transport_execution'])}
    trainer.parent = ParentProxy(parent, comparison)
    trainer.prepare = transport_prepare
    try: yield trainer
    finally: trainer.parent = parent; trainer.prepare = prepare


def bootstrap_fixture_root(plan, current):
    """Adopt historical input bytes; never fabricate a newly trained checkpoint."""
    comparison = ContinuationComparison(plan, current); origin_cfg = comparison.origin
    trainer = load_trainer(); out = Path(plan['target']['out']); origin = Path(plan['origin']['checkpoint'])
    require(not out.exists(), 'Refuse to overwrite any existing continuation root')
    out.mkdir(parents=True)
    adopted = out / 'checkpoints' / origin.name; adopted.parent.mkdir()
    shutil.copytree(origin, adopted, symlinks=True)
    require(tree_manifest(adopted) == plan['origin']['checkpoint_tree_manifest'], 'Adopted historical tree differs')
    atomic(out / 'run_config.json', current)
    transport_archive = out / 'transport_provenance'; transport_archive.mkdir()
    shutil.copyfile(__file__, transport_archive / 'transport_resume_driver.py')
    atomic(transport_archive / 'plan.json', plan)
    atomic(transport_archive / 'target_config.json', current)
    atomic(transport_archive / 'COMPLETE.json', {'schema': SCHEMA, 'status': 'PASS_CPU_PROVENANCE_ARCHIVE',
        'fixture_only': True, 'not_a_training_result': True,
        'files_sha256': {name: sha(transport_archive / name) for name in
            ('transport_resume_driver.py', 'plan.json', 'target_config.json')},
        'plan_content_sha256': fingerprint(plan), 'driver_source_sha256': sha(__file__)})
    for name, expected in current['source_sha256'].items():
        source = PROJECT / name; require(sha(source) == expected, 'Frozen source differs')
        target = out / 'provenance' / name; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
    (out / 'latest_checkpoint.txt').write_text(str(adopted) + '\n')
    with comparison_driver(plan, current):
        proof = trainer.validate_checkpoint(adopted, current, require_production=False)
    saved = trainer.torch.load(adopted / 'trainer_state.pt', map_location='cpu', weights_only=False)
    comparison(saved['config'], current)
    require(saved['progress'] == proof['progress'] and len(saved['rng_by_rank']) == 2, 'Adopted state cursor/rank coverage differs')
    result = {'status': 'PASS_CPU_FIXTURE_BOOTSTRAP_NOT_TRAINING', 'at': now(),
        'driver_source_sha256': sha(__file__), 'target_config_sha256': sha(out / 'run_config.json'),
        'origin_config_sha256': sha(origin / 'run_config.json'), 'origin_complete_sha256': sha(origin / 'COMPLETE'),
        'adopted_checkpoint': str(adopted), 'adopted_checkpoint_complete_sha256': sha(adopted / 'COMPLETE'),
        'adopted_input_only_not_new_model': True, 'fixture_only': True, 'training_started': False,
        'CUDA_initialized': trainer.torch.cuda.is_initialized(), 'original_cursor': proof['progress'],
        'state_digests': {key: trainer.state_digest(saved[key]) for key in ('optimizer', 'scheduler', 'progress', 'rng_by_rank')},
        'changed_config_keys': sorted(key for key in origin_cfg.keys() | current.keys() if origin_cfg.get(key) != current.get(key))}
    atomic(out / 'TRANSPORT_BOOTSTRAP_CPU_FIXTURE.json', result)
    return result


def validate_transport_config(config, plan, *, require_production=True):
    expected = expected_fixture_config(plan)
    require(config == expected, 'Transport config is not the exact plan/source-bound target')
    if require_production:
        raise ValueError('CPU prototype/fixture is never a production or paper result; real GPU smoke/release pending')
    load_trainer().verify_run_identity(config)
    return {'status': 'PASS_CPU_FIXTURE_IDENTITY_ONLY', 'production_eligible': False}


def assert_numerical_functions_unchanged(plan, current):
    trainer = load_trainer(); original_parent = trainer.parent
    functions = {key: getattr(trainer, key) for key in ('main', 'save_checkpoint', 'scheduler_for', 'batch_partition',
        'capture_rng', 'restore_rng', 'paired_policy_reference_logits', 'sample_weights_from_labels')}
    with comparison_driver(plan, current):
        require(all(getattr(trainer, key) is value for key, value in functions.items()), 'Numerical function identity changed')
        for key in ('objective_loss', 'load_fixed_reference', 'verify_loaded_adapter', 'cache_aligned_tiger_scores', 'aligned_tiger_scores'):
            require(getattr(trainer.parent, key) is getattr(original_parent, key), 'Parent numerical function changed: ' + key)
    return {'status': 'PASS_ORIGINAL_MAIN_AND_NUMERICAL_FUNCTION_IDENTITIES', 'function_names': list(functions),
            'parent_proxy_only_override': 'frozen_config', 'prepare_wrapper': 'Append exact transport_execution only after unmodified prepare/actual labels match'}


def audit_real_cpu_state(plan, current, adopted):
    """Restore the real2590 Adam/scheduler and compare a synthetic CPU update.

    This does not load the2B backbone or replay a real training batch. Parameter
    shapes/dtypes come from the real Adam moments; four deterministic synthetic
    gradients exercise the exact restored optimizer/scheduler in two copies.
    CUDA RNG bytes are preserved/fingerprinted but never restored on a CPU run.
    """
    import random
    import numpy as np
    trainer = load_trainer(); torch = trainer.torch
    from decider_usersim.sidreasoner_domain_rl import capture_cpu_rng, restore_cpu_rng
    require(not torch.cuda.is_initialized() and os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'CPU-only state audit required')
    saved = torch.load(Path(adopted) / 'trainer_state.pt', map_location='cpu', weights_only=False)
    comparison = ContinuationComparison(plan, current); comparison(saved['config'], current)
    trainer.parent.frozen_config(saved['config'], comparison.origin)
    require(saved['progress'] == plan['origin']['progress'] and len(saved['rng_by_rank']) == 2, 'Real progress/rank coverage differs')
    before = {key: trainer.state_digest(saved[key]) for key in ('optimizer', 'scheduler', 'progress', 'rng_by_rank')}
    copies = []
    for cfg in (comparison.origin, current):
        group = saved['optimizer']['param_groups']
        require(len(group) == 1 and len(group[0]['params']) == 372, 'Expected the exact372 LoRA optimizer tensors')
        params = [torch.nn.Parameter(torch.zeros_like(saved['optimizer']['state'][index]['exp_avg']))
                  for index in group[0]['params']]
        optimizer = torch.optim.AdamW(params, lr=cfg['lr'], betas=tuple(cfg['betas']), weight_decay=cfg['weight_decay'])
        scheduler = trainer.scheduler_for(optimizer, cfg, saved['progress']['lr_phase'])
        optimizer.load_state_dict(copy.deepcopy(saved['optimizer'])); scheduler.load_state_dict(copy.deepcopy(saved['scheduler']))
        require(trainer.state_digest(optimizer.state_dict()) == before['optimizer']
            and trainer.state_digest(scheduler.state_dict()) == before['scheduler'], 'Real Adam/scheduler restoration differs')
        for parameter in params[:4]: parameter.grad = torch.full_like(parameter, .001)
        optimizer.step(); scheduler.step()
        copies.append({'optimizer': trainer.state_digest(optimizer.state_dict()),
            'scheduler': trainer.state_digest(scheduler.state_dict()), 'parameters': trainer.state_digest(params)})
    require(copies[0] == copies[1], 'Synthetic next-update control and transport states differ')
    cpu_outer = capture_cpu_rng(); rng_proofs = []
    try:
        for rank, rng in enumerate(saved['rng_by_rank']):
            observations = []
            for _ in range(2):
                restore_cpu_rng(rng)
                observations.append(trainer.state_digest({'python': random.random(), 'numpy': np.random.random(), 'torch': torch.rand(8)}))
            require(observations[0] == observations[1], 'Logical-rank CPU RNG restoration differs')
            rng_proofs.append({'logical_rank': rank, 'CPU_next_draws_equal': True,
                'complete_rng_sha256': trainer.state_digest(rng),
                'opaque_CUDA_rng_sha256': trainer.state_digest(rng['cuda']), 'CUDA_rng_restored': False})
    finally: restore_cpu_rng(cpu_outer)
    require(before == {key: trainer.state_digest(saved[key]) for key in before}, 'Audit mutated the loaded origin state')
    return {'status': 'PASS_REAL2590_STATE_CPU_RESTORE_AND_SYNTHETIC_UPDATE_CONTROL',
        'origin_state_sha256': sha(Path(adopted) / 'trainer_state.pt'), 'progress': saved['progress'],
        'state_digests_before': before, 'control_after': copies[0], 'transport_after': copies[1],
        'rank_rng': rng_proofs, 'CUDA_initialized': torch.cuda.is_initialized(), 'GPU_queries': 0,
        'full_model_or_training_batch_replayed': False, 'synthetic_gradients_only': True,
        'production_or_paper_result': False, 'real_GPU_resume_smoke_pending': True}


def main(argv=None):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare-cpu-fixture', 'audit'))
    parser.add_argument('--origin'); parser.add_argument('--target-out'); parser.add_argument('--plan', required=True)
    parser.add_argument('--fixture-gpu', action='append', help='Hypothetical INDEX=GPU-UUID, not an actual resource claim')
    args = parser.parse_args(argv)
    if args.action == 'prepare-cpu-fixture':
        require(args.origin and args.target_out and args.fixture_gpu, 'CPU fixture needs origin, independent target and two mocked bindings')
        bindings = []
        for item in args.fixture_gpu:
            index, uuid = item.split('=', 1); bindings.append({'index': int(index), 'uuid': uuid})
        plan = build_cpu_fixture_plan(args.origin, args.target_out, bindings)
        require(not Path(args.plan).exists(), 'Refuse to overwrite a sealed prototype plan')
        atomic(args.plan, plan)
        current = prepare_fixture_config(plan)
        result = bootstrap_fixture_root(plan, current)
    else:
        plan = read(args.plan); current = prepare_fixture_config(plan)
        result = assert_numerical_functions_unchanged(plan, current)
        validate_transport_config(current, plan, require_production=False)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__': main()
