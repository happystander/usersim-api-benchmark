#!/usr/bin/env python3
"""Queue three-epoch rank-conditioned per-domain RL and natural Top-10 evaluation.

This controller imports only the Python standard library. Preparation and
metrics run with an empty CUDA_VISIBLE_DEVICES; GPU children are created only
after a compute-process/memory/utilization probe, a per-GPU flock, and a second
probe. A domain keeps its assigned physical GPU through three epochs and all twenty-four fixed A/B/C natural-candidate evaluations. No old Amazon RL adapter is trained here. The frozen SFT4375 reference
anchors exact categorical KL(policy || reference) with coefficient 0.001.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'sidreasoner_domain_rl_rank_curriculum_queue_v6'
OBJECTIVE_REVISION = 'rank_full_train_natural1_injected0p1_v1'
CURRICULUM_REVISION = 'rank_hint_abc_curriculum_v1'
SAMPLE_WEIGHTING = {
    'natural': 1.0, 'injected': 0.1,
    'normalization': 'sum_weights_per_global_optimizer_batch',
    'applies_to': ['expected_reward_loss', 'ce', 'kl'],
    'assignment': 'sealed_training_label_gt_injected',
}
VARIANTS = ('A', 'B', 'C')
CURRICULUM = {'1': {'A': .8, 'B': .1, 'C': .1}, '2': {'A': .4, 'B': .3, 'C': .3}, '3': {'A': 0., 'B': .3, 'C': .7}}
EPOCHS = (1, 2, 3)
EVALUATED_EPOCHS = (0, *EPOCHS)
AUTHORIZED_GPU = {'index': 0, 'uuid': 'GPU-644ed116-6b33-e282-7b22-4d70f4c1ab2c'}
RANK_PROVENANCE = {
    'rank_hint_gt_blind': True,
    'rendered_retrieval_scores': False,
    'rank_hint_template': ' | TIGER retrieval rank: {rank} of {k}',
    'rank_signal_source': 'selected_tiger_full_vocab_sid_plus_eos_teacher_forcing_within_current_candidate_pool',
    'rank_signal_gt_blind': True,
    'candidate_pool_shuffle_unchanged': True,
}
COUNTS = {'amazon_industrial': 36259, 'amazon_games': 49133, 'amazon_office': 38924}
DOMAINS = tuple(COUNTS)
K_VALUES = tuple(range(8, 15))
TRAINER = 'scripts/train_sidreasoner_domain_rl_rank_curriculum.py'
EVALUATOR = 'scripts/evaluate_sidreasoner_domain_rl_rank_curriculum.py'
REPORTER = 'scripts/report_sidreasoner_domain_rl_rank_curriculum.py'
STAGE = 'sidreasoner_independent_domain_exact_reward_rl_rank_curriculum_v6'
CP_FILES = ('adapter_model.safetensors', 'adapter_config.json', 'decider_config.json',
            'run_config.json', 'trainer_state.pt', 'progress.json')
INIT_FILES = ('adapter_model.safetensors', 'adapter_config.json', 'run_config.json',
              'progress.json', 'COMPLETE')
SOURCES = ('scripts/run_sidreasoner_domain_rl_rank_curriculum_queue.py', TRAINER, EVALUATOR, REPORTER,
           'scripts/evaluate_decider_amazon_natural_rerank.py',
           'scripts/evaluate_decider_benchmarks.py',
           'src/decider_usersim/sidreasoner_domain_rl.py',
           'src/decider_usersim/sidreasoner_rank_curriculum_data.py',
           'src/decider_usersim/sidreasoner_rank_hint.py',
           'src/decider_usersim/sidreasoner_domain_rl_var_k_data.py',
           'src/decider_usersim/sidreasoner_rerank.py',
           'src/decider_usersim/amazon_natural_rerank.py',
           'src/decider_usersim/runtime.py', 'vendor/decider/decider/model.py',
           'vendor/decider/decider/prompt.py', 'vendor/decider/decider/systemone.py')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def atomic(path, value):
    """Every writer gets its own file, including concurrent worker threads."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def machine_identity():
    path = Path('/etc/machine-id')
    return {'hostname': socket.gethostname(), 'machine_id': path.read_text().strip() if path.exists() else None,
            'uid': os.getuid(), 'root': str(ROOT.resolve())}


def project_path(value, *, resolve=True):
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve() if resolve else Path(os.path.abspath(path))
    require(path.is_relative_to(ROOT.resolve()), 'Configured project path escaped ROOT: ' + str(path))
    return path


def load_config(path):
    raw = read(path)
    require(raw.get('schema') == SCHEMA, 'Wrong queue configuration schema')
    allowed = {'schema', 'out', 'python', 'model', 'model_lock', 'init_adapter', 'allowed_gpus',
               'max_parallel', 'poll_seconds', 'domains', 'report', 'seed', 'micro_max_rows',
               'micro_max_tokens', 'source_files', 'evidence_files', 'objective_revision', 'sample_weighting', 'curriculum_schedule', 'curriculum_revision', 'partial_rank_keep_probability', 'primary_evaluation_variant'}
    require(set(raw) <= allowed, 'Unknown queue configuration keys: ' + ', '.join(sorted(set(raw) - allowed)))
    require(raw.get('objective_revision') == OBJECTIVE_REVISION and raw.get('sample_weighting') == SAMPLE_WEIGHTING,
            'Queue must explicitly bind full-data natural1/injected0.1 weighted objective revision')
    require(raw.get('curriculum_schedule') == CURRICULUM and raw.get('curriculum_revision') == CURRICULUM_REVISION
            and raw.get('partial_rank_keep_probability') == .5
            and raw.get('primary_evaluation_variant') == 'C', 'Wrong frozen epoch A/B/C curriculum')
    cfg = dict(raw)
    for key in ('out', 'model', 'model_lock', 'init_adapter'):
        cfg[key] = str(project_path(cfg[key]))
    require(Path(cfg['out']) == ROOT / 'runs/sidreasoner_domain_rl_rank_curriculum_20261018',
            'Rank-signal experiment must use its separate, new output directory')
    cfg['python'] = str(project_path(cfg['python'], resolve=False))
    require(Path(cfg['python']).is_file() and os.access(cfg['python'], os.X_OK), 'Missing queue Python executable')
    cfg.setdefault('max_parallel', 1); cfg.setdefault('poll_seconds', 300)
    cfg.setdefault('allowed_gpus', [0]); cfg.setdefault('seed', 20261018)
    cfg.setdefault('micro_max_rows', 24); cfg.setdefault('micro_max_tokens', 49152)
    require(type(cfg['max_parallel']) is int and 1 <= cfg['max_parallel'] <= 3,
            'At most three independent domains may run concurrently')
    require(type(cfg['poll_seconds']) is int and cfg['poll_seconds'] >= 1, 'Invalid GPU polling interval')
    require(isinstance(cfg['allowed_gpus'], list) and cfg['allowed_gpus']
            and all(type(g) is int and 0 <= g <= 7 for g in cfg['allowed_gpus'])
            and len(set(cfg['allowed_gpus'])) == len(cfg['allowed_gpus']), 'Expected distinct physical GPU indices 0..7')
    require(cfg['allowed_gpus'] == [0] and cfg['max_parallel'] == 1,
            'Current authorization is physical GPU 0 only, one independent domain at a time')
    require(type(cfg['seed']) is int and type(cfg['micro_max_rows']) is int and cfg['micro_max_rows'] > 0
            and type(cfg['micro_max_tokens']) is int and cfg['micro_max_tokens'] >= 10048, 'Invalid frozen microbatch recipe')
    require(set(cfg['domains']) == set(DOMAINS), 'Queue must contain each author domain exactly once')
    normalized = {}
    for domain in DOMAINS:
        spec = cfg['domains'][domain]
        require(set(spec) == {'train', 'validation', 'test'}, 'Each domain requires train, validation and test paths')
        normal = {'train': str(project_path(spec['train']))}
        for split in ('validation', 'test'):
            require(set(spec[split]) == {'variants', 'labels'} and set(spec[split]['variants']) == set(VARIANTS),
                    'Each natural split needs fixed A/B/C prompt inputs and separate labels')
            normal[split] = {'labels': str(project_path(spec[split]['labels'])),
                            'variants': {v: str(project_path(spec[split]['variants'][v])) for v in VARIANTS}}
        normalized[domain] = normal
    cfg['domains'] = normalized
    require(set(cfg['report']) == {'config', 'out'}, 'Report requires its configuration and output directory')
    cfg['report'] = {key: str(project_path(value)) for key, value in cfg['report'].items()}
    require(Path(cfg['report']['out']) == Path(cfg['out']) / 'final_report', 'Final report must be in this queue output')
    output = Path(cfg['out'])
    require(output != ROOT.resolve(), 'Queue output cannot be the project root')
    inputs = [cfg['model'], cfg['model_lock'], cfg['init_adapter']]
    for spec in cfg['domains'].values():
        inputs.append(spec['train'])
        inputs.extend(spec[s]['labels'] for s in ('validation', 'test'))
        inputs.extend(spec[s]['variants'][v] for s in ('validation', 'test') for v in VARIANTS)
    for value in inputs:
        p = Path(value)
        require(p != output and not p.is_relative_to(output) and not output.is_relative_to(p),
                'Queue output overlaps an immutable input: ' + str(p))
    for key in ('source_files', 'evidence_files'):
        cfg[key] = [str(project_path(value)) for value in cfg.get(key, [])]
    return cfg


def source_paths(cfg):
    names = list(SOURCES)
    # Parse source declarations without importing torch or model code.
    for filename in (TRAINER, EVALUATOR, REPORTER):
        for node in ast.parse((ROOT / filename).read_text()).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'SOURCES' for t in node.targets):
                values = ast.literal_eval(node.value)
                require(isinstance(values, (tuple, list)) and all(isinstance(v, str) for v in values),
                        'Source closure must be a static string sequence')
                names.extend(values)
    return sorted({str(project_path(name)) for name in names} | set(cfg['source_files']))


def bind(path, evidence, expected=None):
    path = Path(path).resolve()
    actual = digest(path)
    require(expected is None or actual == expected, 'Frozen artifact hash changed: ' + str(path))
    require(str(path) not in evidence or evidence[str(path)] == actual, 'Conflicting artifact fingerprints')
    evidence[str(path)] = actual
    return actual


def bind_seal(directory, evidence):
    directory = Path(directory).resolve()
    marker = read(directory / 'COMPLETE')
    require(marker.get('status') == 'PASS', 'Unfinished artifact: ' + str(directory))
    bind(directory / 'COMPLETE', evidence)
    covered = False
    if marker.get('manifest_sha256'):
        bind(directory / 'manifest.json', evidence, marker['manifest_sha256']); covered = True
    for name, expected in marker.get('files_sha256', {}).items():
        target = (directory / name).resolve()
        require(not Path(name).is_absolute() and target.is_relative_to(directory) and target != directory,
                'Completion seal escaped its artifact directory')
        bind(target, evidence, expected); covered = True
    require(covered, 'Artifact completion seal contains no file fingerprints')
    return marker


def verify_training_candidates(manifest, domain, epoch=None):
    counts = manifest.get('k_counts')
    require(manifest.get('schema') == 'sidreasoner_domain_rl_rank_curriculum_train_v1'
            and manifest.get('candidate_k_range') == [8, 14]
            and manifest.get('source_natural_pool_size') == 14
            and isinstance(counts, dict) and set(counts) == {str(k) for k in K_VALUES}
            and all(type(n) is int and n > 0 for n in counts.values())
            and sum(counts.values()) == COUNTS[domain], 'Wrong full variable-K curriculum training cache')
    current = manifest.get('curriculum_epoch')
    require(current in EPOCHS and (epoch is None or current == epoch)
            and manifest.get('curriculum_ratios') == CURRICULUM[str(current)]
            and manifest.get('rank_hint_gt_blind') is True
            and manifest.get('injected_sample_weight') == .1,
            'Training cache omitted frozen GT-blind curriculum or injected weighting')
    require(all(manifest.get(k) == v for k, v in RANK_PROVENANCE.items())
            and manifest.get('mask_does_not_use_gt_or_injected') is True
            and manifest.get('partial_rank_policy') == 'independent_bernoulli_0p5_per_prompt_option_allow_all_or_none',
            'Rank masks must use actual GT-blind scores and independent Bernoulli masking')
    modes = manifest.get('mode_counts')
    require(isinstance(modes, dict) and set(modes) == set(VARIANTS)
            and all(type(n) is int and n >= 0 for n in modes.values())
            and sum(modes.values()) == COUNTS[domain], 'Training mode counts do not preserve every author row')
    require(current != 3 or modes['A'] == 0, 'Epoch3 must never expose mode A')


def audit_training_domain(directory, domain, evidence):
    from decider_usersim.sidreasoner_rank_curriculum_data import TrainingDataset
    identities = None
    for epoch in EPOCHS:
        path = Path(directory) / f'epoch{epoch}'; bind_seal(path, evidence)
        train = TrainingDataset(path, full_hashes=True); manifest = train.manifest
        verify_training_candidates(manifest, domain, epoch)
        require(len(train) == COUNTS[domain] and manifest.get('domain') == domain
                and manifest.get('validation_test_rows_used') is False, 'Wrong complete train split')
        modes = {v: 0 for v in VARIANTS}; seen = set(); current = []
        for index, label in enumerate(train.rows):
            mode, mask = label.get('rank_hint_mode'), label.get('rank_hint_mask')
            require(mode in VARIANTS and isinstance(mask, list) and len(mask) == int(train.nopts[index])
                    and all(type(bit) is bool for bit in mask), 'Invalid per-candidate GT-blind rank mask')
            require(mode != 'A' or all(mask), 'A must expose every candidate rank')
            require(mode != 'C' or not any(mask), 'C must expose no candidate ranks')
            modes[mode] += 1
            require(label['sample_id'] not in seen, 'An epoch repeated a training row')
            seen.add(label['sample_id'])
            current.append((label['sample_id'], int(train.nopts[index]), int(train.golds[index]), label.get('gt_injected')))
        require(modes == manifest['mode_counts'], 'Declared mode distribution differs from actual cache')
        injected = sum(label.get('gt_injected') is True for label in train.rows)
        require(manifest.get('gt_injected_count') == injected
                and manifest.get('natural_gt_in_pool_count') == len(train)-injected,
                'Actual injection counts differ from the declared weighting groups')
        require(identities is None or identities == current, 'Epoch curriculum changed rows, options, GT or injection')
        identities = current
    return True


def verify_weighting_policy(cfg, evidence):
    paths = [Path(p) for p in cfg['evidence_files'] if Path(p).name == 'weighting_policy.json']
    require(len(paths) == 1, 'Queue needs one curriculum-cache weighting policy')
    policy = read(paths[0]); bind(paths[0], evidence)
    require(policy.get('schema') == 'sidreasoner_domain_rl_rank_curriculum_weighting_policy_v1'
            and policy.get('status') == 'PASS' and policy.get('objective_revision') == OBJECTIVE_REVISION
            and policy.get('sample_weighting') == SAMPLE_WEIGHTING
            and policy.get('curriculum_revision') == CURRICULUM_REVISION
            and policy.get('curriculum_schedule') == CURRICULUM
            and policy.get('partial_rank_keep_probability') == .5
            and policy.get('n_questions') == sum(COUNTS.values())
            and policy.get('all_official_train_rows_preserved') is True
            and policy.get('rendered_in_prompt') is False
            and set(policy.get('domains', {})) == set(DOMAINS), 'Wrong full-data curriculum weighting policy')
    for domain in DOMAINS:
        spec = policy['domains'][domain]
        require(set(spec.get('epochs', {})) == {'1', '2', '3'}, 'Weighting policy must bind all epoch caches')
        for epoch in EPOCHS:
            directory = Path(cfg['domains'][domain]['train'])/f'epoch{epoch}'; manifest = read(directory/'manifest.json')
            natural, injected = manifest['natural_gt_in_pool_count'], manifest['gt_injected_count']
            require(spec.get('n_questions') == COUNTS[domain] == natural+injected
                    and spec.get('n_natural') == natural and spec.get('n_injected') == injected,
                    'Weighting policy dropped rows or changed injection counts')
            pins = spec['epochs'][str(epoch)]
            require(pins.get('train_manifest_sha256') == digest(directory/'manifest.json')
                    and pins.get('train_complete_sha256') == digest(directory/'COMPLETE')
                    and pins.get('labels_sha256') == manifest['files']['labels']['sha256'],
                    'Weighting policy binds another curriculum cache')
            bind(directory/manifest['files']['labels']['file'], evidence, pins['labels_sha256'])
            mass = natural+.1*injected
            require(math.isclose(spec.get('sum_weights_full_epoch',-1), mass, abs_tol=1e-9)
                    and math.isclose(spec.get('effective_injection_mass',.1*injected/mass), .1*injected/mass, abs_tol=1e-12),
                    'Weighting policy effective mass changed')
    return policy


def freeze(config_path, cfg):
    out = Path(cfg['out']); out.mkdir(parents=True, exist_ok=True)
    path = out / 'queue_plan.json'
    if path.exists():
        plan = read(path)
        verify_plan(config_path, cfg, plan, full=True)
        return plan
    evidence = {}; sources = {p: digest(p) for p in source_paths(cfg)}
    for domain, spec in cfg['domains'].items():
        audit_training_domain(spec['train'], domain, evidence)
        for split in ('validation', 'test'):
            bind_seal(spec[split]['labels'], evidence)
            for variant in VARIANTS:
                directory = Path(spec[split]['variants'][variant]); bind_seal(directory, evidence)
                manifest = read(directory / 'manifest.json')
                require(manifest.get('schema') == 'sidreasoner_domain_rl_rank_curriculum_eval_v1'
                        and manifest.get('rank_hint_mode') == variant
                        and set(manifest.get('domains', {})) == {domain}
                        and manifest.get('n_questions') == {'amazon_industrial': {'validation': 4532, 'test': 4533},
                            'amazon_games': {'validation': 6142, 'test': 6142},
                            'amazon_office': {'validation': 4866, 'test': 4866}}[domain][split]
                        and manifest.get('split') == split, 'Natural evaluation variant/split/domain changed')
    verify_weighting_policy(cfg, evidence)
    lock = read(cfg['model_lock']); bind(cfg['model_lock'], evidence)
    names = [n for n in lock['files'] if n.endswith('.safetensors')]
    names += ['config.json', 'decider_config.json', 'tokenizer.json', 'tokenizer_config.json']
    for name in set(names):
        p = (Path(cfg['model']) / name).resolve()
        require(p.is_relative_to(Path(cfg['model'])), 'Base lock filename escaped model directory')
        require(p.stat().st_size == lock['files'][name]['bytes'], 'Base model file size changed')
        bind(p, evidence, lock['files'][name]['sha256'])
    for name in INIT_FILES:
        bind(Path(cfg['init_adapter']) / name, evidence)
    report_cfg = read(cfg['report']['config']); bind(cfg['report']['config'], evidence)
    require(report_cfg.get('schema') == 'sidreasoner_domain_rl_rank_curriculum_report_config_v6', 'Wrong report configuration schema')
    require(report_cfg.get('objective_revision') == OBJECTIVE_REVISION
            and report_cfg.get('sample_weighting') == SAMPLE_WEIGHTING
            and report_cfg.get('curriculum_schedule') == CURRICULUM
            and report_cfg.get('curriculum_revision') == CURRICULUM_REVISION
            and report_cfg.get('partial_rank_keep_probability') == .5
            and report_cfg.get('primary_evaluation_variant') == 'C',
            'Report must use the same full-data sample weighting as the trainer')
    require(set(report_cfg['domains']) == set(DOMAINS), 'Report must contain all three independent domains')
    for domain, spec in cfg['domains'].items():
        report_domain = report_cfg['domains'][domain]
        require(project_path(report_domain['train_data']) == Path(spec['train']), 'Report binds another train domain')
        for split in ('validation', 'test'):
            require(project_path(report_domain['labels'][split]) == Path(spec[split]['labels']),
                    'Report binds another natural supervision split')
            for variant in VARIANTS:
                for epoch in EVALUATED_EPOCHS:
                    require(project_path(report_domain['evaluations'][variant][f'epoch{epoch}'][split])
                            == out / 'eval' / domain / variant / f'epoch{epoch}' / split, 'Report evaluation path differs from queue')
    for p in cfg['evidence_files']:
        bind(p, evidence)
    plan = {'schema': 'sidreasoner_domain_rl_rank_curriculum_queue_plan_v6', 'config': cfg,
            'config_path': str(Path(config_path).resolve()), 'config_sha256': digest(config_path),
            'machine': machine_identity(), 'sources_sha256': sources, 'evidence_sha256': evidence,
            'recipe': {'epochs': 3, 'global_batch': 48, 'lr': 1e-6, 'warmup': 50,
                       'reward_weight': .8, 'ce_weight': .2, 'kl_weight': .001, 'init': 'sft4375', 'reference': 'frozen_sft4375',
                       'kl_direction': 'policy||reference',
                       'independent_domains': True, 'validation_test_gt_injection': False,
                       'train_candidate_k_range': [8, 14], 'natural_eval_candidate_count': 10},
            'gpu_idle_rule': 'no compute PIDs AND memory.used < 512 MiB AND utilization <= 5%',
            'gpu_assignment': 'fixed authorized A800 UUID/index 0 for all three epochs and evaluations',
            'rank_signal': RANK_PROVENANCE, 'curriculum_schedule': CURRICULUM,
            'curriculum_revision': CURRICULUM_REVISION, 'partial_rank_keep_probability': .5,
            'evaluation_variants': list(VARIANTS), 'primary_evaluation_variant': 'C',
            'objective_revision': OBJECTIVE_REVISION, 'sample_weighting': SAMPLE_WEIGHTING,
            'created_at': now()}
    atomic(path, plan)
    return plan


def verify_plan(config_path, cfg, plan, *, full=False):
    require(plan.get('schema') == 'sidreasoner_domain_rl_rank_curriculum_queue_plan_v6' and plan.get('config') == cfg
            and plan.get('config_path') == str(Path(config_path).resolve())
            and plan.get('config_sha256') == digest(config_path) and plan.get('machine') == machine_identity(),
            'Queue configuration or host differs from its frozen plan')
    require(set(plan['sources_sha256']) == set(source_paths(cfg)), 'Frozen source closure changed')
    for p, expected in plan['sources_sha256'].items():
        require(digest(p) == expected, 'Frozen queue/training/evaluation source changed: ' + p)
    for p, expected in plan['evidence_sha256'].items():
        if full or Path(p).name in ('COMPLETE', 'manifest.json') or p in (cfg['model_lock'], cfg['report']['config']):
            require(digest(p) == expected, 'Frozen queue evidence changed: ' + p)


def parse_gpu_probe(gpu_csv, process_csv):
    gpus = []
    for fields in csv.reader(io.StringIO(gpu_csv)):
        if not fields or not ''.join(fields).strip():
            continue
        require(len(fields) == 5, 'Incomplete nvidia-smi GPU row')
        index, uuid, used, total, utilization = [part.strip() for part in fields]
        row = {'index': int(index), 'uuid': uuid, 'used_mib': int(used), 'total_mib': int(total),
               'utilization_percent': int(utilization), 'compute_pids': []}
        require(row['uuid'] and min(row['used_mib'], row['utilization_percent']) >= 0,
                'Invalid/unknown GPU accounting data')
        gpus.append(row)
    require(bool(gpus) and len({r['index'] for r in gpus}) == len(gpus)
            and len({r['uuid'] for r in gpus}) == len(gpus), 'Missing or duplicate GPU identities')
    by_uuid = {r['uuid']: r for r in gpus}
    for fields in csv.reader(io.StringIO(process_csv)):
        if not fields or not ''.join(fields).strip():
            continue
        require(len(fields) == 2, 'Unknown compute-process accounting format')
        uuid, pid = [part.strip() for part in fields]
        require(uuid in by_uuid and int(pid) > 0, 'Unknown GPU/process identity')
        by_uuid[uuid]['compute_pids'].append(int(pid))
    return gpus


def probe_gpus():
    results = []
    for fields, kind in [('index,uuid,memory.used,memory.total,utilization.gpu', 'gpu'),
                         ('gpu_uuid,pid', 'compute-apps')]:
        p = subprocess.run(['nvidia-smi', '--query-' + kind + '=' + fields,
                            '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30)
        require(p.returncode == 0, 'nvidia-smi probe failed: ' + p.stderr.strip())
        results.append(p.stdout)
    return parse_gpu_probe(*results)


def idle(row):
    return not row['compute_pids'] and row['used_mib'] < 512 and row['utilization_percent'] <= 5


class GpuLease:
    def __init__(self, handle, row, path):
        self.handle, self.row, self.path = handle, row, Path(path)

    def close(self):
        if self.handle is not None:
            fcntl.flock(self.handle, fcntl.LOCK_UN)
            self.handle.close(); self.handle = None


def acquire_gpu(row, *, probe=probe_gpus, lock_root=None):
    if not idle(row):
        return None
    lock_root = Path(tempfile.gettempdir()) if lock_root is None else Path(lock_root)
    require('/' not in row['uuid'] and '..' not in row['uuid'], 'Unsafe GPU UUID for lock filename')
    path = lock_root / ('laya-usersim-gpu-' + row['uuid'] + '.lock')
    flags = os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0)
    try:
        fd = os.open(path, flags, 0o600)
        if os.fstat(fd).st_uid != os.getuid():
            os.close(fd); return None
        handle = os.fdopen(fd, 'r+')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close(); return None
    except (PermissionError, FileExistsError):
        return None
    lease = GpuLease(handle, row, path)
    try:
        current = next((r for r in probe() if r['index'] == row['index'] and r['uuid'] == row['uuid']), None)
        if current is None or not idle(current):
            lease.close(); return None
        handle.seek(0); handle.truncate()
        json.dump({'schema': 'sidreasoner_gpu_lease_v1', 'controller_pid': os.getpid(),
                   'machine': machine_identity(), 'gpu': current, 'acquired_at': now()}, handle)
        handle.flush(); os.fsync(handle.fileno()); lease.row = current
        return lease
    except BaseException:
        lease.close(); raise


def process_snapshot(pid, script=None, *, proc_root=Path('/proc')):
    try:
        proc = Path(proc_root) / str(pid)
        if proc.stat().st_uid != os.getuid() or (proc / 'cwd').resolve() != ROOT.resolve():
            return None
        argv = [v.decode() for v in (proc / 'cmdline').read_bytes().split(b'\0') if v]
        if script is not None and str(script) not in argv:
            return None
        fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return {'pid': int(pid), 'ppid': int(fields[1]), 'start_ticks': int(fields[19]),
                'uid': os.getuid(), 'cwd': str(ROOT.resolve()), 'argv': argv,
                'script': str(script) if script is not None else None}
    except (OSError, ValueError, UnicodeError, IndexError):
        return None


def same_process(identity, *, proc_root=Path('/proc')):
    current = process_snapshot(identity['pid'], identity['script'], proc_root=proc_root)
    return current is not None and all(current[k] == identity[k]
        for k in ('pid', 'start_ticks', 'uid', 'cwd', 'argv', 'script'))


def signal_owned(identity, sig):
    if not same_process(identity):
        return False
    try:
        os.kill(identity['pid'], sig); return True
    except ProcessLookupError:
        return False


def stop_owned(identity, *, process=None, grace_seconds=180):
    started = time.monotonic(); forced = []
    signal_owned(identity, signal.SIGTERM)
    while same_process(identity):
        if time.monotonic() - started >= grace_seconds:
            if signal_owned(identity, signal.SIGKILL):
                forced.append(identity['pid'])
            break
        time.sleep(.25)
    if process is not None and process.poll() is None:
        process.wait(timeout=10)
    return {'identity': identity, 'grace_seconds': grace_seconds, 'forced_pids': forced,
            'elapsed_seconds': time.monotonic() - started, 'still_same_process': same_process(identity)}


def bind_child(process, command, script, *, timeout=2):
    deadline = time.monotonic() + timeout
    while True:
        snapshot = process_snapshot(process.pid, script)
        if snapshot is not None:
            require(snapshot['ppid'] == os.getpid() and snapshot['argv'] == list(command),
                    'Launched child identity does not match its exact Popen command')
            return snapshot
        if process.poll() is not None:
            return None
        if time.monotonic() >= deadline:
            # Only the original direct child, exact argv, UID/cwd and start ticks
            # may be signaled. No process-group or unverified PID termination.
            fallback = process_snapshot(process.pid)
            require(fallback is not None and fallback['ppid'] == os.getpid()
                    and fallback['argv'] == list(command), 'Cannot establish direct-child cleanup identity')
            stop_owned(fallback, process=process)
            raise ValueError('Child identity binding timed out; verified own child stopped')
        time.sleep(.02)


class CampaignStopped(RuntimeError):
    pass


class Campaign:
    def __init__(self, config_path, cfg, plan):
        self.config_path, self.cfg, self.plan = Path(config_path), cfg, plan
        self.out = Path(cfg['out']); self.stop = threading.Event(); self.lock = threading.RLock()
        self.state = {d: {'state': 'pending', 'stage': 'queued'} for d in DOMAINS}
        self.probe_state = {}; self.active = {}; self.failure = None

    def status(self, state=None, domain=None, **extra):
        with self.lock:
            if domain is not None:
                if 'domain_state' in extra:
                    self.state[domain]['state'] = extra.pop('domain_state')
                elif state in ('running', 'failed', 'complete', 'stopped'):
                    self.state[domain]['state'] = state
                self.state[domain].update(extra)
            payload = {'schema': 'sidreasoner_domain_rl_rank_curriculum_queue_status_v6', 'time': now(),
                       'pid': os.getpid(), 'machine': machine_identity(),
                       'state': state or ('running' if self.active else 'waiting_for_gpu'),
                       'max_parallel': self.cfg['max_parallel'], 'domains': self.state,
                       'gpu_probe': self.probe_state, 'config_sha256': self.plan['config_sha256']}
            atomic(self.out / 'status.json', payload)

    def guard(self):
        control = self.out / 'control.json'
        if control.exists():
            require(read(control).get('stop') is True, 'Unknown queue control request; refusing to launch')
            self.stop.set()
        if self.stop.is_set():
            raise CampaignStopped('Queue stop requested')

    def environment(self, gpu=None):
        return dict(os.environ, CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
                    OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                    TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
                    HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                    PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                    NCCL_IB_DISABLE='1', NCCL_P2P_DISABLE='1', RANK='0', LOCAL_RANK='0', WORLD_SIZE='1',
                    PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider') + ':' + str(ROOT / 'scripts'))

    def command(self, script, *args):
        return [self.cfg['python'], '-B', str(ROOT / script), *map(str, args)]

    def recover_children(self):
        """A previous SIGKILL cannot leave a child running into a resumed job."""
        for path in sorted((self.out / 'processes').glob('*.json')):
            entry = read(path)
            if entry.get('state') != 'running' or not entry.get('identity'):
                continue
            identity = entry['identity']
            require(identity.get('script') in {str(ROOT / name) for name in (TRAINER, EVALUATOR, REPORTER)},
                    'Unrecognized owned-child registry script')
            require(identity['argv'] == entry.get('command') and identity['cwd'] == str(ROOT.resolve())
                    and identity['uid'] == os.getuid(), 'Invalid owned-child registry identity')
            if same_process(identity):
                audit = stop_owned(identity)
                require(not audit['still_same_process'], 'Previous owned child did not stop')
                entry['recovery_cleanup'] = audit
            entry.update(state='recovered', recovered_at=now()); atomic(path, entry)

    def wait_idle(self, gpu, uuid, domain):
        while True:
            self.guard()
            try:
                row = next((r for r in probe_gpus() if r['index'] == gpu and r['uuid'] == uuid), None)
                require(row is not None, 'Assigned physical GPU identity changed')
                if idle(row):
                    return
                self.status(domain=domain, state='running', stage='waiting_for_assigned_gpu',
                            gpu=gpu, foreign_compute_pids=row['compute_pids'])
            except subprocess.SubprocessError as error:
                self.status(domain=domain, state='running', stage='waiting_for_assigned_gpu', probe_error=repr(error))
            if self.stop.wait(self.cfg['poll_seconds']):
                self.guard()

    def child(self, command, stage, *, domain=None, gpu=None, uuid=None):
        self.guard(); verify_plan(self.config_path, self.cfg, self.plan)
        if gpu is not None:
            require(domain is not None and uuid is not None, 'GPU child needs its reserved domain identity')
            self.wait_idle(gpu, uuid, domain)
        if domain is not None:
            self.status(domain=domain, state='running', stage=stage, gpu=gpu)
        scripts = [arg for arg in command if arg in {str(ROOT / s) for s in (TRAINER, EVALUATOR, REPORTER)}]
        require(len(scripts) == 1, 'Child command must identify one exact campaign script')
        log_path = self.out / 'logs' / (stage + '.log'); log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a', buffering=1) as log:
            process = subprocess.Popen(command, cwd=ROOT, env=self.environment(gpu), stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            identity = None
            record = {'schema': 'sidreasoner_queue_owned_child_v1', 'state': 'starting', 'stage': stage,
                      'domain': domain, 'gpu': gpu, 'command': command, 'started_at': now()}
            registry = self.out / 'processes' / f'{stage}.{time.time_ns()}.{process.pid}.json'
            try:
                identity = bind_child(process, command, scripts[0])
                if identity is None:
                    require(process.returncode == 0, 'Child exited before identity binding: ' + stage)
                    return
                record.update(identity=identity, state='running'); atomic(registry, record)
                while process.poll() is None:
                    self.guard()
                    try:
                        process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass
                require(process.returncode == 0, 'Child failed with code ' + str(process.returncode) + ': ' + stage)
            except BaseException:
                if process.poll() is None:
                    if identity is None:
                        candidate = process_snapshot(process.pid)
                        require(candidate is not None and candidate['ppid'] == os.getpid()
                                and candidate['argv'] == list(command), 'Cannot verify failed-startup child ownership')
                        identity = candidate
                    record['cleanup'] = stop_owned(identity, process=process)
                record.update(state='stopped' if self.stop.is_set() else 'failed', returncode=process.poll(), ended_at=now())
                atomic(registry, record); raise
            record.update(state='finished', returncode=process.returncode, ended_at=now()); atomic(registry, record)

    def train_command(self, domain, stop_epoch=0, *, prepare=False):
        run = self.out / 'rl' / domain
        args = ['--model', self.cfg['model'], '--model-lock', self.cfg['model_lock'],
                '--data', self.cfg['domains'][domain]['train'], '--init-adapter', self.cfg['init_adapter'],
                '--out', run, '--domain', domain, '--epochs', 3, '--global-batch', 48,
                '--lr', '1e-6', '--warmup', 50, '--seed', self.cfg['seed'],
                '--natural-sample-weight', '1.0', '--injected-sample-weight', '0.1',
                '--micro-max-rows', self.cfg['micro_max_rows'], '--micro-max-tokens', self.cfg['micro_max_tokens'],
                '--max-length', 10000, '--gradient-checkpointing', 'on', '--save-every', 100, '--log-every', 10]
        if prepare:
            args.append('--prepare-only')
        else:
            args.extend(['--stop-after-epoch', stop_epoch])
            if (run / 'run_config.json').exists():
                require((run / 'latest_checkpoint.txt').is_file(), 'Initialized run has no resumable checkpoint: ' + domain)
                args.extend(['--resume', 'latest'])
        return self.command(TRAINER, *args)

    def eval_command(self, domain, split, epoch, checkpoint, out, gpu, *, variant, prepare=False):
        args = ['evaluate', '--data', self.cfg['domains'][domain][split]['variants'][variant], '--variant', variant,
                '--adapter', checkpoint, '--model', self.cfg['model'], '--model-lock', self.cfg['model_lock'],
                '--out', out, '--domain', domain, '--epoch', epoch, '--device', gpu,
                '--micro-max-rows', self.cfg['micro_max_rows'], '--micro-max-tokens', self.cfg['micro_max_tokens']]
        if prepare:
            args.append('--prepare-only')
        elif (Path(out) / 'run_config.json').exists():
            args.append('--resume')
        return self.command(EVALUATOR, *args)

    def prepare(self):
        path = self.out / 'PREPARED.json'
        if path.exists():
            receipt = read(path)
            require(receipt['plan_sha256'] == digest(self.out / 'queue_plan.json'), 'CPU preflight binds another frozen plan')
            for p, expected in receipt['preflight_sha256'].items():
                require(digest(p) == expected, 'CPU preflight evidence changed: ' + p)
            return
        evidence = {}
        self.status(state='preparing')
        for domain in DOMAINS:
            self.child(self.train_command(domain, prepare=True), 'prepare_train_' + domain)
            bind(self.out / 'rl' / domain / 'PREPARED.json', evidence)
            for variant in VARIANTS:
                for split in ('validation', 'test'):
                    out = self.out / 'prepare_checks' / domain / variant / split
                    self.child(self.eval_command(domain, split, 0, self.cfg['init_adapter'], out, 0,
                                                variant=variant, prepare=True),
                               'prepare_eval_' + domain + '_' + variant + '_' + split)
                    bind(out / 'PREPARED', evidence); bind(out / 'run_config.json', evidence)
        atomic(path, {'schema': 'sidreasoner_domain_rl_rank_curriculum_queue_prepared_v6', 'status': 'PASS', 'time': now(),
                      'plan_sha256': digest(self.out / 'queue_plan.json'), 'gpu_started': False,
                      'preflight_sha256': evidence})
        self.status(state='prepared')

    def checkpoint(self, domain, epoch):
        steps = math.ceil(COUNTS[domain] / 48); update = steps * epoch
        path = self.out / 'rl' / domain / 'checkpoints' / f'step_{update:08d}'
        if not (path / 'COMPLETE').exists():
            return None
        seal = read(path / 'COMPLETE'); progress = read(path / 'progress.json'); cfg = read(path / 'run_config.json')
        require(seal.get('schema') == 'sidreasoner_domain_rl_rank_curriculum_checkpoint_v6' and seal.get('stage') == STAGE
                and seal.get('domain') == domain and seal.get('epoch') == epoch and seal.get('update') == update
                and set(seal.get('files_sha256', {})) == set(CP_FILES), 'Wrong complete epoch checkpoint')
        for name, expected in seal['files_sha256'].items():
            require(digest(path / name) == expected, 'Complete epoch checkpoint hash changed: ' + name)
        require(progress.get('epoch') == epoch and progress.get('update') == update
                and progress.get('next_batch') == 0 and progress.get('questions_seen') == epoch * COUNTS[domain]
                and progress.get('epoch_endpoint') is True and cfg.get('domain') == domain
                and cfg.get('n_train') == COUNTS[domain] and cfg.get('epochs') == 3
                and cfg.get('reward_weight') == .8 and cfg.get('ce_weight') == .2 and cfg.get('kl_weight') == .001,
                'Only complete three-epoch rank-signal domain checkpoints may be evaluated')
        reference_pins = {name: self.plan['evidence_sha256'][str(Path(self.cfg['init_adapter']) / name)]
                          for name in INIT_FILES}
        require(cfg.get('stage') == STAGE and cfg.get('schema') == 'sidreasoner_domain_rl_rank_curriculum_run_v6'
                and cfg.get('objective') == '0.8*(1-p_GT) + 0.2*CE + 0.001*KL(policy||SFT4375)'
                and cfg.get('reference_policy') == 'sft4375'
                and cfg.get('reference_identity') == {'files_sha256': reference_pins, 'frozen': True,
                    'temperature': 1., 'mode': 'separate_frozen_gpu_model'},
                'KL checkpoint must retain the exact independently frozen SFT4375 reference')
        train_manifest = read(Path(self.cfg['domains'][domain]['train']) / f'epoch{epoch}' / 'manifest.json')
        verify_training_candidates(train_manifest, domain, epoch)
        require(cfg.get('candidate_k_range') == [8, 14]
                and cfg.get('k_counts') == train_manifest['k_counts']
                and cfg.get('candidate_k_policy') == 'per_example_K_seeded_uniform'
                and cfg.get('source_natural_pool_size') == 14 and 'candidate_count' not in cfg,
                'Checkpoint must train with the actual 8..14-option cache, never fixed ten')
        require(all(cfg.get(k) == v for k,v in RANK_PROVENANCE.items()), 'Checkpoint real rank provenance changed')
        require(cfg.get('curriculum_schedule') == CURRICULUM
                and cfg.get('curriculum_revision') == CURRICULUM_REVISION
                and cfg.get('partial_rank_keep_probability') == .5
                and cfg.get('primary_evaluation_variant') == 'C'
                and cfg.get('rank_hint_gt_blind') is True
                and cfg.get('reference_prompt') == 'exact_same_sealed_rank_mask_as_policy',
                'Checkpoint must bind the rank curriculum and same masked reference prompt')
        require(cfg.get('objective_revision') == OBJECTIVE_REVISION
                and cfg.get('sample_weighting') == SAMPLE_WEIGHTING
                and cfg.get('reduction') == 'sample_weighted_question_mean',
                'Checkpoint must bind the weighted objective normalized per global optimizer batch')
        for e in EPOCHS:
            path_e = Path(self.cfg['domains'][domain]['train']) / f'epoch{e}'
            pins = cfg.get('data_by_epoch', {}).get(str(e), {})
            manifest_e = read(path_e / 'manifest.json')
            require(pins.get('manifest_sha256') == digest(path_e/'manifest.json')
                    and pins.get('complete_sha256') == digest(path_e/'COMPLETE')
                    and pins.get('mode_counts') == manifest_e['mode_counts'], 'Checkpoint changed an epoch cache')
        assignment = read(self.out / 'assignments' / (domain + '.json'))
        require(cfg.get('cuda_visible_devices') == str(assignment['gpu']['index']), 'Checkpoint physical GPU changed')
        return path

    def run_domain(self, domain, lease):
        gpu, uuid = lease.row['index'], lease.row['uuid']
        proof = {}
        for epoch in EVALUATED_EPOCHS:
            self.guard()
            checkpoint = Path(self.cfg['init_adapter']) if epoch == 0 else self.checkpoint(domain, epoch)
            if checkpoint is None:
                self.child(self.train_command(domain, epoch if epoch < 3 else 0), f'train_{domain}_epoch{epoch}',
                           domain=domain, gpu=gpu, uuid=uuid)
                checkpoint = self.checkpoint(domain, epoch)
                if checkpoint is None and (self.out / 'rl' / domain / 'STOPPED.json').exists():
                    self.stop.set(); raise CampaignStopped('Trainer stopped before complete domain epoch')
                require(checkpoint is not None, 'Trainer did not publish its complete epoch checkpoint')
            if epoch == 3:
                done = read(self.out / 'rl' / domain / 'FINISHED.json')
                require(done.get('progress', {}).get('epoch') == 3 and Path(done['checkpoint']).resolve() == checkpoint,
                        'Epoch 3 requires the trainer completion marker')
            proof[str(checkpoint / 'COMPLETE')] = digest(checkpoint / 'COMPLETE')
            for variant in VARIANTS:
                for split in ('validation', 'test'):
                    out = self.out / 'eval' / domain / variant / f'epoch{epoch}' / split
                    if not (out / 'COMPLETE').exists():
                        self.child(self.eval_command(domain, split, epoch, checkpoint, out, gpu, variant=variant),
                                   f'eval_{domain}_{variant}_epoch{epoch}_{split}', domain=domain, gpu=gpu, uuid=uuid)
                    self.child(self.command(EVALUATOR, 'audit', '--out', out),
                               f'audit_{domain}_{variant}_epoch{epoch}_{split}', domain=domain)
                    metricdir = out / 'metrics'
                    if metricdir.exists() and not (metricdir / 'COMPLETE').exists():
                        metricdir.rename(metricdir.with_name('metrics.incomplete.' + str(time.time_ns())))
                    if not (metricdir / 'COMPLETE').exists():
                        self.child(self.command(EVALUATOR, 'metrics', '--evaluation', out,
                            '--labels', self.cfg['domains'][domain][split]['labels'], '--out', metricdir),
                            f'metrics_{domain}_{variant}_epoch{epoch}_{split}', domain=domain)
                    bind_seal(out, proof); bind_seal(metricdir, proof)
            self.status(domain=domain, state='running', stage=f'epoch{epoch}_evaluated', gpu=gpu)
        atomic(self.out / 'domains' / domain / 'COMPLETE', {
            'schema': 'sidreasoner_domain_rl_rank_curriculum_domain_complete_v6', 'status': 'PASS', 'domain': domain,
            'gpu': lease.row, 'epochs': 3, 'plan_sha256': digest(self.out / 'queue_plan.json'),
            'objective_revision': OBJECTIVE_REVISION, 'sample_weighting': SAMPLE_WEIGHTING,
            'curriculum_schedule': CURRICULUM, 'evaluation_variants': list(VARIANTS),
            'evidence_sha256': proof, 'time': now()})
        self.status(domain=domain, state='running', stage='complete', domain_state='complete', gpu=gpu)

    def assignment(self, domain, row):
        require({'index': row['index'], 'uuid': row['uuid']} == AUTHORIZED_GPU,
                'Only the authorized A800 physical GPU 0 UUID may run this experiment')
        path = self.out / 'assignments' / (domain + '.json')
        expected = {'schema': 'sidreasoner_domain_rl_rank_curriculum_fixed_gpu_assignment_v6', 'domain': domain,
                    'machine': machine_identity(), 'gpu': {'index': row['index'], 'uuid': row['uuid']},
                    'config_sha256': self.plan['config_sha256']}
        if path.exists():
            require(read(path) == expected, 'Domain cannot change its fixed physical GPU assignment')
        else:
            atomic(path, expected)

    def choose_domain(self, pending, row):
        for domain in pending:
            path = self.out / 'assignments' / (domain + '.json')
            if path.exists():
                assignment = read(path)
                if assignment['gpu'] == {'index': row['index'], 'uuid': row['uuid']}:
                    return domain
        return next((d for d in pending if not (self.out / 'assignments' / (d + '.json')).exists()), None)

    def verify_domain_complete(self, domain):
        path = self.out / 'domains' / domain / 'COMPLETE'
        if not path.exists():
            return False
        marker = read(path)
        require(marker.get('status') == 'PASS' and marker.get('domain') == domain and marker.get('epochs') == 3
                and marker.get('objective_revision') == OBJECTIVE_REVISION
                and marker.get('sample_weighting') == SAMPLE_WEIGHTING
                and marker.get('curriculum_schedule') == CURRICULUM
                and marker.get('evaluation_variants') == list(VARIANTS)
                and marker.get('plan_sha256') == digest(self.out / 'queue_plan.json'), 'Wrong domain completion')
        for p, expected in marker['evidence_sha256'].items():
            require(digest(p) == expected, 'Completed domain evidence changed')
        return True

    def run(self):
        if (self.out / 'COMPLETE').exists():
            evidence = {}; bind_seal(self.out, evidence)
            require(read(self.out / 'COMPLETE').get('plan_sha256') == digest(self.out / 'queue_plan.json'),
                    'Completed queue binds another frozen plan')
            require(all(self.verify_domain_complete(d) for d in DOMAINS), 'Missing completed domain')
            self.status(state='complete'); return
        pending = [d for d in DOMAINS if not self.verify_domain_complete(d)]
        for domain in set(DOMAINS) - set(pending):
            self.state[domain] = {'state': 'complete', 'stage': 'complete'}
        futures = {}; next_probe = 0.
        with ThreadPoolExecutor(max_workers=self.cfg['max_parallel']) as pool:
            try:
                while pending or futures:
                    self.guard()
                    for future, (domain, lease) in list(futures.items()):
                        if not future.done():
                            continue
                        try:
                            future.result()
                            self.state[domain].update(state='complete', stage='complete')
                        finally:
                            lease.close(); self.active.pop(domain, None); del futures[future]
                        next_probe = 0.
                    if pending and len(futures) < self.cfg['max_parallel'] and time.monotonic() >= next_probe:
                        try:
                            rows = probe_gpus()
                            self.probe_state = {'time': now(), 'gpus': rows, 'error': None}
                        except (subprocess.SubprocessError, OSError, ValueError) as error:
                            self.probe_state = {'time': now(), 'error': repr(error), 'gpus': []}
                            rows = []
                        for row in rows:
                            if len(futures) >= self.cfg['max_parallel']:
                                break
                            if (row['index'] not in self.cfg['allowed_gpus']
                                    or {'index': row['index'], 'uuid': row['uuid']} != AUTHORIZED_GPU
                                    or not idle(row)):
                                continue
                            domain = self.choose_domain(pending, row)
                            if domain is None:
                                continue
                            lease = acquire_gpu(row)
                            if lease is None:
                                continue
                            try:
                                self.assignment(domain, row)
                                pending.remove(domain); self.active[domain] = row
                                future = pool.submit(self.run_domain, domain, lease)
                                futures[future] = (domain, lease)
                            except BaseException:
                                lease.close(); raise
                        next_probe = time.monotonic() + self.cfg['poll_seconds']
                    self.status()
                    self.stop.wait(1)
            except BaseException as error:
                self.stop.set()
                for future, (_, lease) in list(futures.items()):
                    try:
                        future.result()
                    except BaseException:
                        pass
                    finally:
                        lease.close()
                self.active.clear()
                if isinstance(error, CampaignStopped):
                    self.status(state='stopped')
                    atomic(self.out / 'STOPPED.json', {'status': 'STOPPED', 'time': now(), 'reason': str(error)})
                else:
                    self.status(state='failed')
                    atomic(self.out / 'FAILED.json', {'status': 'FAILED', 'time': now(), 'error': repr(error)})
                raise
        self.guard(); verify_plan(self.config_path, self.cfg, self.plan, full=True)
        self.status(state='reporting')
        report = Path(self.cfg['report']['out'])
        if report.exists() and not (report / 'COMPLETE').exists():
            report.rename(report.with_name('final_report.incomplete.' + str(time.time_ns())))
        if not (report / 'COMPLETE').exists():
            self.child(self.command(REPORTER, '--config', self.cfg['report']['config'], '--out', report), 'final_report')
        evidence = {}; bind_seal(report, evidence)
        for domain in DOMAINS:
            require(self.verify_domain_complete(domain), 'Missing completed domain')
            bind(self.out / 'domains' / domain / 'COMPLETE', evidence)
        verify_plan(self.config_path, self.cfg, self.plan, full=True)
        atomic(self.out / 'COMPLETE', {'schema': 'sidreasoner_domain_rl_rank_curriculum_queue_complete_v6', 'status': 'PASS',
            'plan_sha256': digest(self.out / 'queue_plan.json'), 'files_sha256': {
                str(Path(p).relative_to(self.out)): sha for p, sha in evidence.items()}, 'time': now()})
        self.status(state='complete')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    cfg = load_config(args.config); out = Path(cfg['out']); out.mkdir(parents=True, exist_ok=True)
    with (out / '.queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        campaign = None
        try:
            plan = freeze(args.config, cfg); campaign = Campaign(args.config, cfg, plan)
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, lambda *_: campaign.stop.set())
            campaign.recover_children()
            campaign.prepare()
            if args.prepare_only:
                print(json.dumps({'status': 'PREPARED', 'gpu_started': False, 'out': str(out)})); return
            campaign.run()
        except BaseException as error:
            stopped = isinstance(error, (CampaignStopped, KeyboardInterrupt))
            state = 'stopped' if stopped else 'failed'
            if campaign is not None:
                campaign.stop.set(); campaign.status(state=state)
            else:
                atomic(out / 'status.json', {'state': state, 'stage': 'freeze', 'time': now(),
                                           'pid': os.getpid(), 'error': repr(error)})
            atomic(out / ('STOPPED.json' if stopped else 'FAILED.json'),
                   {'status': state.upper(), 'time': now(), 'error': repr(error)})
            raise


if __name__ == '__main__':
    main()
