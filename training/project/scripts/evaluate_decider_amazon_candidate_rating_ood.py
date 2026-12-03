#!/usr/bin/env python3
"""Pinned three-domain epoch OOD inference, resumable journals and independent audit.

The training controller calls this once after each COMPLETE SFT/RL epoch checkpoint.
Use --parent-locks-held only while that controller owns GPUs 6,7.  No checkpoint
selection or global experiment append occurs here.  --prepare-only and --audit-only
are CPU-only; the latter can finish a suite from all six sealed rank shards.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from report_decider_hist50_ood import (
    DOMAINS, METRICS, NAMES, atomic, audit_saved_model, canonical, digest, read,
    require, rows, table, verify_cache,
)
from report_decider_stage3_hist50_ood import compare, result_files, verify_files
from run_decider_latest_rating_ood import atomic_json, require_free_gpus

CACHE = ROOT / 'data/processed/decider_rating_ood_hist50_capped10k_8k_v1'
CACHE_SHA = '80817a949031ed7c416e365190d8810fe5667fd6045fbd2b3a4a6e88ff0563e8'
MODEL = ROOT / 'data/models/decider_2b_v8'
MODEL_LOCK = ROOT / 'configs/decider_model_lock.json'
BASE_RESULTS = ROOT / 'runs/decider_stage2_step2000_hist50_ood_20260929/base'
BASE_PINS = {
    'COMPLETE': '2afa77d899e859cc97ff9b02059542124cb8b3cf8bbb46b34b1abb888bfb01cd',
    'run_config.json': 'a21ae5c277239ac48a700f5ab90170ba4c31095034ea30907239612360cea66d',
}
COUNTS = dict(zip(DOMAINS, (2985, 3510, 10000)))
from amazon_candidate_resources import PHYSICAL_DEVICES, WORLD_SIZE, CUDA_DEVICE_MASK
DEVICES = PHYSICAL_DEVICES
ADAPTER_FILES = {'adapter_model.safetensors', 'adapter_config.json', 'run_config.json', 'progress.json', 'COMPLETE'}
SOURCE_PINS = {
    'scripts/evaluate_decider_rating_ood.py': 'a91ee4d57246d52b51512f3fade951fc45e89958cdbd34075b27837e591c15c6',
    'scripts/evaluate_decider_benchmarks.py': '8bdf8f1a465618755a1d541744b3d13ba587197ef9ea0886238217b6a3fb1615',
    'src/decider_usersim/runtime.py': '5b5b5fa7569e6234401e2d0f653911336353c40e7ada3e10291c23c64a6b9b19',
    'vendor/decider/decider/model.py': '2feae466895e84b7637ee3504522d809d88dded0b290f6c87b071e4b7f43e027',
    'vendor/decider/decider/prompt.py': '46f8158cd00c708408f6340340517c5a0c50fb0a339d0e46cd0a30f8801624cd',
}
HELPERS = ('scripts/evaluate_decider_amazon_candidate_rating_ood.py', 'scripts/amazon_candidate_resources.py', 'scripts/report_decider_hist50_ood.py',
           'scripts/report_decider_stage3_hist50_ood.py', 'scripts/run_decider_latest_rating_ood.py')
GPU_LOCKS = (ROOT / 'logs/runs/kev_gpu0_7.lock', ROOT / 'logs/runs/decider_gpu5_6.lock')
# Public parent-controller freeze contract; checkpoint artifacts are bound per epoch.
SOURCES = tuple(dict.fromkeys([*SOURCE_PINS, *HELPERS]))
EVIDENCE_PATHS = (CACHE / 'manifest.json', CACHE / 'COMPLETE', MODEL_LOCK,
                  *result_files(BASE_RESULTS),
                  ROOT / 'results/decider_rating_ood_hist50_raw_independent_audit.json',
                  ROOT / 'results/decider_rating_ood_hist50_native_independent_audit.json')


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def base_identity(base):
    return {key: value for key, value in base.items() if key not in ('path', 'model_lock_path')}


def adapter_header(path, model_config):
    """Check every expected LoRA A/B name and rank, reading only safetensor metadata."""
    from safetensors import safe_open
    config = read(path / 'adapter_config.json')
    rank = config.get('r')
    require(type(rank) is int and rank > 0 and not config.get('rank_pattern'), 'Unsupported LoRA rank configuration')
    expected = set()
    for layer, kind in enumerate(model_config['layer_types']):
        modules = ['mlp.' + name for name in ('down_proj', 'gate_proj', 'up_proj')]
        if kind == 'linear_attention':
            modules += ['linear_attn.' + name for name in ('in_proj_a', 'in_proj_b', 'in_proj_qkv', 'in_proj_z', 'out_proj')]
        else:
            require(kind == 'full_attention', 'Unknown pinned base layer type')
            modules += ['self_attn.' + name for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj')]
        expected.update(f'base_model.model.model.layers.{layer}.{module}.lora_{side}.weight'
                        for module in modules for side in ('A', 'B'))
    require(len(expected) == 372, 'Pinned base must have exactly 372 LoRA tensors')
    with safe_open(path / 'adapter_model.safetensors', framework='pt', device='cpu') as handle:
        require(set(handle.keys()) == expected, 'Adapter does not contain the complete 372 LoRA tensor names')
        shapes = {key: handle.get_slice(key).get_shape() for key in sorted(expected)}
    for key, shape in shapes.items():
        require(len(shape) == 2 and all(type(size) is int and size > 0 for size in shape)
                and shape[0 if '.lora_A.' in key else 1] == rank, 'Invalid LoRA tensor rank/shape: ' + key)
    return {'n_tensors': len(shapes), 'rank': rank, 'tensor_shapes_sha256': hashlib.sha256(canonical(shapes)).hexdigest()}


def checkpoint_proof(adapter, model):
    path = Path(adapter['path'])
    require(set(adapter['files_sha256']) == ADAPTER_FILES, 'Incomplete checkpoint identity')
    verify_files(path, adapter['files_sha256'], 'Complete checkpoint')
    training = read(path / 'run_config.json')
    require(training.get('smoke') is not True, 'A smoke checkpoint cannot be reported as an epoch checkpoint')
    marker_text = (path / 'COMPLETE').read_text().strip()
    if marker_text != 'complete':
        marker = json.loads(marker_text)
        require(marker.get('adapter_sha256') == adapter['files_sha256']['adapter_model.safetensors']
                and marker.get('run_config_sha256') == adapter['files_sha256']['run_config.json'],
                'Checkpoint COMPLETE hashes differ from actual checkpoint files')
    require(read(path / 'progress.json') == adapter['progress']
            and read(path / 'adapter_config.json') == adapter['config'], 'Checkpoint metadata changed')
    return adapter_header(path, read(Path(model) / 'config.json'))


def inference_config(config, cache):
    return {'schema_version': 1, 'base': config['base'], 'adapter': config['adapter'],
            'cache': config['cache'], 'cache_manifest_sha256': config['cache_manifest_sha256'],
            'cache_manifest': cache, 'protocol': cache['protocol'], 'n_questions': cache['n_questions'],
            'world_size': WORLD_SIZE, 'micro_max_rows': config['micro_max_rows'],
            'micro_max_tokens': config['micro_max_tokens'], 'source_sha256': config['source_sha256'],
            'packages': config['packages']}


def verify_frozen(config):
    verify_files(ROOT, config['source_sha256'], 'Frozen evaluator')
    verify_files(ROOT, config['wrapper_source_sha256'], 'Frozen epoch auditor')
    verify_files(Path(config['base']['path']), config['base']['files_sha256'], 'Pinned base model')
    require(digest(config['base']['model_lock_path']) == config['base']['model_lock_sha256'], 'Pinned model lock changed')
    verify_files(Path(config['adapter']['path']), config['adapter']['files_sha256'], 'Complete checkpoint')
    verify_files(Path(config['base_results']), config['reference_files_sha256'], 'Original zero-shot')
    require(config['source_sha256'] == SOURCE_PINS and config['cache_manifest_sha256'] == CACHE_SHA,
            'Changed source/cohort pin')
    require(all(config['reference_files_sha256'][name] == value for name, value in BASE_PINS.items()),
            'Changed original zero-shot pin')
    require(type(config['world_size']) is int and config['world_size'] == WORLD_SIZE
            and config['physical_devices'] == list(DEVICES), 'Expected two ranks on physical GPUs 6,7')


def prepare(args):
    """CPU preflight; write a deterministic immutable identity before inference."""
    from evaluate_decider_benchmarks import model_identity
    out = Path(args.out).resolve()
    adapter = Path(args.adapter).resolve(); model = Path(args.model).resolve(); cache_path = Path(args.cache).resolve()
    reference = Path(args.base_results).resolve()
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.label) is not None
            and args.label != 'base_zero_shot', 'Invalid/reserved epoch label')
    protected = [model, cache_path, reference, adapter.parents[1] if adapter.parent.name == 'checkpoints' else adapter]
    require(all(out != path and path not in out.parents and out not in path.parents for path in protected),
            'Epoch OOD output must be outside model/cache/reference/training directories')
    verify_files(ROOT, SOURCE_PINS, 'Pinned evaluator')
    verify_files(reference, BASE_PINS, 'Original zero-shot anchor')
    cache, cache_proof = verify_cache(cache_path, CACHE_SHA)
    require(cache['max_length'] == 8192 and {d: cache['domains'][d]['n_questions'] for d in DOMAINS} == COUNTS,
            'Expected the unchanged 16,495-question native8k cohort')
    base, adapter_identity = model_identity(model, adapter, args.model_lock)
    header = checkpoint_proof(adapter_identity, model)
    baseline, baseline_proof, _ = audit_saved_model(reference, cache_path, cache, CACHE_SHA)
    require(baseline['adapter'] is None and base_identity(baseline['base']) == base_identity(base),
            'Original zero-shot and checkpoint must use the same released v8 base')
    config = {'schema_version': 1, 'label': args.label, 'out': str(out), 'base': base, 'adapter': adapter_identity,
              'cache': str(cache_path), 'cache_manifest_sha256': CACHE_SHA, 'n_questions': cache['n_questions'],
              'base_results': str(reference), 'reference_files_sha256': {
                  str(path.relative_to(reference)): digest(path) for path in result_files(reference)},
              'physical_devices': list(DEVICES), 'world_size': WORLD_SIZE,
              'micro_max_rows': args.micro_max_rows, 'micro_max_tokens': args.micro_max_tokens,
              'source_sha256': SOURCE_PINS, 'wrapper_source_sha256': {name: digest(ROOT / name) for name in HELPERS},
              'packages': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'peft')},
              'adapter_header': header, 'checkpoint_selection': 'fixed epoch boundary; never selected on OOD'}
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'epoch_config.json'
    if path.exists():
        require(read(path) == config, 'Resume requires the identical epoch label, checkpoint, inputs, code and execution settings')
    else:
        require(not (out / 'inference').exists() and not (out / 'COMPLETE').exists(),
                'Unowned inference/completion output lacks epoch_config.json')
        atomic_json(path, config)
        atomic_json(out / 'preflight.json', {'status': 'PASS', 'cache': cache_proof, 'original_zero_shot': baseline_proof,
                                          'adapter_header': header})
    verify_frozen(config)
    existing = out / 'inference/run_config.json'
    if existing.exists():
        require(read(existing) == inference_config(config, cache), 'Existing inference configuration differs from pinned epoch')
    return config, cache, cache_proof


def loading_proof(directory):
    proof = {}
    for rank in range(WORLD_SIZE):
        path = directory / f'loading_info.rank{rank}.json'
        require(path.is_file(), f'Missing rank {rank} adapter loading proof')
        info = read(path)
        require(all(key in info and info[key] == [] for key in
                    ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
                and info.get('adapter_tensors_exactly_verified') == 372,
                f'Rank {rank} did not completely load and verify all 372 adapter tensors')
        proof[path.name] = digest(path)
    return proof


def sealed_shards(config, cache):
    """Read sealed journals without modifying them; reject duplicates, gaps or damage."""
    from evaluate_decider_rating_ood import rating_text, validate_rating_prediction
    directory = Path(config['out']) / 'inference'
    actual = read(directory / 'run_config.json')
    require(actual == inference_config(config, cache), 'Shard configuration differs from pinned epoch')
    fingerprint = hashlib.sha256(canonical(actual)).hexdigest()
    expected = {row['index']: dict(row, options=[rating_text(v) for v in row['rating_values']])
                for row in rows(Path(config['cache']) / 'records.jsonl')}
    merged, proof = [], {}
    for domain in DOMAINS:
        spec = cache['domains'][domain]
        indices = range(spec['first_index'], spec['first_index'] + spec['n_questions'])
        for rank in range(WORLD_SIZE):
            path = directory / 'shards' / f'{domain}.rank{rank}.jsonl'
            marker_path = path.with_suffix('.COMPLETE.json')
            require(path.is_file() and marker_path.is_file(), 'Missing sealed rank shard: ' + str(path))
            marker = read(marker_path); assigned = {i for i in indices if i % WORLD_SIZE == rank}
            require(marker.get('config_sha256') == fingerprint and marker.get('n_questions') == len(assigned)
                    and marker.get('sha256') == digest(path), 'Rank shard seal/configuration differs: ' + str(path))
            seen = set()
            with path.open('rb') as handle:
                for line in handle:
                    require(line.endswith(b'\n'), 'Sealed rank shard has an unterminated record')
                    row = json.loads(line); index = row['index']
                    require(type(index) is int and index in assigned and index not in seen,
                            'Rank shard contains duplicate/unassigned question')
                    validate_rating_prediction(row, expected[index])
                    seen.add(index); merged.append(row)
            require(seen == assigned, 'Incomplete sealed rank shard coverage')
            for item in (path, marker_path):
                proof[str(item.relative_to(directory))] = digest(item)
    merged.sort(key=lambda row: row['index'])
    require([row['index'] for row in merged] == list(range(cache['n_questions'])), 'Incomplete full shard coverage')
    return merged, proof


def recover_complete_shards(config, cache):
    """CPU-only recovery after inference finished but rank0 aggregation was interrupted."""
    from evaluate_decider_rating_ood import rating_metrics
    from evaluate_decider_benchmarks import write_predictions
    directory = Path(config['out']) / 'inference'
    if (directory / 'COMPLETE').exists():
        return True
    if not (directory / 'run_config.json').exists() or not all(
        (directory / 'shards' / f'{domain}.rank{rank}.COMPLETE.json').is_file()
        for domain in DOMAINS for rank in range(WORLD_SIZE)
    ):
        return False
    loading_proof(directory)
    merged, _ = sealed_shards(config, cache)
    fingerprint = hashlib.sha256(canonical(read(directory / 'run_config.json'))).hexdigest()
    domain_results = {}; (directory / 'domains').mkdir(exist_ok=True)
    for domain in DOMAINS:
        selected = [row for row in merged if row['domain'] == domain]
        result = {'domain': domain, 'config_sha256': fingerprint, 'cache_manifest_sha256': config['cache_manifest_sha256'],
                  'protocol': cache['protocol'], **rating_metrics(selected, cache['domains'][domain]['rating_values'])}
        pp = directory / 'domains' / f'{domain}.predictions.jsonl'; mp = pp.with_name(f'{domain}.metrics.json')
        write_predictions(pp, selected); atomic_json(mp, result)
        atomic_json(pp.with_name(f'{domain}.COMPLETE'), {'config_sha256': fingerprint, 'n_questions': len(selected),
                    'predictions_sha256': digest(pp), 'metrics_sha256': digest(mp)})
        domain_results[domain] = result
    result = {'config_sha256': fingerprint, 'cache_manifest_sha256': config['cache_manifest_sha256'],
              'protocol': cache['protocol'], 'base': config['base'], 'adapter': config['adapter'],
              'n_questions': len(merged), 'domains': domain_results,
              'overall_accuracy': sum(row['correct'] for row in merged) / len(merged),
              'overall_nll': math.fsum(row['nll'] for row in merged) / len(merged),
              'cross_domain_mae': 'not pooled because domain rating scales can differ', 'elapsed_s': None,
              'completed_at': now(), 'completion_method': 'CPU merge of all six sealed rank shards; no new inference'}
    write_predictions(directory / 'predictions.jsonl', merged); atomic_json(directory / 'metrics.json', result)
    atomic_json(directory / 'COMPLETE', {'config_sha256': fingerprint, 'n_questions': len(merged),
                'files_sha256': {name: digest(directory / name) for name in ('predictions.jsonl', 'metrics.json')}})
    return True


def audit_epoch(config, cache, cache_proof):
    directory = Path(config['out']) / 'inference'
    require((directory / 'COMPLETE').is_file(), 'Inference suite is not COMPLETE')
    verify_frozen(config)
    loading = loading_proof(directory)
    shard_rows, shard_hashes = sealed_shards(config, cache)
    candidate, candidate_proof, decisions = audit_saved_model(directory, Path(config['cache']), cache, config['cache_manifest_sha256'])
    baseline, baseline_proof, base_decisions = audit_saved_model(Path(config['base_results']), Path(config['cache']), cache, config['cache_manifest_sha256'])
    require(candidate['adapter'] == config['adapter'] and candidate['base'] == config['base'], 'Evaluated checkpoint/base identity differs')
    require(baseline['adapter'] is None and base_identity(candidate['base']) == base_identity(baseline['base']), 'Zero-shot base identity differs')
    # Shard provenance must certify the exact suite bytes/values being reported.
    require(list(rows(directory / 'predictions.jsonl')) == shard_rows, 'Suite predictions differ from sealed rank shards')
    label = config['label']
    audit = {'status': 'PASS', 'label': label, 'n_questions': cache['n_questions'], 'all_paired_identities_equal': True,
             'cache': cache_proof, 'models': {'base_zero_shot': baseline_proof, label: candidate_proof},
             'loading_info_sha256': loading, 'rank_shards_sha256': shard_hashes,
             'adapter_tensors_exactly_verified_per_rank': 372, 'n_ranks': WORLD_SIZE,
             'epoch_config_sha256': digest(Path(config['out']) / 'epoch_config.json'),
             'native_inputs_and_labels_unchanged': True, 'ood_checkpoint_selection': False,
             'method': 'All native token hashes, paired IDs/GT/history, probabilities/logits/NLL, '
                       '372-tensor loading per rank, sealed shard/suite equality and metrics independently verified.'}
    return {'label': label, 'n_questions': cache['n_questions'], 'checkpoint': config['adapter'],
            'checkpoint_selection': config['checkpoint_selection'], 'models': {'base_zero_shot': baseline, label: candidate},
            'comparison': {'reference': 'base_zero_shot', 'candidate': label,
                           'domains': compare(baseline, candidate, base_decisions, decisions, cache)},
            'raw_predictions': str(directory / 'predictions.jsonl'), 'audit': audit}


def render_report(payload):
    label = payload['label']; number = lambda value: 'NA' if value is None else f'{value:.6f}'
    lines = [f'# Epoch OOD · {label}', '', f"独立审核：PASS；每模型 {payload['n_questions']:,} 条。", '',
             '使用既有完全相同的三域均衡 native8k cohort，实际可见的严格过去历史至少 50 条。1–5 分选项固定，T=1，无校准；目标评分及目标评论不进入输入。', '',
             '原始 v8 zero-shot 复用已封存完整结果。当前 checkpoint 按训练 epoch 边界固定，不能用这些 OOD 测试表现选择最佳 checkpoint。', '',
             'Google Local 的范围仅为 2021 New York，不能泛化为美国全国。', '',
             '硬相关：argmax 评分与 GT；期望相关：Σ p(r)r 与 GT。Spearman 对并列值使用平均秩；常量预测相关为 NA。', '']
    table(lines, ['模型', '域', 'N', 'Acc', 'MacroF1', 'MAE', 'NLL', '硬 Pearson', '期望 Pearson', '硬 Spearman', '期望 Spearman'],
          [[name, NAMES[domain], metric['n_questions'], *[number(metric[key]) for key in METRICS]]
           for name, model in payload['models'].items() for domain, metric in model['domains'].items()])
    lines += ['## 相对原始 v8 zero-shot 的同题配对差值', '']
    table(lines, ['域', '预测改变', '错→对', '对→错', *['Δ ' + key for key in METRICS]],
          [[NAMES[domain], item['changed_predictions'], item['reference_wrong_candidate_correct'], item['reference_correct_candidate_wrong'],
            *[number(item['delta'][key]) for key in METRICS]] for domain, item in payload['comparison']['domains'].items()])
    lines += ['## 每评分指标', '']
    table(lines, ['模型', '域', '评分', 'GT 数', '预测数', 'Precision', 'Recall', 'F1'],
          [[name, NAMES[domain], cls['rating'], cls['support'], cls['predicted_count'],
            *[number(cls[key]) for key in ('precision', 'recall', 'f1')]]
           for name, model in payload['models'].items() for domain, metric in model['domains'].items() for cls in metric['per_class']])
    lines += [f"完整原始预测：`{payload['raw_predictions']}`。所有输入/GT 逐题一致、两个 rank 各 372 个 LoRA 张量完整加载并逐值相等、rank shards 与 suite 一致，才封存本报告。", '']
    return '\n'.join(lines)


def completion_artifacts(out):
    paths = [out / name for name in ('epoch_config.json', 'preflight.json', 'report.md', 'comparison.json', 'paired_audit.json')]
    paths += result_files(out / 'inference')
    paths += [out / 'inference' / f'loading_info.rank{rank}.json' for rank in range(WORLD_SIZE)]
    paths += [out / 'inference/shards' / f'{domain}.rank{rank}{suffix}'
              for domain in DOMAINS for rank in range(WORLD_SIZE) for suffix in ('.jsonl', '.COMPLETE.json')]
    return paths


def finalize(config, cache, cache_proof):
    out = Path(config['out'])
    if (out / 'COMPLETE').exists():
        marker = read(out / 'COMPLETE')
        require(marker.get('status') == 'PASS' and marker.get('epoch_config_sha256') == digest(out / 'epoch_config.json'),
                'Epoch completion marker/configuration changed')
        require(marker.get('label') == config['label'] and marker.get('n_questions') == cache['n_questions']
                and set(marker['files_sha256']) == {str(path.relative_to(out)) for path in completion_artifacts(out)},
                'Epoch completion seal has incomplete artifact coverage')
        verify_frozen(config)
        verify_files(out, marker['files_sha256'], 'Sealed epoch evaluation')
        return marker
    payload = audit_epoch(config, cache, cache_proof)
    atomic(out / 'report.md', render_report(payload))
    atomic_json(out / 'comparison.json', payload)
    atomic_json(out / 'paired_audit.json', payload['audit'])
    artifacts = completion_artifacts(out)
    marker = {'status': 'PASS', 'label': config['label'], 'completed_at': now(), 'n_questions': cache['n_questions'],
              'epoch_config_sha256': digest(out / 'epoch_config.json'),
              'files_sha256': {str(path.relative_to(out)): digest(path) for path in artifacts}}
    atomic_json(out / 'COMPLETE', marker)
    return marker


def command(config):
    directory = Path(config['out']) / 'inference'
    argv = [str(ROOT / '.venv-decider/bin/torchrun'), '--standalone', f'--nproc_per_node={WORLD_SIZE}',
            str(ROOT / 'scripts/evaluate_decider_rating_ood.py'), 'evaluate', '--model', config['base']['path'],
            '--model-lock', config['base']['model_lock_path'], '--cache', config['cache'],
            '--adapter', config['adapter']['path'], '--out', str(directory),
            '--micro-max-rows', str(config['micro_max_rows']), '--micro-max-tokens', str(config['micro_max_tokens']),
            '--log-every', '200']
    return argv + (['--resume'] if (directory / 'run_config.json').exists() else [])


def launch(config):
    out = Path(config['out']); stopped = [False]
    def request_stop(*_):
        stopped[0] = True
    old_handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    child = None
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=CUDA_DEVICE_MASK, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', NCCL_IB_DISABLE='1', NCCL_P2P_DISABLE='1',
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                   PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider'))
        argv = command(config)
        with (out / 'inference.log').open('a') as log:
            child = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            atomic_json(out / 'launch.json', {'pid': child.pid, 'argv': argv, 'started_at': now(), 'physical_devices': list(DEVICES)})
            while child.poll() is None:
                if stopped[0] or (out / 'STOP').exists():
                    raise KeyboardInterrupt('OOD safe stop requested; rank journals can resume')
                time.sleep(1)
            require(child.returncode == 0, f'OOD evaluator returned {child.returncode}; complete rank journals are reusable')
    finally:
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait(timeout=10)
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def run_evaluation(args):
    """Importable orchestration helper; accepts the Namespace returned by parse_args."""
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((out / 'controller.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config, cache, cache_proof = prepare(args)
        if args.prepare_only:
            return {'status': 'PREPARED', 'out': str(out), 'epoch_config_sha256': digest(out / 'epoch_config.json')}
        if (out / 'COMPLETE').exists() or recover_complete_shards(config, cache):
            return finalize(config, cache, cache_proof)
        require(not args.audit_only, 'CPU audit-only needs a COMPLETE suite or all six sealed rank shards')
        require(not (out / 'STOP').exists(), 'Remove STOP after deciding to resume this evaluation')
        if not args.parent_locks_held:
            for path in GPU_LOCKS:
                path.parent.mkdir(parents=True, exist_ok=True)
                gpu_lock = stack.enter_context(path.open('a'))
                fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            atomic_json(out / 'gpu_snapshot_before.json', require_free_gpus(DEVICES))
        launch(config)
        return finalize(config, cache, cache_proof)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', required=True); parser.add_argument('--out', required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--model', default=str(MODEL)); parser.add_argument('--model-lock', default=str(MODEL_LOCK))
    parser.add_argument('--cache', default=str(CACHE)); parser.add_argument('--base-results', default=str(BASE_RESULTS))
    parser.add_argument('--micro-max-rows', type=int, default=128); parser.add_argument('--micro-max-tokens', type=int, default=131072)
    parser.add_argument('--parent-locks-held', action='store_true', help='Parent owns and has checked physical GPUs 6,7')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true'); mode.add_argument('--audit-only', action='store_true')
    args = parser.parse_args(argv)
    if args.micro_max_rows < 1 or args.micro_max_tokens < 8192:
        parser.error('Microbatch rows must be positive and tokens must accommodate one native8k row')
    return args


if __name__ == '__main__':
    result = run_evaluation(parse_args())
    print(json.dumps({key: value for key, value in result.items() if key != 'files_sha256'}, ensure_ascii=False), flush=True)
