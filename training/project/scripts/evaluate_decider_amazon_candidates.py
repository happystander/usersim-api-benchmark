#!/usr/bin/env python3
"""Independent, sealed 5k nominal candidate evaluation; no training or retrieval.

Use two torchrun ranks on physical GPUs 6,7. First evaluate the original
joint-SFT epoch1 step4375 adapter without --reference-results. Later candidate-RL
checkpoints require that complete baseline directory, preserving every option
probability and the exact frozen tokens/GT/candidate order for KL comparisons.
--prepare-only performs CPU provenance checks and freezes the same run config.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
import evaluate_decider_benchmarks as common
from decider_usersim.amazon_candidate_data import AmazonCandidateDataset, verify_amazon_candidate_dataset
from amazon_candidate_resources import PHYSICAL_DEVICES, WORLD_SIZE, validate_runtime_devices

SFT_ADAPTER = ROOT / 'runs/decider_joint_sft210k_then_rl50k_20261007/sft/checkpoints/step_00004375'
SFT_STAGE = 'joint_sft_stage1_stage2_native210k'
RL_STAGE = 'amazon_sasrec_nominal_candidate_exact_reward50k_v1'
SCHEMA = 'amazon_sasrec_candidate_test_v1'
DEVICES = list(PHYSICAL_DEVICES)
LEGACY_DEVICES = [0, 3, 6, 7]
FAILURE_DIRECTORY = None
EXECUTION_ID = None
PROTOCOL = {
    'name': SCHEMA, 'split': 'test', 'n_questions': 5000, 'layout': 'plain state_first',
    'temperature': 1.0, 'precision': 'bf16', 'max_length': 10000,
    'inputs': 'sealed native eight-file cache; gold stays outside input; no retrieval or option reshuffle',
    'scoring': 'restricted native letter logits; BF16 forward then FP32 log_softmax',
    'ranking': 'score descending, ties choose smaller frozen option index',
    'reward': 'nominal exact match: expected reward = probability of GT',
    'hit_at_1': 'identical to accuracy of the frozen candidate MCQ',
    'mrr': 'mean reciprocal rank of the one GT among frozen options',
    'ndcg_at_k': 'mean 1/log2(GT rank+1), one relevant item, K=row option count',
    'macro_f1': 'mean over domain/K/position classes represented in group; all configured positions included',
    'nll': 'mean negative log-softmax probability of GT; no clipping',
    'kl': 'KL(current||fixed joint-SFT4375 full native option probabilities)',
    'correlation': 'undefined for nominal shuffled option positions; no Pearson/Spearman',
    'retrieval_scope': 'candidate-choice metrics; GT injection is reported separately; not whole-catalog retrieval',
    'end_to_end_scope': 'fixed SASRec original Top-K + this policy; balanced long-history target population; absent original GT contributes zero',
    'updates': 'none; frozen model, no optimizer, backward, training or benchmark selection',
}
SOURCE_NAMES = (
    'scripts/amazon_candidate_resources.py',
    'scripts/evaluate_decider_amazon_candidates.py', 'scripts/evaluate_decider_benchmarks.py',
    'scripts/evaluate_decider_joint_epoch_ood.py', 'scripts/train_decider_amazon_candidate_rl.py',
    'scripts/report_decider_stage3_hist50_ood.py',
    'src/decider_usersim/amazon_candidate_data.py', 'src/decider_usersim/data.py',
    'src/decider_usersim/runtime.py', 'src/decider_usersim/movielens_stage2.py',
    'vendor/decider/decider/model.py', 'vendor/decider/decider/prompt.py',
    'vendor/decider/decider/systemone.py',
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def ranked_indices(probabilities):
    return sorted(range(len(probabilities)), key=lambda i: (-probabilities[i], i))


def reference_statistics(probabilities, reference, gold):
    require(len(reference) == len(probabilities) and all(numeric(q) and 0 < q <= 1 for q in reference)
            and abs(math.fsum(reference) - 1) <= 1e-5, 'Fixed reference must contain all positive normalized options')
    kl = math.fsum(p * (math.log(p) - math.log(q)) for p, q in zip(probabilities, reference) if p > 0)
    require(kl >= -1e-6, 'Invalid negative KL to fixed reference')
    return {'kl_to_reference': kl, 'reference_expected_reward': reference[gold],
            'expected_reward_gain': probabilities[gold] - reference[gold],
            'reference_prediction': ranked_indices(reference)[0]}


def prediction_record(row, logits, probabilities, nll, reference=None):
    record = dict(row)
    gold, k = row['correct_index'], row['n_options']
    order = ranked_indices(probabilities)
    gt_rank = order.index(gold) + 1
    record.update(logits=list(logits), probabilities=list(probabilities), prediction=order[0],
                  correct=order[0] == gold, nll=float(nll), gold_rank=gt_rank,
                  reciprocal_rank=1 / gt_rank, ndcg_at_k=1 / math.log2(gt_rank + 1),
                  expected_reward=probabilities[gold])
    require(len(order) == k, 'Unexpected option count during inference')
    if reference is not None:
        record['reference_probabilities'] = list(reference)
        record.update(reference_statistics(probabilities, reference, gold))
    validate_prediction(record, row, reference)
    return record


def validate_prediction(record, row, reference=None):
    """Reject drift of ANY selected-row field, native identity, GT or option order."""
    for key, expected in row.items():
        require(key in record and type(record[key]) is type(expected) and record[key] == expected,
                'Prediction/cache row identity mismatch: ' + key)
    k, gold = row['n_options'], row['correct_index']
    p, z = record.get('probabilities'), record.get('logits')
    require(isinstance(p, list) and isinstance(z, list) and len(p) == len(z) == k
            and all(numeric(v) for v in p + z) and all(0 <= v <= 1 for v in p)
            and abs(math.fsum(p) - 1) <= 1e-5, 'Invalid native logits/probabilities')
    shift = [v - max(z) for v in z]
    logden = math.log(math.fsum(math.exp(v) for v in shift))
    require(all(abs(p[i] - math.exp(shift[i] - logden)) <= 2e-6 for i in range(k)),
            'Probabilities are not T=1 native option softmax')
    order = ranked_indices(p)
    gt_rank = order.index(gold) + 1
    require(type(record.get('prediction')) is int and record['prediction'] == order[0]
            and type(record.get('correct')) is bool and record['correct'] == (order[0] == gold)
            and type(record.get('gold_rank')) is int and record['gold_rank'] == gt_rank,
            'Decision/GT ranking differs from frozen option scores')
    expected = {'nll': logden - shift[gold], 'reciprocal_rank': 1 / gt_rank,
                'ndcg_at_k': 1 / math.log2(gt_rank + 1), 'expected_reward': p[gold]}
    for key, value in expected.items():
        require(numeric(record.get(key)) and abs(record[key] - value) <= (2e-5 if key == 'nll' else 1e-8),
                'Prediction metric differs from scores: ' + key)
    if reference is None:
        require(not any(key in record for key in ('reference_probabilities', 'kl_to_reference',
                    'reference_expected_reward', 'expected_reward_gain', 'reference_prediction')),
                'Baseline prediction must not claim an unbound reference')
    else:
        require(record.get('reference_probabilities') == list(reference), 'Frozen reference probability mismatch')
        expected = reference_statistics(p, reference, gold)
        for key, value in expected.items():
            require(numeric(record.get(key)) and abs(record[key] - value) <= 1e-8,
                    'Reference statistic differs from exact paired probabilities: ' + key)


def metric_group(records):
    """Positions are separate classes within each domain/K task, never ordinal."""
    n = len(records)
    if not n:
        return {'n_questions': 0, 'accuracy': None, 'hit_at_1': None, 'macro_f1': None,
                'mrr': None, 'ndcg_at_k': None, 'nll': None, 'expected_reward': None,
                'original_topk_recall': None, 'end_to_end_top1_accuracy': None,
                'end_to_end_mrr': None, 'end_to_end_ndcg_at_k': None,
                'kl_to_reference': None, 'reference_expected_reward': None, 'expected_reward_gain': None}
    tasks = defaultdict(list)
    for row in records:
        tasks[(row['domain'], row['n_options'])].append(row)
    f1, matrices = [], {}
    for (domain, k), rows in sorted(tasks.items()):
        matrix = [[0] * k for _ in range(k)]
        for row in rows:
            matrix[row['correct_index']][row['prediction']] += 1
        per_class = []
        for c in range(k):
            actual, predicted, tp = sum(matrix[c]), sum(line[c] for line in matrix), matrix[c][c]
            value = 2 * tp / (actual + predicted) if actual + predicted else 0.0
            f1.append(value)
            per_class.append({'position': c, 'support': actual, 'predicted': predicted, 'f1': value,
                              'precision': tp / predicted if predicted else 0.0,
                              'recall': tp / actual if actual else 0.0})
        matrices[f'{domain}/k{k}'] = {'n_options': k, 'confusion_matrix': matrix, 'per_class': per_class}
    mean = lambda key: math.fsum(row[key] for row in records) / n
    accuracy = math.fsum(row['correct'] for row in records) / n
    referenced = ['reference_probabilities' in row for row in records]
    require(all(referenced) or not any(referenced), 'Mixed referenced/unreferenced evaluation records')
    result = {'n_questions': n, 'correct': sum(row['correct'] for row in records),
              'accuracy': accuracy, 'hit_at_1': accuracy, 'micro_f1': accuracy,
              'macro_f1': math.fsum(f1) / len(f1), 'n_macro_classes': len(f1),
              'mrr': mean('reciprocal_rank'), 'ndcg_at_k': mean('ndcg_at_k'), 'nll': mean('nll'),
              'expected_reward': mean('expected_reward'), 'mean_confidence': math.fsum(max(row['probabilities']) for row in records) / n,
              'entropy': math.fsum(-math.fsum(p * math.log(p) for p in row['probabilities'] if p > 0) for row in records) / n,
              'uniform_random_expected_accuracy': math.fsum(1 / row['n_options'] for row in records) / n,
              'gt_injected_count': sum(row['gt_injected'] for row in records),
              'gt_natural_in_top_k_count': sum(not row['gt_injected'] for row in records),
              'original_topk_recall': math.fsum(not row['gt_injected'] for row in records) / n,
              'end_to_end_top1_accuracy': math.fsum(row['correct'] and not row['gt_injected'] for row in records) / n,
              'end_to_end_mrr': math.fsum(row['reciprocal_rank'] if not row['gt_injected'] else 0 for row in records) / n,
              'end_to_end_ndcg_at_k': math.fsum(row['ndcg_at_k'] if not row['gt_injected'] else 0 for row in records) / n,
              'task_position_classes': matrices}
    for key in ('kl_to_reference', 'reference_expected_reward', 'expected_reward_gain'):
        result[key] = mean(key) if all(referenced) else None
    if all(referenced):
        result['reference_agreement'] = math.fsum(row['prediction'] == row['reference_prediction'] for row in records) / n
        result['reference_accuracy'] = math.fsum(row['correct_index'] == row['reference_prediction'] for row in records) / n
        result['rl_objective'] = -.7 * result['expected_reward'] + .3 * result['nll'] + .001 * result['kl_to_reference']
    return result


def summarize_predictions(records):
    require(len({row['sample_id'] for row in records}) == len(records), 'Duplicate evaluation sample identity')
    axes = {
        'by_domain': lambda row: row['domain'],
        'by_k': lambda row: f'k{row["n_options"]}',
        'by_domain_k': lambda row: f'{row["domain"]}/k{row["n_options"]}',
        'by_gt_injected': lambda row: 'gt_injected' if row['gt_injected'] else 'sasrec_natural_gt_present',
        'by_domain_k_gt_injected': lambda row: f'{row["domain"]}/k{row["n_options"]}/' +
            ('gt_injected' if row['gt_injected'] else 'sasrec_natural_gt_present'),
    }
    result = {'overall': metric_group(records)}
    for name, fn in axes.items():
        groups = defaultdict(list)
        for record in records:
            groups[fn(record)].append(record)
        if name == 'by_gt_injected':
            groups.setdefault('gt_injected', [])
            groups.setdefault('sasrec_natural_gt_present', [])
        if name == 'by_domain_k_gt_injected':
            for domain, k in {(row['domain'], row['n_options']) for row in records}:
                for label in ('gt_injected', 'sasrec_natural_gt_present'):
                    groups.setdefault(f'{domain}/k{k}/{label}', [])
        result[name] = {key: metric_group(rows) for key, rows in sorted(groups.items())}
    return result


def read_journal(path, expected, *, resume=False, repair_tail=False, references=None):
    """Only explicitly resumed rank journals may truncate an interrupted last line."""
    path = Path(path)
    if not path.exists():
        return {}
    require(resume, 'Existing predictions require --resume')
    records = {}
    with path.open('r+b' if repair_tail else 'rb') as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                require(repair_tail, 'Sealed prediction has an unterminated line')
                stream.truncate(offset)
                stream.flush()
                os.fsync(stream.fileno())
                break
            record = json.loads(line)
            index = record.get('index')
            require(type(index) is int and index in expected and index not in records,
                    'Prediction journal contains duplicate/unassigned index')
            ref = None if references is None else references[index]['probabilities']
            validate_prediction(record, expected[index], ref)
            records[index] = record
    return records


def verify_loading(loading):
    require(type(loading.get('adapter_tensors_exactly_verified')) is int
            and loading['adapter_tensors_exactly_verified'] == 372
            and not loading.get('released_base_without_adapter'), 'Expected all 372 frozen adapter tensors loaded exactly')
    require(not any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')),
            'Incomplete released base loading')


def validate_model_pair(adapter, training, data_path, manifest_sha, reference_config=None):
    require(adapter is not None, 'An explicit complete LoRA adapter is required')
    require(training.get('smoke') is not True, 'Smoke checkpoints cannot be reported as production candidate evaluation')
    if reference_config is None:
        require(Path(adapter['path']).resolve() == SFT_ADAPTER.resolve()
                and training.get('stage') == SFT_STAGE
                and training.get('initialization') == 'original_unrl_v8_fresh_lora'
                and adapter['progress'].get('update') == 4375
                and adapter['progress'].get('epoch') == 1
                and adapter['progress'].get('questions_seen') == 210000
                and adapter['progress'].get('next_batch') == 0
                and adapter['progress'].get('epoch_endpoint') is True,
                'Unreferenced baseline must be the original joint-SFT first-epoch step4375')
        return {'kind': 'fixed_sft_epoch1_step4375_baseline', 'reference': None}
    ref = reference_config['adapter']
    require(reference_config.get('model_pair', {}).get('kind') == 'fixed_sft_epoch1_step4375_baseline'
            and reference_config.get('reference_results') is None
            and Path(ref['path']).resolve() == SFT_ADAPTER.resolve(), 'Reference is not the original unmodified SFT4375 baseline')
    require(training.get('stage') == RL_STAGE and training.get('ordered') is False
            and training.get('nominal_exact_match_reward') is True
            and training.get('reward_weight') == .7 and training.get('ce_weight') == .3
            and training.get('kl_weight') == .001 and training.get('temperature') == 1.
            and training.get('candidate_option_counts') == list(range(5, 11))
            and Path(training.get('data', '')).resolve() == Path(data_path).resolve()
            and training.get('data_sha256') == manifest_sha,
            'Candidate-RL model recipe/cache differs from this evaluation')
    expected = ref['files_sha256']
    for key in ('init_adapter_identity', 'reference_adapter_identity'):
        require(training.get(key) == expected, 'RL initialization/reference adapter identity differs from test baseline: ' + key)
    for key in ('init_adapter', 'reference_adapter'):
        require(Path(training.get(key, '')).resolve() == Path(ref['path']).resolve(),
                'RL initialization/reference adapter path differs from test baseline: ' + key)
    progress = adapter['progress']
    require(all(type(progress.get(key)) is int for key in ('update', 'epoch', 'next_batch', 'questions_seen'))
            and progress.get('update') in (1042, 2084) and progress.get('epoch') == progress['update'] // 1042
            and progress.get('next_batch') == 0 and progress.get('epoch_endpoint') is True
            and progress.get('questions_seen') == 50000 * progress['epoch']
            and training.get('n_train') == 50000 and training.get('updates_per_epoch') == 1042
            and training.get('epochs') == 2 and training.get('total_updates') == 2084,
            'Candidate evaluation requires the complete RL epoch1/2 endpoint')
    return {'kind': 'candidate_rl_exactly_paired_to_sft4375', 'reference': ref}


def checked_child(directory, name):
    path = (directory / name).resolve()
    require(path != directory and path.is_relative_to(directory), 'Result file escapes sealed evaluation directory')
    return path


def sealed_file_names(world=WORLD_SIZE):
    names = {'run_config.json', 'predictions.jsonl', 'metrics.json', 'dataset_audit.json'}
    for rank in range(world):
        names.update((f'loading_info.rank{rank}.json', f'shards/test.rank{rank}.jsonl',
                      f'shards/test.rank{rank}.COMPLETE.json'))
    return names


def saved_topology(config):
    """Historical four-rank references retain their original topology evidence."""
    world, devices = config.get('world_size'), config.get('physical_devices')
    require(type(world) is int and ((world == WORLD_SIZE and devices == DEVICES)
            or (world == 4 and devices == LEGACY_DEVICES)), 'Unsupported saved inference topology')
    return world


def verify_saved_evaluation(directory, dataset, *, base=None, source_sha256=None, packages=None, references=None):
    """Read-only verification of every full probability, metric, rank and seal."""
    directory = Path(directory).resolve()
    cfg, seal = read_json(directory / 'run_config.json'), read_json(directory / 'COMPLETE')
    world = saved_topology(cfg)
    require(not any((directory / f'{label}_rank{rank}.json').exists()
                    for label in ('FAILED', 'STOPPED') for rank in range(world)),
            'Evaluation has an unresolved failure/stop marker')
    fingerprint = common.json_hash(cfg)
    manifest_sha = common.digest(dataset.directory / 'manifest.json')
    require(cfg.get('schema') == SCHEMA and cfg.get('protocol') == PROTOCOL
            and cfg.get('split') == 'test' and cfg.get('n_questions') == len(dataset)
            and cfg.get('data') == str(dataset.directory)
            and cfg.get('cache_manifest_sha256') == manifest_sha
            and cfg.get('test_rows_sha256') == dataset.manifest['splits']['test']['rows_sha256'],
            'Completed evaluation protocol/cache/model inputs differ')
    require(seal.get('status') == 'PASS' and seal.get('config_sha256') == fingerprint
            and seal.get('n_questions') == len(dataset)
            and set(seal.get('files_sha256', {})) == sealed_file_names(world), 'Incomplete or unsealed candidate test evaluation')
    for name, expected in seal['files_sha256'].items():
        require(common.digest(checked_child(directory, name)) == expected, 'Sealed evaluation file changed: ' + name)
    require(cfg.get('base') == base if base is not None else True, 'Reference base model identity differs')
    if source_sha256 is not None:
        require(cfg.get('source_sha256') == source_sha256, 'Reference evaluator source identity differs')
    if packages is not None:
        require(cfg.get('packages') == packages, 'Reference evaluator package identity differs')
    require(bool(cfg.get('source_sha256')), 'Missing evaluator source evidence')
    for name, expected in cfg['source_sha256'].items():
        require(common.digest(ROOT / name) == expected, 'Frozen evaluator source changed: ' + name)
    audit = read_json(directory / 'dataset_audit.json')
    require(common.digest(directory / 'dataset_audit.json') == cfg['data_audit_sha256']
            and audit.get('status') == 'PASS' and audit.get('manifest_sha256') == manifest_sha
            and audit.get('source_file_hashes_verified') is True
            and audit.get('all_selected_native_tokens_verified') is True,
            'Reference native/source audit is incomplete')
    for name, expected in cfg.get('initialization_provenance_evidence_sha256', {}).items():
        require(common.digest(name) == expected, 'Pinned SFT initialization provenance changed')
    for key in ('base', 'adapter'):
        identity = cfg[key]
        require(isinstance(identity, dict) and bool(identity.get('files_sha256')), 'Missing model files identity')
        for name, expected in identity['files_sha256'].items():
            require(common.digest(Path(identity['path']) / name) == expected, 'Result model checkpoint changed')
    require(common.digest(cfg['base']['model_lock_path']) == cfg['base']['model_lock_sha256'], 'Pinned model lock changed')
    for entry in dataset.manifest['splits']['test']['files'].values():
        require(common.digest(dataset.directory / entry['file']) == entry['sha256'], 'Test native file changed')
    fixed_config = None
    proof = cfg.get('reference_results')
    if proof is not None:
        fixed_directory = Path(proof['path']).resolve()
        require(fixed_directory != directory, 'Evaluation cannot reference itself')
        fixed_config = read_json(fixed_directory / 'run_config.json')
        require(fixed_config.get('reference_results') is None, 'Reference must be the independently scored initial baseline')
        fixed_config, _, fixed_records = verify_saved_evaluation(fixed_directory, dataset, base=cfg['base'],
            source_sha256=cfg['source_sha256'], packages=cfg['packages'])
        require(proof.get('config_sha256') == common.json_hash(fixed_config)
                and proof.get('complete_sha256') == common.digest(fixed_directory / 'COMPLETE')
                and proof.get('files_sha256') == read_json(fixed_directory / 'COMPLETE')['files_sha256']
                and proof.get('adapter') == fixed_config['adapter'], 'Reference directory/probability seal differs from frozen proof')
        if references is not None:
            require(references == fixed_records, 'Supplied reference is not the complete fixed baseline')
        references = fixed_records
        require(all(p > 0 for row in references.values() for p in row['probabilities']),
                'Fixed baseline contains zero option probability')
    else:
        require(references is None, 'Unreferenced baseline cannot use external probabilities')
    training = read_json(Path(cfg['adapter']['path']) / 'run_config.json')
    pair = validate_model_pair(cfg['adapter'], training, dataset.directory, manifest_sha, fixed_config)
    require(cfg.get('model_pair') == pair, 'Saved model pair does not match exact checkpoint initialization/reference')
    expected_rows = {i: row for i, row in enumerate(dataset.rows)}
    merged = read_journal(directory / 'predictions.jsonl', expected_rows, resume=True, references=references)
    require(list(merged) == list(range(len(dataset))), 'Merged predictions do not retain complete canonical test order')
    shard_records = {}
    for rank in range(world):
        verify_loading(read_json(directory / f'loading_info.rank{rank}.json'))
        journal = directory / f'shards/test.rank{rank}.jsonl'
        marker = read_json(journal.with_suffix('.COMPLETE.json'))
        local = {i: row for i, row in expected_rows.items() if i % world == rank}
        require(marker.get('config_sha256') == fingerprint and marker.get('sha256') == common.digest(journal)
                and marker.get('n_questions') == len(local), 'Invalid completed rank journal seal')
        records = read_journal(journal, local, resume=True, references=references)
        require(set(records) == set(local), 'Incomplete rank coverage')
        require(all(merged[i] == row for i, row in records.items()), 'Rank probabilities differ from merged predictions')
        shard_records.update(records)
    require(set(shard_records) == set(expected_rows), 'Missing or overlapping rank coverage')
    records = list(merged.values())
    metrics = read_json(directory / 'metrics.json')
    require(metrics.get('config_sha256') == fingerprint and metrics.get('n_questions') == len(dataset)
            and metrics.get('base') == cfg['base'] and metrics.get('adapter') == cfg['adapter']
            and metrics.get('cache_manifest_sha256') == manifest_sha and metrics.get('protocol') == PROTOCOL
            and metrics.get('reference_results') == cfg.get('reference_results')
            and metrics.get('model_pair') == cfg.get('model_pair')
            and metrics.get('summary') == summarize_predictions(records), 'Saved metrics differ from full probability recomputation')
    return cfg, metrics, merged


def reference_evaluation(directory, dataset, base, sources, packages):
    cfg, _, records = verify_saved_evaluation(directory, dataset, base=base, source_sha256=sources, packages=packages)
    training = read_json(Path(cfg['adapter']['path']) / 'run_config.json')
    validate_model_pair(cfg['adapter'], training, dataset.directory,
                        common.digest(dataset.directory / 'manifest.json'))
    require(cfg.get('reference_results') is None and cfg.get('model_pair', {}).get('reference') is None,
            'Fixed baseline cannot itself be a referenced evaluation')
    for record in records.values():
        require(all(p > 0 for p in record['probabilities']), 'Fixed baseline contains zero option probabilities; KL would be undefined')
    path = Path(directory).resolve()
    proof = {'path': str(path), 'config_sha256': common.json_hash(cfg),
             'complete_sha256': common.digest(path / 'COMPLETE'),
             'files_sha256': read_json(path / 'COMPLETE')['files_sha256'], 'adapter': cfg['adapter']}
    return cfg, records, proof


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--split', choices=('test',), default='test')
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--model', default=str(ROOT / 'data/models/decider_2b_v8'))
    parser.add_argument('--model-lock', default=str(ROOT / 'configs/decider_model_lock.json'))
    parser.add_argument('--reference-results')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--micro-max-rows', type=int, default=12)
    parser.add_argument('--micro-max-tokens', type=int, default=100000)
    return parser.parse_args(argv)


def archive_prior_failures(directory, execution_id):
    """Rank0 clears only previous attempts, preserving already-failed new peers."""
    for rank in range(WORLD_SIZE):
        for label in ('FAILED', 'STOPPED'):
            path = directory / f'{label}_rank{rank}.json'
            if path.exists() and read_json(path).get('execution_id') != execution_id:
                path.rename(path.with_name(path.name + f'.previous.{time.time_ns()}'))


def peer_stopped(directory, execution_id, *, resume, requested=False):
    for rank in range(WORLD_SIZE):
        for label in ('FAILED', 'STOPPED'):
            path = directory / f'{label}_rank{rank}.json'
            if path.exists():
                if resume and read_json(path).get('execution_id') != execution_id:
                    continue  # Rank0 will archive the previous attempt's marker.
                require(label != 'FAILED', f'Peer rank {rank} failed; inspect {path}')
                return True
    return requested


def main(argv=None):
    global FAILURE_DIRECTORY, EXECUTION_ID
    args = parse_args(argv)
    EXECUTION_ID = os.environ.get('TORCHELASTIC_RUN_ID') or (
        f'cpu{os.getpid()}' if args.prepare_only else f'parent{os.getppid()}')
    rank, world, local_rank = (int(os.environ.get(key, default)) for key, default in
                               (('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')))
    require(args.micro_max_rows > 0 and args.micro_max_tokens >= 10000, 'Invalid native inference microbatch bounds')
    if args.prepare_only:
        require(world == 1 and rank == 0, '--prepare-only is a single CPU process')
    else:
        validate_runtime_devices(world, os.environ.get('CUDA_VISIBLE_DEVICES'), rank, local_rank)
    out = Path(args.out).resolve()
    protected = [Path(args.data).resolve(), Path(args.model).resolve(), Path(args.adapter).resolve().parents[1]]
    if args.reference_results:
        protected.append(Path(args.reference_results).resolve())
    require(not any(out == path or path in out.parents or out in path.parents for path in protected),
            'Evaluation output overlaps protected cache/model/checkpoint/reference')
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / f'.rank{rank}.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    FAILURE_DIRECTORY = out
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    log_file = (out / f'events.rank{rank}.jsonl').open('a', buffering=1)

    def log(event, **values):
        text = json.dumps({'time': datetime.now().astimezone().isoformat(), 'rank': rank, 'pid': os.getpid(),
                           'event': event, **values}, allow_nan=False)
        print(text, flush=True)
        log_file.write(text + '\n')

    def wait(path):
        common.wait_for(path, lambda: peer_stopped(out, EXECUTION_ID, resume=args.resume, requested=stop[0]))

    if args.resume and rank == 0:
        archive_prior_failures(out, EXECUTION_ID)
    dataset = AmazonCandidateDataset(args.data, 'test')
    require(len(dataset) == 5000, 'The independent candidate test must contain exactly 5000 frozen questions')
    sources = {name: common.digest(ROOT / name) for name in SOURCE_NAMES}
    packages = {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'peft', 'numpy', 'safetensors')}
    base, adapter = common.model_identity(args.model, args.adapter, args.model_lock)
    from evaluate_decider_joint_epoch_ood import checkpoint_proof
    header = checkpoint_proof(adapter, args.model)
    require(header['n_tensors'] == 372 and header['rank'] == 16, 'Expected complete r16 native adapter')
    for name, expected in dataset.manifest['tokenizer_files_sha256'].items():
        path = (Path(args.model) / name).resolve()
        require(path.is_relative_to(Path(args.model).resolve()) and common.digest(path) == expected,
                'Tokenizer differs from frozen candidate native inputs')
    audit_path = out / 'dataset_audit.json'
    if rank == 0:
        log('dataset_audit_start')
        audit = verify_amazon_candidate_dataset(args.data, full_hashes=True)
        if audit_path.exists():
            require(read_json(audit_path) == audit, 'Frozen candidate audit changed')
        else:
            common.atomic_json(audit_path, audit)
        log('dataset_audit_complete')
    wait(audit_path)
    # Reuse the trainer's thorough first-epoch/source-run proof without fitting anything.
    from train_decider_amazon_candidate_rl import verify_joint_sft_initialization
    selected = {name for name in base['files_sha256'] if name.endswith('.safetensors')}
    selected.update(('config.json', 'decider_config.json', 'tokenizer.json', 'tokenizer_config.json'))
    initial_identity, approved, _ = verify_joint_sft_initialization(
        SimpleNamespace(init_adapter=str(SFT_ADAPTER), model_lock=args.model_lock), Path(args.model).resolve(),
        {name: base['files_sha256'][name] for name in selected})
    reference_cfg, references, reference_proof = None, None, None
    if args.reference_results:
        reference_cfg, references, reference_proof = reference_evaluation(
            args.reference_results, dataset, base, sources, packages)
        require(reference_cfg['adapter']['files_sha256'] == initial_identity, 'Baseline differs from approved initialization')
    training = read_json(Path(adapter['path']) / 'run_config.json')
    pair = validate_model_pair(adapter, training, dataset.directory,
                               common.digest(dataset.directory / 'manifest.json'), reference_cfg)
    config = {'schema': SCHEMA, 'base': base, 'adapter': adapter, 'adapter_header': header, 'model_pair': pair,
              'protocol': PROTOCOL, 'data': str(dataset.directory), 'split': 'test',
              'cache_manifest_sha256': common.digest(dataset.directory / 'manifest.json'),
              'test_rows_sha256': dataset.manifest['splits']['test']['rows_sha256'],
              'data_audit_sha256': common.digest(audit_path), 'n_questions': len(dataset),
              'world_size': WORLD_SIZE, 'physical_devices': DEVICES, 'micro_max_rows': args.micro_max_rows,
              'micro_max_tokens': args.micro_max_tokens, 'source_sha256': sources, 'packages': packages,
              'reference_results': reference_proof, 'initialization_policy': approved,
              'initialization_provenance_evidence_sha256': approved['provenance_evidence_sha256']}
    fingerprint, config_path = common.json_hash(config), out / 'run_config.json'
    if rank == 0:
        if config_path.exists():
            require(read_json(config_path) == config, 'Resume/prepared config requires identical inputs/model/code/reference')
            prepared = out / 'PREPARED'
            require(args.resume or args.prepare_only or (prepared.exists()
                    and read_json(prepared).get('config_sha256') == fingerprint
                    and not any((out / 'shards').glob('*.jsonl'))), 'Existing evaluation requires --resume')
        else:
            require(not args.resume, 'No run configuration to resume')
            common.atomic_json(config_path, config)
    wait(config_path)
    require(read_json(config_path) == config, 'Rank configuration differs from frozen config')
    if args.prepare_only:
        common.atomic_json(out / 'PREPARED', {'status': 'PASS', 'config_sha256': fingerprint,
                           'n_questions': len(dataset), 'gpu_started': False})
        log('prepared', config_sha256=fingerprint)
        return
    if (out / 'COMPLETE').exists():
        require(args.resume, 'Completed evaluation requires --resume')
        verify_saved_evaluation(out, dataset, base=base, source_sha256=sources, packages=packages, references=references)
        log('already_complete')
        return
    import torch
    from decider.model import collate
    from decider_usersim.runtime import microbatches
    require(torch.cuda.is_available(), 'Inference requires CUDA')
    torch.cuda.set_device(local_rank)
    require(torch.cuda.is_bf16_supported(), 'BF16 is required')
    device = torch.device('cuda', local_rank)
    log('model_loading')
    model, loading = common.load_model(args.model, args.adapter)
    verify_loading(loading)
    model.to(device)
    model.eval()
    require(all(not parameter.requires_grad for parameter in model.parameters()), 'Evaluation weights must all be frozen')
    common.atomic_json(out / f'loading_info.rank{rank}.json', loading)
    log('model_ready')
    (out / 'shards').mkdir(exist_ok=True)
    local = {i: row for i, row in enumerate(dataset.rows) if i % world == rank}
    journal = out / 'shards' / f'test.rank{rank}.jsonl'
    restored = read_journal(journal, local, resume=args.resume, repair_tail=args.resume, references=references)
    todo = [i for i in local if i not in restored]
    started = time.monotonic()

    def score(group):
        batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in
                 collate([dataset[i] for i in group], model.tok.pad_token_id).items()}
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(batch).float()
        logp = torch.log_softmax(logits, dim=-1)
        result = []
        for offset, index in enumerate(group):
            row, k = local[index], local[index]['n_options']
            p = logp[offset, :k].exp().cpu().tolist()
            ref = None if references is None else references[index]['probabilities']
            result.append(prediction_record(row, logits[offset, :k].cpu().tolist(), p,
                          -logp[offset, row['correct_index']].item(), ref))
        return result

    def oom(size):
        torch.cuda.empty_cache()
        log('oom_split', batch_size=size)

    next_log = len(restored) + 100
    with journal.open('a') as stream:
        for group in microbatches(todo, dataset.lengths, args.micro_max_rows, args.micro_max_tokens):
            if stop[0]:
                raise KeyboardInterrupt('Stopped at completed inference microbatch')
            for record in common.split_on_oom(group, score, oom):
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                restored[record['index']] = record
            stream.flush()
            os.fsync(stream.fileno())
            if len(restored) >= next_log or len(restored) == len(local):
                log('progress', completed=len(restored), total=len(local), elapsed_s=time.monotonic() - started)
                next_log = len(restored) + 100
    require(set(restored) == set(local), 'Incomplete candidate test rank coverage')
    common.atomic_json(journal.with_suffix('.COMPLETE.json'), {'config_sha256': fingerprint,
                       'n_questions': len(restored), 'sha256': common.digest(journal)})
    if rank == 0:
        merged = {}
        for peer in range(world):
            path = out / f'shards/test.rank{peer}.jsonl'
            wait(path.with_suffix('.COMPLETE.json'))
            marker = read_json(path.with_suffix('.COMPLETE.json'))
            expected = {i: row for i, row in enumerate(dataset.rows) if i % world == peer}
            require(marker.get('config_sha256') == fingerprint and marker.get('sha256') == common.digest(path)
                    and marker.get('n_questions') == len(expected), 'Changed/incomplete peer candidate shard')
            verify_loading(read_json(out / f'loading_info.rank{peer}.json'))
            records = read_journal(path, expected, resume=True, references=references)
            require(set(records) == set(expected), 'Incomplete peer coverage')
            merged.update(records)
        require(set(merged) == set(range(len(dataset))), 'Incomplete/duplicate candidate test coverage')
        ordered = [merged[i] for i in range(len(dataset))]
        common.write_predictions(out / 'predictions.jsonl', ordered)
        result = {'schema': SCHEMA, 'base': base, 'adapter': adapter, 'config_sha256': fingerprint,
                  'cache_manifest_sha256': config['cache_manifest_sha256'], 'n_questions': len(dataset),
                  'protocol': PROTOCOL, 'reference_results': reference_proof, 'model_pair': pair,
                  'summary': summarize_predictions(ordered), 'elapsed_s': time.monotonic() - started,
                  'completed_at': datetime.now().astimezone().isoformat()}
        common.atomic_json(out / 'metrics.json', result)
        seal = {'status': 'PASS', 'config_sha256': fingerprint, 'n_questions': len(dataset),
                'files_sha256': {name: common.digest(out / name) for name in sorted(sealed_file_names())}}
        common.atomic_json(out / 'COMPLETE', seal)
        verify_saved_evaluation(out, dataset, base=base, source_sha256=sources, packages=packages, references=references)
        log('evaluation_complete', **{key: result['summary']['overall'][key] for key in ('accuracy', 'macro_f1', 'mrr', 'ndcg_at_k', 'nll')})


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except BaseException as error:
        traceback.print_exc()
        if FAILURE_DIRECTORY is not None:
            label = 'STOPPED' if isinstance(error, KeyboardInterrupt) else 'FAILED'
            common.atomic_json(FAILURE_DIRECTORY / f'{label}_rank{os.environ.get("RANK", "0")}.json',
                               {'execution_id': EXECUTION_ID, 'error': repr(error), 'traceback': traceback.format_exc()})
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(130 if isinstance(error, KeyboardInterrupt) else 1)
