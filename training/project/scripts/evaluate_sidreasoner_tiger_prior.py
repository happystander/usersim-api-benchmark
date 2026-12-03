#!/usr/bin/env python3
"""GT-blind natural Top-10 evaluation of the TIGER-prior objective experiment.

Supervision is opened only by the separate CPU metrics command, after the full
prediction cohort is sealed. Every option is scored in one joint softmax.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
from decider_usersim.amazon_natural_rerank import (
    canonical, digest, inference_collate, prediction_record, require,
)
from decider_usersim.sidreasoner_rank_curriculum_data import (
    RankCurriculumDataset as NaturalRerankDataset, EVAL_SCHEMA as CACHE_SCHEMA, PROMPT_VARIANT,
)
from evaluate_decider_amazon_natural_rerank import read_journal, validate_loading
import evaluate_decider_benchmarks as common
import train_sidreasoner_tiger_prior as trainer
from train_sidreasoner_tiger_prior import STAGE, COUNTS, INIT_PINS, LOCK_SHA256, CHECKPOINT_FILES, load_epoch_datasets
from decider_usersim.sidreasoner_domain_rl_rank_data import FILES as TRAIN_CACHE_FILES
from decider_usersim.sidreasoner_domain_rl_rank_curriculum import (
    SAMPLE_WEIGHTING, RANK_PROVENANCE, verify_variable_k_metadata,
    CURRICULUM_SCHEDULE, CURRICULUM_REVISION,
)

OBJECTIVE_REVISION = trainer.OBJECTIVE_REVISION
ARMS = ('current', 'uniform', 'tilt01', 'tiltsoft', 'tilthard')
SCHEMA = 'sidreasoner_tiger_prior_probability_rerank_v1'
EVAL_COUNTS = {'amazon_industrial': {'validation': 4532, 'test': 4533},
               'amazon_games': {'validation': 6142, 'test': 6142},
               'amazon_office': {'validation': 4866, 'test': 4866}}
SOURCES = ('scripts/evaluate_sidreasoner_tiger_prior.py',
    'scripts/evaluate_sidreasoner_domain_rl_rank_curriculum.py',
    'scripts/train_sidreasoner_domain_rl_rank_curriculum.py',
    'src/decider_usersim/sidreasoner_rank_hint.py',
    'src/decider_usersim/sidreasoner_rank_curriculum_data.py',
    'scripts/evaluate_decider_amazon_natural_rerank.py', 'scripts/evaluate_decider_benchmarks.py',
    'scripts/train_sidreasoner_tiger_prior.py', 'src/decider_usersim/sidreasoner_domain_rl_rank_curriculum.py',
    'src/decider_usersim/sidreasoner_tiger_prior_objective.py',
    'src/decider_usersim/sidreasoner_domain_rl_var_k.py',
    'src/decider_usersim/sidreasoner_domain_rl_kl.py',
    'src/decider_usersim/sidreasoner_domain_rl.py', 'src/decider_usersim/sidreasoner_rerank.py',
    'src/decider_usersim/sidreasoner_domain_rl_rank_data.py',
           'src/decider_usersim/sidreasoner_domain_rl_var_k_data.py',
           'src/decider_usersim/sidreasoner_rank_training_rerank.py',
           'src/decider_usersim/sidreasoner_tiger_candidate_score.py',
           'src/decider_usersim/sidreasoner_tiger.py',
    'src/decider_usersim/sidreasoner_var_k_rerank.py', 'src/decider_usersim/amazon_natural_rerank.py',
    'src/decider_usersim/runtime.py', 'vendor/decider/decider/model.py',
    'vendor/decider/decider/prompt.py', 'vendor/decider/decider/systemone.py')
OWNED_OUTPUT = None


def read(path): return json.loads(Path(path).read_text())
def rows(path): return [json.loads(line) for line in Path(path).read_text().splitlines()]
def atomic(path, value):
    path = Path(path); temp = path.with_name(path.name + '.tmp')
    temp.write_bytes(canonical(value) + b'\n'); temp.replace(path)


def verify_dataset(dataset, domain, variant=None):
    manifest = dataset.manifest; split = manifest.get('split')
    variant = manifest.get('rank_hint_variant') if variant is None else variant
    require(variant in ('A', 'B', 'C') and manifest.get('rank_hint_variant') == variant
            and manifest.get('rank_hint_gt_blind') is True, 'Inference A/B/C rank mask variant changed')
    require(manifest.get('schema') == CACHE_SCHEMA
            and manifest.get('prompt_variant') == PROMPT_VARIANT
            and all(isinstance(manifest.get(key), str) and len(manifest[key]) == 64
                    for key in ('baseline_native_manifest_sha256', 'baseline_complete_sha256',
                                'unchanged_fields_sha256')),
            'Evaluation requires the independently sealed rank-hint inference variant')
    require(domain in EVAL_COUNTS and split in ('validation', 'test')
            and len(dataset) == EVAL_COUNTS[domain][split]
            and set(manifest.get('domains', {})) == {domain}
            and manifest['domains'][domain]['n_questions'] == len(dataset)
            and manifest.get('candidate_unit') == 'author_semantic_id_group'
            and manifest.get('requested_k') == 10 and manifest.get('temperature') == 1.0,
            'Evaluation requires the complete natural official split of exactly one selected domain')
    for index, row in enumerate(dataset.rows):
        groups = row.get('candidate_sid_item_groups')
        require(row['domain'] == domain and row['split'] == split
                and row['sample_id'] == f'{domain}:{split}:{index:08d}'
                and row.get('candidate_unit') == 'author_semantic_id_group'
                and row.get('prompt_variant') == PROMPT_VARIANT
                and row.get('rank_hint_mode') == variant
                and isinstance(row.get('rank_hint_mask'), list) and len(row['rank_hint_mask']) == 10
                and all(type(value) is bool for value in row['rank_hint_mask'])
                and (variant != 'A' or all(row['rank_hint_mask']))
                and (variant != 'C' or not any(row['rank_hint_mask']))
                and row.get('requested_k') == row['n_options'] == 10
                and isinstance(groups, list) and len(groups) == 10
                and all(isinstance(group, list) and group and len(group) == len(set(group)) for group in groups)
                and len({item for group in groups for item in group}) == sum(map(len, groups))
                and row['history_start_index'] == 0
                and 0 <= row['history_available_count'] == row['history_kept_count'] <= 10,
                'A complete author query/SID group/history was modified or omitted')
    return dataset


def adapter_identity(directory):
    directory = Path(directory).resolve()
    names = ('adapter_model.safetensors', 'adapter_config.json', 'run_config.json', 'progress.json', 'COMPLETE')
    return {'path': str(directory), 'files_sha256': {name: digest(directory / name) for name in names},
            'config': read(directory / 'adapter_config.json'), 'progress': read(directory / 'progress.json')}


def verify_adapter(identity, base, domain, epoch, arm=None):
    """Accept only the original SFT initialization or a complete selected domain epoch."""
    path = Path(identity['path']); cfg = read(path / 'run_config.json')
    for name, expected in identity['files_sha256'].items():
        require(digest(path / name) == expected, 'Measured adapter content changed')
    require(read(path / 'adapter_config.json') == identity['config']
            and read(path / 'progress.json') == identity['progress'], 'Adapter metadata changed')
    adapter = identity['config']
    require(adapter.get('peft_type') == 'LORA' and adapter.get('r') == 16
            and adapter.get('lora_alpha') == 32 and adapter.get('bias') == 'none'
            and not adapter.get('modules_to_save'), 'Expected complete r16 alpha32 LoRA-only adaptation')
    from safetensors import safe_open
    with safe_open(path / 'adapter_model.safetensors', framework='pt', device='cpu') as handle:
        keys = list(handle.keys())
        require(len(keys) == 372 and all('.lora_A.' in key or '.lora_B.' in key for key in keys),
                'Expected exactly 372 LoRA A/B tensors')
        for key in keys:
            shape = handle.get_slice(key).get_shape()
            require(len(shape) == 2 and shape[0 if '.lora_A.' in key else 1] == 16,
                    'Adapter tensor rank changed')
    base_files = cfg.get('base_files_sha256')
    require(base_files and all(base['files_sha256'].get(name) == sha for name, sha in base_files.items())
            and base['model_lock_sha256'] == LOCK_SHA256, 'Adapter and measured original v8 base differ')
    if epoch == 0:
        require(identity['files_sha256'] == INIT_PINS
                and cfg.get('stage') == 'joint_sft_stage1_stage2_native210k'
                and identity['progress'].get('epoch') == 1
                and identity['progress'].get('update') == 4375,
                'Only the exact clean SFT4375 may be used as the epoch-zero control')
        return {'policy': 'sft4375', 'train_data_manifest_sha256': None}
    arm = cfg.get('arm') if arm is None else arm
    hyperparameters = {key: cfg.get(key) for key in
                       ('arm', 'rho', 'reward_scale', 'tiger_temperature', 'extra_kl')}
    require(arm in ARMS and cfg.get('arm') == arm
            and all(type(hyperparameters[key]) in (int, float) and math.isfinite(hyperparameters[key])
                    for key in ('rho', 'reward_scale', 'tiger_temperature', 'extra_kl')),
            'Unknown objective arm or nonfinite target hyperparameters')
    require(0 < cfg['rho'] < 1 and 0 <= cfg['reward_scale'] < 1
            and cfg['tiger_temperature'] > 0 and cfg['extra_kl'] == .001
            and cfg.get('objective_hyperparameters') == hyperparameters,
            'Objective hyperparameters or the required .001 reference KL changed')
    require(epoch in (1, 2, 3) and domain in COUNTS
            and cfg.get('stage') == STAGE and cfg.get('schema') == 'sidreasoner_tiger_prior_run_v1'
            and cfg.get('domain') == domain and cfg.get('n_train') == COUNTS[domain]
            and cfg.get('epochs') == 3 and cfg.get('global_batch') == 48
            and cfg.get('smoke') is False and cfg.get('world_size') == 1
            and cfg.get('kl_weight') == .001
            and cfg.get('objective_revision') == OBJECTIVE_REVISION and cfg.get('sample_weighting') == SAMPLE_WEIGHTING
            and cfg.get('curriculum_revision') == CURRICULUM_REVISION
            and cfg.get('curriculum_schedule') == CURRICULUM_SCHEDULE
            and cfg.get('partial_rank_keep_probability') == .5 and cfg.get('primary_evaluation_variant') == 'C'
            and cfg.get('reference_prompt') == 'exact_same_sealed_rank_mask_as_policy'
            and cfg.get('natural_sample_weight') == 1.0 and cfg.get('injected_sample_weight') == 0.1
            and cfg.get('reduction') == 'sample_weighted_question_mean'
            and cfg.get('objective') == trainer.objective_description(arm)
            and cfg.get('reference_policy') == 'sft4375'
            and cfg.get('reference_identity') == {'files_sha256': INIT_PINS, 'frozen': True,
                'temperature': 1., 'mode': 'separate_frozen_gpu_model'}
            and cfg.get('temperature') == 1. and cfg.get('candidate_k_range') == [8, 14]
            and cfg.get('candidate_k_policy') == 'per_example_K_seeded_uniform'
            and all(cfg.get(key) == value for key, value in RANK_PROVENANCE.items())
            and cfg.get('source_natural_pool_size') == 14 and 'candidate_count' not in cfg
            and cfg.get('candidate_unit') == 'author_semantic_id_group'
            and cfg.get('precision') == 'bf16' and cfg.get('adaptation') == 'lora_only'
            and cfg.get('lora_r') == 16 and cfg.get('lora_alpha') == 32
            and cfg.get('model_identity') == {'repo_id': 'Mapika/decider-2b', 'tag': 'v8', 'content_sha256': base_files}
            and cfg.get('init_adapter_identity', {}).get('files_sha256') == INIT_PINS
            and cfg.get('production_result_eligible') is True and cfg.get('max_updates') == 0
            and cfg.get('target_gradients') is False,
            'Wrong domain, objective arm, initialization or training provenance')
    progress = identity['progress']; steps = math.ceil(COUNTS[domain] / 48)
    require(progress.get('epoch') == epoch and progress.get('next_batch') == 0
            and progress.get('epoch_endpoint') is True and progress.get('questions_seen') == epoch * COUNTS[domain]
            and progress.get('update') == steps * epoch
            and cfg.get('updates_per_epoch') == steps and cfg.get('total_updates') == steps * 3,
            'Only exact complete epoch endpoints may be evaluated')
    marker = read(path / 'COMPLETE')
    require(marker.get('schema') == 'sidreasoner_tiger_prior_checkpoint_v1'
            and marker.get('stage') == STAGE and marker.get('domain') == domain
            and marker.get('epoch') == epoch and marker.get('update') == progress['update']
            and marker.get('data_sha256') == cfg.get('data_sha256')
            and set(marker.get('files_sha256', {})) == set(CHECKPOINT_FILES),
            'RL checkpoint completion seal is incomplete or for another domain/epoch')
    for name, expected in marker['files_sha256'].items():
        require(digest(path / name) == expected, 'RL checkpoint seal content changed')
    # Re-open every epoch realization, not just the final epoch's cache. This
    # rejects a resealed checkpoint that silently dropped the partial/no-rank phase.
    import hashlib
    datasets, identities = load_epoch_datasets(cfg['data'], domain)
    aggregate = hashlib.sha256(canonical({key: row['manifest_sha256'] for key, row in identities.items()})).hexdigest()
    aggregate_complete = hashlib.sha256(canonical({key: row['complete_sha256'] for key, row in identities.items()})).hexdigest()
    require(identities == cfg.get('data_by_epoch') and aggregate == cfg.get('data_sha256')
            and aggregate_complete == cfg.get('data_complete_sha256'),
            'Curriculum training cache identity or all-three-epoch coverage changed')
    k_counts = verify_variable_k_metadata(datasets[1].manifest, datasets[1].nopts, datasets[1].golds, datasets[1].rows)
    require(cfg.get('k_counts') == k_counts, 'Training config K counts differ from the actual option array')
    return {'policy': 'independent_domain_tiger_prior', 'arm': arm,
            'train_data_manifest_sha256': aggregate,
            'objective': cfg['objective'], 'reference_identity': cfg['reference_identity'],
            'objective_hyperparameters': hyperparameters, 'kl_weight': .001,
            'target_vs_final_policy': cfg.get('target_vs_final_policy'),
            'training_candidate_k_range': [8, 14], 'training_k_counts': k_counts,
            'training_rank_provenance': RANK_PROVENANCE,
            'curriculum_revision': CURRICULUM_REVISION, 'curriculum_schedule': CURRICULUM_SCHEDULE,
            'partial_rank_keep_probability': .5, 'primary_evaluation_variant': 'C',
            'objective_revision': OBJECTIVE_REVISION, 'sample_weighting': SAMPLE_WEIGHTING}


def measured_model(model, adapter, model_lock, domain, epoch, arm=None):
    base, _ = common.model_identity(model, None, model_lock)
    identity = adapter_identity(adapter)
    metadata = verify_adapter(identity, base, domain, epoch, arm)
    return base, identity, metadata


def joint_distribution(native_logits, n_rows):
    """Restrict the native 255-letter head to its ten unmasked valid options."""
    import torch
    require(native_logits.ndim == 2 and native_logits.shape[0] == n_rows
            and native_logits.shape[1] >= 10 and torch.isfinite(native_logits[:, :10]).all().item()
            and (native_logits.shape[1] == 10 or torch.isneginf(native_logits[:, 10:]).all().item()),
            'Decider returned invalid logits or unmasked options outside the full ten-option pool')
    logits = native_logits[:, :10].float()
    return logits, torch.softmax(logits, dim=-1)


def audit_evaluation(out, dataset=None):
    out = Path(out).resolve(); cfg = read(out / 'run_config.json'); done = read(out / 'COMPLETE')
    require(cfg.get('schema') == SCHEMA and cfg.get('arm') in ARMS and cfg.get('world_size') == 1
            and len(cfg.get('physical_devices', [])) == 1 and cfg['physical_devices'][0] >= 0
            and cfg.get('single_joint_softmax_per_query') is True
            and cfg.get('candidate_pool_unchanged') is True and cfg.get('metric_supervision_not_read') is True
            and cfg.get('inference_variant') == PROMPT_VARIANT
            and cfg.get('rank_hint_variant') in ('A', 'B', 'C')
            and cfg.get('temperature') == 1.0 and cfg.get('candidate_unit') == 'author_semantic_id_group',
            'Scoring protocol, candidate pool or single-GPU topology changed')
    dataset = dataset if dataset is not None else NaturalRerankDataset(cfg['data'])
    verify_dataset(dataset, cfg['domain'], cfg['rank_hint_variant'])
    fingerprint = common.json_hash(cfg)
    require(cfg['data_manifest_sha256'] == digest(dataset.directory / 'manifest.json')
            and cfg['data_complete_sha256'] == digest(dataset.directory / 'COMPLETE')
            and cfg['baseline_native_manifest_sha256'] == dataset.manifest['baseline_native_manifest_sha256']
            and cfg['baseline_complete_sha256'] == dataset.manifest['baseline_complete_sha256']
            and cfg['unchanged_fields_sha256'] == dataset.manifest['unchanged_fields_sha256']
            and cfg['n_questions'] == len(dataset) and cfg['split'] == dataset.manifest['split']
            and done.get('status') == 'PASS' and done.get('config_sha256') == fingerprint,
            'Completed evaluation binds another native cache or configuration')
    require(not any((out / name).exists() for name in ('FAILED.json', 'STOPPED.json')),
            'Evaluation contains an unresolved failure or stop')
    names = {'run_config.json', 'predictions.jsonl', 'predictions.journal.jsonl',
             'predictions.journal.COMPLETE.json', 'loading_info.json'}
    require(set(done.get('files_sha256', {})) == names, 'Completion omitted inference evidence')
    for name, expected in done['files_sha256'].items():
        require(digest(out / name) == expected, 'Sealed inference file changed')
    require(set(cfg['source_sha256']) == set(SOURCES), 'Inference source closure changed')
    for name, expected in cfg['source_sha256'].items():
        require(digest(ROOT / name) == expected, 'Frozen inference source changed')
    base, identity, metadata = measured_model(cfg['base']['path'], cfg['adapter']['path'],
        cfg['base']['model_lock_path'], cfg['domain'], cfg['epoch'], cfg['arm'])
    require(base == cfg['base'] and identity == cfg['adapter']
            and all(cfg.get(key) == value for key, value in metadata.items()), 'Frozen measured model changed')
    validate_loading(read(out / 'loading_info.json'))
    expected = {i: row for i, row in enumerate(dataset.rows)}
    journal = out / 'predictions.journal.jsonl'; part = read(out / 'predictions.journal.COMPLETE.json')
    require(part.get('config_sha256') == fingerprint and part.get('sha256') == digest(journal)
            and part.get('n_questions') == len(dataset), 'Prediction journal completion differs')
    restored = read_journal(journal, expected)
    require(set(restored) == set(expected), 'Prediction journal omitted official queries')
    predictions = rows(out / 'predictions.jsonl')
    require(predictions == [restored[i] for i in expected], 'Published probability-to-SID mappings differ from journal')
    return cfg, predictions


def evaluate(args):
    global OWNED_OUTPUT
    require(args.device >= 0 and int(os.environ.get('WORLD_SIZE', '1')) == 1
            and int(os.environ.get('RANK', '0')) == 0, 'Only one process on one reserved GPU is supported')
    require(args.prepare_only or os.environ.get('CUDA_VISIBLE_DEVICES') == str(args.device),
            'CUDA_VISIBLE_DEVICES must select exactly the requested physical GPU')
    require(args.micro_max_rows > 0 and args.micro_max_tokens >= 10048,
            'Microbatch must fit a complete maximum-length native input')
    out, data, adapter, model = map(lambda value: Path(value).resolve(), (args.out, args.data, args.adapter, args.model))
    require(all(out != source and not out.is_relative_to(source) and not source.is_relative_to(out)
                for source in (data, adapter, model)), 'Output overlaps an immutable cache/model/checkpoint')
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); OWNED_OUTPUT = out
        if args.resume:
            for name in ('FAILED.json', 'STOPPED.json'):
                prior = out / name
                if prior.exists(): prior.rename(prior.with_name(prior.name + f'.previous.{time.time_ns()}'))
        stopped = [False]
        for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, lambda *_: stopped.__setitem__(0, True))
        dataset = verify_dataset(NaturalRerankDataset(data), args.domain, args.variant)
        base, identity, metadata = measured_model(model, adapter, args.model_lock, args.domain, args.epoch, args.arm)
        for name, expected in dataset.manifest['tokenizer_files_sha256'].items():
            require(digest(model / name) == expected, 'Native cache tokenizer differs from measured v8 base')
        cfg = {'schema': SCHEMA, 'domain': args.domain, 'epoch': args.epoch, 'arm': args.arm, **metadata,
            'base': base, 'adapter': identity, 'data': str(data),
            'data_manifest_sha256': digest(data / 'manifest.json'), 'data_complete_sha256': digest(data / 'COMPLETE'),
            'n_questions': len(dataset), 'split': dataset.manifest['split'], 'world_size': 1,
            'physical_devices': [args.device], 'requested_k': 10, 'candidate_unit': 'author_semantic_id_group',
            'temperature': 1.0, 'precision': 'bf16', 'max_length': 10000,
            'single_joint_softmax_per_query': True, 'candidate_pool_unchanged': True,
            'inference_variant': PROMPT_VARIANT, 'rank_hint_variant': args.variant,
            'baseline_native_manifest_sha256': dataset.manifest['baseline_native_manifest_sha256'],
            'baseline_complete_sha256': dataset.manifest['baseline_complete_sha256'],
            'unchanged_fields_sha256': dataset.manifest['unchanged_fields_sha256'],
            'metric_supervision_not_read': True, 'micro_max_rows': args.micro_max_rows,
            'micro_max_tokens': args.micro_max_tokens, 'source_sha256': {name: digest(ROOT / name) for name in SOURCES},
            'packages': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'peft', 'numpy')}}
        fingerprint = common.json_hash(cfg); config_path = out / 'run_config.json'
        if config_path.exists():
            require(read(config_path) == cfg and (args.resume or args.prepare_only), 'Resume requires identical configuration')
        else:
            require(not args.resume, 'No existing inference configuration to resume'); atomic(config_path, cfg)
        if args.prepare_only:
            atomic(out / 'PREPARED', {'status': 'PASS', 'config_sha256': fingerprint, 'gpu_started': False}); return
        if (out / 'COMPLETE').exists():
            require(args.resume, 'Scoring is already complete'); audit_evaluation(out, dataset); return
        import torch
        from decider_usersim.runtime import microbatches
        require(torch.cuda.is_available(), 'CUDA is required for scoring')
        torch.cuda.set_device(0); require(torch.cuda.is_bf16_supported(), 'GPU BF16 support is required')
        device = torch.device('cuda', 0)
        policy, loading = common.load_model(model, adapter); validate_loading(loading); policy.to(device).eval()
        require(all(not parameter.requires_grad for parameter in policy.parameters()), 'Inference policy must be frozen')
        atomic(out / 'loading_info.json', loading)
        expected = {i: row for i, row in enumerate(dataset.rows)}; journal = out / 'predictions.journal.jsonl'
        require(args.resume or not journal.exists(), 'Existing prediction journal requires --resume')
        restored = read_journal(journal, expected, repair_tail=args.resume)
        todo = [i for i in expected if i not in restored]
        batches = microbatches(todo, dataset.lengths, args.micro_max_rows, args.micro_max_tokens)
        with journal.open('ab') as stream:
            def score(indices):
                if stopped[0]: raise KeyboardInterrupt('Inference safely stopped at a complete microbatch')
                try:
                    batch = {key: value.to(device) for key, value in inference_collate(
                        [dataset[i] for i in indices], policy.tok.pad_token_id).items()}
                    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                        z = policy(batch).float()
                    z, probabilities = joint_distribution(z, len(indices))
                    scored = [(i, z[j].cpu().tolist(), probabilities[j].cpu().tolist()) for j, i in enumerate(indices)]
                except torch.cuda.OutOfMemoryError:
                    require(len(indices) > 1, 'One complete ten-option native query cannot fit the reserved GPU')
                    for key in ('batch', 'z', 'probabilities'):
                        if key in locals():
                            if key == 'batch': del batch
                            elif key == 'z': del z
                            else: del probabilities
                    torch.cuda.empty_cache(); middle = len(indices) // 2
                    score(indices[:middle]); score(indices[middle:]); return
                for index, logits, probs in scored:
                    stream.write(canonical(prediction_record(expected[index], logits, probs)) + b'\n')
                stream.flush(); os.fsync(stream.fileno())
            completed = len(restored)
            for indices in batches:
                score(indices); completed += len(indices)
                progress = {'time': datetime.now().astimezone().isoformat(), 'domain': args.domain,
                    'epoch': args.epoch, 'split': cfg['split'], 'completed': completed, 'total': len(dataset)}
                atomic(out / 'status.json', progress); print(json.dumps(progress), flush=True)
        completed = read_journal(journal, expected)
        require(set(completed) == set(expected), 'Scoring omitted official queries')
        atomic(out / 'predictions.journal.COMPLETE.json', {'config_sha256': fingerprint,
            'sha256': digest(journal), 'n_questions': len(dataset)})
        with (out / 'predictions.jsonl').open('wb') as stream:
            for index in expected: stream.write(canonical(completed[index]) + b'\n')
        names = ('run_config.json', 'predictions.jsonl', 'predictions.journal.jsonl',
                 'predictions.journal.COMPLETE.json', 'loading_info.json')
        atomic(out / 'COMPLETE', {'status': 'PASS', 'config_sha256': fingerprint,
            'n_questions': len(dataset), 'files_sha256': {name: digest(out / name) for name in names}})
        audit_evaluation(out, dataset)


def sid_metrics(predictions, labels):
    require(len({row['sample_id'] for row in labels}) == len(labels), 'Duplicate SID labels')
    truth = {row['sample_id']: row for row in labels}
    require(len(predictions) == len(truth) and set(truth) == {row['sample_id'] for row in predictions},
            'Metric query coverage differs from the complete inference cohort')
    per_query = []
    for prediction in predictions:
        label = truth[prediction['sample_id']]
        require(all(label[key] == prediction[key] for key in ('domain', 'user_id', 'split')),
                'Independent SID label/query identity differs')
        target = label['target_sid']; natural = prediction['candidate_item_ids']; reranked = prediction['reranked_item_ids']
        require(len(natural) == len(reranked) == len(set(natural)) == 10 and set(natural) == set(reranked),
                'Reranking changed the natural Top-10 SID pool')
        row = {key: prediction[key] for key in ('sample_id', 'domain', 'user_id', 'split')}
        row.update(target_sid=target, target_group_size=label.get('target_group_size'),
                   candidate_sids=list(natural), reranked_sids=list(reranked))
        for policy, candidates in (('tiger', natural), ('decider', reranked)):
            rank = candidates.index(target) + 1 if target in candidates else None
            values = {'gt_rank': rank, 'mrr_at_10': 1. / rank if rank else 0.}
            values.update({f'recall_at_{k}': int(rank is not None and rank <= k) for k in (1, 5, 10)})
            values.update({f'ndcg_at_{k}': 1. / math.log2(rank + 1) if rank is not None and rank <= k else 0. for k in (5, 10)})
            row[policy] = values
        require(row['tiger']['recall_at_10'] == row['decider']['recall_at_10'], 'Top-10 pool recall changed')
        row.update(tiger_gt_sid_rank=row['tiger']['gt_rank'], gt_sid_rank=row['decider']['gt_rank'])
        per_query.append(row)
    keys = ('recall_at_1', 'recall_at_5', 'recall_at_10', 'ndcg_at_5', 'ndcg_at_10', 'mrr_at_10')
    def summary(group):
        require(bool(group), 'No metric samples')
        models = {policy: {key: math.fsum(row[policy][key] for row in group) / len(group) for key in keys}
                  for policy in ('tiger', 'decider')}
        return {'n_questions': len(group), 'models': models,
            'delta_decider_minus_tiger': {key: models['decider'][key] - models['tiger'][key] for key in keys},
            'gt_absent_count': sum(row['tiger']['gt_rank'] is None for row in group)}
    domains = defaultdict(list)
    for row in per_query: domains[row['domain']].append(row)
    return {'overall': summary(per_query), 'by_domain': {key: summary(value) for key, value in sorted(domains.items())},
            'pool_recall_invariant': True, 'metric_unit': 'author_sid_exact_match', 'per_query': per_query}


def log_distribution(prediction):
    """Recover stable FP64 log probabilities without another model forward."""
    logits = prediction['logits']
    require(len(logits) == 10 and all(type(value) in (int, float) and math.isfinite(value)
                                   for value in logits), 'Probability diagnostics require ten finite joint logits')
    peak = max(logits)
    log_normalizer = math.log(math.fsum(math.exp(value - peak) for value in logits))
    logs = [value - peak - log_normalizer for value in logits]
    return logs, [math.exp(value) for value in logs]


def audit_reference_evaluation(directory, policy_config, policy_predictions):
    """Reuse only a completed, GT-blind SFT4375 cache for these exact prompts."""
    directory = Path(directory).resolve()
    saved = read(directory / 'run_config.json')
    if saved.get('schema') == SCHEMA:
        reference_config, reference_predictions = audit_evaluation(directory)
    else:
        # Earlier curriculum SFT0 inference has exactly the same native prompts
        # and probability schema. Its own frozen-source auditor still applies.
        import evaluate_sidreasoner_domain_rl_rank_curriculum as legacy
        require(saved.get('schema') == legacy.SCHEMA, 'Unknown SFT reference inference schema')
        reference_config, reference_predictions = legacy.audit_evaluation(directory)
    require(reference_config.get('epoch') == 0 and reference_config.get('policy') == 'sft4375'
            and reference_config['adapter']['files_sha256'] == INIT_PINS,
            'Probability reference must be the exact clean SFT4375 epoch-zero policy')
    for key in ('domain', 'split', 'n_questions', 'data_manifest_sha256', 'data_complete_sha256',
                'rank_hint_variant', 'temperature', 'inference_variant', 'candidate_unit',
                'baseline_native_manifest_sha256', 'baseline_complete_sha256', 'unchanged_fields_sha256'):
        require(reference_config.get(key) == policy_config.get(key),
                'Reference inference uses another prompt/cohort/protocol: ' + key)
    require(reference_config['base'] == policy_config['base'], 'Policy and reference released bases differ')
    require(len(reference_predictions) == len(policy_predictions), 'Reference prediction coverage changed')
    by_id = {row['sample_id']: row for row in reference_predictions}
    require(len(by_id) == len(reference_predictions)
            and set(by_id) == {row['sample_id'] for row in policy_predictions},
            'Reference predictions are duplicated or omit policy queries')
    for row in policy_predictions:
        ref = by_id[row['sample_id']]
        # These records contain only inference metadata, never GT supervision.
        for key in ('domain', 'user_id', 'split', 'input_ids_sha256', 'candidate_item_ids',
                    'prompt_candidate_item_ids', 'rank_hint_mode', 'rank_hint_mask'):
            require(ref.get(key) == row.get(key), 'Reference and policy inputs differ: ' + key)
    return reference_config, reference_predictions


def probability_diagnostics(predictions, labels, reference_predictions):
    """Top-label ECE/entropy/KL use every query; NLL/Brier condition on recall.

    The policy has no none-of-the-above output. Assigning a multiclass NLL or
    Brier score to an absent GT would silently change the prediction space.
    Ranking and top-label ECE therefore retain absent-GT queries, while the
    conditional metrics name their smaller denominator explicitly.
    """
    # Reuse the complete natural-pool and identity checks before reading labels.
    ranking = sid_metrics(predictions, labels)
    truth = {row['sample_id']: row for row in labels}
    reference = {row['sample_id']: row for row in reference_predictions}
    require(len(reference) == len(reference_predictions) == len(predictions)
            and set(reference) == set(truth), 'Reference diagnostic cohort differs or contains duplicates')
    per_query = []
    for prediction in predictions:
        ref = reference[prediction['sample_id']]
        for key in ('domain', 'user_id', 'split', 'candidate_item_ids', 'prompt_candidate_item_ids'):
            require(prediction[key] == ref[key], 'Diagnostic reference/query candidate mapping differs')
        logs, probabilities = log_distribution(prediction)
        ref_logs, _ = log_distribution(ref)
        kl = math.fsum(p * (log_p - log_q) for p, log_p, log_q in zip(probabilities, logs, ref_logs))
        require(math.isfinite(kl) and kl >= -1e-10, 'Invalid policy-to-SFT KL diagnostic')
        kl = max(0., kl)
        target = truth[prediction['sample_id']]['target_sid']
        options = prediction['prompt_candidate_item_ids']
        present = target in options
        index = options.index(target) if present else None
        row = {key: prediction[key] for key in ('sample_id', 'domain', 'user_id', 'split')}
        row.update(gt_in_pool=present, entropy=-math.fsum(p * lp for p, lp in zip(probabilities, logs)),
                   kl_policy_reference=kl, confidence=max(probabilities),
                   top1_correct=int(prediction['reranked_item_ids'][0] == target),
                   nll_if_gt_in_pool=-logs[index] if present else None,
                   brier_if_gt_in_pool=math.fsum((p - int(j == index)) ** 2
                                               for j, p in enumerate(probabilities)) if present else None)
        per_query.append(row)

    def summarize(group):
        count = len(group)
        require(count > 0, 'Empty probability diagnostic cohort')
        bins = [[] for _ in range(15)]
        for row in group:
            bins[min(14, int(row['confidence'] * 15))].append(row)
        descriptions = []
        for index, bucket in enumerate(bins):
            n = len(bucket)
            accuracy = math.fsum(row['top1_correct'] for row in bucket) / n if n else None
            confidence = math.fsum(row['confidence'] for row in bucket) / n if n else None
            descriptions.append({'bin': index, 'lower': index / 15, 'upper': (index + 1) / 15,
                                 'upper_inclusive': index == 14, 'n_questions': n,
                                 'accuracy': accuracy, 'mean_confidence': confidence})
        recalled = [row for row in group if row['gt_in_pool']]
        conditional = {'n_questions': len(recalled), 'excluded_gt_absent': count - len(recalled),
                       'conditioning': 'GT semantic-ID group present in the unchanged natural Top-10',
                       'nll': math.fsum(row['nll_if_gt_in_pool'] for row in recalled) / len(recalled)
                              if recalled else None,
                       'brier': math.fsum(row['brier_if_gt_in_pool'] for row in recalled) / len(recalled)
                                if recalled else None,
                       'brier_definition': 'sum over 10 options of (probability - one_hot_GT)^2; no division by K'}
        return {'n_questions': count, 'gt_in_pool_count': len(recalled),
                'gt_absent_count': count - len(recalled), 'ece_n_bins': 15,
                'ece_bin_policy': 'equal-width [lower,upper), last bin includes 1',
                'top_label_ece': math.fsum(bin_['n_questions'] * abs(bin_['accuracy'] - bin_['mean_confidence'])
                                         for bin_ in descriptions if bin_['n_questions']) / count,
                'top1_accuracy': math.fsum(row['top1_correct'] for row in group) / count,
                'mean_confidence': math.fsum(row['confidence'] for row in group) / count,
                'mean_entropy': math.fsum(row['entropy'] for row in group) / count,
                'mean_kl_policy_reference': math.fsum(row['kl_policy_reference'] for row in group) / count,
                'ece_bins': descriptions, 'conditional_gt_in_pool': conditional}

    domains = defaultdict(list)
    for row in per_query:
        domains[row['domain']].append(row)
    diagnostics = {'distribution_source': 'recorded joint T=1 logits, FP64 log-softmax recomputation',
                   'reference': 'exact frozen clean SFT4375, same inference prompt and candidate permutation',
                   'calibration_caveat': 'candidate-conditional confidence; absent GT counts as top-label error',
                   'overall': summarize(per_query),
                   'by_domain': {key: summarize(value) for key, value in sorted(domains.items())}}
    indexed = {row['sample_id']: row for row in per_query}
    for row in ranking['per_query']:
        row['probability_diagnostics'] = {key: value for key, value in indexed[row['sample_id']].items()
                                          if key not in ('sample_id', 'domain', 'user_id', 'split')}
    ranking['probability_diagnostics'] = diagnostics
    return ranking


def metrics(args):
    # Deliberately audit predictions first: this is the only command opening labels.
    cfg, predictions = audit_evaluation(args.evaluation)
    labeldir = Path(args.labels).resolve(); marker = read(labeldir / 'COMPLETE'); manifest = read(labeldir / 'manifest.json')
    require(marker.get('status') == 'PASS' and marker.get('manifest_sha256') == digest(labeldir / 'manifest.json')
            and manifest.get('schema') == 'sidreasoner_rerank_labels_v1'
            and manifest['native_manifest_sha256'] == cfg['baseline_native_manifest_sha256']
            and manifest['n_questions'] == cfg['n_questions'], 'Independent SID labels bind another cohort')
    path = (labeldir / manifest['labels_file']).resolve()
    require(path.is_relative_to(labeldir) and digest(path) == manifest['labels_sha256'], 'Independent SID supervision changed')
    reference_dir = args.reference_evaluation
    if reference_dir is None:
        require(cfg['epoch'] == 0, 'Trained-policy diagnostics require --reference-evaluation with SFT4375 epoch0')
        reference_dir = args.evaluation
    reference_cfg, reference_predictions = audit_reference_evaluation(reference_dir, cfg, predictions)
    result = probability_diagnostics(predictions, rows(path), reference_predictions)
    per_query = result.pop('per_query')
    result.update(status='PASS', domain=cfg['domain'], epoch=cfg['epoch'], arm=cfg['arm'],
        split=cfg['split'], policy=cfg['policy'],
        inference_variant=cfg['inference_variant'], rank_hint_variant=cfg['rank_hint_variant'],
        baseline_native_manifest_sha256=cfg['baseline_native_manifest_sha256'],
        n_questions=cfg['n_questions'], evaluation_complete_sha256=digest(Path(args.evaluation) / 'COMPLETE'),
        labels_manifest_sha256=digest(labeldir / 'manifest.json'),
        reference_evaluation=str(Path(reference_dir).resolve()),
        reference_evaluation_complete_sha256=digest(Path(reference_dir) / 'COMPLETE'),
        reference_adapter_sha256=reference_cfg['adapter']['files_sha256']['adapter_model.safetensors'])
    out = Path(args.out).resolve(); require(not out.exists(), 'Refuse overwriting sealed SID metrics'); out.mkdir(parents=True)
    atomic(out / 'metrics.json', result)
    with (out / 'per_query.jsonl').open('wb') as stream:
        for row in per_query: stream.write(canonical(row) + b'\n')
    atomic(out / 'COMPLETE', {'status': 'PASS', 'files_sha256': {name: digest(out / name) for name in ('metrics.json', 'per_query.jsonl')}})
    print(json.dumps(result), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); commands = parser.add_subparsers(dest='command', required=True)
    evaluate_parser = commands.add_parser('evaluate')
    for name in ('data', 'adapter', 'model', 'model-lock', 'out', 'domain'):
        evaluate_parser.add_argument('--' + name, required=True)
    evaluate_parser.add_argument('--variant', choices=('A', 'B', 'C'), required=True)
    evaluate_parser.add_argument('--arm', choices=ARMS, required=True,
                                 help='Matched objective arm; epoch0 is the identical frozen SFT4375 control')
    evaluate_parser.add_argument('--epoch', type=int, choices=(0, 1, 2, 3), required=True,
                                 help='0 selects the exact original SFT4375 control')
    evaluate_parser.add_argument('--device', type=int, default=0)
    evaluate_parser.add_argument('--micro-max-rows', type=int, default=24)
    evaluate_parser.add_argument('--micro-max-tokens', type=int, default=49152)
    for name in ('prepare-only', 'resume'): evaluate_parser.add_argument('--' + name, action='store_true')
    audit_parser = commands.add_parser('audit'); audit_parser.add_argument('--out', required=True)
    metric_parser = commands.add_parser('metrics')
    for name in ('evaluation', 'labels', 'out'): metric_parser.add_argument('--' + name, required=True)
    metric_parser.add_argument('--reference-evaluation',
                              help='Completed SFT4375 epoch0 inference with this same split and A/B/C prompts')
    return parser.parse_args(argv)


def main(argv=None):
    global OWNED_OUTPUT
    OWNED_OUTPUT = None; args = parse_args(argv)
    if args.command == 'audit':
        cfg, _ = audit_evaluation(args.out); print(json.dumps({'status': 'PASS', 'n_questions': cfg['n_questions']})); return
    if args.command == 'metrics': return metrics(args)
    try: evaluate(args)
    except BaseException as error:
        out = Path(args.out).resolve()
        if OWNED_OUTPUT == out:
            atomic(out / ('STOPPED.json' if isinstance(error, KeyboardInterrupt) else 'FAILED.json'), {'error': repr(error)})
        raise


if __name__ == '__main__':
    main()
