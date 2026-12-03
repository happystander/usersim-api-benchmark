#!/usr/bin/env python3
"""Prepare the fixed hist50 cohort, evaluate stage-two step 6000, compare frozen references, then resume."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

from run_decider_latest_rating_ood import (
    atomic_json, now, read, require_free_gpus, sha256, verify_paused,
)

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/decider2b_v8_lora_movielens32m_enriched_stage2_10k_gpu0_5_6_7_v1'
READY = ROOT / 'results/decider_movielens_stage2_launch_ready.json'
CAMPAIGN = ROOT / 'scripts/run_decider_movielens_stage2_campaign.py'
REPORT = ROOT / 'scripts/report_decider_step6000_hist50_ood.py'
EVALUATOR = ROOT / 'scripts/evaluate_decider_rating_ood.py'
CACHE = ROOT / 'data/processed/decider_rating_ood_hist50_capped10k_8k_v1'
REFERENCE = ROOT / 'runs/decider_stage2_step2000_hist50_ood_20260929'
REFERENCE_AUDIT = ROOT / 'results/decider_hist50_final_independent_audit.json'
REFERENCE3000 = ROOT / 'runs/decider_stage2_step3000_hist50_ood_20260929'
REFERENCE3000_AUDIT = ROOT / 'results/decider_hist50_step3000_final_independent_audit.json'
CHECKPOINT_FILES = ('adapter_model.safetensors', 'adapter_config.json', 'trainer_state.pt',
                    'run_config.json', 'progress.json', 'COMPLETE')
ARCHIVE_FILES = tuple(name for name in CHECKPOINT_FILES if name != 'trainer_state.pt')


def live_stage2_processes():
    """Read /proc only; do not kill or signal any process."""
    names = {'train_decider_movielens_stage2.py', 'run_decider_movielens_stage2_campaign.py'}
    found = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            argv = [part.decode() for part in (proc / 'cmdline').read_bytes().split(b'\0') if part]
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if argv and Path(argv[0]).name.startswith(('python', 'torchrun')) and any(Path(arg).name in names for arg in argv[1:]):
            found.append({'pid': int(proc.name), 'argv': argv})
    return found


def wait_for_clean_pause(run, out, status):
    request = read(run / 'control.json')
    if (request.get('action') != 'save_and_stop'
            or request.get('requested_by') != 'user_stage2_step6000_hist50_ood_evaluation'
            or Path(request.get('evaluation_campaign', '')).resolve() != out):
        raise ValueError('This run lacks the exact user-requested stage-two OOD pause')
    request_sha = sha256(run / 'control.json')
    while True:
        if sha256(run / 'control.json') != request_sha or (run / 'campaign_cancel.json').exists():
            raise RuntimeError('A new user control/cancellation arrived; this OOD campaign will not continue')
        live = live_stage2_processes()
        if (run / 'STOPPED.json').exists() and not live:
            return request
        status('waiting_for_clean_training_pause', live_stage2_processes=live)
        time.sleep(10)


def trainer_state_audit(checkpoint, stopped):
    """CPU-inspect the full resume state; no optimizer or RNG is reset."""
    sys.path.insert(0, str(ROOT / 'src'))
    import torch
    from decider_usersim.runtime import state_fingerprint, validate_progress
    state = torch.load(checkpoint / 'trainer_state.pt', map_location='cpu', weights_only=False)
    config = read(checkpoint / 'run_config.json')
    if state['config'] != config or state['progress'] != stopped['progress']:
        raise ValueError('Paused trainer payload disagrees with checkpoint configuration/progress')
    if (config.get('stage') != 'movielens32m_enriched_stage2' or config.get('smoke') is not False
            or config.get('world_size') != 4 or config.get('CUDA_VISIBLE_DEVICES') != '0,5,6,7'
            or config.get('epochs') != 2 or config.get('global_batch') != 32 or config.get('n_train') != 100000):
        raise ValueError('Source is not the authorized production four-GPU MovieLens stage')
    validate_progress(state['progress'], 100000, 32, 2)
    if state['scheduler']['last_epoch'] != state['progress']['update']:
        raise ValueError('Paused scheduler step differs from training update')
    if len(state['optimizer']['state']) != 372 or len(state['rng_by_rank']) != 4:
        raise ValueError('Paused checkpoint lacks complete optimizer or four-rank RNG state')
    for rng in state['rng_by_rank']:
        if set(rng) != {'python', 'numpy', 'torch', 'cuda'} or not torch.is_tensor(rng['cuda']):
            raise ValueError('Incomplete per-rank RNG state')
    return {'status': 'PASS', 'optimizer_states': 372, 'rng_ranks': 4,
            'scheduler_last_epoch': state['scheduler']['last_epoch'],
            'optimizer_fingerprint': state_fingerprint(state['optimizer']),
            'scheduler_fingerprint': state_fingerprint(state['scheduler']),
            'rng_fingerprints': [state_fingerprint(rng) for rng in state['rng_by_rank']],
            'progress_fingerprint': state_fingerprint(state['progress'])}


def local_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def verify_stage2_dependencies(config):
    for name, digest in config['code_sha256'].items():
        if sha256(name) != digest:
            raise RuntimeError(f'Frozen OOD implementation changed: {name}')
    if sha256(READY) != config['stage2_launch_ready_sha256']:
        raise RuntimeError('Stage-two launch readiness changed')
    proof = read(READY)
    if proof.get('status') != 'PASS':
        raise RuntimeError('Stage-two launch readiness is not PASS')
    for name, digest in proof['frozen_files_sha256'].items():
        if sha256(local_path(name)) != digest:
            raise RuntimeError(f'Frozen stage-two dependency changed: {name}')
    if sha256(config['dataset_ready_path']) != config['dataset_ready_sha256']:
        raise RuntimeError('Hist50 independent dataset readiness proof changed')
    for name, digest in config['data_frozen_files_sha256'].items():
        if sha256(local_path(name)) != digest:
            raise RuntimeError(f'Frozen hist50 dataset/audit artifact changed: {name}')
    verify_reference_files(config['reference_files_sha256'])
    cache = Path(config['cache'])
    if sha256(cache / 'manifest.json') != config['cache_manifest_sha256'] or sha256(cache / 'COMPLETE') != config['cache_complete_sha256']:
        raise RuntimeError('Hist50 cache manifest or COMPLETE changed')
    adapter = Path(config['candidate_adapter'])
    for name, digest in config['archive_file_sha256'].items():
        if sha256(adapter / name) != digest:
            raise RuntimeError(f'Step-6000 evaluation adapter changed: {name}')
    if (RUN / 'campaign_cancel.json').exists():
        raise RuntimeError('User cancelled the stage-two campaign; automatic resume cancelled')


def verify_reference_files(frozen):
    if not frozen:
        raise RuntimeError('Missing frozen base and step2000 reference files')
    for name, digest in frozen.items():
        if sha256(local_path(name)) != digest:
            raise RuntimeError(f'Frozen reference result/audit/archive changed: {name}')


def reference_proof_base2000(model, cache, ready):
    """Bind completed reference predictions to their independent final audit, without GPU work."""
    final = read(REFERENCE_AUDIT)
    previous = read(REFERENCE / 'campaign.json')
    paired = read(REFERENCE / 'paired_audit.json')
    manifest = read(cache / 'manifest.json')
    n, cache_sha = ready['n_questions'], ready['cache_manifest_sha256']
    if (final.get('status') != 'PASS' or final.get('samples_per_model') != n
            or final.get('cache_manifest_sha256') != cache_sha
            or Path(final.get('campaign', '')).resolve() != REFERENCE
            or final.get('all_suites_and_domains_COMPLETE_and_SHA_verified') is not True
            or final.get('all_paired_identities_GT_metadata_native_inputs_equal') is not True
            or final.get('candidate_2000_archive_hashes_bound_to_frozen_campaign') is not True):
        raise ValueError('Reference campaign lacks a PASS independent final audit for this exact cohort')
    if (previous.get('stage') != 'movielens_stage2' or previous.get('n_questions') != n
            or previous.get('cache_manifest_sha256') != cache_sha
            or Path(previous['cache']).resolve() != cache
            or paired.get('status') != 'PASS' or paired.get('all_available_models_complete') is not True
            or paired.get('n_questions') != n or paired['cache']['manifest_sha256'] != cache_sha):
        raise ValueError('Reference models were not fully evaluated on the same frozen hist50 cohort')
    old_specs = {entry['role']: entry for entry in previous['queue']}
    archive = REFERENCE / 'checkpoint_archive/step_00002000'
    if (set(old_specs) != {'base_zero_shot', 'candidate'}
            or old_specs['base_zero_shot']['adapter'] is not None
            or old_specs['base_zero_shot']['label'] != 'base'
            or old_specs['candidate']['label'] != 'step_00002000'
            or old_specs['candidate']['step'] != 2000
            or Path(old_specs['candidate']['adapter']).resolve() != archive
            or set(previous['archive_file_sha256']) != set(ARCHIVE_FILES)):
        raise ValueError('Reference provenance is not raw v8 and the original stage-two step2000')
    references = [
        {'label': 'base', 'role': 'base_zero_shot', 'step': 0, 'adapter': None,
         'directory': str(REFERENCE / 'base')},
        {'label': 'step_00002000', 'role': 'step2000', 'step': 2000, 'adapter': str(archive),
         'directory': str(REFERENCE / 'step_00002000')},
    ]
    frozen = {}
    def freeze(path, expected=None):
        path = local_path(path)
        actual = frozen.setdefault(str(path), sha256(path))
        if expected is not None and actual != expected:
            raise ValueError(f'Reference artifact differs from its completed independent audit: {path}')
        return actual
    freeze(REFERENCE_AUDIT)
    for name in ('campaign.json', 'comparison.json', 'paired_audit.json', 'EVALUATION_COMPLETE', 'COMPLETE',
                 'training_resume_confirmed.json'):
        freeze(REFERENCE / name)
    for path, digest in final['final_report_files'].items():
        freeze(path, digest)
    for proof in final.get('prior_audits', {}).values():
        freeze(proof['path'], proof['sha256'])
    for name, digest in previous['archive_file_sha256'].items():
        freeze(archive / name, digest)
    base_identity = None
    for reference, audit_role in zip(references, ('base_zero_shot', 'candidate')):
        directory = Path(reference['directory'])
        config, complete = read(directory / 'run_config.json'), read(directory / 'COMPLETE')
        source = final['source_files'][audit_role]
        model_audit = paired['models'][audit_role]
        if (config['n_questions'] != n or config['cache_manifest_sha256'] != cache_sha
                or Path(config['cache']).resolve() != cache or Path(config['base']['path']).resolve() != model
                or complete['n_questions'] != n or model_audit.get('status') != 'PASS'
                or model_audit['n_questions'] != n
                or complete['config_sha256'] != model_audit['config_sha256']):
            raise ValueError('Reference evaluation configuration or completion does not match the fixed cohort')
        if base_identity is not None and config['base'] != base_identity:
            raise ValueError('The two reference models do not share the same original v8 base')
        base_identity = config['base']
        if reference['adapter'] is None:
            if config['adapter'] is not None:
                raise ValueError('The zero-shot reference unexpectedly has an adapter')
        elif (Path(config['adapter']['path']).resolve() != archive
              or config['adapter']['progress']['update'] != 2000
              or config['adapter']['files_sha256'] != previous['archive_file_sha256']):
            raise ValueError('The step2000 reference adapter provenance changed')
        freeze(directory / 'run_config.json', source['run_config_sha256'])
        freeze(directory / 'COMPLETE', source['suite_complete_sha256'])
        for name, audit_key in (('metrics.json', 'suite_metrics_sha256'), ('predictions.jsonl', 'suite_predictions_sha256')):
            digest = freeze(directory / name, source[audit_key])
            if complete['files_sha256'][name] != digest or model_audit['result_files_sha256'][name] != digest:
                raise ValueError('Reference suite marker no longer binds the completed predictions/metrics')
        expected_domains = {f'{domain}.{suffix}' for domain in manifest['domains']
                            for suffix in ('COMPLETE', 'metrics.json', 'predictions.jsonl')}
        if {p.name for p in (directory / 'domains').iterdir() if p.is_file()} != expected_domains:
            raise ValueError('Missing or unexpected reference domain files')
        for domain, spec in manifest['domains'].items():
            prefix = directory / 'domains' / domain
            marker = read(str(prefix) + '.COMPLETE')
            if marker['n_questions'] != spec['n_questions'] or marker['config_sha256'] != complete['config_sha256']:
                raise ValueError('Reference domain marker does not match its suite or cohort')
            for suffix, key in (('COMPLETE', 'complete_sha256'), ('metrics.json', 'metrics_sha256'),
                                ('predictions.jsonl', 'predictions_sha256')):
                digest = freeze(str(prefix) + '.' + suffix, source['domains'][domain][key])
                if suffix != 'COMPLETE' and marker[key] != digest:
                    raise ValueError('Reference domain marker no longer binds its predictions/metrics')
    return {'reference_campaign': str(REFERENCE), 'reference_models': references,
            'reference_independent_audit': str(REFERENCE_AUDIT),
            'reference_files_sha256': frozen}


def reference_proof(model, cache, ready):
    """Extend the audited base/2000 reference chain with the completed step3000 suite."""
    proof = reference_proof_base2000(model, cache, ready)
    frozen = proof['reference_files_sha256']
    final = read(REFERENCE3000_AUDIT)
    previous = read(REFERENCE3000 / 'campaign.json')
    paired = read(REFERENCE3000 / 'paired_audit.json')
    manifest = read(cache / 'manifest.json')
    n, cache_sha = ready['n_questions'], ready['cache_manifest_sha256']
    if (final.get('status') != 'PASS' or final.get('samples_per_model') != n
            or final.get('cache_manifest_sha256') != cache_sha
            or Path(final.get('campaign', '')).resolve() != REFERENCE3000
            or final.get('all_suites_and_domains_COMPLETE_and_SHA_verified') is not True
            or final.get('all_paired_identities_GT_metadata_native_inputs_equal') is not True
            or final.get('candidate_3000_archive_hashes_bound_to_frozen_campaign') is not True):
        raise ValueError('Step3000 lacks a PASS independent final audit for the identical cohort')
    if (previous.get('stage') != 'movielens_stage2' or previous.get('n_questions') != n
            or previous.get('cache_manifest_sha256') != cache_sha or Path(previous['cache']).resolve() != cache
            or previous['reference_models'] != proof['reference_models']
            or previous['reference_files_sha256'] != frozen
            or paired.get('status') != 'PASS' or paired.get('all_available_models_complete') is not True
            or paired.get('n_questions') != n or paired['cache']['manifest_sha256'] != cache_sha):
        raise ValueError('Step3000 comparison did not use the same frozen cohort and base/2000 references')
    archive = REFERENCE3000 / 'checkpoint_archive/step_00003000'
    directory = REFERENCE3000 / 'step_00003000'
    candidate = {'label': 'step_00003000', 'role': 'candidate', 'step': 3000, 'adapter': str(archive)}
    if (previous['queue'] != [candidate] or set(previous['archive_file_sha256']) != set(ARCHIVE_FILES)
            or final['candidate_archive_files_sha256'] != previous['archive_file_sha256']):
        raise ValueError('Reference candidate is not the archived MovieLens step3000')

    def freeze(path, expected=None):
        path = local_path(path); actual = sha256(path)
        if (expected is not None and actual != expected) or (str(path) in frozen and frozen[str(path)] != actual):
            raise ValueError(f'Step3000 reference artifact changed since its completed independent audit: {path}')
        frozen[str(path)] = actual
        return actual

    freeze(REFERENCE3000_AUDIT)
    for name in ('campaign.json', 'comparison.json', 'paired_audit.json', 'EVALUATION_COMPLETE', 'COMPLETE',
                 'training_resume_confirmed.json'):
        freeze(REFERENCE3000 / name)
    for name, digest in final['final_report_files'].items():
        freeze(name, digest)
    for name, digest in previous['archive_file_sha256'].items():
        freeze(archive / name, digest)
    config, complete = read(directory / 'run_config.json'), read(directory / 'COMPLETE')
    source = final['source_files']['candidate']; model_audit = paired['models']['candidate']
    base_config = read(REFERENCE / 'base/run_config.json')
    if (config['n_questions'] != n or config['cache_manifest_sha256'] != cache_sha
            or Path(config['cache']).resolve() != cache or Path(config['base']['path']).resolve() != model
            or config['base'] != base_config['base'] or complete['n_questions'] != n
            or model_audit.get('status') != 'PASS' or model_audit['n_questions'] != n
            or complete['config_sha256'] != model_audit['config_sha256']
            or Path(config['adapter']['path']).resolve() != archive
            or config['adapter']['progress']['update'] != 3000
            or config['adapter']['files_sha256'] != previous['archive_file_sha256']):
        raise ValueError('Step3000 suite configuration, completion or adapter provenance changed')
    freeze(directory / 'run_config.json', source['run_config_sha256'])
    freeze(directory / 'COMPLETE', source['suite_complete_sha256'])
    for name, key in (('metrics.json', 'suite_metrics_sha256'), ('predictions.jsonl', 'suite_predictions_sha256')):
        digest = freeze(directory / name, source[key])
        if complete['files_sha256'][name] != digest or model_audit['result_files_sha256'][name] != digest:
            raise ValueError('Step3000 suite marker no longer binds its predictions/metrics')
    expected_domains = {f'{domain}.{suffix}' for domain in manifest['domains']
                        for suffix in ('COMPLETE', 'metrics.json', 'predictions.jsonl')}
    if {p.name for p in (directory / 'domains').iterdir() if p.is_file()} != expected_domains:
        raise ValueError('Missing or unexpected step3000 reference domain files')
    for domain, spec in manifest['domains'].items():
        prefix = directory / 'domains' / domain; marker = read(str(prefix) + '.COMPLETE')
        if marker['n_questions'] != spec['n_questions'] or marker['config_sha256'] != complete['config_sha256']:
            raise ValueError('Step3000 domain marker differs from its suite or cohort')
        for suffix, key in (('COMPLETE', 'complete_sha256'), ('metrics.json', 'metrics_sha256'),
                            ('predictions.jsonl', 'predictions_sha256')):
            digest = freeze(str(prefix) + '.' + suffix, source['domains'][domain][key])
            if suffix != 'COMPLETE' and marker[key] != digest:
                raise ValueError('Step3000 domain marker no longer binds its predictions/metrics')
    proof['reference_models'].append({**candidate, 'role': 'step3000', 'directory': str(directory)})
    proof['reference_campaigns'] = [str(REFERENCE), str(REFERENCE3000)]
    proof['reference_independent_audits'] = [str(REFERENCE_AUDIT), str(REFERENCE3000_AUDIT)]
    return proof


def verify_actual_base(run, model, cache=CACHE):
    sys.path.insert(0, str(ROOT / 'src'))
    from decider_usersim.movielens_stage2 import verify_base_files
    training_config = read(run / 'run_config.json')
    actual = verify_base_files(model, training_config['model_identity'], read(cache / 'manifest.json'), ROOT)
    if actual != training_config['base_files_sha256']:
        raise ValueError('Actual v8 weights/tokenizer differ from the running MovieLens stage')
    return actual


def inspect_hist50_cache(cache, ready):
    from collections import Counter
    manifest, marker = read(cache / 'manifest.json'), read(cache / 'COMPLETE')
    digest = sha256(cache / 'manifest.json')
    if (digest != ready['cache_manifest_sha256'] or marker['manifest_sha256'] != digest
            or marker['n_questions'] != ready['n_questions'] or manifest['n_questions'] != ready['n_questions']):
        raise ValueError('Hist50 cache and independent READY disagree')
    domains = {'amazon_movies', 'amazon_books', 'google_local_2021_new_york'}
    if set(manifest['domains']) != domains or manifest['max_length'] != 8192:
        raise ValueError('Expected the three original domains with the original 8K input protocol')
    for name, info in manifest['files'].items():
        path = (cache / name).resolve()
        if not path.is_relative_to(cache) or path.stat().st_size != info['bytes'] or sha256(path) != info['sha256']:
            raise ValueError(f'Hist50 cache payload differs from manifest: {name}')
    counts = {domain: Counter() for domain in domains}; users = {domain: set() for domain in domains}
    minima = {domain: {'original': None, 'visible': None} for domain in domains}
    n = 0
    with (cache / 'records.jsonl').open() as handle:
        for line in handle:
            row = json.loads(line); domain = row['domain']; meta = row['metadata']
            if domain not in domains or row['index'] != n or row['rating_values'] != [1, 2, 3, 4, 5]:
                raise ValueError('Unexpected hist50 row identity, index, domain or rating options')
            if row['user_id'] in users[domain]:
                raise ValueError('A hist50 domain repeats a user')
            users[domain].add(row['user_id'])
            original, kept = meta['history_original_count'], meta['history_kept_count']
            if (not isinstance(original, int) or not isinstance(kept, int) or not 50 <= kept <= original
                    or not 0 < meta['n_tokens'] <= 8192
                    or meta['latest_history_timestamp'] >= meta['target']['timestamp']):
                raise ValueError('A hist50 input lacks at least 50 visible strictly earlier interactions')
            if row['answer_index'] not in range(5) or row['gold_rating'] != row['rating_values'][row['answer_index']]:
                raise ValueError('Invalid hist50 gold option')
            counts[domain][row['answer_index']] += 1
            for name, value in [('original', original), ('visible', kept)]:
                minima[domain][name] = value if minima[domain][name] is None else min(minima[domain][name], value)
            n += 1
    for domain in sorted(domains):
        spec = manifest['domains'][domain]; total = sum(counts[domain].values())
        actual = [counts[domain][index] for index in range(5)]
        if (not 0 < total <= 10000 or total != spec['n_questions'] or total % 5
                or actual != [total // 5] * 5 or spec['class_counts'] != actual or spec['rating_values'] != [1, 2, 3, 4, 5]):
            raise ValueError(f'Hist50 {domain} must be exactly balanced and at most 10000 examples')
    if n != ready['n_questions'] or n > 30000:
        raise ValueError('Hist50 actual row count differs from READY')
    return {'status': 'PASS', 'n_questions': n, 'minimum_history': minima,
            'domain_class_counts': {key: [counts[key][index] for index in range(5)] for key in sorted(domains)}}


def make_preparation(args, out, model, cache, adapter, ready_path):
    ready = read(ready_path)
    if ready.get('status') != 'PASS' or not ready.get('independent_audit_files'):
        raise ValueError('Hist50 preparation requires PASS READY with independent_audit_files')
    frozen = ready['frozen_files_sha256']
    for name, digest in ready['independent_audit_files'].items():
        if (frozen.get(name) != digest or sha256(local_path(name)) != digest
                or read(local_path(name)).get('status') != 'PASS'):
            raise ValueError(f'Missing, changed or non-PASS independent hist50 audit: {name}')
    source = RUN / 'checkpoints/step_00006000'
    source_config, source_progress = read(source / 'run_config.json'), read(source / 'progress.json')
    if (source_config.get('stage') != 'movielens32m_enriched_stage2' or source_config.get('smoke') is not False
            or source_progress['update'] != 6000 or Path(source_config['model_identity']['path']).resolve() != model):
        raise ValueError('Candidate must be this production MovieLens stage-two step 6000')
    archive_hashes = {name: sha256(adapter / name) for name in ARCHIVE_FILES}
    if any(sha256(source / name) != digest for name, digest in archive_hashes.items()):
        raise ValueError('Archived candidate is not byte-identical to stage-two step 6000')
    data_proof = inspect_hist50_cache(cache, ready)
    references = reference_proof(model, cache, ready)
    sources = (Path(__file__).resolve(), EVALUATOR, REPORT, CAMPAIGN,
               ROOT / 'scripts/run_decider_latest_rating_ood.py', ROOT / 'scripts/report_decider_rating_ood.py',
               ROOT / 'scripts/evaluate_decider_benchmarks.py', ROOT / 'scripts/train_decider_movielens_stage2.py',
               ROOT / 'scripts/run_decider_movielens_stage2.sh', ROOT / 'src/decider_usersim/movielens_stage2.py',
               ROOT / 'src/decider_usersim/runtime.py', ROOT / 'src/decider_usersim/data.py',
               ROOT / 'vendor/decider/decider/model.py', ROOT / 'vendor/decider/decider/prompt.py',
               ROOT / 'scripts/report_decider_hist50_ood.py', ROOT / 'scripts/report_decider_step3000_hist50_ood.py')
    plan = {'schema_version': 1, 'stage': 'movielens_stage2', 'kind': 'hist50_step6000_with_frozen_references',
            'training_run': str(RUN), 'model': str(model), 'cache': str(cache), 'candidate_adapter': str(adapter),
            'dataset_ready_path': str(ready_path), 'dataset_ready_sha256': sha256(ready_path),
            'data_frozen_files_sha256': frozen, 'data_integrity_audit': data_proof,
            'n_questions': ready['n_questions'], 'cache_manifest_sha256': ready['cache_manifest_sha256'],
            'cache_complete_sha256': sha256(cache / 'COMPLETE'), 'archive_file_sha256': archive_hashes,
            'candidate_source_checkpoint': str(source), 'candidate_source_sha256': archive_hashes,
            'queue': [{'label': 'step_00006000', 'role': 'candidate', 'adapter': str(adapter), 'step': 6000}],
            'physical_gpus': [0, 5, 6, 7], 'training_physical_gpus': [0, 5, 6, 7],
            'micro_max_rows': args.micro_max_rows, 'micro_max_tokens': args.micro_max_tokens,
            'training_after_evaluation': 'automatically_resume_same_stage2_campaign',
            'training_resume_command': [str(ROOT / '.venv-decider/bin/python'), str(CAMPAIGN), '--resume'],
            'stage2_launch_ready_sha256': sha256(READY), 'code_sha256': {str(path): sha256(path) for path in sources},
            'base_files_sha256': verify_actual_base(RUN, model, cache), **references}
    verify_stage2_dependencies(plan)
    return plan


def make_paused_config(preparation, run, out, request):
    stopped = read(run / 'STOPPED.json'); checkpoint = Path(stopped['checkpoint']).resolve()
    if checkpoint.parent.parent != run or not (checkpoint / 'COMPLETE').is_file():
        raise ValueError('STOPPED must identify a complete checkpoint in the current MovieLens run')
    return {**preparation, 'preparation_sha256': sha256(out / 'preparation.json'), 'paused': stopped, 'control': request,
            'checkpoint_sha256': {name: sha256(checkpoint / name) for name in CHECKPOINT_FILES},
            'pause_marker_sha256': {name: sha256(run / name) for name in
                                   ('STOPPED.json', 'control.json', 'latest_checkpoint.txt', 'run_config.json')},
            'full_resume_state_audit': trainer_state_audit(checkpoint, stopped)}


def wait_for_resume_resources(run, out, config, status):
    while True:
        verify_stage2_dependencies(config); verify_paused(run, config)
        if live_stage2_processes():
            raise RuntimeError('Another stage-two campaign or trainer started during OOD evaluation')
        try:
            with ExitStack() as locks:
                for path in (ROOT / 'logs/runs/kev_gpu0_7.lock', ROOT / 'logs/runs/decider_gpu5_6.lock', run / 'campaign.lock'):
                    lock = locks.enter_context(path.open('a'))
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                snapshot = require_free_gpus((0, 5, 6, 7))
            atomic_json(out / 'gpu_snapshot_before_resume.json', snapshot)
            return
        except (RuntimeError, BlockingIOError, FileNotFoundError) as error:
            status('waiting_for_training_gpus', reason=str(error), retry_after_seconds=30)
            time.sleep(30)


def terminate_own_evaluator(child, status):
    """The child was created in its own session; never signal an external PID."""
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 60
    while child.poll() is None and time.monotonic() < deadline:
        status('evaluation_stopping', evaluator_pid=child.pid)
        time.sleep(10)
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    child.wait(timeout=15)


def run_evaluator(command, run, out, config, env, log, status):
    child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    atomic_json(out / 'evaluation_launch.json', {'pid': child.pid, 'argv': command, 'started_at': now(),
                'physical_gpus': [0, 5, 6, 7], 'independent_session': True})
    try:
        while child.poll() is None:
            try:
                changed = sha256(run / 'control.json') != config['pause_marker_sha256']['control.json']
            except FileNotFoundError:
                changed = True
            if changed or (run / 'campaign_cancel.json').exists():
                raise RuntimeError('New user control/cancellation received; stopping only this OOD evaluator and refusing resume')
            status('evaluating', checkpoint=config['queue'][0], evaluator_pid=child.pid)
            time.sleep(10)
        if child.returncode:
            raise RuntimeError(f'OOD evaluator exited with code {child.returncode}')
    except BaseException:
        terminate_own_evaluator(child, status)
        raise


def resume_campaign(run, out, config, status):
    wait_for_resume_resources(run, out, config, status)
    verify_actual_base(run, Path(config['model']), Path(config['cache']))
    verify_stage2_dependencies(config); verify_paused(run, config)
    state_proof = trainer_state_audit(Path(config['paused']['checkpoint']), config['paused'])
    if state_proof != config['full_resume_state_audit']:
        raise RuntimeError('Optimizer/scheduler/RNG changed while evaluating')
    recovery = run / 'recovery' / (datetime.now().strftime('%Y%m%dT%H%M%S') + '_resume_after_step6000_hist50_rating_ood')
    recovery.mkdir(parents=True, exist_ok=False)
    for name in ('STOPPED.json', 'campaign_status.json', 'training_launch.json', 'launch.json'):
        if (run / name).exists():
            shutil.copy2(run / name, recovery / name)
    atomic_json(recovery / 'ood_resume_audit.json', {'campaign': str(out), 'paused': config['paused'],
                'control': config['control'], 'checkpoint_sha256': config['checkpoint_sha256'],
                'full_resume_state_audit': state_proof, 'authorized': 'pause, evaluate, resume same stage-two campaign'})
    events = run / 'training.jsonl'; offset = events.stat().st_size
    verify_paused(run, config)
    (run / 'control.json').replace(recovery / 'control.json')
    try:
        with (out / 'stage2_campaign_resume.log').open('a') as log:
            child = subprocess.Popen(config['training_resume_command'], cwd=ROOT, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    except BaseException:
        if not (run / 'control.json').exists():
            shutil.copy2(recovery / 'control.json', run / 'control.json')
        raise
    launch = {'pid': child.pid, 'argv': config['training_resume_command'], 'started_at': now(),
              'resume': config['paused']['checkpoint'], 'recovery_evidence': str(recovery),
              'restores_movielens_final_best_test_chain': True}
    atomic_json(out / 'training_resume_launched.json', launch)
    atomic_json(run / 'ood_campaign_resume_launch.json', launch)
    status('training_resume_launched', training_status='resuming', **launch)
    deadline = time.monotonic() + 1200
    resume_event = backward_event = None
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError(f'Resumed stage-two campaign exited before a training update: {child.returncode}')
        if (run / 'control.json').exists() or (run / 'campaign_cancel.json').exists():
            status('new_user_control_after_resume', training_status='inspect_resume')
            raise RuntimeError('A new user control arrived after launch; the resumed campaign will honor it')
        with events.open() as handle:
            handle.seek(offset)
            for line in handle:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get('event') == 'resume':
                    if (event['progress'] != config['paused']['progress'] or event.get('world_size') != 4
                            or event.get('physical_devices') != '0,5,6,7'
                            or Path(event['resume']).resolve() != Path(config['paused']['checkpoint']).resolve()):
                        raise RuntimeError('Trainer resumed the wrong checkpoint, progress or GPU topology')
                    resume_event = event
                if event.get('event') == 'first_backward_validation':
                    backward_event = event
                if event.get('event') == 'train' and event.get('update', -1) > config['paused']['progress']['update']:
                    if resume_event is None or backward_event is None:
                        raise RuntimeError('New training update lacks resume and backward validation evidence')
                    proof = {'confirmed_at': now(), 'campaign_pid': child.pid, 'resume_event': resume_event,
                             'first_backward_validation': backward_event, 'first_train_event': event,
                             'full_resume_state_audit': state_proof,
                             'restoration_evidence': 'Frozen trainer loaded the checksummed full same-stage checkpoint; new update observed',
                             'restores_movielens_final_best_test_chain': True}
                    atomic_json(out / 'training_resume_confirmed.json', proof)
                    atomic_json(recovery / 'resume_confirmed.json', proof)
                    status('complete', training_status='running', update=event['update'])
                    return
        time.sleep(10)
    raise RuntimeError('Campaign launched but no subsequent training update was confirmed within 20 minutes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/decider_stage2_step6000_hist50_ood_20260930')
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--ready', type=Path)
    parser.add_argument('--model', type=Path, default=ROOT / 'data/models/decider_2b_v8')
    parser.add_argument('--micro-max-rows', type=int, default=128)
    parser.add_argument('--micro-max-tokens', type=int, default=131072)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-only', action='store_true', help='Prepare/freeze all inputs while training continues; never pause or launch GPUs')
    mode.add_argument('--resume', action='store_true', help='After root requests a pause, evaluate this frozen prepared campaign and resume training')
    args = parser.parse_args()
    if min(args.micro_max_rows, args.micro_max_tokens) < 1:
        parser.error('Microbatch limits must be positive')
    out, run, model, cache = args.out.resolve(), RUN.resolve(), args.model.resolve(), args.cache.resolve()
    for protected in (run, model, cache, REFERENCE, REFERENCE3000):
        if out == protected or protected in out.parents:
            raise ValueError('OOD output must be outside the training run, model, cache and reference campaign')
    out.mkdir(parents=True, exist_ok=True)
    adapter = args.adapter.resolve() if args.adapter else out / 'checkpoint_archive/step_00006000'
    ready_path = args.ready.resolve() if args.ready else out / 'dataset_ready.json'
    def status(stage, **values):
        value = {'time': now(), 'pid': os.getpid(), 'stage': stage, 'training_status': 'paused', **values}
        atomic_json(out / 'status.json', value); print(json.dumps(value, ensure_ascii=False), flush=True)
    with (out / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / 'COMPLETE').exists() or (out / 'training_resume_launched.json').exists():
            raise RuntimeError('Campaign already completed or launched restoration; inspect instead of duplicating it')
        try:
            preparation = make_preparation(args, out, model, cache, adapter, ready_path)
            prepared_path = out / 'preparation.json'
            if prepared_path.exists():
                if read(prepared_path) != preparation:
                    raise ValueError('Prepared campaign inputs/code/audits changed; refusing to reuse it')
            elif args.prepare_only:
                atomic_json(prepared_path, preparation)
            else:
                raise ValueError('Run --prepare-only successfully before requesting a training pause')
            if args.prepare_only:
                status('prepared', training_status='unchanged', n_questions=preparation['n_questions'],
                       queue=preparation['queue'], minimum_history=preparation['data_integrity_audit']['minimum_history'])
                return
            request = wait_for_clean_pause(run, out, status)
            config = make_paused_config(preparation, run, out, request)
            verify_stage2_dependencies(config); verify_paused(run, config)
            campaign_path = out / 'campaign.json'
            if campaign_path.exists():
                if read(campaign_path) != config:
                    raise ValueError('Paused training state changed since this campaign began')
            else:
                atomic_json(campaign_path, config)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='0,5,6,7', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                       TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                       PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider'))
            with ExitStack() as evaluation_locks:
                for lock_name in ('kev_gpu0_7.lock', 'decider_gpu5_6.lock'):
                    gpu_lock = evaluation_locks.enter_context((ROOT / 'logs/runs' / lock_name).open('a'))
                    fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                atomic_json(out / 'gpu_snapshot_before_evaluation.json', require_free_gpus((0, 5, 6, 7)))
                for spec in config['queue']:
                    verify_stage2_dependencies(config); verify_paused(run, config)
                    result = out / spec['label']
                    command = [str(ROOT / '.venv-decider/bin/torchrun'), '--standalone', '--nproc_per_node=4',
                               str(EVALUATOR), 'evaluate', '--model', str(model), '--cache', str(cache), '--out', str(result),
                               '--micro-max-rows', str(args.micro_max_rows), '--micro-max-tokens', str(args.micro_max_tokens)]
                    if spec['adapter'] is not None:
                        command.extend(['--adapter', spec['adapter']])
                    if (result / 'run_config.json').exists():
                        command.append('--resume')
                    status('evaluating', checkpoint=spec, command=command)
                    with (out / (spec['label'] + '.log')).open('a') as log:
                        run_evaluator(command, run, out, {**config, 'queue': [spec]}, env, log, status)
                    if not (result / 'COMPLETE').exists() or read(result / 'COMPLETE')['n_questions'] != config['n_questions']:
                        raise RuntimeError(f"Model {spec['label']} did not commit the complete dynamic hist50 sample count")
                    atomic_json(out / (spec['label'] + '_evaluation_launch.json'), read(out / 'evaluation_launch.json'))
                    status('checkpoint_complete', checkpoint=spec)
                verify_stage2_dependencies(config); verify_paused(run, config)
                status('auditing', n_questions=config['n_questions'])
                with (out / 'report.log').open('a') as log:
                    subprocess.run([str(ROOT / '.venv-decider/bin/python'), str(REPORT), '--campaign', str(out)],
                                   cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''},
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                audit = read(out / 'paired_audit.json')
                if (audit.get('status') != 'PASS' or audit.get('all_available_models_complete') is not True
                        or audit.get('n_questions') != config['n_questions']
                        or set(audit.get('models', {})) != {'base_zero_shot', 'step2000', 'step3000', 'candidate'}
                        or not all(value.get('status') == 'PASS' for value in audit.get('models', {}).values())
                        or not all((out / spec['label'] / 'COMPLETE').is_file() for spec in config['queue'])):
                    raise RuntimeError('Independent hist50 audit did not confirm step6000 and all three frozen references')
                verify_stage2_dependencies(config); verify_paused(run, config)
                atomic_json(out / 'EVALUATION_COMPLETE', {'completed_at': now(), 'n_questions_per_model': config['n_questions'],
                            'models': config['queue'], 'reference_models': config['reference_models'],
                            'paired_audit_sha256': sha256(out / 'paired_audit.json'),
                            'model_complete_sha256': {spec['label']: sha256(out / spec['label'] / 'COMPLETE') for spec in config['queue']}})
                status('evaluation_complete', n_questions=config['n_questions'])
            resume_campaign(run, out, config, status)
            atomic_json(out / 'COMPLETE', {'completed_at': now(), 'evaluation_complete': True, 'training_resumed': True,
                                         'resume_proof_sha256': sha256(out / 'training_resume_confirmed.json')})
        except BaseException as error:
            status('failed', error=repr(error), training_status='inspect_resume' if (out / 'training_resume_launched.json').exists() else ('unchanged' if args.prepare_only else 'paused'))
            raise


if __name__ == '__main__':
    main()
