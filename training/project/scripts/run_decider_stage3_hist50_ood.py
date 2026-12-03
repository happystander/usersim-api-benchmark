#!/usr/bin/env python3
"""Evaluate frozen Stage3 checkpoints and their actual Stage2 starting policy."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_decider_latest_rating_ood import atomic_json, read, require_free_gpus, sha256

OUT = ROOT / 'runs/decider_stage3_hist50_ood_20261006'
TRAIN = ROOT / 'runs/decider_stage3_mixed20k_expected_reward_20261005'
STAGE2 = ROOT / 'runs/decider2b_v8_lora_movielens32m_enriched_stage2_10k_gpu0_5_6_7_v1/checkpoints/step_00006250'
CACHE = ROOT / 'data/processed/decider_rating_ood_hist50_capped10k_8k_v1'
CACHE_SHA = '80817a949031ed7c416e365190d8810fe5667fd6045fbd2b3a4a6e88ff0563e8'
BASE_RESULTS = ROOT / 'runs/decider_stage2_step2000_hist50_ood_20260929/base'
MODEL = ROOT / 'data/models/decider_2b_v8'
PYTHON = ROOT / '.venv-decider/bin/python'
EVALUATOR = ROOT / 'scripts/evaluate_decider_rating_ood.py'
REPORTER = ROOT / 'scripts/report_decider_stage3_hist50_ood.py'
DEVICES = (0, 3, 6, 7)
ADAPTER_FILES = ('adapter_model.safetensors', 'adapter_config.json', 'run_config.json', 'progress.json', 'COMPLETE')
EVAL_SOURCES = ('scripts/evaluate_decider_rating_ood.py', 'scripts/evaluate_decider_benchmarks.py',
                'src/decider_usersim/runtime.py', 'vendor/decider/decider/model.py', 'vendor/decider/decider/prompt.py')
CAMPAIGN_SOURCES = ('scripts/run_decider_stage3_hist50_ood.py', 'scripts/report_decider_stage3_hist50_ood.py',
                    'scripts/report_decider_hist50_ood.py', 'scripts/run_decider_latest_rating_ood.py',
                    'scripts/append_mixed_experiment_report.py')


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def checkpoint_spec(path, label, role, step, display_name):
    from evaluate_decider_benchmarks import model_identity
    _, adapter = model_identity(MODEL, path, ROOT / 'configs/decider_model_lock.json')
    if adapter['progress']['update'] != step:
        raise ValueError('Checkpoint step mismatch: ' + str(path))
    config = read(path / 'run_config.json')
    if config.get('smoke') is not False:
        raise ValueError('A smoke checkpoint cannot be evaluated as production')
    if role.startswith('stage3'):
        seal = read(path / 'COMPLETE')
        if (seal['adapter_sha256'] != adapter['files_sha256']['adapter_model.safetensors']
                or seal['run_config_sha256'] != adapter['files_sha256']['run_config.json']
                or config.get('stage') != 'stage3_exact_expected_reward_mixed20k'):
            raise ValueError('Stage3 checkpoint seal/stage mismatch')
    return {'label': label, 'role': role, 'step': step, 'display_name': display_name,
            'adapter': str(path), 'directory': str(OUT / label),
            'adapter_files_sha256': adapter['files_sha256']}


def prepare(scope):
    from evaluate_decider_benchmarks import model_identity
    from report_decider_hist50_ood import verify_cache, audit_saved_model
    OUT.mkdir(parents=True, exist_ok=True)
    finished = read(TRAIN / 'FINISHED.json')
    progress = finished['progress']
    if (progress['epoch'], progress['update'], progress['questions_seen']) != (3, 1251, 60000):
        raise ValueError('Expected the completed three-epoch Stage3 run')
    validation = [read(p) for p in sorted((TRAIN / 'evaluations').glob('validation_step*.json'))]
    validation = [r for r in validation if r['update'] > 0]
    best_acc = max(validation, key=lambda r: (r['overall']['accuracy'], -r['update']))
    best_f1 = max(validation, key=lambda r: (r['overall']['macro_f1'], -r['update']))
    if best_acc['update'] != best_f1['update'] or best_acc['update'] != 834:
        raise ValueError('Expected the independently selected validation-best step834')
    cache, data_proof = verify_cache(CACHE, CACHE_SHA)
    if cache['n_questions'] != 16495:
        raise ValueError('Unexpected fixed OOD cohort size')
    atomic_json(OUT / 'data_preflight.json', data_proof)
    base, _ = model_identity(MODEL, None, ROOT / 'configs/decider_model_lock.json')
    baseline, baseline_proof, _ = audit_saved_model(BASE_RESULTS, CACHE, cache, CACHE_SHA)
    if baseline['adapter'] is not None or baseline['base'] != base:
        raise ValueError('Historical zero-shot is not this unadapted released model')
    atomic_json(OUT / 'zero_shot_reuse_audit.json', baseline_proof)
    queue = [checkpoint_spec(TRAIN / 'checkpoints/step_00001251', 'stage3_step_00001251',
                             'stage3_final', 1251, 'Stage3 final · step1251')]
    init_sha = sha256(STAGE2 / 'adapter_model.safetensors')
    if init_sha != '4b78f64c67ccf18e80bef736a79c519e272c4272091fc39e36d1bf3894cf1377' or init_sha != sha256(TRAIN / 'checkpoints/step_00000000/adapter_model.safetensors'):
        raise ValueError('Stage2 control is not the exact Stage3 initialization')
    queue.append(checkpoint_spec(STAGE2, 'stage2_step_00006250', 'stage2_initialization', 6250, 'Stage2 starting policy · step6250'))
    selected = [] if scope == 'final' else [834] if scope == 'recommended' else sorted(r['update'] for r in validation if r['update'] != 1251)
    for step in selected:
        queue.append(checkpoint_spec(TRAIN / f'checkpoints/step_{step:08d}', f'stage3_step_{step:08d}',
                     'stage3_validation_best' if step == 834 else 'stage3_checkpoint', step,
                     f'Stage3 {"validation best · " if step == 834 else ""}step{step}'))
    reference_files = [BASE_RESULTS / n for n in ('run_config.json', 'COMPLETE', 'metrics.json', 'predictions.jsonl')]
    reference_files += [p for p in (BASE_RESULTS / 'domains').iterdir() if p.is_file()]
    reference_files += [ROOT / 'results/decider_hist50_final_independent_audit.json']
    references = [{'label': 'base_zero_shot', 'role': 'base_zero_shot', 'step': 0, 'adapter': None,
                   'adapter_files_sha256': {}, 'directory': str(BASE_RESULTS), 'display_name': 'Original v8 zero-shot'}]
    data_evidence = [CACHE / n for n in ('manifest.json', 'COMPLETE')]
    data_evidence += [ROOT / 'results' / n for n in ('decider_rating_ood_hist50_raw_independent_audit.json',
                                                   'decider_rating_ood_hist50_native_independent_audit.json')]
    for p, expected_status in zip(data_evidence[2:], ('PASS_RAW_ONLY', 'PASS')):
        if read(p).get('status') != expected_status:
            raise ValueError('Prior cohort audit is not PASS: ' + str(p))
    config = {'schema_version': 1, 'experiment': 'stage3_hist50_ood_20261006', 'scope': scope,
              'cache': str(CACHE), 'cache_manifest_sha256': CACHE_SHA, 'n_questions': 16495,
              'model': str(MODEL), 'base_files_sha256': base['files_sha256'],
              'model_lock_sha256': base['model_lock_sha256'], 'queue': queue, 'references': references,
              'physical_devices': list(DEVICES), 'world_size': 4, 'micro_max_rows': 128, 'micro_max_tokens': 131072,
              'source_sha256': {n: sha256(ROOT / n) for n in EVAL_SOURCES},
              'campaign_code_sha256': {n: sha256(ROOT / n) for n in CAMPAIGN_SOURCES},
              'reference_files_sha256': {str(p): sha256(p) for p in reference_files},
              'data_evidence_sha256': {str(p): sha256(p) for p in data_evidence},
              'training_finished_sha256': sha256(TRAIN / 'FINISHED.json'),
              'checkpoint_selection': {'method': 'heldout', 'criterion': 'accuracy_and_macro_f1', 'selected_step': 834,
                 'final_step': 1251, 'never_select_on_ood': True,
                 'validation_files_sha256': {str(p): sha256(p) for p in (TRAIN / 'evaluations').glob('validation_step*.json')}},
              'baseline_equivalence': {'stage2_step6250_adapter_sha256': init_sha,
                 'stage3_step0_adapter_sha256': init_sha, 'new_stage2_inference_required': True},
              'training_resume': False, 'automatic_restart': False,
              'report': str(OUT / 'report.md'), 'status_policy': 'Sequential models; four GPU replicas per model'}
    if (OUT / 'campaign.json').exists() and read(OUT / 'campaign.json') != config:
        raise ValueError('Existing campaign differs; do not overwrite a launched evaluation')
    atomic_json(OUT / 'campaign.json', config)
    print(json.dumps({'status': 'PASS', 'queue': [s['label'] for s in queue], 'n_questions': 16495}))


def verify(config, full=False):
    if config['physical_devices'] != list(DEVICES) or config['world_size'] != 4:
        raise ValueError('Expected four physical GPUs 0,3,6,7')
    for key in ('source_sha256', 'campaign_code_sha256'):
        for name, digest in config[key].items():
            if sha256(ROOT / name) != digest:
                raise ValueError('Frozen implementation changed: ' + name)
    for group in ('reference_files_sha256', 'data_evidence_sha256'):
        for name, digest in config[group].items():
            if sha256(name) != digest:
                raise ValueError('Frozen result/cohort evidence changed: ' + name)
    for name, digest in config['checkpoint_selection']['validation_files_sha256'].items():
        if sha256(name) != digest:
            raise ValueError('Validation selection evidence changed')
    if sha256(TRAIN / 'FINISHED.json') != config['training_finished_sha256']:
        raise ValueError('Completed training marker changed')
    if sha256(ROOT / 'configs/decider_model_lock.json') != config['model_lock_sha256']:
        raise ValueError('Base model lock changed')
    for spec in config['queue']:
        for name, digest in spec['adapter_files_sha256'].items():
            if sha256(Path(spec['adapter']) / name) != digest:
                raise ValueError('Requested checkpoint changed: ' + spec['label'])
    if full:
        for name, digest in config['base_files_sha256'].items():
            if sha256(MODEL / name) != digest:
                raise ValueError('Base weights changed')
        from report_decider_hist50_ood import verify_cache
        verify_cache(CACHE, CACHE_SHA)


def command(config, spec):
    result = Path(spec['directory'])
    cmd = [str(ROOT / '.venv-decider/bin/torchrun'), '--standalone', '--nproc_per_node=4', str(EVALUATOR),
           'evaluate', '--model', config['model'], '--cache', config['cache'], '--adapter', spec['adapter'],
           '--out', str(result), '--micro-max-rows', str(config['micro_max_rows']),
           '--micro-max-tokens', str(config['micro_max_tokens']), '--log-every', '200']
    return cmd + (['--resume'] if (result / 'run_config.json').exists() else [])


def signal_child(child, sig):
    if child.poll() is None:
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            pass


def stop_child(child):
    if child.poll() is None:
        signal_child(child, signal.SIGTERM)
        try:
            child.wait(timeout=90)
        except subprocess.TimeoutExpired:
            signal_child(child, signal.SIGKILL); child.wait()


def finish_report(config):
    """An interrupted canonical append reuses sealed report bytes unchanged."""
    verify(config)
    seal = OUT / 'report_seal.json'
    if seal.exists():
        for name, digest in read(seal)['files_sha256'].items():
            if sha256(OUT / name) != digest:
                raise ValueError('Sealed final OOD report changed')
    else:
        with (OUT / 'report.log').open('a') as log:
            subprocess.run([str(PYTHON), str(REPORTER), '--campaign', str(OUT)], cwd=ROOT,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        names = ('report.md', 'comparison.json', 'paired_audit.json', 'summary.png')
        atomic_json(seal, {'files_sha256': {n: sha256(OUT / n) for n in names}})
    from append_mixed_experiment_report import append_immutable_report
    evidence = {str(OUT / n): digest for n, digest in read(seal)['files_sha256'].items()}
    evidence[str(OUT / 'campaign.json')] = sha256(OUT / 'campaign.json')
    result = append_immutable_report(OUT / 'report.md', 'decider-stage3-hist50-ood-20261006',
             'Decider Stage3：三域长历史域外测评', evidence, OUT / 'report_append')
    atomic_json(OUT / 'report_append_audit.json', result)
    atomic_json(OUT / 'COMPLETE', {'status': 'PASS', 'completed_at': now(), 'n_questions_per_model': 16495,
                'models': [s['label'] for s in config['queue'] + config['references']],
                'campaign_sha256': sha256(OUT / 'campaign.json'), 'report_seal_sha256': sha256(seal)})


def run(finalize_only=False):
    config = read(OUT / 'campaign.json'); verify(config, full=not finalize_only)
    stopped = False
    def request_stop(*_):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGINT, request_stop); signal.signal(signal.SIGTERM, request_stop)
    def status(state, **details):
        atomic_json(OUT / 'status.json', {'state': state, 'pid': os.getpid(), 'updated_at': now(), **details})
    owns_controller = False
    try:
        with ExitStack() as stack:
            for path in [OUT / 'controller.lock'] + ([] if finalize_only else
                         [ROOT / 'logs/runs/kev_gpu0_7.lock', ROOT / 'logs/runs/decider_gpu5_6.lock']):
                lock = stack.enter_context(path.open('a'))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if path == OUT / 'controller.lock':
                    owns_controller = True
            if (OUT / 'COMPLETE').exists():
                status('completed', completion=read(OUT / 'COMPLETE')); return
            if (OUT / 'report_seal.json').exists():
                status('finalizing_report'); finish_report(config)
                status('completed', completion=read(OUT / 'COMPLETE')); return
            if not finalize_only:
                atomic_json(OUT / 'gpu_snapshot_before.json', require_free_gpus(DEVICES))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='0,3,6,7', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                           OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
                           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', NCCL_IB_DISABLE='1', NCCL_P2P_DISABLE='1',
                           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                           PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider'))
                for spec in config['queue']:
                    if stopped or (OUT / 'STOP').exists():
                        status('stopped'); return
                    verify(config)
                    cmd = command(config, spec)
                    with (OUT / (spec['label'] + '.log')).open('a') as log:
                        child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                 stdin=subprocess.DEVNULL, start_new_session=True)
                        try:
                            atomic_json(OUT / (spec['label'] + '_launch.json'), {'pid': child.pid, 'argv': cmd,
                                        'physical_devices': list(DEVICES), 'started_at': now()})
                            status('evaluating', current=spec, child_pid=child.pid)
                            while child.poll() is None:
                                if stopped or (OUT / 'STOP').exists():
                                    stop_child(child); status('stopped', current=spec); return
                                time.sleep(2)
                            if child.returncode:
                                raise RuntimeError(f"Evaluator {spec['label']} returned {child.returncode}")
                        finally:
                            stop_child(child)
                    complete = read(Path(spec['directory']) / 'COMPLETE')
                    if complete['n_questions'] != 16495:
                        raise ValueError('Incomplete OOD cohort coverage')
                    status('checkpoint_complete', current=spec)
                    with (OUT / 'report.log').open('a') as log:
                        subprocess.run([str(PYTHON), str(REPORTER), '--campaign', str(OUT), '--partial'],
                                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            status('finalizing_report'); finish_report(config)
            status('completed', completion=read(OUT / 'COMPLETE'))
    except BaseException as error:
        if owns_controller:
            status('failed', exception=str(error), traceback=traceback.format_exc())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--scope', choices=('recommended', 'final', 'all'), default='recommended')
    parser.add_argument('--finalize-report', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        prepare(args.scope)
    else:
        run(args.finalize_report)


if __name__ == '__main__':
    main()
