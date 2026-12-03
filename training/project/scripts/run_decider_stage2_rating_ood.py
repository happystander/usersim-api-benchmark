#!/usr/bin/env python3
"""Audit one paused MovieLens-stage adapter on fixed OOD data, then resume its campaign."""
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
    atomic_json, now, read, require_free_gpus, sha256, verify_frozen, verify_paused,
)

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/decider2b_v8_lora_movielens32m_enriched_stage2_10k_gpu0_5_6_7_v1'
READY = ROOT / 'results/decider_movielens_stage2_launch_ready.json'
CAMPAIGN = ROOT / 'scripts/run_decider_movielens_stage2_campaign.py'
REPORT = ROOT / 'scripts/report_decider_stage2_rating_ood.py'
EVALUATOR = ROOT / 'scripts/evaluate_decider_rating_ood.py'
CACHE = ROOT / 'data/processed/decider_rating_ood_capped10k_8k_v1'
CACHE_SHA = 'ceae6a714749f71b6e4f5ba1b2c032f99077031a72f7ab870aadf82ba6b9e9de'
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
            or request.get('requested_by') != 'user_stage2_ood_rating_evaluation'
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


def verify_stage2_dependencies(config):
    verify_frozen(config)
    if sha256(READY) != config['stage2_launch_ready_sha256']:
        raise RuntimeError('Stage-two launch readiness proof changed')
    ready = read(READY)
    if ready.get('status') != 'PASS':
        raise ValueError('Stage-two readiness audit is not PASS')
    for relative, expected in ready['frozen_files_sha256'].items():
        if sha256(ROOT / relative) != expected:
            raise RuntimeError(f'Frozen stage-two dependency changed: {relative}')
    if (RUN / 'campaign_cancel.json').exists():
        raise RuntimeError('User cancelled the stage-two campaign; automatic resume cancelled')


def verify_actual_base(run, model):
    sys.path.insert(0, str(ROOT / 'src'))
    from decider_usersim.movielens_stage2 import verify_base_files
    training_config = read(run / 'run_config.json')
    actual = verify_base_files(model, training_config['model_identity'], read(CACHE / 'manifest.json'), ROOT)
    if actual != training_config['base_files_sha256']:
        raise ValueError('Actual v8 base weights/tokenizer differ from the running stage-two training base')
    return actual


def make_config(args, request, run, out, model, adapter):
    stopped = read(run / 'STOPPED.json'); checkpoint = Path(stopped['checkpoint']).resolve()
    if checkpoint.parent.parent != run or not (checkpoint / 'COMPLETE').is_file():
        raise ValueError('STOPPED does not name a COMPLETE checkpoint in this stage-two run')
    if Path(read(checkpoint / 'run_config.json')['model_identity']['path']).resolve() != model:
        raise ValueError('OOD base model differs from the paused training model')
    archive_hashes = {name: sha256(adapter / name) for name in ARCHIVE_FILES}
    for name, digest in archive_hashes.items():
        if sha256(checkpoint / name) != digest:
            raise ValueError(f'Archived adapter differs from latest paused checkpoint: {name}')
    manifest = read(CACHE / 'manifest.json'); marker = read(CACHE / 'COMPLETE')
    if (sha256(CACHE / 'manifest.json') != CACHE_SHA or marker['manifest_sha256'] != CACHE_SHA
            or marker['n_questions'] != 30000 or manifest['n_questions'] != 30000):
        raise ValueError('OOD input is not the unchanged original 30000-question cache')
    if set(manifest['domains']) != {'amazon_movies', 'amazon_books', 'google_local_2021_new_york'}:
        raise ValueError('Unexpected OOD domains')
    if any(spec['n_questions'] != 10000 or spec['class_counts'] != [2000] * 5
           or spec['rating_values'] != [1, 2, 3, 4, 5] for spec in manifest['domains'].values()):
        raise ValueError('Original domain rating distributions changed')
    sources = (Path(__file__).resolve(), EVALUATOR, REPORT, CAMPAIGN,
               ROOT / 'scripts/run_decider_latest_rating_ood.py', ROOT / 'scripts/report_decider_rating_ood.py',
               ROOT / 'scripts/evaluate_decider_benchmarks.py', ROOT / 'scripts/train_decider_movielens_stage2.py',
               ROOT / 'scripts/run_decider_movielens_stage2.sh', ROOT / 'src/decider_usersim/movielens_stage2.py',
               ROOT / 'src/decider_usersim/runtime.py', ROOT / 'src/decider_usersim/data.py',
               ROOT / 'vendor/decider/decider/model.py', ROOT / 'vendor/decider/decider/prompt.py')
    step = stopped['progress']['update']
    return {'schema_version': 1, 'stage': 'movielens_stage2', 'kind': 'latest_only_fixed_rating_ood',
            'model': str(model), 'cache': str(CACHE), 'training_run': str(run), 'n_questions': 30000,
            'cache_manifest_sha256': CACHE_SHA, 'cache_complete_sha256': sha256(CACHE / 'COMPLETE'),
            'paused': stopped, 'control': request,
            'checkpoint_sha256': {name: sha256(checkpoint / name) for name in CHECKPOINT_FILES},
            'pause_marker_sha256': {name: sha256(run / name) for name in
                                    ('STOPPED.json', 'control.json', 'latest_checkpoint.txt', 'run_config.json')},
            'archive_file_sha256': archive_hashes,
            'queue': [{'label': f'step_{step:08d}', 'adapter': str(adapter), 'step': step}],
            'physical_gpus': [0, 7], 'training_physical_gpus': [0, 5, 6, 7],
            'micro_max_rows': args.micro_max_rows, 'micro_max_tokens': args.micro_max_tokens,
            'training_after_evaluation': 'automatically_resume_same_stage2_campaign',
            'training_resume_command': [str(ROOT / '.venv-decider/bin/python'), str(CAMPAIGN), '--resume'],
            'stage2_launch_ready_sha256': sha256(READY), 'code_sha256': {str(path): sha256(path) for path in sources},
            'full_resume_state_audit': trainer_state_audit(checkpoint, stopped),
            'base_files_sha256': verify_actual_base(run, model)}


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
                'physical_gpus': [0, 7], 'independent_session': True})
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
    verify_actual_base(run, Path(config['model']))
    verify_stage2_dependencies(config); verify_paused(run, config)
    state_proof = trainer_state_audit(Path(config['paused']['checkpoint']), config['paused'])
    if state_proof != config['full_resume_state_audit']:
        raise RuntimeError('Optimizer/scheduler/RNG changed while evaluating')
    recovery = run / 'recovery' / (datetime.now().strftime('%Y%m%dT%H%M%S') + '_resume_after_stage2_rating_ood')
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
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/decider_stage2_rating_ood_20260929')
    parser.add_argument('--adapter', type=Path, help='Defaults to OUT/checkpoint_archive/step_<paused update>')
    parser.add_argument('--model', type=Path, default=ROOT / 'data/models/decider_2b_v8')
    parser.add_argument('--micro-max-rows', type=int, default=128)
    parser.add_argument('--micro-max-tokens', type=int, default=131072)
    parser.add_argument('--resume', action='store_true', help='Continue the identical prepared/partial OOD campaign')
    parser.add_argument('--prepare-only', action='store_true', help='CPU preflight and freeze configuration; do not evaluate or resume training')
    args = parser.parse_args()
    if min(args.micro_max_rows, args.micro_max_tokens) < 1:
        parser.error('Microbatch limits must be positive')
    out, run, model = args.out.resolve(), RUN.resolve(), args.model.resolve()
    if out == run or run in out.parents:
        raise ValueError('OOD output must be outside the training run')
    out.mkdir(parents=True, exist_ok=True)
    def status(stage, **values):
        value = {'time': now(), 'pid': os.getpid(), 'stage': stage, 'training_status': 'paused', **values}
        atomic_json(out / 'status.json', value); print(json.dumps(value, ensure_ascii=False), flush=True)
    with (out / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / 'COMPLETE').exists() or (out / 'training_resume_launched.json').exists():
            raise RuntimeError('This campaign already completed or launched restoration; inspect instead of duplicating it')
        try:
            request = wait_for_clean_pause(run, out, status)
            stopped = read(run / 'STOPPED.json')
            adapter = args.adapter.resolve() if args.adapter else out / 'checkpoint_archive' / f"step_{stopped['progress']['update']:08d}"
            config = make_config(args, request, run, out, model, adapter)
            verify_stage2_dependencies(config); verify_paused(run, config)
            path = out / 'campaign.json'
            if path.exists():
                if not args.resume or read(path) != config:
                    raise ValueError('Existing prepared campaign requires --resume and identical frozen configuration')
            elif args.resume:
                raise ValueError('--resume requires an existing campaign.json')
            else:
                atomic_json(path, config)
            if args.prepare_only:
                status('prepared', checkpoint=config['queue'][0], n_questions=30000)
                return
            spec = config['queue'][0]; result = out / spec['label']
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='0,7', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                       TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                       PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider'))
            with (ROOT / 'logs/runs/kev_gpu0_7.lock').open('a') as gpu_lock:
                fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                atomic_json(out / 'gpu_snapshot_before_evaluation.json', require_free_gpus((0, 7)))
                verify_stage2_dependencies(config); verify_paused(run, config)
                command = [str(ROOT / '.venv-decider/bin/torchrun'), '--standalone', '--nproc_per_node=2',
                           str(EVALUATOR), 'evaluate', '--model', str(model), '--cache', str(CACHE),
                           '--adapter', str(adapter), '--out', str(result),
                           '--micro-max-rows', str(args.micro_max_rows), '--micro-max-tokens', str(args.micro_max_tokens)]
                if (result / 'run_config.json').exists():
                    if not args.resume:
                        raise ValueError('Existing evaluation results require --resume')
                    command.append('--resume')
                status('evaluating', checkpoint=spec, command=command)
                with (out / (spec['label'] + '.log')).open('a') as log:
                    run_evaluator(command, run, out, config, env, log, status)
                if not (result / 'COMPLETE').exists():
                    raise RuntimeError('OOD evaluator did not commit all 30000 predictions')
                verify_stage2_dependencies(config); verify_paused(run, config)
                status('auditing', checkpoint=spec)
                with (out / 'report.log').open('a') as log:
                    subprocess.run([str(ROOT / '.venv-decider/bin/python'), str(REPORT), '--campaign', str(out)],
                                   cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''},
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                audit = read(out / 'paired_audit.json')
                if (audit.get('status') != 'PASS' or audit.get('all_available_models_complete') is not True
                        or audit.get('n_questions') != 30000):
                    raise RuntimeError('Independent OOD audit did not confirm the complete 30000-question suite')
                atomic_json(out / 'EVALUATION_COMPLETE', {'completed_at': now(), 'n_questions': 30000,
                            'paired_audit_sha256': sha256(out / 'paired_audit.json'), 'result_complete_sha256': sha256(result / 'COMPLETE')})
                status('evaluation_complete', checkpoint=spec)
            resume_campaign(run, out, config, status)
            atomic_json(out / 'COMPLETE', {'completed_at': now(), 'evaluation_complete': True, 'training_resumed': True,
                                         'resume_proof_sha256': sha256(out / 'training_resume_confirmed.json')})
        except BaseException as error:
            status('failed', error=repr(error), training_status='inspect_resume' if (out / 'training_resume_launched.json').exists() else 'paused')
            raise


if __name__ == '__main__':
    main()
