#!/usr/bin/env python3
"""Pause the authorized joint campaign only after data audit, evaluate, then resume it."""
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
import time

from usersim_ood4_common import ROOT, UserSimCache, common, require

TRAIN = ROOT / 'runs/decider_joint_sft210k_then_rl50k_20261007'
OUT = ROOT / 'runs/decider_usersim_ood4_sft_epoch1_20261009'
CACHE = ROOT / 'data/processed/decider_usersim_ood4_20261009/native/combined'
ADAPTER = TRAIN / 'sft/checkpoints/step_00004375'
PYTHON = ROOT / '.venv-decider/bin/python'
DEVICES = (0, 3, 6, 7)
REASON = 'authorized_usersim_ood4_zero_shot_and_sft_epoch1_20261009'
LOCKS = [ROOT / 'logs/runs/kev_gpu0_7.lock', ROOT / 'logs/runs/decider_gpu5_6.lock']


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def status(state, **extra):
    common.atomic_json(OUT / 'status.json', {'state': state, 'time': now(), 'pid': os.getpid(), **extra})


def preflight():
    import run_decider_joint_campaign as original
    original.verify_plan()
    cache = UserSimCache(CACHE)
    audit = read(OUT / 'dataset_audit.json')
    require(audit['status'] == 'PASS' and audit['cache_manifest_sha256'] == cache.manifest_sha256
            and audit['n_questions'] == len(cache), 'Need complete matching four-domain dataset audit before pause')
    for name, expected in audit['evidence_sha256'].items():
        require(common.digest(name) == expected, 'Dataset audit evidence changed: ' + name)
    base, adapter = common.model_identity(ROOT / 'data/models/decider_2b_v8', ADAPTER, ROOT / 'configs/decider_model_lock.json')
    from evaluate_decider_joint_epoch_ood import checkpoint_proof
    checkpoint_proof(adapter, ROOT / 'data/models/decider_2b_v8')
    require(adapter['progress']['update'] == 4375 and adapter['progress']['epoch'] == 1, 'Wrong authorized checkpoint')
    sources = [Path(__file__), ROOT / 'scripts/evaluate_decider_usersim_ood.py', ROOT / 'scripts/usersim_ood4_common.py',
               ROOT / 'scripts/audit_report_decider_usersim_ood.py', ROOT / 'scripts/run_decider_joint_campaign.py']
    proof = {'status': 'PASS', 'cache_manifest_sha256': cache.manifest_sha256, 'base': base, 'adapter': adapter,
             'dataset_audit_sha256': common.digest(OUT / 'dataset_audit.json'),
             'source_sha256': {str(p): common.digest(p) for p in sources},
             'training_campaign_plan_sha256': common.digest(TRAIN / 'campaign_plan.json'),
             'gpu_devices': list(DEVICES), 'models': ['base_zero_shot', 'sft_epoch1_step4375'],
             'resume_training_after_evaluation': True}
    path = OUT / 'preflight.json'
    if path.exists():
        require(read(path) == proof, 'Previously frozen preflight changed')
    else:
        common.atomic_json(path, proof)
    return proof


def request_pause():
    state = read(TRAIN / 'campaign_status.json')
    require(state['state'] == 'running' and state['stage'] == 'sft_epoch2_train',
            'Training is not at a supported active training stage; do not interrupt an existing evaluation')
    phase = state['stage'].split('_')[0]
    pid = state['pid']
    command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    require('run_decider_joint_campaign.py' in command, 'Controller process identity does not match')
    for path in (TRAIN / 'control.json', TRAIN / phase / 'control.json'):
        require(not path.exists(), 'An existing control file requires review; never overwrite another stop request')
    attempt = OUT / 'attempts' / str(time.time_ns())
    attempt.mkdir(parents=True)
    request = {'stop': True, 'reason': REASON, 'requested_at': now(), 'requester_pid': os.getpid(),
               'attempt_directory': str(attempt)}
    common.atomic_json(OUT / 'pause_request.json', {'control': request, 'phase': phase, 'controller_pid': pid,
                                                 'prior_status': state})
    common.atomic_json(attempt / 'pause_request.json', read(OUT / 'pause_request.json'))
    common.atomic_json(TRAIN / 'control.json', request)
    status('waiting_for_saved_training_stop', phase=phase)
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        current = read(TRAIN / 'campaign_status.json')
        if current['state'] == 'stopped':
            break
        require(current['state'] != 'failed', 'Training failed while saving its stop checkpoint')
        time.sleep(2)
    else:
        raise TimeoutError('Training did not save and stop within ten minutes; do not kill arbitrary processes')
    return prove_training_stop(phase)


def prove_training_stop(phase):
    """Inspect the actual immutable-adapter / atomic optimizer-state checkpoint protocol."""
    run = TRAIN / phase
    stop = read(run / 'STOPPED.json')
    checkpoint = Path((run / 'latest_checkpoint.txt').read_text().strip())
    require(checkpoint.parent == run / 'checkpoints', 'Stop checkpoint belongs to another run')
    marker = read(checkpoint / 'COMPLETE')
    for file, key in [('adapter_model.safetensors', 'adapter_sha256'), ('run_config.json', 'run_config_sha256')]:
        require(key in marker and common.digest(checkpoint / file) == marker[key], 'Incomplete resumable stop checkpoint: ' + file)
    saved_progress = read(checkpoint / 'progress.json')
    require(stop['progress'] == saved_progress, 'STOPPED progress differs from saved optimizer/RNG checkpoint')
    import torch
    state = torch.load(checkpoint / 'trainer_state.pt', map_location='cpu', weights_only=False)
    require(state['progress'] == saved_progress and state['config'] == read(checkpoint / 'run_config.json'),
            'Optimizer-state progress/config differs from the saved adapter checkpoint')
    require(state['scheduler']['last_epoch'] == saved_progress['update'] and len(state['rng_by_rank']) == 4
            and bool(state['optimizer']['state']), 'Missing optimizer, scheduler or four-rank RNG state')
    del state
    proof = {'status': 'PASS', 'phase': phase, 'checkpoint': str(checkpoint), 'progress': saved_progress,
             'checkpoint_complete_sha256': common.digest(checkpoint / 'COMPLETE'), 'stop_state': stop,
             'progress_sha256': common.digest(checkpoint / 'progress.json'),
             'trainer_state_sha256': common.digest(checkpoint / 'trainer_state.pt'),
             'stopped_at': now()}
    common.atomic_json(OUT / 'training_pause_proof.json', proof)
    attempt = Path(read(OUT / 'pause_request.json')['control']['attempt_directory'])
    common.atomic_json(attempt / 'training_pause_proof.json', proof)
    return proof


def environment():
    return dict(os.environ, CUDA_VISIBLE_DEVICES='0,3,6,7', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
                HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider'))


def evaluate(label, adapter=None):
    target = OUT / label
    command = [str(PYTHON), '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=4',
               str(ROOT / 'scripts/evaluate_decider_usersim_ood.py'), '--cache', str(CACHE), '--out', str(target)]
    if adapter:
        command += ['--adapter', str(adapter)]
    if (target / 'run_config.json').exists():
        command.append('--resume')
    status('evaluating', model=label)
    with (OUT / (label + '.log')).open('a', buffering=1) as log:
        child = subprocess.Popen(command, cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        common.atomic_json(OUT / (label + '_launch.json'), {'pid': child.pid, 'command': command, 'time': now()})
        try:
            code = child.wait()
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            raise
    require(code == 0 and (target / 'COMPLETE').exists(), f'{label} evaluation failed: {code}')


def restore_training(pause):
    from run_decider_latest_rating_ood import require_free_gpus
    request = read(OUT / 'pause_request.json')
    require(read(TRAIN / 'control.json') == request['control'], 'Another control request supersedes this pause; do not resume')
    child_control = TRAIN / pause['phase'] / 'control.json'
    child = read(child_control)
    require(child.get('stop') is True and child.get('reason') == 'joint_campaign_user_stop', 'Unexpected child stop request; do not clear it')
    require_free_gpus(DEVICES)
    checkpoint = Path(pause['checkpoint'])
    require(Path((TRAIN / pause['phase'] / 'latest_checkpoint.txt').read_text().strip()) == checkpoint,
            'Latest training checkpoint changed during evaluation')
    for filename, key in [('COMPLETE', 'checkpoint_complete_sha256'), ('progress.json', 'progress_sha256'),
                          ('trainer_state.pt', 'trainer_state_sha256')]:
        require(common.digest(checkpoint / filename) == pause[key], 'Saved training state changed during evaluation: ' + filename)
    import run_decider_joint_campaign as original
    original.verify_plan()
    require(common.digest(TRAIN / 'campaign_plan.json') == read(OUT / 'preflight.json')['training_campaign_plan_sha256'],
            'Training plan changed during evaluation')
    attempt = Path(request['control']['attempt_directory'])
    for source, name in [(TRAIN / 'control.json', 'archived_campaign_control.json'), (child_control, 'archived_training_control.json')]:
        destination = attempt / name
        require(not destination.exists(), 'Control archival destination exists')
        source.rename(destination)
    with (OUT / 'training_resume.log').open('a', buffering=1) as log:
        command = [str(PYTHON), str(ROOT / 'scripts/run_decider_joint_campaign.py'), '--resume']
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    proof = {'controller_pid': child.pid, 'command': command, 'time': now(),
             'resume_checkpoint': pause['checkpoint'], 'saved_update': pause['progress']['update']}
    common.atomic_json(OUT / 'training_resume_launch.json', proof)
    common.atomic_json(attempt / 'training_resume_launch.json', proof)
    status('resuming_training', **proof)
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        require(child.poll() is None, 'Resumed training controller exited before health verification')
        current = read(TRAIN / 'campaign_status.json')
        trainer_status = read(TRAIN / pause['phase'] / 'status.json')
        progress = trainer_status.get('progress', {})
        if current.get('pid') == child.pid and current.get('state') == 'running' and progress.get('update', -1) > pause['progress']['update']:
            resumed = []
            with (TRAIN / pause['phase'] / 'training.jsonl').open() as stream:
                for line in stream:
                    event = json.loads(line)
                    if event.get('event') == 'resume_state_exactly_verified' and event.get('checkpoint') == pause['checkpoint']:
                        resumed.append(event)
            require(bool(resumed) and resumed[-1]['trainer_state_sha256'] == pause['trainer_state_sha256']
                    and {r['rank'] for r in resumed[-1]['ranks']} == set(range(4)), 'Missing exact four-rank optimizer/scheduler/RNG resume proof')
            proof.update(status='PASS', verified_at=now(), campaign_status=current, trainer_status=trainer_status)
            proof['exact_resume_event'] = resumed[-1]
            common.atomic_json(OUT / 'training_resume_proof.json', proof)
            common.atomic_json(attempt / 'training_resume_proof.json', proof)
            return proof
        time.sleep(5)
    raise TimeoutError('Resumed controller is alive but progress health proof is not yet available')


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'controller.lock').open('a') as control_lock:
        fcntl.flock(control_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_locked()


def run_locked():
    require(not (OUT / 'campaign_complete.json').exists(), 'This evaluation campaign is already complete')
    proof = preflight()
    status('data_ready_preflight_passed', cache_n=read(CACHE / 'manifest.json')['n_questions'])
    pause = None
    error = None
    try:
        pause = request_pause()
        with ExitStack() as stack:
            # Original controller is finishing its graceful exit; take locks after it relinquishes them.
            for path in LOCKS:
                lock = stack.enter_context(path.open('a'))
                fcntl.flock(lock, fcntl.LOCK_EX)
            from run_decider_latest_rating_ood import require_free_gpus
            common.atomic_json(OUT / 'gpu_before_evaluation.json', require_free_gpus(DEVICES))
            for path, expected in proof['source_sha256'].items():
                require(common.digest(path) == expected, 'Evaluator code changed after preflight')
            evaluate('base_zero_shot')
            evaluate('sft_epoch1_step4375', ADAPTER)
            status('auditing_and_reporting')
            command = [str(PYTHON), str(ROOT / 'scripts/audit_report_decider_usersim_ood.py'), 'compare',
                       '--cache', str(CACHE), '--out', str(OUT), '--base', str(OUT / 'base_zero_shot'),
                       '--sft', str(OUT / 'sft_epoch1_step4375')]
            with (OUT / 'report.log').open('a') as log:
                subprocess.run(command, cwd=ROOT, env=environment(), stdout=log, stderr=subprocess.STDOUT, check=True)
    except BaseException as exc:
        error = exc
        common.atomic_json(OUT / 'evaluation_error.json', {'error': repr(exc), 'time': now()})
    finally:
        # Evaluator children are reaped and original GPU locks released before restoring the authorized training.
        if pause is None and (OUT / 'pause_request.json').exists():
            requested = read(OUT / 'pause_request.json')
            # Recover only this invocation's saved stop. Never clear somebody else's control request.
            control = TRAIN / 'control.json'
            if (requested['control'].get('requester_pid') == os.getpid() and control.exists()
                    and read(control) == requested['control']):
                deadline = time.monotonic() + 600
                while read(TRAIN / 'campaign_status.json')['state'] in ('running', 'stopping') and time.monotonic() < deadline:
                    time.sleep(2)
                if read(TRAIN / 'campaign_status.json')['state'] == 'stopped':
                    pause = prove_training_stop(requested['phase'])
        resume = restore_training(pause) if pause is not None else None
    if error:
        status('evaluation_failed_training_resumed', error=repr(error), resume=resume)
        raise error
    common.atomic_json(OUT / 'campaign_complete.json', {'status': 'PASS', 'finished_at': now(),
        'report_complete_sha256': common.digest(OUT / 'COMPLETE'),
        'training_resume_proof_sha256': common.digest(OUT / 'training_resume_proof.json')})
    status('complete_training_resumed', resume=resume)


if __name__ == '__main__':
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Four-domain controller interrupted; reap its own children and restore saved training')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preflight-only', action='store_true')
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.preflight_only:
        preflight()
    else:
        run()
