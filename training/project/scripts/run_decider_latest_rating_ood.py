#!/usr/bin/env python3
"""Evaluate one latest checkpoint, audit, then wait for four GPUs to resume v4."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pwd
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEVICES = (0, 5, 6, 7)
EXPECTED_RUN = ROOT / 'runs/decider2b_v8_lora_kuaisar_balanced100k_mmlu10k_8k_gpu0_5_6_7_v4_balancedval'
EVALUATOR = ROOT / 'scripts/evaluate_decider_rating_ood.py'
REPORT = ROOT / 'scripts/report_decider_latest_rating_ood.py'
LAUNCHER = ROOT / 'scripts/run_decider_four_gpu_training.sh'
CHECKPOINT_FILES = ('adapter_model.safetensors', 'adapter_config.json', 'progress.json',
                    'trainer_state.pt', 'run_config.json', 'COMPLETE')
MARKER_FILES = ('STOPPED.json', 'control.json', 'latest_checkpoint.txt', 'run_config.json')
ARCHIVE_FILES = ('adapter_model.safetensors', 'adapter_config.json', 'progress.json',
                 'run_config.json', 'COMPLETE')
DESKTOP_PROCESSES = (
    ('lws', ['/snap/snapd-desktop-integration/391/usr/bin/snapd-desktop-integration']),
    ('wyh', ['/usr/lib/vmware/bin/mksSandbox', '--pipeInfo', '3']),
)


def now():
    return datetime.now().astimezone().isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def require_free_gpus(devices=DEVICES):
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used',
                                    '--format=csv,noheader,nounits'], text=True).splitlines()
    gpus = {}
    for row in rows:
        index, uuid, memory = (piece.strip() for piece in row.split(','))
        if int(index) in devices:
            gpus[uuid] = {'index': int(index), 'uuid': uuid, 'memory_used_mib': int(memory)}
    if len(gpus) != len(devices):
        raise RuntimeError(f'Not all requested physical GPUs were found: {devices}')
    rows = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                                    '--format=csv,noheader,nounits'], text=True).splitlines()
    allowed = []
    for row in rows:
        uuid, pid_text, memory = (piece.strip() for piece in row.split(','))
        if uuid not in gpus:
            continue
        pid = int(pid_text)
        if gpus[uuid]['index'] != 0:
            raise RuntimeError(f"Physical GPU {gpus[uuid]['index']} has unknown compute process {pid}")
        proc = Path('/proc') / str(pid)
        owner = pwd.getpwuid(proc.stat().st_uid).pw_name
        cmdline = [arg.decode() for arg in (proc / 'cmdline').read_bytes().split(b'\0') if arg]
        if (owner, cmdline) not in DESKTOP_PROCESSES or int(memory) > 160:
            raise RuntimeError(f'GPU 0 process {pid} is not an allowed desktop process below 160 MiB')
        allowed.append({'pid': pid, 'owner': owner, 'argv': cmdline, 'memory_mib': memory, 'gpu': 0})
    if any(gpu['memory_used_mib'] >= 512 for gpu in gpus.values()):
        raise RuntimeError('An evaluation GPU has at least 512 MiB allocated before model loading')
    return {'checked_at': now(), 'gpus': sorted(gpus.values(), key=lambda item: item['index']),
            'allowed_desktop_processes': allowed,
            'policy': 'GPU-0 desktops require exact owner and argv, each at most 160 MiB; all target GPUs below 512 MiB'}


def wait_for_training_gpus(run, out, config, status):
    """Durably wait without displacing other users; every iteration honors new control."""
    while True:
        verify_frozen(config)
        verify_paused(run, config)
        try:
            with ExitStack() as locks:
                for name in ('kev_gpu0_7.lock', 'decider_gpu5_6.lock'):
                    lock = locks.enter_context((ROOT / 'logs/runs' / name).open('a'))
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                snapshot = require_free_gpus(DEVICES)
                atomic_json(out / 'gpu_snapshot_training_available.json', snapshot)
        except (BlockingIOError, RuntimeError) as error:
            status('waiting_for_training_gpus', training_status='paused',
                   required_physical_gpus=list(DEVICES), reason=str(error), retry_after_seconds=30)
            time.sleep(30)
            continue
        # The launcher acquires the same locks itself. A competitor winning this
        # short handover causes a visible launch failure, never process eviction.
        verify_paused(run, config)
        return


def verify_paused(run, config):
    for name, expected in config['pause_marker_sha256'].items():
        if sha256(run / name) != expected:
            raise RuntimeError(f'Training pause marker changed: {name}; automatic resume cancelled')
    stopped, control = config['paused'], config['control']
    if read(run / 'STOPPED.json') != stopped or read(run / 'control.json') != control:
        raise RuntimeError('Training pause/control changed; automatic resume cancelled')
    checkpoint = Path(stopped['checkpoint']).resolve()
    if Path((run / 'latest_checkpoint.txt').read_text().strip()).resolve() != checkpoint:
        raise RuntimeError('Latest training checkpoint changed')
    if read(checkpoint / 'progress.json') != stopped['progress']:
        raise RuntimeError('Checkpoint and STOPPED progress disagree')
    for name, expected in config['checkpoint_sha256'].items():
        if sha256(checkpoint / name) != expected:
            raise RuntimeError(f'Paused training checkpoint changed: {name}')


def verify_frozen(config):
    for path, expected in config['code_sha256'].items():
        if sha256(path) != expected:
            raise RuntimeError(f'Campaign implementation changed: {path}')
    cache = Path(config['cache'])
    if sha256(cache / 'manifest.json') != config['cache_manifest_sha256']:
        raise RuntimeError('Fixed cache manifest changed')
    if sha256(cache / 'COMPLETE') != config['cache_complete_sha256']:
        raise RuntimeError('Fixed cache complete marker changed')
    adapter = Path(config['queue'][0]['adapter'])
    for name, expected in config['archive_file_sha256'].items():
        if sha256(adapter / name) != expected:
            raise RuntimeError(f'Archived evaluation checkpoint changed: {name}')


def resume_training(run, out, config, status):
    verify_frozen(config)
    verify_paused(run, config)
    snapshot = require_free_gpus()
    atomic_json(out / 'gpu_snapshot_before_training_resume.json', snapshot)
    recovery = run / 'recovery' / (datetime.now().strftime('%Y%m%dT%H%M%S') + '_resume_after_latest_rating_ood')
    recovery.mkdir(parents=True, exist_ok=False)
    for name in ('STOPPED.json', 'launch.json'):
        if (run / name).exists():
            shutil.copy2(run / name, recovery / name)
    atomic_json(recovery / 'request_and_checkpoint_audit.json', {
        'campaign': str(out), 'stopped': config['paused'], 'control': config['control'],
        'checkpoint_sha256': config['checkpoint_sha256'], 'pause_marker_sha256': config['pause_marker_sha256'],
        'verified_at': now(), 'physical_gpus': list(DEVICES),
        'authorization': 'User explicitly requested pause, evaluate, then automatically resume',
    })
    # This unchanged four-rank launcher already contains --resume latest.
    command = ['bash', str(LAUNCHER)]
    log_path = ROOT / 'logs/runs' / (run.name + '.log')
    event_path = run / 'training.jsonl'
    offset = event_path.stat().st_size
    verify_paused(run, config)
    (run / 'control.json').replace(recovery / 'control.json')
    try:
        with log_path.open('a') as log:
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True)
    except BaseException:
        # Never overwrite a new request that arrived during launch.
        if not (run / 'control.json').exists():
            shutil.copy2(recovery / 'control.json', run / 'control.json')
        raise
    launch = {'pid': child.pid, 'started_at': now(), 'argv': command, 'log': str(log_path),
              'resume': config['paused']['checkpoint'], 'recovery_evidence': str(recovery),
              'campaign': str(out), 'physical_gpus': list(DEVICES),
              'reason': 'Automatically resume same four-GPU training after latest rating OOD evaluation',
              'allocator_environment': {'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}}
    atomic_json(run / 'launch.json', launch)
    (ROOT / 'logs/runs' / (run.name + '.pid')).write_text(str(child.pid) + '\n')
    atomic_json(out / 'training_resume_launched.json', launch)
    status('training_resume_launched', training_status='resuming', **launch)
    deadline = time.monotonic() + 900
    resume_event = backward_event = None
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError(f'Training launcher exited during restoration ({child.returncode})')
        with event_path.open() as handle:
            handle.seek(offset)
            for line in handle:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get('event') == 'resume':
                    if (event['progress'] != config['paused']['progress'] or event.get('world_size') != 4
                            or event.get('physical_devices') != '0,5,6,7'):
                        raise RuntimeError('Trainer restored unexpected progress or GPU topology')
                    if Path(event['resume']).resolve() != Path(config['paused']['checkpoint']).resolve():
                        raise RuntimeError('Trainer restored an unexpected checkpoint')
                    resume_event = event
                if event.get('event') == 'first_backward_validation':
                    backward_event = event
                if event.get('event') == 'train' and event.get('update', -1) > config['paused']['progress']['update']:
                    if resume_event is None or backward_event is None:
                        raise RuntimeError('Training update lacks restoration and backward confirmation')
                    proof = {'confirmed_at': now(), 'launcher_pid': child.pid, 'resume_event': resume_event,
                             'first_backward_validation': backward_event, 'first_train_event': event,
                             'checkpoint_sha256': config['checkpoint_sha256']}
                    atomic_json(recovery / 'resume_confirmed.json', proof)
                    atomic_json(out / 'training_resume_confirmed.json', proof)
                    status('complete', training_status='running', update=event['update'])
                    return
        time.sleep(10)
    raise RuntimeError('Training launched, but a subsequent update was not confirmed within 15 minutes')


def build_config(args, run, out, cache, model, adapter):
    if run != EXPECTED_RUN.resolve():
        raise RuntimeError('This controller resumes only the authorized v4 four-GPU training run')
    if out == run or run in out.parents:
        raise RuntimeError('Evaluation campaign must be outside the training run')
    stopped, control = read(run / 'STOPPED.json'), read(run / 'control.json')
    if control.get('action') != 'save_and_stop' or control.get('requested_by') != 'user_ood_rating_evaluation':
        raise RuntimeError('Missing the explicitly requested OOD save-and-stop request')
    checkpoint = Path(stopped['checkpoint']).resolve()
    source_config = read(checkpoint / 'run_config.json')
    if source_config.get('world_size') != 4 or source_config.get('CUDA_VISIBLE_DEVICES') != '0,5,6,7':
        raise RuntimeError('Paused checkpoint is not the authorized four-GPU training state')
    if Path(source_config['model_identity']['path']).resolve() != model:
        raise RuntimeError('Evaluation base model differs from the paused training base')
    archive_hashes = {name: sha256(adapter / name) for name in ARCHIVE_FILES}
    for name, expected in archive_hashes.items():
        if sha256(checkpoint / name) != expected:
            raise RuntimeError(f'Archive differs from latest paused checkpoint: {name}')
    cache_sha = sha256(cache / 'manifest.json')
    cache_manifest, cache_complete = read(cache / 'manifest.json'), read(cache / 'COMPLETE')
    if cache_complete['manifest_sha256'] != cache_sha or cache_complete['n_questions'] != 30000:
        raise RuntimeError('Expected the complete immutable 30000-question cache')
    if cache_manifest['n_questions'] != 30000 or set(cache_manifest['domains']) != {
            'amazon_books', 'amazon_movies', 'google_local_2021_new_york'}:
        raise RuntimeError('Unexpected OOD domains or total sample count')
    if any(spec['n_questions'] != 10000 or spec['class_counts'] != [2000] * 5
           for spec in cache_manifest['domains'].values()):
        raise RuntimeError('Each OOD domain must retain the original balanced 10000 questions')
    sources = (Path(__file__).resolve(), EVALUATOR, REPORT, LAUNCHER,
               ROOT / 'scripts/report_decider_rating_ood.py',
               ROOT / 'scripts/evaluate_decider_benchmarks.py', ROOT / 'scripts/train_decider_ddp.py',
               ROOT / 'src/decider_usersim/runtime.py', ROOT / 'src/decider_usersim/data.py',
               ROOT / 'vendor/decider/decider/model.py', ROOT / 'vendor/decider/decider/prompt.py')
    step = stopped['progress']['update']
    return {'schema_version': 1, 'kind': 'latest_only_rating_ood', 'model': str(model), 'cache': str(cache),
            'training_run': str(run), 'cache_manifest_sha256': cache_sha,
            'cache_complete_sha256': sha256(cache / 'COMPLETE'), 'n_questions': 30000,
            'paused': stopped, 'control': control,
            'pause_marker_sha256': {name: sha256(run / name) for name in MARKER_FILES},
            'checkpoint_sha256': {name: sha256(checkpoint / name) for name in CHECKPOINT_FILES},
            'archive_file_sha256': archive_hashes,
            'queue': [{'label': f'step_{step:08d}', 'adapter': str(adapter), 'step': step}],
            'missing_checkpoints': [], 'physical_gpus': list(args.eval_devices),
            'training_physical_gpus': list(DEVICES),
            'training_after_evaluation': 'automatically_resume_same_four_gpu_run',
            'micro_max_rows': args.micro_max_rows, 'micro_max_tokens': args.micro_max_tokens,
            'code_sha256': {str(path): sha256(path) for path in sources}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('training-run', 'model', 'cache', 'out', 'adapter'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--eval-devices', choices=('0,7', '0,5,6,7'), default='0,7')
    parser.add_argument('--micro-max-rows', type=int, default=128)
    parser.add_argument('--micro-max-tokens', type=int, default=131072)
    args = parser.parse_args()
    args.eval_devices = tuple(int(device) for device in args.eval_devices.split(','))
    if min(args.micro_max_rows, args.micro_max_tokens) < 1:
        parser.error('Microbatch limits must be positive')
    run, out, cache, model, adapter = [path.resolve() for path in
                                      (args.training_run, args.out, args.cache, args.model, args.adapter)]
    out.mkdir(parents=True, exist_ok=True)

    def status(stage, **values):
        record = {'time': now(), 'pid': os.getpid(), 'stage': stage, 'training_status': 'paused', **values}
        atomic_json(out / 'status.json', record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    with (out / 'controller.lock').open('a') as controller:
        fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / 'COMPLETE').exists():
            raise RuntimeError('Campaign already completed and resumed training')
        if (out / 'training_resume_launched.json').exists():
            raise RuntimeError('Training resume already launched; inspect it instead of creating a duplicate')
        try:
            config = build_config(args, run, out, cache, model, adapter)
            verify_paused(run, config)
            campaign_file = out / 'campaign.json'
            if campaign_file.exists():
                if not args.resume or read(campaign_file) != config:
                    raise RuntimeError('Existing campaign requires --resume and identical configuration')
            elif args.resume:
                raise RuntimeError('--resume requires an existing campaign.json')
            else:
                atomic_json(campaign_file, config)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(map(str, args.eval_devices)), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                       TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
                       PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', HF_HUB_OFFLINE='1',
                       TRANSFORMERS_OFFLINE='1', PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider'))
            with ExitStack() as locks:
                lock_names = ('kev_gpu0_7.lock', 'decider_gpu5_6.lock') if len(args.eval_devices) == 4 else ('kev_gpu0_7.lock',)
                for name in lock_names:
                    lock = locks.enter_context((ROOT / 'logs/runs' / name).open('a'))
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                atomic_json(out / 'gpu_snapshot_before_evaluation.json', require_free_gpus(args.eval_devices))
                verify_frozen(config)
                verify_paused(run, config)
                spec = config['queue'][0]
                result = out / spec['label']
                command = [str(ROOT / '.venv-decider/bin/torchrun'), '--standalone', f'--nproc_per_node={len(args.eval_devices)}',
                           str(EVALUATOR), 'evaluate', '--cache', str(cache), '--model', str(model),
                           '--adapter', str(adapter), '--out', str(result),
                           '--micro-max-rows', str(args.micro_max_rows), '--micro-max-tokens', str(args.micro_max_tokens)]
                if (result / 'run_config.json').exists():
                    if not args.resume:
                        raise RuntimeError('Existing evaluation requires --resume')
                    command.append('--resume')
                status('evaluating', checkpoint=spec, command=command)
                with (out / (spec['label'] + '.log')).open('a') as log:
                    subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                if not (result / 'COMPLETE').exists():
                    raise RuntimeError('Latest checkpoint did not commit complete results')
                status('auditing', checkpoint=spec)
                verify_frozen(config)
                report_command = [str(ROOT / '.venv-decider/bin/python'), str(REPORT), '--campaign', str(out)]
                with (out / 'report.log').open('a') as log:
                    subprocess.run(report_command, cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''},
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                audit = read(out / 'paired_audit.json')
                if (audit.get('status') != 'PASS' or audit.get('all_available_models_complete') is not True
                        or audit.get('n_questions') != 30000):
                    raise RuntimeError('Independent audit did not confirm all 30000 requested predictions')
                verify_frozen(config)
                verify_paused(run, config)
                atomic_json(out / 'EVALUATION_COMPLETE', {
                    'completed_at': now(), 'queue': config['queue'], 'n_questions': 30000,
                    'paired_audit_sha256': sha256(out / 'paired_audit.json'),
                    'result_complete_sha256': sha256(result / 'COMPLETE')})
                status('evaluation_complete', checkpoint=spec)
            # Release evaluation GPUs, then wait until the unchanged four-rank
            # training launcher can run without overlapping another user's job.
            status('waiting_for_training_gpus', required_physical_gpus=list(DEVICES))
            wait_for_training_gpus(run, out, config, status)
            resume_training(run, out, config, status)
            atomic_json(out / 'COMPLETE', {'completed_at': now(), 'evaluation_complete': True,
                                         'training_resumed': True,
                                         'resume_proof_sha256': sha256(out / 'training_resume_confirmed.json')})
        except BaseException as error:
            resumed = (out / 'training_resume_launched.json').exists()
            status('failed', error=repr(error), training_status='inspect_resume' if resumed else 'paused')
            raise


if __name__ == '__main__':
    main()
