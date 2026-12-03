#!/usr/bin/env python3
"""Evaluate the archived rating checkpoints, then resume the exact paused run."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.now().astimezone().isoformat()


def require_free_gpus():
    lines = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader,nounits'
    ], text=True).splitlines()
    uuids = {row.split(',')[1].strip() for row in lines
             if row.split(',')[0].strip() in ('0', '7')}
    if len(uuids) != 2:
        raise RuntimeError('Physical GPUs 0 and 7 were not found')
    processes = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'
    ], text=True).splitlines()
    if any(row.split(',')[0].strip() in uuids for row in processes):
        raise RuntimeError('Physical GPU 0 or 7 is occupied by another compute process')


def verify_paused(run, stopped, control, checkpoint_hashes):
    if read(run / 'STOPPED.json') != stopped or read(run / 'control.json') != control:
        raise RuntimeError('Training pause/control changed; automatic resumption is cancelled')
    checkpoint = Path(stopped['checkpoint'])
    if Path((run / 'latest_checkpoint.txt').read_text().strip()).resolve() != checkpoint.resolve():
        raise RuntimeError('Latest training checkpoint changed during evaluation')
    if read(checkpoint / 'progress.json') != stopped['progress']:
        raise RuntimeError('Saved training progress differs from STOPPED marker')
    if not (checkpoint / 'COMPLETE').exists():
        raise RuntimeError('Paused training checkpoint is incomplete')
    for name, digest in checkpoint_hashes.items():
        if sha256(checkpoint / name) != digest:
            raise RuntimeError(f'Paused training state changed: {name}')


def resume_training(run, out, stopped, control, hashes, status):
    """Clear only this campaign's stop request, retaining full recovery evidence."""
    verify_paused(run, stopped, control, hashes)
    require_free_gpus()
    recovery = run / 'recovery' / (datetime.now().strftime('%Y%m%dT%H%M%S') + '_resume_after_rating_ood')
    recovery.mkdir(parents=True, exist_ok=False)
    for name in ('STOPPED.json', 'launch.json'):
        if (run / name).exists():
            shutil.copy2(run / name, recovery / name)
    atomic_json(recovery / 'request_and_checkpoint_audit.json', {
        'campaign': str(out), 'stopped': stopped, 'control': control,
        'checkpoint_sha256': hashes, 'verified_at': now(),
        'authorization': 'User explicitly requested pause, evaluate, then automatically resume',
    })
    # The unchanged launcher restores optimizer, scheduler, both ranks' RNG, and batch cursor.
    command = ['bash', 'scripts/run_decider_balanced_validation_training.sh', '--resume', 'latest']
    log_path = ROOT / 'logs/runs' / (run.name + '.log')
    event_path = run / 'training.jsonl'
    offset = event_path.stat().st_size
    (run / 'control.json').replace(recovery / 'control.json')
    try:
        with log_path.open('a') as log:
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True)
    except BaseException:
        shutil.copy2(recovery / 'control.json', run / 'control.json')
        raise
    launch = {'pid': child.pid, 'started_at': now(), 'argv': command,
              'log': str(log_path), 'resume': stopped['checkpoint'],
              'recovery_evidence': str(recovery), 'campaign': str(out),
              'reason': 'Automatically resume after requested OOD rating evaluation',
              'allocator_environment': {'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}}
    atomic_json(run / 'launch.json', launch)
    (ROOT / 'logs/runs' / (run.name + '.pid')).write_text(str(child.pid) + '\n')
    atomic_json(out / 'training_resume_launched.json', launch)
    status('training_resume_launched', training_status='resuming', **launch)
    # Confirm actual restoration and an update beyond the paused step, not merely a PID.
    deadline = time.monotonic() + 900
    resume_event = backward_event = None
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError(f'Training launcher exited during restoration ({child.returncode})')
        with event_path.open() as handle:
            handle.seek(offset)
            events = []
            for line in handle:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        for event in events:
            if event.get('event') == 'resume':
                if event['progress'] != stopped['progress']:
                    raise RuntimeError('Trainer restored a different progress record')
                resume_event = event
            if event.get('event') == 'first_backward_validation':
                backward_event = event
            if event.get('event') == 'train' and event.get('update', -1) > stopped['progress']['update']:
                if resume_event is None:
                    raise RuntimeError('Training update exists without expected resume event')
                proof = {'confirmed_at': now(), 'launcher_pid': child.pid,
                         'resume_event': resume_event, 'first_backward_validation': backward_event,
                         'first_train_event': event, 'checkpoint_sha256': hashes}
                atomic_json(recovery / 'resume_confirmed.json', proof)
                atomic_json(out / 'training_resume_confirmed.json', proof)
                status('complete', training_status='running', update=event['update'])
                return
        time.sleep(10)
    raise RuntimeError('Training was launched but no subsequent update was confirmed within 15 minutes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-run', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--preparation-pid', type=int,
                        help='Wait for this CPU preparation process to atomically complete the fixed cache')
    parser.add_argument('--micro-max-rows', type=int, default=128)
    parser.add_argument('--micro-max-tokens', type=int, default=131072)
    args = parser.parse_args()
    run, out, cache, model = [p.resolve() for p in (args.training_run, args.out, args.cache, args.model)]
    out.mkdir(parents=True, exist_ok=True)

    def status(stage, **kwargs):
        value = {'time': now(), 'pid': os.getpid(), 'stage': stage, 'training_status': 'paused', **kwargs}
        atomic_json(out / 'status.json', value)
        print(json.dumps(value, ensure_ascii=False), flush=True)

    with (out / 'controller.lock').open('a') as controller:
        fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / 'COMPLETE').exists():
            raise RuntimeError('This campaign already completed and resumed training')
        if (out / 'training_resume_launched.json').exists():
            raise RuntimeError('Training resume was already launched; inspect it instead of starting a duplicate')
        stopped, control = read(run / 'STOPPED.json'), read(run / 'control.json')
        if control.get('action') != 'save_and_stop' or control.get('requested_by') != 'user_ood_rating_evaluation':
            raise RuntimeError('Missing this campaign\'s explicit save-and-stop request')
        checkpoint = Path(stopped['checkpoint'])
        hashes = {name: sha256(checkpoint / name) for name in (
            'adapter_model.safetensors', 'adapter_config.json', 'progress.json',
            'trainer_state.pt', 'run_config.json')}
        verify_paused(run, stopped, control, hashes)
        while not (cache / 'COMPLETE').exists():
            if args.preparation_pid is None:
                raise RuntimeError('The fixed input cache is not complete')
            verify_paused(run, stopped, control, hashes)
            try:
                cmdline = Path(f'/proc/{args.preparation_pid}/cmdline').read_bytes().replace(b'\0', b' ')
                if b'evaluate_decider_rating_ood.py prepare ' not in cmdline:
                    raise ProcessLookupError('Preparation PID no longer identifies the expected CPU job')
            except (FileNotFoundError, ProcessLookupError) as error:
                if (cache / 'COMPLETE').exists():
                    break
                status('failed', error='CPU input preparation exited before committing COMPLETE')
                raise RuntimeError('CPU input preparation did not complete') from error
            status('preparing_fixed_inputs', preparation_pid=args.preparation_pid, cache=str(cache))
            time.sleep(10)
        cache_manifest_sha = sha256(cache / 'manifest.json')
        if read(cache / 'COMPLETE')['manifest_sha256'] != cache_manifest_sha:
            raise RuntimeError('Fixed cache complete marker does not match its manifest')
        inventory = read(out / 'checkpoint_inventory.json')
        steps = sorted((r for r in inventory['available'] if r['step']), key=lambda r: r['step'], reverse=True)
        if not steps or steps[0]['step'] != stopped['progress']['update']:
            raise RuntimeError('The archived evaluation queue does not start with the latest paused checkpoint')
        for row in steps:
            if sha256(Path(row['archive']) / 'adapter_model.safetensors') != row['adapter_sha256']:
                raise RuntimeError('Archived adapter no longer matches the protected checkpoint inventory')
        queue = [dict(label=f"step_{r['step']:08d}", adapter=r['archive'], step=r['step']) for r in steps]
        queue.append(dict(label='base', adapter=None, step=0))
        evaluator = ROOT / 'scripts/evaluate_decider_rating_ood.py'
        config = {'model': str(model), 'cache': str(cache), 'training_run': str(run),
                  'cache_manifest_sha256': cache_manifest_sha,
                  'paused': stopped, 'control': control, 'checkpoint_sha256': hashes,
                  'queue': queue, 'missing_checkpoints': inventory['missing'],
                  'physical_gpus': [0, 7], 'training_after_evaluation': 'automatically_resume',
                  'micro_max_rows': args.micro_max_rows, 'micro_max_tokens': args.micro_max_tokens,
                  'code_sha256': {str(p): sha256(p) for p in (
                      evaluator, Path(__file__).resolve(), ROOT / 'scripts/report_decider_rating_ood.py')}}
        config_path = out / 'campaign.json'
        if config_path.exists():
            if not args.resume or read(config_path) != config:
                raise RuntimeError('Existing campaign requires --resume and identical configuration')
        else:
            atomic_json(config_path, config)
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES='0,7', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                   TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', HF_HUB_OFFLINE='1',
                   TRANSFORMERS_OFFLINE='1',
                   PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider'))
        gpu_lock = (ROOT / 'logs/runs/kev_gpu0_7.lock').open('a')
        try:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            require_free_gpus()
            for queue_index, spec in enumerate(queue):
                verify_paused(run, stopped, control, hashes)
                result = out / spec['label']
                command = [str(ROOT / '.venv-decider/bin/torchrun'), '--standalone', '--nproc_per_node=2',
                           str(evaluator), 'evaluate', '--cache', str(cache), '--model', str(model),
                           '--out', str(result), '--micro-max-rows', str(args.micro_max_rows),
                           '--micro-max-tokens', str(args.micro_max_tokens)]
                if spec['adapter']:
                    command += ['--adapter', spec['adapter']]
                if (result / 'run_config.json').exists():
                    if not args.resume:
                        raise RuntimeError(f'Existing evaluation requires --resume: {result}')
                    command.append('--resume')
                status('evaluating', checkpoint=spec, command=command)
                with (out / (spec['label'] + '.log')).open('a') as log:
                    subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
                if not (result / 'COMPLETE').exists():
                    raise RuntimeError(f"Checkpoint {spec['label']} did not commit complete results")
                status('checkpoint_complete', checkpoint=spec)
                report_command = [sys.executable, str(ROOT / 'scripts/report_decider_rating_ood.py'), '--campaign', str(out)]
                if queue_index + 1 < len(queue):
                    report_command.append('--allow-partial')
                subprocess.run(report_command, cwd=ROOT, check=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
            if not read(out / 'paired_audit.json')['all_available_models_complete']:
                raise RuntimeError('The full paired audit did not confirm every requested available model')
            atomic_json(out / 'EVALUATION_COMPLETE', {'completed_at': now(), 'queue': queue})
            status('evaluation_complete')
            verify_paused(run, stopped, control, hashes)
            fcntl.flock(gpu_lock, fcntl.LOCK_UN)
            gpu_lock.close()
            resume_training(run, out, stopped, control, hashes, status)
            atomic_json(out / 'COMPLETE', {'completed_at': now(), 'evaluation_complete': True, 'training_resumed': True})
        except BaseException as error:
            resume_launched = (out / 'training_resume_launched.json').exists()
            status('failed', error=repr(error), training_status='inspect_resume' if resume_launched else 'paused')
            raise
        finally:
            if not gpu_lock.closed:
                gpu_lock.close()


if __name__ == '__main__':
    main()
