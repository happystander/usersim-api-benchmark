#!/usr/bin/env python3
"""Finish the current zero-shot, stop at update zero, then launch the uniform run.

The current trainer creates its first evaluations directory only after every
rank has finished validation, gathered predictions, and checked stop requests.
Observing that directory via inotify lets us request stop while the completed
predictions and step-zero checkpoint are being written, before training starts.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAME = 'decider2b_v8_lora_kuaisar_balanced100k_mmlu10k_8k_gpu0_7_v1'
TARGET_NAME = 'decider2b_v8_lora_kuaisar_balanced100k_mmlu10k_8k_gpu0_7_v2_uniform'


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def process_alive(pid, expected):
    try:
        return expected.encode() in Path(f'/proc/{pid}/cmdline').read_bytes()
    except FileNotFoundError:
        return False


def arm_boundary_stop(source):
    """Only call after validation's output-writing phase is observable."""
    source = Path(source)
    cfg = read_json(source / 'run_config.json')
    if cfg.get('smoke') or cfg.get('resume') or not cfg.get('eval_before_training') or cfg['n_validation'] != 20190:
        raise ValueError('The source must be the full, fresh zero-shot run')
    for line in (source / 'training.jsonl').read_text().splitlines():
        event = json.loads(line)
        if event.get('event') == 'train' or event.get('update', 0) > 0:
            raise ValueError('Source already advanced beyond zero-shot; refusing the planned boundary switch')
    path = source / 'control.json'
    if path.exists():
        control = read_json(path)
        if control.get('requested_by') != 'bridge_decider_uniform':
            raise ValueError('External control request exists; refusing to override it')
        return
    atomic_json(path, {'action': 'save_and_stop', 'requested_by': 'bridge_decider_uniform',
                      'reason': 'Finish and save full zero-shot, then use the user-requested uniform ordinal training data',
                      'requested_at': datetime.now().astimezone().isoformat()})


def verify_ready(ready_path, source, target):
    ready = read_json(ready_path)
    if Path(ready['source_run']).resolve() != source.resolve() or Path(ready['target_run']).resolve() != target.resolve():
        raise ValueError('Readiness record identifies a different experiment')
    for relative, expected in ready['required_sha256'].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f'Ready artifact changed: {relative}')
    data = Path(ready['data'])
    complete = read_json(data / 'COMPLETE')
    if complete['manifest_sha256'] != sha256(data / 'manifest.json'):
        raise ValueError('New cache manifest is not the completed version')
    manifest = read_json(data / 'manifest.json')
    train = manifest['splits']['train']; validation = manifest['splits']['validation']
    if train['n_questions'] != 110000 or validation['n_questions'] != 20190:
        raise ValueError('Wrong experiment size')
    for key in ('watch_time', 'watch_ratio'):
        if train['labels'][key]['class_counts'] != [1667, 1667, 1667, 1667, 1666, 1666]:
            raise ValueError(f'Ordinal task is not uniform: {key}')
    for key, info in train['labels'].items():
        if key not in ('watch_time', 'watch_ratio', 'mmlu_answer') and info['class_counts'] != [5000, 5000]:
            raise ValueError(f'Binary task changed: {key}')
    if train['labels']['mmlu_answer']['class_counts'] != [2220, 2577, 2690, 2513]:
        raise ValueError('MMLU selection changed')
    return ready


def switch_monitor(target):
    pid_file = ROOT / 'logs/runs/decider_monitor.pid'
    if pid_file.exists():
        previous = int(pid_file.read_text())
        if process_alive(previous, 'scripts/monitor_decider_training.py'):
            os.kill(previous, signal.SIGTERM)
            for _ in range(50):
                if not process_alive(previous, 'scripts/monitor_decider_training.py'):
                    break
                time.sleep(.1)
            else:
                raise RuntimeError('Previous report writer did not stop')
    env = os.environ.copy(); env['CUDA_VISIBLE_DEVICES'] = ''; env['OMP_NUM_THREADS'] = '2'
    command = [str(ROOT / '.venv-decider/bin/python'), '-u', 'scripts/monitor_decider_training.py',
               '--run', str(target), '--watch', '60']
    with (ROOT / 'logs/runs/decider_monitor.log').open('ab', buffering=0) as output:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    pid_file.write_text(str(process.pid) + '\n')
    return process.pid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, default=ROOT / 'runs' / SOURCE_NAME)
    parser.add_argument('--target-run', type=Path, default=ROOT / 'runs' / TARGET_NAME)
    parser.add_argument('--state-dir', type=Path, default=ROOT / 'runs/decider_uniform_switch')
    args = parser.parse_args()
    source, target, state_dir = args.source_run.resolve(), args.target_run.resolve(), args.state_dir.resolve()
    state_dir.mkdir(parents=True, exist_ok=True)
    lock = (state_dir / 'bridge.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    events = (state_dir / 'events.jsonl').open('a', buffering=1)

    def log(event, **values):
        row = {'time': datetime.now().astimezone().isoformat(timespec='seconds'),
               'pid': os.getpid(), 'event': event, **values}
        line = json.dumps(row, ensure_ascii=False, allow_nan=False)
        print(line, flush=True); events.write(line + '\n')
        atomic_json(state_dir / 'status.json', row)

    if (state_dir / 'LAUNCHED.json').exists():
        log('already_launched', launch=read_json(state_dir / 'LAUNCHED.json'))
        return
    if (target / 'launch.json').exists() or (target / 'run_config.json').exists():
        raise ValueError('Target run already exists; refusing duplicate launch')
    cfg = read_json(source / 'run_config.json')
    if cfg.get('smoke') or cfg.get('resume') or cfg['n_validation'] != 20190 or not cfg.get('eval_before_training'):
        raise ValueError('Wrong zero-shot source experiment')
    source_pid = read_json(source / 'launch.json')['pid']
    evaluations = source / 'evaluations'
    # A first evaluation directory is a stronger boundary signal than a log
    # poll: in this pinned trainer it is created only after validation gather.
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    if fd < 0 or libc.inotify_add_watch(fd, os.fsencode(source), 0x100 | 0x80) < 0:
        raise OSError(ctypes.get_errno(), 'Could not watch the zero-shot writing boundary')
    atomic_json(source / 'DATA_SWITCH_PENDING.json', {
        'target_run': str(target), 'reason': 'User requested uniform watch_time and watch_ratio class sampling',
        'old_run_training_is_superseded': True, 'bridge_pid': os.getpid(), 'bridge_state': str(state_dir),
        'transition': 'complete zero-shot, save at update zero, then fresh v8 LoRA on the audited uniform dataset'})
    log('watching_zero_shot', source_run=str(source), source_launcher_pid=source_pid, target_run=str(target))
    requested = False
    while True:
        if evaluations.exists() and not requested:
            arm_boundary_stop(source)
            requested = True
            log('stop_queued_during_completed_validation_write')
        if list(source.glob('FAILED_rank*.json')):
            raise RuntimeError('Source zero-shot failed; do not launch training without a complete baseline')
        if (source / 'STOPPED.json').exists():
            stopped = read_json(source / 'STOPPED.json')
            progress = stopped['progress']
            if progress['update'] != 0 or progress['questions_seen'] != 0 or progress['last_eval_step'] != 0:
                raise ValueError('Source did not stop after a complete zero-shot at update zero')
            if not requested:
                control = read_json(source / 'control.json')
                if control.get('requested_by') != 'bridge_decider_uniform':
                    raise ValueError('Source was stopped externally; preserving that request')
            if not (Path(stopped['checkpoint']) / 'COMPLETE').exists():
                raise ValueError('Source step-zero checkpoint incomplete')
            metric = read_json(evaluations / 'validation_step00000000.json')
            if metric.get('smoke') or metric.get('stage') != 'zero_shot' or metric['n_questions'] != 20190:
                raise ValueError('Source baseline is incomplete')
            log('full_zero_shot_saved_at_update_zero', checkpoint=stopped['checkpoint'],
                metrics=str(evaluations / 'validation_step00000000.json'))
            break
        if not process_alive(source_pid, 'train_decider_ddp.py'):
            raise RuntimeError('Source launcher exited before a complete step-zero save')
        ready, _, _ = select.select([fd], [], [], 1.)
        if ready:
            try:
                os.read(fd, 65536)
            except BlockingIOError:
                pass
    os.close(fd)
    last_wait = 0.
    while True:
        ready_file = state_dir / 'READY.json'
        if ready_file.exists() and not process_alive(source_pid, 'train_decider_ddp.py'):
            ready = verify_ready(ready_file, source, target)
            gpu_users = subprocess.check_output(
                ['nvidia-smi', '-i', '0,7', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
            if not gpu_users:
                break
        if time.monotonic() - last_wait >= 60:
            log('waiting_for_audited_uniform_data_and_free_gpu', ready_file_exists=ready_file.exists())
            last_wait = time.monotonic()
        time.sleep(1.)
    command = ['bash', 'scripts/run_decider_uniform_training.sh', '--zero-shot-from', str(source)]
    log_path = ROOT / 'logs/runs' / (target.name + '.log')
    with log_path.open('ab', buffering=0) as output:
        process = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    launch = {'pid': process.pid, 'started_at': datetime.now().astimezone().isoformat(),
              'argv': command, 'log': str(log_path), 'zero_shot_source': str(source), 'resume': None,
              'training_data': ready['data'], 'bridge': str(state_dir)}
    (ROOT / 'logs/runs' / (target.name + '.pid')).write_text(str(process.pid) + '\n')
    atomic_json(target / 'launch.json', launch)
    atomic_json(state_dir / 'LAUNCHED.json', launch)
    monitor_pid = switch_monitor(target)
    log('uniform_run_launched', launch=launch, monitor_pid=monitor_pid)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        traceback.print_exc()
        # An unmistakable marker makes a failed bridge visible without
        # silently falling back to training on the superseded distribution.
        parsed = argparse.ArgumentParser(add_help=False)
        parsed.add_argument('--state-dir', type=Path, default=ROOT / 'runs/decider_uniform_switch')
        parsed.add_argument('--source-run', type=Path, default=ROOT / 'runs' / SOURCE_NAME)
        args, _ = parsed.parse_known_args()
        args.state_dir.mkdir(parents=True, exist_ok=True)
        # A failed owner must not leave its superseded source run free to train.
        # A duplicate bridge, --help, or an unrelated controller is not an owner.
        marker = args.source_run / 'DATA_SWITCH_PENDING.json'
        try:
            if marker.exists() and read_json(marker).get('bridge_pid') == os.getpid():
                control = args.source_run / 'control.json'
                if not control.exists():
                    atomic_json(control, {'action': 'save_and_stop', 'requested_by': 'bridge_decider_uniform',
                                          'reason': 'Bridge failed; stop instead of training the superseded distribution'})
        except Exception:
            traceback.print_exc()
        atomic_json(args.state_dir / 'FAILED.json', {'exception': str(error), 'traceback': traceback.format_exc(),
                                                  'time': datetime.now().astimezone().isoformat()})
        raise
