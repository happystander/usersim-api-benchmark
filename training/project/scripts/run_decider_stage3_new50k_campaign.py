#!/usr/bin/env python3
"""Guarded four-GPU fresh50k Stage3 campaign with durable diagnostics and final report."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
PYTHON = ROOT / '.venv-decider/bin/python'
OUT = ROOT / 'runs/decider_stage3_new50k_hist51_expected_reward_20261006'
DATA = ROOT / 'data/processed/decider_stage3_new50k_hist51_20261006/native'
INIT = ROOT / 'runs/decider2b_v8_lora_movielens32m_enriched_stage2_10k_gpu0_5_6_7_v1/checkpoints/step_00006250'
SMOKE = ROOT / 'runs/decider_stage3_new50k_smoke_20261006/smoke_audit.json'
REPORT = ROOT / 'results/decider_stage3_new50k_monitor.md'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with tmp.open('w') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(tmp, path)


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def signal_owned(child, signum):
    if child.poll() is None:
        try:
            os.killpg(child.pid, signum)
        except ProcessLookupError:
            pass


def close_owned_child(child):
    """ExitStack keeps GPU locks until this controller's child has exited."""
    if child.poll() is not None:
        return
    try:
        atomic(OUT / 'control.json', {'stop': True, 'reason': 'controller_exit', 'requested_at': now()})
        atomic(OUT / 'campaign_status.json', {'state': 'controller_failed_stopping_owned_child',
               'pid': os.getpid(), 'child_pid': child.pid, 'updated_at': now()})
    except OSError:
        pass
    try:
        child.wait(timeout=180)
    except subprocess.TimeoutExpired:
        signal_owned(child, signal.SIGTERM)
        try:
            child.wait(timeout=90)
        except subprocess.TimeoutExpired:
            signal_owned(child, signal.SIGKILL)
            child.wait()


def trainer_command(resume=False):
    cmd = [str(ROOT / '.venv-decider/bin/torchrun'), '--standalone', '--nproc_per_node=4',
           str(ROOT / 'scripts/train_decider_stage3_new50k.py'), '--model', str(ROOT / 'data/models/decider_2b_v8'),
           '--data', str(DATA), '--out', str(OUT), '--init-adapter', str(INIT), '--epochs', '2',
           '--global-batch', '48', '--max-length', '10000', '--micro-max-rows', '12',
           '--micro-max-tokens', '120576', '--eval-micro-max-rows', '12', '--eval-micro-max-tokens', '120576',
           '--gradient-checkpointing', 'on', '--lr', '0.000001', '--warmup', '50', '--log-every', '10']
    return cmd + (['--resume', 'auto'] if resume else [])


def freeze():
    smoke = read(SMOKE)
    if smoke.get('status') != 'PASS' or smoke.get('physical_devices') != [0, 3, 6, 7]:
        raise ValueError('A successful real four-GPU smoke audit is required')
    if smoke.get('global_batch') != 48 or smoke.get('micro_max_rows') != 12:
        raise ValueError('Smoke audit has a different batch configuration')
    sources = dict(smoke['source_sha256'])
    for name, digest in sources.items():
        if sha(ROOT / name) != digest:
            raise ValueError('Code changed since four-GPU smoke: ' + name)
    for name in ('scripts/monitor_decider_stage3_new50k.py', 'scripts/run_decider_stage3_new50k_campaign.py',
                 'scripts/run_decider_latest_rating_ood.py', 'scripts/append_mixed_experiment_report.py'):
        sources[name] = sha(ROOT / name)
    probe = read(OUT / 'memory_probe.json')
    if probe.get('status') != 'PASS' or probe.get('recommended_micro_rows') != 12:
        raise ValueError('Longest-context memory probe is absent or differs')
    audit = read(DATA / 'data_audit.json')
    if audit.get('status') != 'PASS' or not audit.get('fresh_targets_excluded_from_prior_training') or not audit.get('strict_history_gt50'):
        raise ValueError('Fresh additional-source data audit failed')
    files = {str(p): sha(p) for p in (SMOKE, OUT / 'memory_probe.json', DATA / 'manifest.json',
             DATA / 'COMPLETE', DATA / 'train_selection.jsonl', DATA / 'validation_selection.jsonl',
             DATA / 'data_audit.json', INIT / 'adapter_model.safetensors', OUT / 'user_request.json')}
    for group in ('exclusion_evidence_sha256', 'component_proofs_sha256'):
        for name, expected in audit[group].items():
            if sha(name) != expected:
                raise ValueError('Fresh data evidence changed: ' + name)
            files[name] = expected
    for name in ('scripts/prepare_decider_stage3_new50k.py',
                 'scripts/prepare_decider_stage3_new_kuaisar.py',
                 'scripts/prepare_decider_stage3_new_movielens.py',
                 'scripts/prepare_decider_stage3_new_mmlu.py'):
        sources[name] = sha(ROOT / name)
    plan = {'stage': 'stage3_exact_expected_reward_fresh50k_histgt50', 'physical_devices': [0, 3, 6, 7],
            'command': trainer_command(), 'source_sha256': sources, 'evidence_sha256': files,
            'total_updates': 2084, 'total_questions': 100000, 'epochs': 2, 'report': str(REPORT),
            'manual_monitoring': 'until_stable_then_background', 'automatic_restart': False}
    path = OUT / 'campaign_plan.json'
    if path.exists() and read(path) != plan:
        raise ValueError('Existing campaign plan differs; review before changing it')
    atomic(path, plan)
    return plan


def verify_plan():
    plan = read(OUT / 'campaign_plan.json')
    if plan['command'] != trainer_command():
        raise ValueError('Frozen command differs')
    for name, digest in plan['source_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError('Frozen source changed: ' + name)
    for name, digest in plan['evidence_sha256'].items():
        if sha(name) != digest:
            raise ValueError('Frozen evidence changed: ' + name)
    return plan


def publish_monitor():
    completed = subprocess.run([str(PYTHON), str(ROOT / 'scripts/monitor_decider_stage3_new50k.py'),
                               '--run', str(OUT), '--out', str(REPORT)],
                              cwd=ROOT, capture_output=True, text=True, timeout=90)
    if completed.returncode:
        raise RuntimeError('Monitor generation failed: ' + completed.stderr[-4000:])


def append_final_report():
    from append_mixed_experiment_report import append_immutable_report
    seal = OUT / 'final_report_seal.json'
    if seal.exists():
        for name, digest in read(seal)['files'].items():
            if sha(OUT / name) != digest:
                raise ValueError('Immutable final report changed: ' + name)
    else:
        if (OUT / 'report_append/plan.json').exists():
            raise ValueError('Append transaction exists without a final report seal')
        for suffix in ('.json', '.png'):
            shutil.copy2(REPORT.with_suffix(suffix), OUT / ('final_report' + suffix))
        text = REPORT.read_text().replace(REPORT.with_suffix('.png').name, 'final_report.png')
        text = text.replace(REPORT.with_suffix('.json').name, 'final_report.json')
        (OUT / 'final_report.md').write_text(text)
        atomic(seal, {'sealed_at': now(), 'files': {name: sha(OUT / name) for name in
               ('final_report.md', 'final_report.json', 'final_report.png')}})
    paths = [OUT / name for name in ('FINISHED.json', 'run_config.json', 'reference/COMPLETE',
                                     'final_report.json', 'final_report.png', 'campaign_plan.json')]
    return append_immutable_report(OUT / 'final_report.md', 'decider-stage3-new50k-hist51-expected-reward-20261006',
                                   'Decider Stage3：新增50k长历史均衡数据与精确期望奖励',
                                   {str(p): sha(p) for p in paths}, OUT / 'report_append')


def completed_progress(plan):
    completed = read(OUT / 'FINISHED.json')
    progress = completed.get('progress', {})
    if (progress.get('update') != plan['total_updates'] or progress.get('questions_seen') != plan['total_questions']
            or progress.get('epoch') != plan['epochs']):
        raise ValueError('Campaign has not completed exactly two epochs')
    return progress


def finalize_report():
    plan = verify_plan()
    progress = completed_progress(plan)
    with (OUT / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic(OUT / 'campaign_status.json', {'state': 'completed', 'pid': os.getpid(),
               'updated_at': now(), 'progress': progress, 'report_append_status': 'finalizing'})
        try:
            if not (OUT / 'final_report_seal.json').exists():
                publish_monitor()
            report = append_final_report()
            atomic(OUT / 'final_report_append.json', report)
            atomic(OUT / 'campaign_status.json', {'state': 'completed', 'pid': os.getpid(),
                   'updated_at': now(), 'progress': progress, 'report_append_status': 'PASS'})
        except Exception:
            atomic(OUT / 'campaign_status.json', {'state': 'completed_report_append_failed',
                   'pid': os.getpid(), 'updated_at': now(), 'error': traceback.format_exc()})
            raise


def run(resume):
    plan = verify_plan()
    stop_requested = False
    def signal_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGTERM, signal_stop); signal.signal(signal.SIGINT, signal_stop)
    child = None
    started = now()
    def status(state, **details):
        atomic(OUT / 'campaign_status.json', {'state': state, 'pid': os.getpid(), 'started_at': started,
               'updated_at': now(), 'child_pid': child.pid if child else None, **details})
    with ExitStack() as stack:
        for path in (OUT / 'controller.lock', ROOT / 'logs/runs/kev_gpu0_7.lock', ROOT / 'logs/runs/decider_gpu5_6.lock'):
            lock = stack.enter_context(path.open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from run_decider_latest_rating_ood import require_free_gpus
        gpu_proof = require_free_gpus((0, 3, 6, 7))
        atomic(OUT / 'launch_gpu_snapshot.json', gpu_proof)
        if (OUT / 'FINISHED.json').exists():
            raise ValueError('This campaign is already finished')
        if (OUT / 'run_config.json').exists() != resume:
            raise ValueError('Explicit --resume is required exactly when a run config exists')
        control = read(OUT / 'control.json') if (OUT / 'control.json').exists() else {}
        if control.get('stop') or control.get('action') in ('stop', 'save_and_stop'):
            raise ValueError('An active trainer stop request must be reviewed before resume')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='0,3,6,7', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                   NCCL_IB_DISABLE='1', NCCL_P2P_DISABLE='1',
                   PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider'))
        log = stack.enter_context((OUT / 'torchrun.log').open('a', buffering=1))
        child = subprocess.Popen(trainer_command(resume), cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        stack.callback(close_owned_child, child)
        status('running', plan_sha256=sha(OUT / 'campaign_plan.json'))
        next_monitor, stop_time = 0., None
        last_monitor_error = None
        while child.poll() is None:
            if (OUT / 'control.json').exists():
                control = read(OUT / 'control.json')
                stop_requested |= control.get('stop') is True or control.get('action') in ('stop', 'save_and_stop')
            if stop_requested and stop_time is None:
                atomic(OUT / 'control.json', {'stop': True, 'reason': 'controller_signal', 'requested_at': now()})
                stop_time = time.monotonic()
            if time.monotonic() >= next_monitor:
                try:
                    publish_monitor(); last_monitor_error = None
                except Exception as exc:
                    last_monitor_error = str(exc)
                status('stopping' if stop_time else 'running', monitor_error=last_monitor_error)
                next_monitor = time.monotonic() + 60
            if stop_time and time.monotonic() - stop_time > 300:
                signal_owned(child, signal.SIGTERM)
                try:
                    child.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    signal_owned(child, signal.SIGKILL); child.wait()
                break
            time.sleep(2)
        returncode = child.wait()
        complete = read(OUT / 'FINISHED.json') if (OUT / 'FINISHED.json').exists() else {}
        progress = complete.get('progress', {})
        if (returncode == 0 and progress.get('update') == plan['total_updates']
                and progress.get('questions_seen') == plan['total_questions'] and progress.get('epoch') == plan['epochs']):
            status('completed', returncode=returncode, progress=progress)
            try:
                publish_monitor()
                report = append_final_report()
                atomic(OUT / 'final_report_append.json', report)
            except Exception:
                status('completed_report_append_failed', returncode=returncode, error=traceback.format_exc())
                raise
        elif (returncode == 0 and (OUT / 'STOPPED.json').exists()) or stop_time:
            status('stopped', returncode=returncode)
            publish_monitor()
        else:
            status('failed', returncode=returncode)
            publish_monitor()
            raise RuntimeError(f'Trainer failed with return code {returncode}; see torchrun.log/FAILED_rank*.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--finalize-report', action='store_true', help='CPU-only retry of sealed final report append')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.finalize_report:
        finalize_report()
    elif args.prepare:
        plan = freeze()
        print(json.dumps({'status': 'PASS', 'plan': str(OUT / 'campaign_plan.json'), 'total_updates': plan['total_updates']}))
    else:
        run(args.resume)


if __name__ == '__main__':
    main()
