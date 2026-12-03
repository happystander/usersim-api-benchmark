#!/usr/bin/env python3
"""Checkpoint the owned old ablation controller, then start joint RL on 0/3/6/7."""
from __future__ import annotations
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('scripts', 'src', 'vendor/decider')]
import run_sidreasoner_joint_rl_campaign_v2 as joint
import handoff_sidreasoner_tiger_prior_c_extension as identity


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default=str(joint.DEFAULT_OUT))
    a = p.parse_args(argv)
    out = Path(a.out).resolve()
    cfg = joint.read(out / 'experiment_config.json')
    joint.verify(cfg)
    cpu = joint.read(out / 'cpu_validation.json')
    joint.require(cpu.get('status') == 'PASS' and cpu.get('config_sha256') == joint.sha256_file(out / 'experiment_config.json'),
                  'Completed data/archive/CPU validation is required before handoff')
    handoff = out / 'handoff'
    handoff.mkdir(parents=True, exist_ok=True)
    with (handoff / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        existing_path = out / 'controller_launch.json'
        if existing_path.exists():
            launch = joint.read(existing_path)
            found = identity.identity(launch['pid'])
            if found and found['process_state'] != 'Z':
                joint.require(found['uid'] == os.getuid() and found['cwd'] == str(ROOT)
                    and found['start_ticks'] == int(launch['start_ticks'])
                    and str(ROOT / 'scripts/run_sidreasoner_joint_rl_campaign_v2.py') in found['argv'],
                    'An unrelated process has the recorded joint PID')
                print({'status': 'already_running', 'pid': found['pid']}, flush=True)
                return
        before_path = handoff / 'before.json'
        if before_path.exists():
            before = joint.read(before_path)
            joint.require(before['joint_config_sha256'] == joint.sha256_file(out / 'experiment_config.json'),
                          'Handoff restart changed experiment identity')
            old = before['old_launch']
        else:
            old = joint.read(joint.PRIOR / 'controller_launch.json')
            found = identity.verify_controller(old, ROOT / 'scripts/run_sidreasoner_letter_collision_v2_campaign.py')
            # All RL4/retriever metrics are already copied and independently sealed.
            # Snapshot permanent parent markers; rotating recovery points may advance normally.
            permanent = identity.sealed_markers(joint.PRIOR)
            before = {'status': 'prepared', 'time': joint.now(), 'old_launch': old, 'old_identity': found,
                'old_status': joint.read(joint.PRIOR / 'status.json'),
                'joint_config_sha256': joint.sha256_file(out / 'experiment_config.json'),
                'historical_archive_complete_sha256': joint.sha256_file(joint.ARCHIVE / 'COMPLETE'),
                'permanent_parent_markers_sha256': permanent,
                'old_resume_command': [str(joint.PYTHON), '-B', str(ROOT / 'scripts/run_sidreasoner_letter_collision_v2_campaign.py'),
                    '--out', str(joint.LETTER), '--previous-multi-out', str(joint.MULTI)]}
            joint.atomic_json(before_path, before)
        live = identity.identity(old['pid'])
        if live and live['process_state'] != 'Z':
            identity.verify_controller(old, ROOT / 'scripts/run_sidreasoner_letter_collision_v2_campaign.py')
            fd = os.pidfd_open(old['pid'])
            try:
                identity.verify_controller(old, ROOT / 'scripts/run_sidreasoner_letter_collision_v2_campaign.py')
                signal.pidfd_send_signal(fd, signal.SIGTERM)
            finally:
                os.close(fd)
            print({'status': 'checkpoint_and_stop_requested', 'old_pid': old['pid']}, flush=True)
            started = time.monotonic()
            while True:
                live = identity.identity(old['pid'])
                if live is None or live['process_state'] == 'Z': break
                joint.require(live['start_ticks'] == old['start_ticks'], 'Old PID identity changed')
                joint.require(time.monotonic() - started < 650, 'Old controller did not checkpoint and stop')
                time.sleep(1)
        identity.verify_preserved(joint.PRIOR, before['permanent_parent_markers_sha256'])
        joint.verify(cfg)
        recovery = {}
        for ptr in joint.PRIOR.glob('train/*/*/latest_checkpoint.txt'):
            cp = Path(ptr.read_text().strip())
            if (cp / 'COMPLETE').exists():
                marker = joint.read(cp / 'COMPLETE')
                for name, expected in marker['files_sha256'].items():
                    joint.require(joint.sha256_file(cp / name) == expected, 'Stopped optimizer checkpoint payload changed')
                recovery[str(ptr)] = {'checkpoint': str(cp), 'complete_sha256': joint.sha256_file(cp / 'COMPLETE'),
                                     'progress': joint.read(cp / 'progress.json')}
        joint.atomic_json(handoff / 'old_recovery_points.json', recovery)
        joint.atomic_json(joint.PRIOR / 'PAUSED_FOR_JOINT_RL.json', {
            'status': 'paused', 'time': joint.now(), 'reason': 'User requested joint three-domain four-epoch RL',
            'new_experiment': str(out), 'old_controller_pid': old['pid'],
            'old_resume_command': before['old_resume_command'], 'recovery_points': str(handoff / 'old_recovery_points.json')})
        log = (out / 'controller.log').open('a')
        child = subprocess.Popen([str(joint.PYTHON), '-B', str(ROOT / 'scripts/run_sidreasoner_joint_rl_campaign_v2.py'),
                                  '--out', str(out)], cwd=ROOT, env=joint.environment(),
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        log.close()
        started = time.monotonic()
        while True:
            joint.require(child.poll() is None, 'Joint controller exited during startup; see controller.log')
            live = identity.identity(child.pid)
            if existing_path.exists():
                published = joint.read(existing_path)
                if published.get('pid') == child.pid and live:
                    joint.require(live['uid'] == os.getuid() and live['cwd'] == str(ROOT)
                        and live['start_ticks'] == int(published['start_ticks'])
                        and str(ROOT / 'scripts/run_sidreasoner_joint_rl_campaign_v2.py') in live['argv']
                        and published['config_sha256'] == joint.sha256_file(out / 'experiment_config.json'),
                        'Published joint controller identity differs')
                    break
            joint.require(time.monotonic() - started < 60, 'Joint controller did not publish its verified identity')
            time.sleep(1)
        joint.atomic_json(handoff / 'COMPLETE', {'status': 'PASS', 'time': joint.now(),
            'old_controller_pid': old['pid'], 'new_controller_pid': child.pid,
            'joint_config_sha256': joint.sha256_file(out / 'experiment_config.json'),
            'historical_archive_complete_sha256': before['historical_archive_complete_sha256'],
            'permanent_parent_markers_preserved': len(before['permanent_parent_markers_sha256']),
            'recovery_points': len(recovery)})
        print({'status': 'joint_controller_started', 'pid': child.pid, 'out': str(out)}, flush=True)


if __name__ == '__main__': main()
