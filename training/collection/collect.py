"""Finite CPU-only event collector for a separately launched ablation executor.

`prepare` never starts a watcher or workload. `run` must be explicitly invoked
after the authorized GPU executor is stable. No GPU search, restart or GT read.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import selectors
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from reporting import (ARMS, CORE_FILES, EXPECTED_STEPS, atomic, freeze_original_control,
                       now, read, render, require, safe_relative, sha, validate_epoch_bundle)
from remote_event_watch import install_deadline

HERE = Path(__file__).resolve().parent
WATCHER = HERE / 'remote_event_watch.py'
EPOCH_RE = re.compile(r'^runs/(' + '|'.join(ARMS) + r')/reports/epoch([1-4])/COMPLETE$')
MAX_SECONDS = 30 * 86400


def source_pins():
    return {name: sha(HERE / name) for name in ('collect.py', 'reporting.py', 'remote_event_watch.py')}


def prepare(campaign, workspace, report_path):
    original = freeze_original_control(workspace, campaign / 'collection/reference')
    payload = render(campaign, report_path)
    receipt = {'schema': 'component_ablation_CPU_collection_prepared_v1', 'at': now(),
               'status': 'READY_NOT_STARTED', 'source_sha256': source_pins(),
               'original_control_snapshot_sha256': sha(original),
               'protocol_sha256': sha(campaign / 'PREDECLARED_PROTOCOL.json'),
               'expected_new_arm_epochs': 16, 'max_total_seconds': MAX_SECONDS,
               'remote_notifications': '16 perarmepoch COMPLETE plus final/failure; no GPU query',
               'reports_only_allowlist': sorted(CORE_FILES | {'COMPLETE'}),
               'raw_predictions_GT_or_weights_transferred': False,
               'collector_started': False, 'report': str(report_path),
               'published_status': payload['status']}
    atomic(campaign / 'collection/PREPARED.json', receipt)
    return receipt


class Collector:
    def __init__(self, args):
        self.args = args; self.campaign = Path(args.campaign).resolve()
        self.area = self.campaign / 'collection'
        self.remote_results = self.campaign / 'remote_results'
        self.ssh = ['ssh', '-S', args.control_socket, '-o', 'BatchMode=yes',
                    '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=10', args.remote]
        self.deadline = time.monotonic() + args.timeout_seconds
        self.child = None; self.processed = {}; self.ready_seen = False
        self.report_path = Path(args.report_path)
        self.area.mkdir(parents=True, exist_ok=True)

    def state(self, status, **fields):
        atomic(self.area / 'STATUS.json', {'at': now(), 'status': status,
               'completed_new_arm_epochs': len(self.processed), 'expected_new_arm_epochs': 16,
               'periodic_GPU_scan': False, 'training_or_restart_actions': False, **fields})

    def sync(self, paths, name):
        paths = sorted(set(str(safe_relative(p)) for p in paths))
        require(paths and all(not any(q in Pure.split('/') for q in ('predictions.jsonl', 'per_query.jsonl',
                'trainer_state.pt', 'adapter_model.safetensors')) for Pure in paths),
                'Raw/model artifact outside report-only allowlist')
        self.remote_results.mkdir(parents=True, exist_ok=True)
        listing = self.area / 'requests' / (name + '.files.txt')
        listing.parent.mkdir(exist_ok=True)
        listing.write_text('\n'.join(paths) + '\n')
        command = ['rsync', '-a', '--relative', '--protect-args', '--files-from=' + str(listing),
                   '-e', shlex.join(self.ssh[:-1]),
                   self.args.remote + ':' + self.args.remote_campaign.rstrip('/') + '/',
                   str(self.remote_results) + '/']
        result = subprocess.run(command, capture_output=True, text=True,
                 timeout=max(1, min(180, int(self.deadline - time.monotonic()))))
        atomic(self.area / 'requests' / (name + '.receipt.json'),
               {'at': now(), 'exit_code': result.returncode, 'files': paths,
                'stdout': result.stdout[-3000:], 'stderr': result.stderr[-3000:],
                'same_SSH_control_connection': self.args.control_socket})
        require(result.returncode == 0, 'Report-only rsync failed: ' + result.stderr[-1000:])

    def verify_metadata(self):
        self.sync(['experiment_config.json', 'CONTROLLER_STARTED.json'], 'initial_metadata')
        config = self.remote_results / 'experiment_config.json'
        require(sha(config) == self.args.expected_config_sha256,
                'Remote executor config differs from predeclared launch')
        receipt = read(self.remote_results / 'CONTROLLER_STARTED.json')
        require(receipt['config_sha256'] == self.args.expected_config_sha256,
                'Controller receipt belongs to different config')
        self.ready_seen = True

    def epoch(self, event):
        relative = event['relative_path']; match = EPOCH_RE.fullmatch(relative)
        require(match is not None, 'Unexpected epoch marker path')
        arm, epoch = match[1], int(match[2])
        key = (arm, epoch)
        if key in self.processed:
            require(self.processed[key] == event['sha256'], 'Previously collected epoch was changed')
            return
        seal = event['seal']
        require(seal.get('status') == 'PASS' and seal.get('arm') == arm
                and seal.get('epoch') == epoch and set(seal['files_sha256']) == CORE_FILES,
                'Unsealed/wrong epoch artifact notification')
        parent = str(safe_relative(relative).parent)
        self.sync([relative, *(parent + '/' + p for p in CORE_FILES)], arm + f'_epoch{epoch}')
        directory = self.remote_results / parent
        validate_epoch_bundle(directory, arm, epoch, event['sha256'])
        self.processed[key] = event['sha256']
        require(len(self.processed) <= 16, 'Exceeded fixed16 epochs')
        atomic(self.area / 'COLLECTED_EPOCHS.json',
               {'at': now(), 'status': 'PARTIAL', 'seals_sha256': {
                a + '/epoch' + str(e): v for (a, e), v in sorted(self.processed.items())}})
        render(self.campaign, self.report_path)
        self.state('EPOCH_COLLECTED_WAITING_NEXT_EVENT', last_arm=arm, last_epoch=epoch)

    def final(self, event):
        require(event['relative_path'] == 'COMPLETE.json', 'Unexpected final marker')
        require(len(self.processed) == 16, 'Final event before all16 sealed epochs')
        seal = event['seal']
        require(seal.get('status') == 'PASS' and set(seal['arms']) == set(ARMS)
                and seal.get('epochs') == 4 and seal.get('n_inference_stages') == 224
                and seal.get('n_native_metric_stages') == 192
                and seal.get('config_sha256') == self.args.expected_config_sha256,
                'Final fixed coverage/config differs')
        paths = ['COMPLETE.json']
        for epoch in EXPECTED_STEPS:
            paths += [f'results/epoch{epoch}/' + name for name in (*sorted(CORE_FILES), 'COMPLETE')]
        self.sync(paths, 'final_complete_and_global_epoch_seals')
        require(sha(self.remote_results / 'COMPLETE.json') == event['sha256'],
                'Final seal changed during transfer')
        for epoch in EXPECTED_STEPS:
            directory = self.remote_results / 'results' / f'epoch{epoch}'
            marker_path = directory / 'COMPLETE'; marker = read(marker_path)
            remote_absolute = self.args.remote_campaign.rstrip('/') + f'/results/epoch{epoch}/COMPLETE'
            require(seal['epoch_seals'].get(remote_absolute) == sha(marker_path),
                    'Final/global epoch seal link differs')
            require(marker.get('status') == 'PASS' and marker['epoch'] == epoch
                    and set(marker['files_sha256']) == CORE_FILES,
                    'Global epoch seal identity/allowlist differs')
            for name, expected in marker['files_sha256'].items():
                require(sha(directory / name) == expected, 'Global epoch artifact hash mismatch')
            require(set(marker['arm_report_seals']) == set(ARMS), 'Global epoch missing an arm')
            payload = read(directory / 'comparison.json')
            require(set(payload) == set(ARMS), 'Global epoch aggregate missing an arm')
            for arm in ARMS:
                require(marker['arm_report_seals'][arm] == self.processed[arm, epoch],
                        'Global/perarm epoch seal link differs')
                original = self.remote_results / 'runs' / arm / 'reports' / f'epoch{epoch}' / 'comparison.json'
                require(payload[arm] == read(original), 'Global/perarm payload differs')
        atomic(self.area / 'FINAL_COLLECTION_COMPLETE.json',
               {'at': now(), 'status': 'PASS_ALL16_EPOCHS_FINAL_AND_GLOBAL_SEALS',
                'final_seal_sha256': event['sha256'], 'config_sha256': self.args.expected_config_sha256,
                'expected_arm_epochs': 16, 'raw_data_or_weights_copied': False})
        render(self.campaign, self.report_path)
        self.state('COMPLETE_ALL16_EPOCHS_AND_FINAL_VERIFIED')

    def process_event(self, event):
        with (self.area / 'EVENTS.jsonl').open('a') as stream:
            stream.write(json.dumps({'received_at': now(), **event}, ensure_ascii=False) + '\n')
        kind = event.get('event')
        if kind == 'watch_ready':
            require(event.get('config_sha256') == self.args.expected_config_sha256,
                    'Watcher registered a different executor')
            if not self.ready_seen: self.verify_metadata()
            self.state('WAITING_REGISTERED_INOTIFY_AND_PIDFD_EVENTS', controller=event['controller'])
        elif kind == 'epoch':
            # Startup snapshot may emit completed epochs before watch_ready.
            if not self.ready_seen: self.verify_metadata()
            self.epoch(event)
        elif kind == 'final':
            if not self.ready_seen: self.verify_metadata()
            self.final(event)
            return True
        elif kind == 'failure':
            self.sync(['FAILED.json', 'CONTROLLER_STARTED.json'], 'campaign_failure')
            require(sha(self.remote_results / 'FAILED.json') == event['sha256'],
                    'Failure marker changed during collection')
            raise RuntimeError('Remote campaign FAILED; preserve partial results: ' + str(event['seal'].get('error')))
        elif kind in ('timeout', 'executor_exit_without_final_seal', 'watcher_error'):
            raise RuntimeError('Remote event watcher stopped: ' + json.dumps(event, ensure_ascii=False))
        else:
            raise ValueError('Unknown event message')
        return False

    def run(self):
        require(0 < self.args.timeout_seconds <= MAX_SECONDS, 'Deadline exceeds30 days')
        require(re.fullmatch(r'[0-9a-f]{64}', self.args.expected_config_sha256) is not None,
                'Explicit registered executor config SHA required')
        prepared = read(self.area / 'PREPARED.json')
        require(prepared['source_sha256'] == source_pins(), 'Prepared collector source changed')
        require(not (self.area / 'EXIT.json').exists(),
                'Prior collector EXIT exists; preserve and audit before any explicit new attempt')
        lock = (self.area / 'collector.lock').open('a+')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stat = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
        atomic(self.area / 'PROCESS.json', {'at': now(), 'pid': os.getpid(), 'uid': os.getuid(),
               'start_ticks': int(stat[19]), 'source_sha256': source_pins(),
               'expected_config_sha256': self.args.expected_config_sha256,
               'max_total_seconds': self.args.timeout_seconds, 'periodic_GPU_scan': False,
               'restart_training': False})
        stderr = (self.area / 'REMOTE_WATCHER.stderr').open('wb')
        selector = selectors.DefaultSelector(); complete = False; failure = None
        deadline_timer = install_deadline(selector, self.deadline - time.monotonic(), 'deadline')
        try:
            command = [*self.ssh, 'python3', '-u', '-', '--campaign', self.args.remote_campaign,
                       '--timeout-seconds', str(self.args.timeout_seconds)]
            self.child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr)
            self.child.stdin.write(WATCHER.read_bytes()); self.child.stdin.close()
            os.set_blocking(self.child.stdout.fileno(), False)
            selector.register(self.child.stdout, selectors.EVENT_READ)
            self.state('CONNECTING_SINGLE_REMOTE_EVENT_WATCHER')
            pending = b''
            while not complete:
                remaining = self.deadline - time.monotonic()
                require(remaining > 0, 'Local30-day collection deadline reached')
                events = selector.select()  # timerfd supplies the single finite deadline event.
                for key, _ in events:
                    require(key.data != 'deadline', 'Local finite timerfd deadline reached')
                    try: data = os.read(key.fileobj.fileno(), 65536)
                    except BlockingIOError: continue
                    require(data, 'Remote watcher disconnected before final COMPLETE')
                    pending += data
                    require(len(pending) <= 2 * 1024 * 1024, 'Unbounded remote event line')
                    while b'\n' in pending:
                        line, pending = pending.split(b'\n', 1)
                        if not line: continue
                        complete = self.process_event(json.loads(line))
                        if complete: break
            return_code = self.child.wait(timeout=15)
            require(return_code == 0, 'Remote watcher did not naturally exit0 after final seal')
        except BaseException as error:
            failure = repr(error)
            self.state('FAIL_PRESERVED_NO_RESTART', error=failure)
            raise
        finally:
            if self.child is not None and self.child.poll() is None:
                # Own SSH event-watcher client only; never signal executor or training children.
                self.child.terminate()
                try: self.child.wait(timeout=10)
                except subprocess.TimeoutExpired: self.child.kill(); self.child.wait(timeout=10)
            selector.close(); os.close(deadline_timer); stderr.close()
            atomic(self.area / 'EXIT.json', {'at': now(), 'status': 'PASS' if complete and failure is None else 'FAIL',
                   'completed_arm_epochs': len(self.processed), 'error': failure,
                   'training_restarted_or_stopped': False, 'GPU_queries': 0})
            render(self.campaign, self.report_path)
            lock.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'render', 'run'))
    p.add_argument('--campaign', default='/data3/lyq/decider_component_ablations_20261201')
    p.add_argument('--workspace', default='/data2/lyq/laya_usersim')
    p.add_argument('--report-path', default='/data2/lyq/laya_usersim/report/component_ablations_20261201.md')
    p.add_argument('--remote', default='lyq@10.249.42.159')
    p.add_argument('--remote-campaign', default='/data3/lyq/decider_component_ablations_20261201')
    p.add_argument('--control-socket', default='/tmp/decider-ablation-20261201/l40.sock')
    p.add_argument('--expected-config-sha256')
    p.add_argument('--timeout-seconds', type=int, default=MAX_SECONDS)
    args = p.parse_args()
    campaign = Path(args.campaign).resolve()
    if args.action == 'prepare':
        value = prepare(campaign, Path(args.workspace), Path(args.report_path))
        print(json.dumps(value, ensure_ascii=False))
    elif args.action == 'render':
        value = render(campaign, Path(args.report_path))
        print(json.dumps({'status': value['status'], 'new_arm_epochs': value['completed_new_arm_epochs']}))
    else:
        Collector(args).run()


if __name__ == '__main__':
    main()
