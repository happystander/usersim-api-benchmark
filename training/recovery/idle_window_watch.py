"""User-authorized finite sampled-idle watcher. Emits eligibility, never allocates.

Every120s: one bounded parallel XML probe per authorized node. A GPU qualifies
only after >=600s and >=6 successful idle observations; >240s gaps reset it.
This is sampled evidence, not continuous physical telemetry or a GPU lease.
"""
from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime, timedelta
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
PROBE = HERE / 'idle_probe.py'
NODES = {
    'local': {'kind': 'local'},
    'l40': {'kind': 'ssh', 'host': 'lyq@10.249.42.159', 'socket': '/tmp/decider-ablation-20261202/l40.sock'},
    'l20': {'kind': 'ssh', 'host': 'lyq@10.249.44.191', 'socket': '/tmp/decider-ablation-20261202/l20.sock'},
    'a800': {'kind': 'ssh', 'host': 'lyq@10.249.40.204', 'socket': '/tmp/decider-ablation-20261202/a800.sock'},
}


def now():
    return datetime.now().astimezone().isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def numeric(value, unit):
    match = re.fullmatch(r'\s*([0-9]+(?:\.[0-9]+)?)\s*' + re.escape(unit) + r'\s*', str(value))
    if not match: raise ValueError('Unparseable ' + unit + ': ' + str(value))
    result = float(match[1])
    if not math.isfinite(result): raise ValueError('Nonfinite telemetry')
    return result


def approve_graphics_from_previous_audit(directory):
    """Use already reviewed Xorg identities, never infer approval from0% utilization."""
    directory = Path(directory)
    mapping = {'local': 'local_resource_once.json', 'l40': 'l40_gpu0_5_resource_once.json',
               'l20': 'oldl20_resource_once.json', 'a800': 'a800_resource_once.json'}
    out = {}; sources = {}
    for node, filename in mapping.items():
        p = directory / filename; payload = json.loads(p.read_text()); approved = set()
        for gpu in payload['gpus']:
            for process in gpu['processes']:
                if process.get('type') == 'G' and process.get('comm') == 'Xorg' \
                   and process.get('executable_basename') == 'Xorg' and process.get('uid') == 128 \
                   and numeric(process.get('used_memory'), 'MiB') <= 8:
                    approved.add((int(process['pid']), 128, 'Xorg'))
        out[node] = sorted(approved); sources[node] = {'file': str(p), 'sha256': sha(p)}
    return out, sources


def classify(gpu, approved_graphics):
    reasons = []; approved = {tuple(x) for x in approved_graphics}
    try: used = numeric(gpu.get('used_memory'), 'MiB')
    except ValueError: used = None; reasons.append('memory_unparseable')
    try: util = numeric(gpu.get('gpu_utilization'), '%')
    except ValueError: util = None; reasons.append('utilization_unparseable')
    if used is not None and used >= 256: reasons.append('memory_at_least256MiB')
    if util is not None and util > 1: reasons.append('utilization_above1percent')
    if not isinstance(gpu.get('processes'), list):
        reasons.append('process_visibility_unknown')
    else:
        for process in gpu['processes']:
            if process.get('type') != 'G':
                reasons.append('compute_or_unknown_client'); continue
            key = (process.get('pid'), process.get('uid'), process.get('comm'))
            try: tiny = numeric(process.get('used_memory'), 'MiB') <= 8
            except ValueError: tiny = False
            if key not in approved or not tiny or process.get('executable_basename') != 'Xorg':
                reasons.append('unapproved_graphics_client')
    fields = gpu.get('ecc_fields', {})
    volatile = {k: v for k, v in fields.items() if k.startswith('volatile/')
                and any(s in k for s in ('uncorrectable', 'uncorrected', 'double_bit'))}
    aggregate = {k: v for k, v in fields.items() if k.startswith('aggregate/')
                 or k.startswith('aggregate_uncorrectable_')}
    if not volatile or not aggregate:
        reasons.append('ECC_visibility_unknown')
    for category, values in [('volatile_uncorrectable', volatile), ('aggregate_ECC', aggregate)]:
        for key, value in values.items():
            if str(value) in ('No', 'no'): continue
            if str(value) in ('Yes', 'yes'):
                reasons.append(category + '_nonzero'); continue
            try: number = int(str(value).strip())
            except ValueError:
                reasons.append(category + '_unparseable'); continue
            if number != 0: reasons.append(category + '_nonzero')
    return {'idle': not reasons, 'reasons': sorted(set(reasons)),
            'memory_used_MiB': used, 'GPU_utilization_percent': util}


class IdleWindows:
    def __init__(self, graphics, nonce, *, idle_seconds=600, minimum_observations=6, maximum_gap=240):
        self.graphics = graphics; self.nonce = nonce
        self.idle_seconds = idle_seconds; self.minimum_observations = minimum_observations
        self.maximum_gap = maximum_gap; self.nodes = {}; self.events = []

    def update(self, node, payload, at_monotonic, at_utc):
        previous = self.nodes.get(node, {'gpus': {}, 'status': None})
        old = previous['gpus']; current = {}
        if payload.get('status') != 'PASS':
            for index, row in old.items():
                current[index] = {**row, 'idle_since_monotonic': None, 'idle_observations': 0,
                                  'eligible': False, 'reasons': ['node_probe_failed'],
                                  'sampled_idle_seconds': 0, 'first_idle_observation_utc': None,
                                  'window_id': None,
                                  'last_observed_monotonic': at_monotonic, 'last_observed_utc': at_utc}
            if previous.get('status') != 'FAIL':
                self.events.append({'event': 'NODE_FAILED_WINDOWS_RESET', 'node': node,
                                    'at': at_utc, 'error': payload.get('error')})
            self.nodes[node] = {'status': 'FAIL', 'error': payload.get('error'), 'gpus': current,
                                'last_sample_utc': at_utc}
            return
        if previous.get('status') == 'FAIL':
            self.events.append({'event': 'NODE_CONNECTION_RECOVERED', 'node': node, 'at': at_utc})
        for gpu in payload['gpus']:
            index = str(gpu['index']); before = old.get(index)
            decision = classify(gpu, self.graphics.get(node, []))
            same_uuid = before is not None and before['uuid'] == gpu['uuid']
            acceptable_gap = same_uuid and 0 <= at_monotonic - before['last_observed_monotonic'] <= self.maximum_gap
            continuing = decision['idle'] and acceptable_gap and before.get('idle_since_monotonic') is not None
            start = before['idle_since_monotonic'] if continuing else at_monotonic if decision['idle'] else None
            count = before['idle_observations'] + 1 if continuing else 1 if decision['idle'] else 0
            elapsed = at_monotonic - start if start is not None else 0
            eligible = bool(decision['idle'] and elapsed >= self.idle_seconds and count >= self.minimum_observations)
            row = {'index': gpu['index'], 'uuid': gpu['uuid'], 'name': gpu.get('name'),
                   'idle_since_monotonic': start,
                   'first_idle_observation_utc': before['first_idle_observation_utc'] if continuing else at_utc if decision['idle'] else None,
                   'last_observed_monotonic': at_monotonic, 'last_observed_utc': at_utc,
                   'idle_observations': count, 'sampled_idle_seconds': elapsed,
                   'eligible': eligible, 'reasons': decision['reasons'],
                   'memory_used_MiB': decision['memory_used_MiB'],
                   'GPU_utilization_percent': decision['GPU_utilization_percent'],
                   'free_memory': gpu.get('free_memory'), 'processes': gpu.get('processes', [])}
            if start is not None:
                row['window_id'] = hashlib.sha256(f'{self.nonce}/{node}/{gpu["uuid"]}/{start:.9f}'.encode()).hexdigest()
            else: row['window_id'] = None
            if eligible and (before is None or not before.get('eligible') or before.get('window_id') != row['window_id']):
                self.events.append({'event': 'GPU_ELIGIBLE_AFTER_SAMPLED_IDLE_WINDOW', 'node': node,
                                    'at': at_utc, 'GPU': row})
            elif before is not None and before.get('idle_since_monotonic') is not None and not continuing:
                self.events.append({'event': 'GPU_IDLE_WINDOW_RESET', 'node': node, 'index': gpu['index'],
                  'uuid': gpu['uuid'], 'at': at_utc,
                  'reason': 'UUID_changed' if not same_uuid else 'sample_gap_exceeded240s' if not acceptable_gap else decision['reasons']})
            current[index] = row
        for index, row in old.items():
            if index not in current and row.get('idle_since_monotonic') is not None:
                self.events.append({'event': 'GPU_DISAPPEARED_WINDOW_RESET', 'node': node,
                                    'index': row['index'], 'uuid': row['uuid'], 'at': at_utc})
        self.nodes[node] = {'status': 'PASS', 'gpus': current, 'last_sample_utc': at_utc,
                            'driver': payload.get('driver')}

    def eligible(self):
        return [{'node': node, **row, 'connection': NODES[node], 'is_GPU_lease': False}
                for node, state in self.nodes.items() for row in state['gpus'].values() if row['eligible']]


def probe_node(node):
    config = NODES[node]
    if config['kind'] == 'local': command = [sys.executable, '-B', str(PROBE)]
    else:
        command = ['ssh', '-S', config['socket'], '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                   '-o', 'ConnectTimeout=5', '-o', 'ConnectionAttempts=1', '-o', 'ServerAliveInterval=5',
                   '-o', 'ServerAliveCountMax=1', config['host'], 'python3', '-B', '-']
    try:
        env = os.environ.copy(); env['CUDA_VISIBLE_DEVICES'] = ''
        result = subprocess.run(command, input=None if config['kind'] == 'local' else PROBE.read_text(),
                  capture_output=True, text=True, timeout=30, env=env)
        if result.returncode:
            return {'status': 'FAIL', 'error': (result.stderr or result.stdout).strip()[:900],
                    'probe_command_returncode': result.returncode}
        payload = json.loads(result.stdout)
        if payload.get('status') != 'PASS' or not isinstance(payload.get('gpus'), list):
            raise ValueError('Malformed node probe output')
        if len({g['index'] for g in payload['gpus']}) != len(payload['gpus']) \
           or len({g['uuid'] for g in payload['gpus']}) != len(payload['gpus']):
            raise ValueError('Duplicate device identity')
        return payload
    except Exception as error:
        return {'status': 'FAIL', 'error': repr(error)}


def acquire_lock(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    stream = (out / 'watcher.lock').open('a+')
    try: fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        stream.close(); raise
    return stream


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default=str(HERE / 'idle_watch'))
    p.add_argument('--interval', type=int, default=120)
    p.add_argument('--idle-seconds', type=int, default=600)
    p.add_argument('--maximum-gap', type=int, default=240)
    p.add_argument('--max-days', type=float, default=30)
    p.add_argument('--nodes', default=','.join(NODES))
    p.add_argument('--stop-after-proof', default='/data3/lyq/decider_component_ablations_20261201/collection/FINAL_COLLECTION_COMPLETE.json')
    args = p.parse_args()
    if args.interval < 120 or args.idle_seconds < 600 or args.maximum_gap != 240 or not 0 < args.max_days <= 30:
        raise ValueError('Monitoring limits: interval>=120s,idle>=600s,gap240s,max30days')
    nodes = args.nodes.split(',')
    if len(set(nodes)) != len(nodes) or any(n not in NODES for n in nodes): raise ValueError('Unknown/duplicate node')
    out = Path(args.out).resolve(); lock = acquire_lock(out)
    graphics, graphics_sources = approve_graphics_from_previous_audit(HERE)
    started = time.monotonic(); deadline = started + args.max_days * 86400
    nonce = hashlib.sha256((str(os.getpid()) + now()).encode()).hexdigest()
    windows = IdleWindows(graphics, nonce, idle_seconds=args.idle_seconds, maximum_gap=args.maximum_gap)
    stop = threading.Event(); received_signal = {}
    def signal_stop(number, _frame):
        received_signal['signal'] = number; stop.set()
    signal.signal(signal.SIGTERM, signal_stop); signal.signal(signal.SIGINT, signal_stop)
    proc = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
    receipt = {'at': now(), 'pid': os.getpid(), 'uid': os.getuid(), 'start_ticks': int(proc[19]),
      'authorization': 'User2026-12-02 explicitly authorized continued waiting and use after>10min idle; root approved120s probes',
      'source_sha256': {'watcher': sha(__file__), 'probe': sha(PROBE)},
      'interval_seconds': args.interval, 'minimum_sampled_idle_seconds': args.idle_seconds,
      'minimum_idle_observations': 6, 'maximum_sample_gap_seconds': args.maximum_gap,
      'deadline_seconds': args.max_days * 86400, 'deadline_utc_approx': (datetime.now().astimezone() + timedelta(days=args.max_days)).isoformat(),
      'nodes': nodes, 'connections': {n: NODES[n] for n in nodes},
      'approved_graphics': graphics, 'graphics_approval_source': graphics_sources,
      'automatic_GPU_allocation': False, 'foreign_process_mutation': False,
      'eligibility_caveat': 'Each spaced observation idle; not uninterrupted physical telemetry or a reservation. Claim-lock+fresh exact-device admission required before later launch.'}
    atomic(out / 'PROCESS.json', receipt)
    cycle = 0; result = 'STOPPED'; error = None
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes)) as pool:
            while not stop.is_set() and time.monotonic() < deadline:
                if Path(args.stop_after_proof).is_file():
                    result = 'CAMPAIGN_FINAL_PROOF_OBSERVED'; break
                cycle_started = time.monotonic(); cycle += 1
                futures = {pool.submit(probe_node, n): n for n in nodes}
                for future in concurrent.futures.as_completed(futures):
                    node = futures[future]
                    try: payload = future.result()
                    except Exception as exc: payload = {'status': 'FAIL', 'error': repr(exc)}
                    observed = time.monotonic(); observed_utc = now()
                    atomic(out / 'last_probe' / (node + '.json'), payload)
                    windows.update(node, payload, observed, observed_utc)
                while windows.events:
                    event = windows.events.pop(0)
                    with (out / 'EVENTS.jsonl').open('a') as stream:
                        stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
                eligible = windows.eligible()
                atomic(out / 'ELIGIBLE.json', {'at': now(), 'cycle': cycle,
                  'status': 'ELIGIBLE_OBSERVED' if eligible else 'NO_ELIGIBLE_GPU_YET', 'gpus': eligible,
                  'not_a_reservation': True, 'automatic_launch_callback_installed': False,
                  'require_claim_lock_and_final_admission': True})
                atomic(out / 'STATUS.json', {'at': now(), 'state': 'WAITING_SAMPLED_IDLE_WINDOWS',
                  'cycle': cycle, 'node_states': windows.nodes, 'n_eligible_GPUs': len(eligible),
                  'sampling_interval_seconds': args.interval,
                  'elapsed_seconds': time.monotonic() - started,
                  'deadline_seconds': args.max_days * 86400, 'GPU_queries_per_node_per_cycle_at_most': 1,
                  'automatic_allocation': False, 'training_restarts_or_foreign_signals': False})
                remaining = min(deadline - time.monotonic(), cycle_started + args.interval - time.monotonic())
                if remaining > 0: stop.wait(remaining)
            else:
                result = 'STOPPED_BY_SIGNAL' if stop.is_set() else 'FINITE30DAY_DEADLINE_REACHED'
            if stop.is_set(): result = 'STOPPED_BY_SIGNAL'
    except BaseException as exc:
        result = 'FAIL_PRESERVED'; error = repr(exc); raise
    finally:
        atomic(out / 'EXIT.json', {'at': now(), 'status': result, 'error': error,
                 'cycles': cycle, 'signal': received_signal.get('signal'),
                 'foreign_processes_signalled': False, 'GPU_allocations_started': False})
        lock.close()


if __name__ == '__main__':
    main()
