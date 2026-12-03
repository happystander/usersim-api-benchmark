"""Run the paired zero-shot comparison on GPUs 0/7, then render its report."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/zeroshot_validation_8192_step1856'
LOGS = ROOT / 'logs/runs'


def status(name, **fields):
    value = {'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'), **fields}
    path = OUT / name
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def main():
    def stop(signum, frame):
        raise SystemExit(f'Stopped by signal {signum}')
    signal.signal(signal.SIGTERM, stop)
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with (OUT / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / 'COMPLETE.json').exists():
            print('Comparison already complete.', flush=True)
            return
        processes, handles = [], []
        try:
            for shard, gpu in enumerate((0, 7)):
                env = {**os.environ, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
                       'CUDA_VISIBLE_DEVICES': str(gpu), 'HF_HUB_OFFLINE': '1',
                       'TRANSFORMERS_OFFLINE': '1', 'OMP_NUM_THREADS': '2',
                       'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}
                log = (LOGS / f'zeroshot_validation_shard_{shard:02d}.log').open('a')
                handles.append(log)
                cmd = [sys.executable, '-u', 'scripts/evaluate_zeroshot_validation.py',
                       '--shard-index', str(shard), '--num-shards', '2',
                       '--device', 'cuda:0', '--batch-size', '1', '--memory-cap-gib', '1.7']
                processes.append(subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL,
                                                  stdout=log, stderr=subprocess.STDOUT))
            status('RUNNING.json', supervisor_pid=os.getpid(),
                   workers=[{'pid': p.pid, 'gpu': gpu} for p, gpu in zip(processes, (0, 7))])
            while any(p.poll() is None for p in processes):
                failures = [p.returncode for p in processes if p.returncode not in (None, 0)]
                if failures:
                    raise RuntimeError(f'Zero-shot worker failed: {failures}; see shard logs.')
                time.sleep(5)
            if any(p.returncode for p in processes):
                raise RuntimeError(f'Zero-shot worker exit codes: {[p.returncode for p in processes]}')
            subprocess.run([sys.executable, '-u', 'scripts/evaluate_zeroshot_validation.py', '--merge'],
                           check=True, stdin=subprocess.DEVNULL)
            status('COMPLETE.json', report=str(OUT / 'comparison.md'))
            (OUT / 'FAILED.json').unlink(missing_ok=True)
        except BaseException as exc:
            status('FAILED.json', error=str(exc), worker_exit_codes=[p.poll() for p in processes])
            raise
        finally:
            for p in processes:
                if p.poll() is None:
                    p.terminate()
            for p in processes:
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    p.kill(); p.wait()
            for log in handles:
                log.close()
            (OUT / 'RUNNING.json').unlink(missing_ok=True)


if __name__ == '__main__':
    main()
