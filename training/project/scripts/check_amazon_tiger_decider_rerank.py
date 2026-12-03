"""Run the real CPU tests and bind them to the TIGER runtime source closure."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import amazon_tiger_campaign_common as c
import run_amazon_tiger_decider_rerank as campaign


def main():
    c.OUT.mkdir(parents=True, exist_ok=True)
    tests = sorted((c.ROOT / 'tests').glob('test_amazon_tiger*.py'))
    c.require(len(tests) >= 4, 'Core, embedding, evaluation and controller tests are all required')
    # The core uses pytest fixtures/functions; the other files use unittest.
    # Pytest collects both, whereas unittest discovery silently skips the core.
    command = [str(c.PYTHON), '-m', 'pytest', '-q', *[str(path.relative_to(c.ROOT)) for path in tests]]
    env = c.environment()
    env['CUDA_VISIBLE_DEVICES'] = ''
    with (c.OUT / 'cpu_checks.log').open('w') as log:
        completed = subprocess.run(command, cwd=c.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    checks = {'status': 'PASS' if completed.returncode == 0 else 'FAIL', 'time': c.now(),
              'returncode': completed.returncode, 'command': command,
              'source_sha256': {str(c.ROOT / name): c.digest(c.ROOT / name) for name in campaign.source_names()},
              'test_sha256': {str(path): c.digest(path) for path in tests},
              'log_sha256': c.digest(c.OUT / 'cpu_checks.log'), 'cuda_visible_devices': ''}
    c.atomic_json(c.OUT / 'cpu_checks.json', checks)
    c.require(checks['status'] == 'PASS', 'TIGER CPU checks failed; read cpu_checks.log')
    print({'status': 'PASS', 'test_files': len(tests), 'source_files': len(checks['source_sha256'])})


if __name__ == '__main__':
    main()
