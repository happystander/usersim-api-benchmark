"""Run only the new experiment's meaningful CPU checks and bind final code."""
from __future__ import annotations

import json
import subprocess

import amazon_rerank_campaign_common as c
import run_amazon_sasrec_decider_rerank_v2 as campaign

TESTS = ('tests/test_amazon_sasrec_rerank_v2_data.py', 'tests/test_amazon_sasrec_v2.py',
         'tests/test_amazon_natural_rerank.py', 'tests/test_amazon_rerank_v2_report.py',
         'tests/test_amazon_sasrec_rerank_v2_campaign.py',
         'tests/test_amazon_sasrec_rerank_v2_smoke_resume.py')


def main():
    c.OUT.mkdir(parents=True, exist_ok=True)
    c.require(not (c.OUT / 'plan.json').exists(), 'CPU checks cannot rewrite evidence of a frozen campaign')
    sources = {str(c.ROOT / name): c.digest(c.ROOT / name) for name in campaign.source_names()}
    tests = {str(c.ROOT / name): c.digest(c.ROOT / name) for name in TESTS}
    command = [str(c.PYTHON), '-m', 'pytest', '-q', *TESTS]
    env = c.environment(); env['CUDA_VISIBLE_DEVICES'] = ''
    with (c.OUT / 'cpu_checks.log').open('w') as log:
        result = subprocess.run(command, cwd=c.ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, check=False)
    c.verify_files(sources); c.verify_files(tests)
    receipt = {'status': 'PASS' if result.returncode == 0 else 'FAIL', 'time': c.now(),
               'returncode': result.returncode, 'command': command, 'cuda_visible_devices': '',
               'source_sha256': sources, 'test_sha256': tests, 'log_sha256': c.digest(c.OUT / 'cpu_checks.log')}
    c.atomic_json(c.OUT / 'cpu_checks.json', receipt)
    print(json.dumps({'status': receipt['status'], 'log': str(c.OUT / 'cpu_checks.log')}))
    c.require(result.returncode == 0, 'New experiment CPU checks failed; inspect the preserved log')


if __name__ == '__main__':
    main()
