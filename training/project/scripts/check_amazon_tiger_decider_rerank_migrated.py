"""Bind complete CPU pytest collection to the final migrated source closure."""
from __future__ import annotations
from pathlib import Path
import subprocess

import amazon_tiger_migrated_campaign_common as c
import run_amazon_tiger_decider_rerank_migrated as campaign


def collect_tests(root=None):
    root = Path(root) if root is not None else c.ROOT
    tests = sorted((root / 'tests').glob('test_amazon_tiger*.py'))
    native = root / 'tests/test_amazon_natural_rerank.py'
    required = {'test_amazon_tiger.py', 'test_amazon_tiger_semantics.py', 'test_amazon_tiger_campaign.py',
        'test_amazon_tiger_rerank.py', 'test_amazon_tiger_world_size_migration.py',
        'test_amazon_tiger_migrated_campaign.py'}
    c.require(required <= {path.name for path in tests} and native.is_file(),
              'Core, semantic, natural-pool, original and migrated controller tests are all mandatory')
    return [*tests, native]


def main():
    c.OUT.mkdir(parents=True, exist_ok=True)
    tests = collect_tests()
    sources = {str(c.ROOT / name): c.digest(c.ROOT / name) for name in campaign.source_names()}
    test_pins = {str(path): c.digest(path) for path in tests}
    command = [str(c.PYTHON), '-B', '-m', 'pytest', '-q', *[str(path.relative_to(c.ROOT)) for path in tests]]
    with (c.OUT / 'cpu_checks.log').open('w') as log:
        completed = subprocess.run(command, cwd=c.ROOT, env=c.environment(cpu=True),
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    changed = [name for name, sha in {**sources, **test_pins}.items() if c.digest(name) != sha]
    checks = {'status': 'PASS' if completed.returncode == 0 and not changed else 'FAIL', 'time': c.now(),
        'returncode': completed.returncode, 'command': command, 'source_sha256': sources, 'test_sha256': test_pins,
        'log_sha256': c.digest(c.OUT / 'cpu_checks.log'), 'cuda_visible_devices': '',
        'source_or_test_changed_while_running': changed, 'physical_devices': [], 'gpu_started': False}
    c.atomic_json(c.OUT / 'cpu_checks.json', checks)
    c.require(checks['status'] == 'PASS', 'Final migrated CPU checks failed; inspect cpu_checks.log')
    print({'status': 'PASS', 'test_files': len(tests), 'source_files': len(sources)})


if __name__ == '__main__': main()
