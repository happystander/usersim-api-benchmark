#!/usr/bin/env python3
"""Run the actual CPU checks and bind their result to all executable sources."""
import os
import subprocess

from run_decider_amazon_candidate_campaign import OUT, PYTHON, ROOT, SOURCE_NAMES, common, now, require

TESTS = (
    'test_build_decider_amazon_sasrec_candidates', 'test_amazon_sasrec',
    'test_amazon_candidate_rl', 'test_amazon_candidate_epoch_ood',
    'test_amazon_candidate_evaluation', 'test_amazon_candidate_campaign',
    'test_amazon_candidate_campaign_report',
)
FIXTURES = ('test_usersim_ood4_rl_pair_report', 'test_decider_joint_epoch_ood',
            'test_decider_stage3_ood_report', 'test_decider_step3000_hist50_ood_report')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = {str(ROOT / name): common.digest(ROOT / name) for name in SOURCE_NAMES}
    tests = {str(ROOT / 'tests' / (name + '.py')): common.digest(ROOT / 'tests' / (name + '.py')) for name in (*TESTS, *FIXTURES)}
    command = [str(PYTHON), '-m', 'unittest', *TESTS]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', PYTHONPATH=':'.join(map(str, (ROOT / 'tests', ROOT / 'scripts', ROOT / 'src', ROOT / 'vendor/decider'))))
    with (OUT / 'cpu_checks.log').open('w') as log:
        result = subprocess.run(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT)
    require(result.returncode == 0, 'CPU checks failed; inspect cpu_checks.log')
    require(sources == {str(ROOT / name): common.digest(ROOT / name) for name in SOURCE_NAMES},
            'Sources changed during the CPU checks')
    require(all(common.digest(path) == value for path, value in tests.items()), 'Tests changed during CPU checks')
    common.atomic_json(OUT / 'cpu_checks.json', {'status': 'PASS', 'time': now(), 'command': command,
                       'source_sha256': sources, 'test_sha256': tests,
                       'log_sha256': common.digest(OUT / 'cpu_checks.log'), 'cuda_visible_devices': ''})
    print((OUT / 'cpu_checks.log').read_text().strip())


if __name__ == '__main__':
    main()
