#!/usr/bin/env python3
"""Wait for frozen CPU likelihood jobs, build all rank-aware training caches."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from decider_usersim.amazon_natural_rerank import digest, require
from decider_usersim.sidreasoner_domain_rl_rank_data import TRAIN_COUNTS, TrainingDataset, atomic
from build_sidreasoner_domain_rl_rank_cache import SOURCE_FILES
from score_sidreasoner_domain_rl_rank_candidates import read_seal

OUT = ROOT / 'runs/sidreasoner_domain_rl_rank_3ep_20261016'
DATA = ROOT / 'data/processed/sidreasoner_domain_rl_rank_3ep_20261016/train'
MODEL = ROOT / 'archives/l20_return_20261015/root/data/models/decider_2b_v8'


def live(proof):
    try:
        now = Path(f'/proc/{proof["pid"]}/stat').read_text().split(') ', 1)[1].split()
        old = proof['proc_stat'].split(') ', 1)[1].split()
        return now[0] != 'Z' and now[19] == old[19]
    except FileNotFoundError:
        return False


def main():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / 'prepare_logs').mkdir(exist_ok=True)
    (OUT / 'prepare_domains').mkdir(exist_ok=True)
    names = (*SOURCE_FILES, 'scripts/run_sidreasoner_domain_rl_rank_prepare.py')
    sources = {name: digest(ROOT / name) for name in names}
    plan = {'schema': 'sidreasoner_domain_rl_rank_prepare_v5', 'source_sha256': sources,
            'counts': TRAIN_COUNTS, 'cpu_only': True, 'model': str(MODEL)}
    plan_path = OUT / 'prepare_plan.json'
    if plan_path.exists(): require(json.loads(plan_path.read_text()) == plan, 'Prepare plan changed')
    else: atomic(plan_path, plan)
    children = {}; finished = {}; started = time.time()
    try:
        while len(finished) < len(TRAIN_COUNTS):
            for domain in TRAIN_COUNTS:
                if domain in finished: continue
                score = OUT / 'candidate_scores/train' / domain
                target = DATA / domain
                if domain not in children:
                    if not (score / 'COMPLETE').exists():
                        proof = json.loads((OUT / 'score_launches' / (domain + '.json')).read_text())
                        require(live(proof), 'Scoring process exited without completion: ' + domain)
                        continue
                    read_seal(score, 'score_manifest.json')
                    args = [str(ROOT / '.venv-decider/bin/python'), '-B',
                        str(ROOT / 'scripts/build_sidreasoner_domain_rl_rank_cache.py'),
                        '--data', str(ROOT / 'data/processed/sidreasoner_tiger_20261015' / domain),
                        '--source-cache', str(ROOT / 'data/processed/sidreasoner_domain_rl_var_k_20261016/train' / domain),
                        '--scores', str(score), '--model', str(MODEL), '--out', str(target)]
                    if (target / 'COMPLETE').exists(): args.append('--resume')
                    env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4',
                        MKL_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false')
                    log = (OUT / 'prepare_logs' / ('build_' + domain + '.log')).open('ab')
                    process = subprocess.Popen(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                    log.close(); children[domain] = process
                child = children[domain]
                if child.poll() is None: continue
                require(child.returncode == 0, f'Rank cache builder failed: {domain} exit={child.returncode}')
                dataset = TrainingDataset(target)
                require(len(dataset) == TRAIN_COUNTS[domain], 'Missing official train rows')
                finished[domain] = {'n_questions': len(dataset), 'train_manifest_sha256': digest(target / 'manifest.json'),
                    'train_complete_sha256': digest(target / 'COMPLETE'),
                    'score_manifest_sha256': digest(score / 'score_manifest.json'),
                    'score_complete_sha256': digest(score / 'COMPLETE'),
                    'k_counts': dataset.manifest['k_counts'],
                    'injected_target_tiger_rank_counts': dataset.manifest['injected_target_tiger_rank_counts']}
                atomic(OUT / 'prepare_domains' / (domain + '.json'), finished[domain])
            atomic(OUT / 'prepare_status.json', {'state': 'running', 'finished': list(finished),
                'builder_pids': {domain: process.pid for domain, process in children.items()},
                'elapsed_seconds': time.time() - started})
            if len(finished) < len(TRAIN_COUNTS): time.sleep(5)
        for name, expected in sources.items(): require(digest(ROOT / name) == expected, 'Frozen prepare source changed')
        result = {'status': 'PASS', 'schema': 'sidreasoner_domain_rl_rank_training_prepared_v5',
            'n_questions': sum(TRAIN_COUNTS.values()), 'domains': finished,
            'source_sha256': sources, 'prepare_plan_sha256': digest(plan_path),
            'elapsed_seconds': time.time() - started}
        atomic(OUT / 'TRAIN_PREPARED.json', result)
        atomic(OUT / 'prepare_status.json', {'state': 'complete', **result})
        print(json.dumps(result), flush=True)
    except Exception as error:
        atomic(OUT / 'prepare_status.json', {'state': 'failed', 'error': repr(error), 'finished': list(finished)})
        raise


if __name__ == '__main__': main()
