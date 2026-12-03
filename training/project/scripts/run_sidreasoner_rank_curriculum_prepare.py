#!/usr/bin/env python3
"""CPU-only frozen preprocessing controller for the three-domain curriculum."""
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
from decider_usersim.sidreasoner_domain_rl_var_k_data import TRAIN_COUNTS, atomic
from decider_usersim.sidreasoner_rank_curriculum_data import DEFAULT_SEED, RATIOS, TrainingDataset
from build_sidreasoner_rank_curriculum_cache import SOURCE_FILES

OUT = ROOT / 'runs/sidreasoner_domain_rl_rank_curriculum_20261018'
DATA = ROOT / 'data/processed/sidreasoner_domain_rl_rank_curriculum_20261018'
OLD = ROOT / 'runs/sidreasoner_domain_rl_rank_3ep_20261016'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ('prepare_logs', 'prepare_domains'): (OUT / name).mkdir(exist_ok=True)
    names = (*SOURCE_FILES, 'scripts/run_sidreasoner_rank_curriculum_prepare.py')
    sources = {name: digest(ROOT / name) for name in names}
    plan = {'schema': 'sidreasoner_rank_curriculum_prepare_v1', 'cpu_only': True,
        'seed': DEFAULT_SEED, 'ratios': RATIOS, 'counts': TRAIN_COUNTS, 'source_sha256': sources}
    plan_path = OUT / 'prepare_plan.json'
    # JSON roundtrip normalizes integer epoch keys before frozen-plan comparison.
    plan = json.loads(json.dumps(plan))
    if plan_path.exists(): require(json.loads(plan_path.read_text()) == plan, 'Frozen prepare plan changed')
    else: atomic(plan_path, plan)
    children = {}; finished = {}; started = time.time()
    try:
        for domain in TRAIN_COUNTS:
            command = [str(ROOT / '.venv-decider/bin/python'), '-B', str(ROOT / 'scripts/build_sidreasoner_rank_curriculum_cache.py'),
                '--domain', domain, '--out', str(DATA), '--proof', str(OUT / 'prepare_domains' / (domain + '.json')), '--resume']
            env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false')
            log = (OUT / 'prepare_logs' / (domain + '.log')).open('ab')
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            log.close(); children[domain] = child
        while len(finished) < len(TRAIN_COUNTS):
            for domain, child in children.items():
                if domain in finished or child.poll() is None: continue
                require(child.returncode == 0, f'Curriculum cache builder failed: {domain} rc={child.returncode}')
                finished[domain] = json.loads((OUT / 'prepare_domains' / (domain + '.json')).read_text())
                require(finished[domain]['status'] == 'PASS', 'Domain proof did not pass')
            atomic(OUT / 'prepare_status.json', {'state': 'running', 'finished': list(finished),
                'builder_pids': {d: p.pid for d, p in children.items()}, 'elapsed_seconds': time.time() - started})
            if len(finished) < len(TRAIN_COUNTS): time.sleep(5)
        for name, expected in sources.items(): require(digest(ROOT / name) == expected, 'Frozen prepare source changed')
        old_policy = json.loads((OLD / 'weighting_policy.json').read_text())
        policy = {key: old_policy[key] for key in ('sample_weighting', 'natural_weight', 'injected_weight',
            'normalization', 'objective_revision', 'loss_formula', 'weight_formula', 'weight_source', 'weighted_terms',
            'validation_test_weighting', 'not_derived_from', 'rendered_in_prompt', 'injection_flag_allowed_use')}
        policy.update(schema='sidreasoner_domain_rl_rank_curriculum_weighting_policy_v1', status='PASS',
            source_weighting_policy_sha256=digest(OLD / 'weighting_policy.json'),
            curriculum_revision='rank_hint_abc_curriculum_v1', curriculum_schedule=RATIOS,
            partial_rank_keep_probability=.5, primary_eval_variant='C', n_questions=sum(TRAIN_COUNTS.values()),
            all_official_train_rows_preserved=True, source_sha256=sources, domains={})
        for domain, count in TRAIN_COUNTS.items():
            detail = {'n_questions': count, 'epochs': {}}
            for epoch in RATIOS:
                path = DATA / 'train' / domain / f'epoch{epoch}'
                dataset = TrainingDataset(path); natural = sum(not r['gt_injected'] for r in dataset.rows)
                injected = len(dataset) - natural
                detail['n_natural'] = natural; detail['n_injected'] = injected
                detail['sum_weights_full_epoch'] = natural + .1 * injected
                detail['epochs'][str(epoch)] = {'train_manifest_sha256': digest(path / 'manifest.json'),
                    'train_complete_sha256': digest(path / 'COMPLETE'), 'labels_sha256': digest(path / 'labels.jsonl'),
                    'n_questions': len(dataset), 'n_natural': natural, 'n_injected': injected,
                    'sum_weights_full_epoch': natural + .1 * injected}
            require(natural == old_policy['domains'][domain]['n_natural'] and injected == old_policy['domains'][domain]['n_injected'],
                'Curriculum changed natural/injected sample counts')
            policy['domains'][domain] = detail
        atomic(OUT / 'weighting_policy.json', policy)
        atomic(OUT / 'curriculum_policy.json', {'schema': 'sidreasoner_rank_curriculum_policy_v1', 'status': 'PASS',
            'curriculum_revision': 'rank_hint_abc_curriculum_v1', 'seed': DEFAULT_SEED, 'schedule': RATIOS,
            'partial_rank_keep_probability': .5, 'mask_sampling': 'independent_per_candidate_no_rejection',
            'mode_assignment': 'exact_largest_remainder_seeded_sample_id_hash_order',
            'primary_eval_variant': 'C', 'fixed_eval_mask_epoch': 0, 'source_sha256': sources})
        result = {'schema': 'sidreasoner_rank_curriculum_training_prepared_v1', 'status': 'PASS',
            'n_questions': sum(TRAIN_COUNTS.values()), 'train_epoch_questions': 3 * sum(TRAIN_COUNTS.values()),
            'domains': finished, 'source_sha256': sources, 'prepare_plan_sha256': digest(plan_path),
            'weighting_policy_sha256': digest(OUT / 'weighting_policy.json'),
            'curriculum_policy_sha256': digest(OUT / 'curriculum_policy.json'),
            'elapsed_seconds': time.time() - started}
        atomic(OUT / 'TRAIN_PREPARED.json', result)
        atomic(OUT / 'prepare_status.json', {'state': 'complete', **result})
        print(json.dumps(result), flush=True)
    except Exception as error:
        atomic(OUT / 'prepare_status.json', {'state': 'failed', 'error': repr(error), 'finished': list(finished)})
        for child in children.values():
            if child.poll() is None: child.terminate()
        raise


if __name__ == '__main__': main()
