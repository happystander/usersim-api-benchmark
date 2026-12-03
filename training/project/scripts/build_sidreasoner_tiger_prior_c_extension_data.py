#!/usr/bin/env python3
"""Create isolated, complete author-train fourth epochs with no ranking tags."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'vendor/decider')]
from decider_usersim.amazon_natural_rerank import digest, require
from decider_usersim.sidreasoner_domain_rl_var_k_data import TrainingDataset as NoHintTrainingDataset, TRAIN_COUNTS, atomic
from decider_usersim.sidreasoner_rank_curriculum_data import TrainingDataset as ParentTrainingDataset, RankCurriculumDataset
from decider_usersim.sidreasoner_tiger_prior_c_extension_data import TrainingDataset, audit_prompt_texts, write_cache, REVISION

SOURCES = ('scripts/build_sidreasoner_tiger_prior_c_extension_data.py',
    'src/decider_usersim/sidreasoner_tiger_prior_c_extension_data.py',
    'src/decider_usersim/sidreasoner_rank_curriculum_data.py',
    'src/decider_usersim/sidreasoner_domain_rl_var_k_data.py',
    'src/decider_usersim/sidreasoner_rank_training_rerank.py',
    'src/decider_usersim/sidreasoner_tiger_candidate_score.py',
    'src/decider_usersim/amazon_natural_rerank.py')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain', choices=list(TRAIN_COUNTS), required=True)
    p.add_argument('--parent', default=str(ROOT / 'data/processed/sidreasoner_domain_rl_rank_curriculum_20261018'))
    p.add_argument('--nohint', default=str(ROOT / 'data/processed/sidreasoner_domain_rl_var_k_20261016/train'))
    p.add_argument('--out', default=str(ROOT / 'data/processed/sidreasoner_tiger_prior_c_extension_20261019'))
    p.add_argument('--model', default=str(ROOT / 'archives/l20_return_20261015/root/data/models/decider_2b_v8'))
    p.add_argument('--resume', action='store_true')
    args = p.parse_args(argv)
    pins = {name: digest(ROOT / name) for name in SOURCES}
    parent_root, out_root = Path(args.parent).resolve(), Path(args.out).resolve()
    parent = ParentTrainingDataset(parent_root / 'train' / args.domain / 'epoch3')
    nohint = NoHintTrainingDataset(Path(args.nohint).resolve() / args.domain)
    require(len(parent) == len(nohint) == TRAIN_COUNTS[args.domain], 'Full author row count changed')
    ids, evidence = {}, {}
    for split in ('validation', 'test'):
        directory = parent_root / 'eval/C' / split / args.domain
        data = RankCurriculumDataset(directory)
        ids[split] = {row['sample_id'] for row in data.records}
        evidence[split] = {'n_questions': len(data),
            'manifest_sha256': digest(directory / 'manifest.json'),
            'complete_sha256': digest(directory / 'COMPLETE'),
            'records_sha256': digest(directory / 'records.jsonl')}
    target = out_root / 'train' / args.domain / 'epoch4'
    if target.exists():
        require(args.resume and (target / 'COMPLETE').exists(), 'Refuse unrequested or partial existing cache')
        m = TrainingDataset(target).manifest
        require(m['extension_source_sha256'] == pins
            and m['source_parent_curriculum_manifest_sha256'] == digest(parent.directory / 'manifest.json')
            and m['source_parent_curriculum_complete_sha256'] == digest(parent.directory / 'COMPLETE')
            and m['extension_evaluation_evidence'] == evidence,
            'Existing extension provenance changed')
    else:
        m = write_cache(parent, nohint, target, eval_sample_ids=ids,
                        evaluation_evidence=evidence, source_sha256=pins)
    from transformers import AutoTokenizer
    model = Path(args.model).resolve()
    require({name: digest(model / name) for name in ('tokenizer.json', 'tokenizer_config.json')}
            == m['tokenizer_files_sha256'], 'Prompt audit tokenizer differs')
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    text_audit = audit_prompt_texts(TrainingDataset(target), tokenizer)
    require(pins == {name: digest(ROOT / name) for name in SOURCES}, 'Data preparation source changed during build')
    proof = {'status': 'PASS', 'extension_revision': REVISION, 'domain': args.domain,
        'n_questions': m['n_questions'], 'output': str(target), 'all_rows_once': True,
        'manifest_sha256': digest(target / 'manifest.json'), 'complete_sha256': digest(target / 'COMPLETE'),
        'mode_counts': m['mode_counts'], 'visible_rank_counts': m['visible_rank_counts'],
        'source_parent_curriculum_manifest_sha256': m['source_parent_curriculum_manifest_sha256'],
        'source_parent_curriculum_complete_sha256': m['source_parent_curriculum_complete_sha256'],
        'source_nohint_native_manifest_sha256': m['source_nohint_native_manifest_sha256'],
        'source_nohint_native_complete_sha256': m['source_nohint_native_complete_sha256'],
        'source_sha256': pins, 'evaluation_evidence': evidence,
        'evaluation_overlap_counts': m['extension_eval_overlap_counts'],
        'all_pools_order_golds_history_real_tiger_scores_preserved': True,
        'natural_sample_weight': m['natural_sample_weight'], 'injected_sample_weight': m['injected_sample_weight'],
        'full_prompt_text_audit': text_audit}
    (out_root / 'proofs').mkdir(exist_ok=True)
    atomic(out_root / 'proofs' / f'{args.domain}.json', proof)
    print(json.dumps(proof), flush=True)


if __name__ == '__main__': main()
