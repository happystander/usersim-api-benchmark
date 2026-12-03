#!/usr/bin/env python3
"""Build all three training epochs and six natural eval variants for one domain."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/decider'), str(ROOT / 'scripts')]
from decider_usersim.amazon_natural_rerank import NaturalRerankDataset, digest, require
from decider_usersim.sidreasoner_domain_rl_rank_data import TrainingDataset as RankedTrain
from decider_usersim.sidreasoner_domain_rl_var_k_data import TrainingDataset as NoHintTrain, TRAIN_COUNTS, atomic, rows
from decider_usersim.sidreasoner_rank_hint import RankHintDataset
from decider_usersim.sidreasoner_rank_curriculum_data import (DEFAULT_SEED, MODES, RATIOS,
    TrainingDataset, RankCurriculumDataset, write_cache)

SOURCE_FILES = ('scripts/build_sidreasoner_rank_curriculum_cache.py',
    'src/decider_usersim/sidreasoner_rank_curriculum_data.py',
    'src/decider_usersim/sidreasoner_domain_rl_rank_data.py',
    'src/decider_usersim/sidreasoner_domain_rl_var_k_data.py',
    'src/decider_usersim/sidreasoner_rank_hint.py',
    'src/decider_usersim/sidreasoner_rank_training_rerank.py',
    'src/decider_usersim/sidreasoner_var_k_rerank.py',
    'src/decider_usersim/sidreasoner_rerank.py',
    'src/decider_usersim/sidreasoner_tiger_candidate_score.py',
    'src/decider_usersim/amazon_natural_rerank.py',
    'vendor/decider/decider/prompt.py')


def author_inputs(path, split, source):
    m, seal = [json.loads((path / name).read_text()) for name in ('manifest.json', 'COMPLETE')]
    require(m['schema'] == 'sidreasoner_tiger_data_v1' and m['status'] == seal['status'] == 'PASS'
            and seal['manifest_sha256'] == digest(path / 'manifest.json') and m['split_rows_unchanged']
            and m['author_sids_unchanged'] and not m['smoke'] and m['counts'][split] == len(source), 'Author split differs')
    for name in ('queries_' + split + '.jsonl', 'catalog.json'):
        spec = m['files'][name]
        require(digest(path / name) == seal['files_sha256'][name] == spec['sha256']
                and (path / name).stat().st_size == spec['bytes'], 'Author query/catalog hash changed')
    if split == 'train':
        evidence = source.manifest['source_evidence_sha256']
        require(evidence['author_train_queries'] == digest(path / 'queries_train.jsonl')
                and evidence['catalog'] == digest(path / 'catalog.json')
                and evidence['author_data_complete'] == digest(path / 'COMPLETE'), 'Train input provenance differs')
    else:
        evidence = source.manifest['author_evidence_sha256']
        require(evidence['queries_' + split + '.jsonl'] == digest(path / ('queries_' + split + '.jsonl'))
                and evidence['catalog.json'] == digest(path / 'catalog.json')
                and evidence['COMPLETE'] == digest(path / 'COMPLETE'), 'Eval input provenance differs')
    return list(rows(path / ('queries_' + split + '.jsonl'))), json.loads((path / 'catalog.json').read_text())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain', required=True, choices=list(TRAIN_COUNTS))
    p.add_argument('--out', required=True); p.add_argument('--proof', required=True)
    p.add_argument('--seed', type=int, default=DEFAULT_SEED)
    p.add_argument('--model', default=str(ROOT / 'archives/l20_return_20261015/root/data/models/decider_2b_v8'))
    p.add_argument('--resume', action='store_true')
    args = p.parse_args(argv)
    out = Path(args.out).resolve(); domain = args.domain
    source_sha256 = {name: digest(ROOT / name) for name in SOURCE_FILES}
    model = Path(args.model).resolve()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    pins = {name: digest(model / name) for name in ('tokenizer.json', 'tokenizer_config.json')}
    author = ROOT / 'data/processed/sidreasoner_tiger_20261015' / domain
    result = {'status': 'PASS', 'domain': domain, 'source_sha256': source_sha256, 'train': {}, 'eval': {}}
    def build(ranked, nohint, split, *, epoch=0, mode=None):
        require(pins == ranked.manifest['tokenizer_files_sha256'] == nohint.manifest['tokenizer_files_sha256'], 'Pinned tokenizer differs')
        require((ranked.manifest['source_original_manifest_sha256'] if split == 'train' else ranked.manifest['baseline_native_manifest_sha256'])
                == digest(nohint.directory / 'manifest.json'), 'Paired source provenance differs')
        target = out / 'train' / domain / f'epoch{epoch}' if split == 'train' else out / 'eval' / mode / split / domain
        queries, catalog = author_inputs(author, split, ranked)
        if target.exists():
            require(args.resume and (target / 'COMPLETE').exists(), 'Refuse partial or unrequested existing output')
            m = (TrainingDataset if split == 'train' else RankCurriculumDataset)(target).manifest
            require(m['curriculum_source_sha256'] == source_sha256 and m['rank_hint_seed'] == args.seed
                    and m['source_rank_native_manifest_sha256'] == digest(ranked.directory / 'manifest.json')
                    and m['source_nohint_native_manifest_sha256'] == digest(nohint.directory / 'manifest.json'), 'Prepared output source changed')
        else:
            m = write_cache(ranked, nohint, queries, catalog, tokenizer, target,
                epoch=epoch, mode=mode, seed=args.seed, source_sha256=source_sha256)
        proof = {'path': str(target.relative_to(out)), 'n_questions': m['n_questions'],
            'manifest_sha256': digest(target / 'manifest.json'), 'complete_sha256': digest(target / 'COMPLETE'),
            'mode_counts': m['mode_counts'], 'visible_rank_counts': m['visible_rank_counts']}
        if split == 'train': proof['labels_sha256'] = digest(target / 'labels.jsonl')
        print(json.dumps({'state': 'cache_complete', 'domain': domain, **proof}), flush=True)
        return proof
    ranked = RankedTrain(ROOT / 'data/processed/sidreasoner_domain_rl_rank_3ep_20261016/train' / domain)
    nohint = NoHintTrain(ROOT / 'data/processed/sidreasoner_domain_rl_var_k_20261016/train' / domain)
    for epoch in RATIOS: result['train'][str(epoch)] = build(ranked, nohint, 'train', epoch=epoch)
    del ranked, nohint
    for split in ('validation', 'test'):
        ranked = RankHintDataset(ROOT / 'data/processed/sidreasoner_rank_hint_20261016' / split / domain)
        nohint = NaturalRerankDataset(ROOT / 'data/processed/sidreasoner_domain_rl_var_k_20261016/validation' / domain
            if split == 'validation' else ROOT / 'runs/sidreasoner_tiger_decider_20261015/native/test' / domain)
        result['eval'][split] = {mode: build(ranked, nohint, split, mode=mode) for mode in MODES}
    for name, sha in source_sha256.items(): require(digest(ROOT / name) == sha, 'Builder source changed while running')
    atomic(args.proof, result)
    print(json.dumps({'state': 'domain_complete', **result}), flush=True)


if __name__ == '__main__': main()
