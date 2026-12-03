#!/usr/bin/env python3
"""Freeze GT-independent K~Uniform{8,...,14} over author-train TIGER Top-14."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
from decider_usersim.amazon_natural_rerank import digest, require, require_gt_free
from decider_usersim.sidreasoner_rerank import project_query
from decider_usersim.sidreasoner_domain_rl_var_k_data import TRAIN_COUNTS, TrainingDataset, rows, write_training_cache


def read(path):
    return json.loads(Path(path).read_text())


def sealed(directory, manifest_name):
    directory = Path(directory).resolve()
    marker = read(directory / 'COMPLETE')
    manifest = read(directory / manifest_name)
    require(marker['status'] == manifest['status'] == 'PASS', 'Incomplete input corpus or ranking')
    if 'manifest_sha256' in marker:
        require(digest(directory / manifest_name) == marker['manifest_sha256'], 'Input manifest SHA changed')
    for name, expected in marker.get('files_sha256', {}).items():
        path = (directory / name).resolve()
        require(path.is_relative_to(directory) and digest(path) == expected, 'Sealed input file changed')
    return manifest, marker


def validated_inputs(data, rankings, domain, *, tiger_finished=None):
    """Validate portable content identities, never trust a historical path alone."""
    data, rankings = Path(data).resolve(), Path(rankings).resolve()
    manifest, marker = sealed(data, 'manifest.json')
    require(manifest['schema'] == 'sidreasoner_tiger_data_v1' and manifest['domain'] == domain
            and domain in TRAIN_COUNTS and manifest['counts']['train'] == TRAIN_COUNTS[domain]
            and manifest['author_sids_unchanged'] and manifest['split_rows_unchanged']
            and manifest['max_history'] == 10 and manifest['smoke'] is False,
            'Expected the complete unchanged official author train split')
    for name in ('train.jsonl', 'queries_train.jsonl', 'catalog.json'):
        require(digest(data / name) == manifest['files'][name]['sha256'] == marker['files_sha256'][name]
                and (data / name).stat().st_size == manifest['files'][name]['bytes'],
                'Author train input or catalog changed')
    rank_manifest, rank_marker = sealed(rankings.parent, 'ranking_manifest.json')
    require(rankings.name == 'predictions.jsonl'
            and set(rank_marker['files_sha256']) == {'run_config.json', 'ranking_manifest.json', 'predictions.jsonl'}
            and rank_manifest['schema'] == 'sidreasoner_tiger_rank_v1'
            and rank_manifest['split'] == 'train' and rank_manifest['domain'] == domain
            and rank_manifest['n_questions'] == rank_marker['n_questions'] == TRAIN_COUNTS[domain]
            and rank_manifest['metric_supervision_not_read'] is True
            and rank_manifest['gt_injection'] is False and rank_manifest['seen_filter'] is False
            and rank_manifest['full_catalog'] is True and rank_manifest['smoke'] is False
            and rank_manifest['k'] == rank_manifest['beam_size'] == 14
            and rank_manifest['length_penalty'] == 0.0
            and rank_manifest['queries_sha256'] == digest(data / 'queries_train.jsonl')
            and rank_manifest['predictions_sha256'] == digest(rankings),
            'Only finished GT-blind natural Top-14 train rankings may feed variable-K RL')
    identity = rank_manifest['data_identity']
    require(identity['manifest_sha256'] == digest(data / 'manifest.json')
            and identity['complete_sha256'] == digest(data / 'COMPLETE')
            and identity['files_sha256'] == marker['files_sha256'],
            'TIGER ranking was generated for a different normalized author corpus')
    checkpoint = rank_manifest['checkpoint']
    require(checkpoint['config']['data_identity'] == identity
            and checkpoint['config']['test_used_for_selection'] is False
            and checkpoint['config']['smoke'] is False
            and checkpoint['config']['domain'] == domain
            and checkpoint['config']['source_sha256'] == rank_manifest['source_sha256'],
            'TIGER checkpoint identity or model-selection protocol changed')
    # Explicit override supports transporting the exact sealed inputs to L20.
    finished_path = Path(tiger_finished) if tiger_finished else Path(checkpoint['config']['out']) / 'FINISHED.json'
    finished = read(finished_path)
    require(finished['status'] == 'PASS' and finished['test_used_for_selection'] is False
            and finished['best_checkpoint_complete_sha256'] == checkpoint['complete_sha256']
            and rank_manifest.get('source_tiger_finished_sha256', digest(finished_path)) == digest(finished_path),
            'Train ranking does not bind the completed validation-best TIGER')
    run_config = read(rankings.parent / 'run_config.json')
    require(all(rank_manifest.get(key) == value for key, value in run_config.items() if key != 'schema'),
            'Sealed ranking manifest differs from its run configuration')
    raw, queries, ranked = list(rows(data / 'train.jsonl')), list(rows(data / 'queries_train.jsonl')), list(rows(rankings))
    require(len(raw) == len(queries) == len(ranked) == TRAIN_COUNTS[domain], 'Missing or extra training rows')
    for index, (row, query, prediction) in enumerate(zip(raw, queries, ranked)):
        require_gt_free(prediction)
        require(project_query(row) == query
                and row['sample_id'] == f'{domain}:train:{index:08d}'
                and prediction['index'] == index
                and all(prediction.get(key) == value for key, value in query.items())
                and prediction['checkpoint_sha256'] == checkpoint['files_sha256']['model.pt'],
                'Train query identity, history, order or TIGER checkpoint changed')
    paths = {'author_train': data / 'train.jsonl', 'author_train_queries': data / 'queries_train.jsonl',
             'catalog': data / 'catalog.json', 'author_data_manifest': data / 'manifest.json',
             'author_data_complete': data / 'COMPLETE', 'natural_train_predictions': rankings,
             'natural_train_rank_manifest': rankings.parent / 'ranking_manifest.json',
             'natural_train_run_config': rankings.parent / 'run_config.json',
             'natural_train_complete': rankings.parent / 'COMPLETE', 'tiger_finished': finished_path}
    evidence = {key: digest(path) for key, path in paths.items()}
    for name in ('scripts/build_sidreasoner_domain_rl_var_k_cache.py',
                 'src/decider_usersim/sidreasoner_domain_rl_var_k_data.py',
                 'src/decider_usersim/sidreasoner_var_k_rerank.py',
                 'src/decider_usersim/sidreasoner_rerank.py',
                 'src/decider_usersim/amazon_natural_rerank.py', 'vendor/decider/decider/prompt.py'):
        evidence['source:' + name] = digest(ROOT / name)
    return raw, ranked, read(data / 'catalog.json'), evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('domain', 'data', 'rankings', 'model', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--tiger-finished')
    parser.add_argument('--seed', type=int, default=20261016)
    parser.add_argument('--resume', action='store_true', help='Reuse only a sealed cache with identical evidence')
    args = parser.parse_args(argv)
    raw, ranked, catalog, evidence = validated_inputs(args.data, args.rankings, args.domain,
                                                     tiger_finished=args.tiger_finished)
    model = Path(args.model).resolve()
    pins = {name: digest(model / name) for name in ('tokenizer.json', 'tokenizer_config.json')}
    out = Path(args.out).resolve()
    if out.exists():
        require(args.resume, 'Existing output requires --resume')
        dataset = TrainingDataset(out)
        result = dataset.manifest
        require(result['source_evidence_sha256'] == evidence and result['tokenizer_files_sha256'] == pins
                and result['permutation_seed'] == args.seed and result['domain'] == args.domain
                and result['n_questions'] == TRAIN_COUNTS[args.domain],
                'Completed training cache binds different source, seed or tokenizer evidence')
    else:
        from transformers import AutoTokenizer
        result = write_training_cache(raw, ranked, catalog,
            AutoTokenizer.from_pretrained(model, local_files_only=True), out,
            domain=args.domain, seed=args.seed, evidence=evidence, tokenizer_pins=pins)
    print(json.dumps({'status': 'PASS', 'domain': args.domain, 'n_questions': result['n_questions'],
                      'gt_injected_count': result['gt_injected_count'], 'out': str(out)}), flush=True)


if __name__ == '__main__':
    main()
