#!/usr/bin/env python3
"""Append real within-pool TIGER ranks while retaining exact old train choices."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/decider'), str(ROOT / 'scripts')]
from decider_usersim.amazon_natural_rerank import digest, require
from decider_usersim.sidreasoner_domain_rl_rank_data import (
    SCHEMA, TRAIN_COUNTS, TrainingDataset, OriginalTrainingDataset, rows, write_training_cache,
)
from decider_usersim.sidreasoner_tiger_candidate_score import SCORE_SCHEMA, RANK_SIGNAL_SOURCE
from decider_usersim.sidreasoner_rerank import project_query
from score_sidreasoner_domain_rl_rank_candidates import read_seal

SOURCE_FILES = ('scripts/build_sidreasoner_domain_rl_rank_cache.py',
    'scripts/score_sidreasoner_domain_rl_rank_candidates.py',
    'src/decider_usersim/sidreasoner_domain_rl_rank_data.py',
    'src/decider_usersim/sidreasoner_rank_training_rerank.py',
    'src/decider_usersim/sidreasoner_tiger_candidate_score.py',
    'src/decider_usersim/sidreasoner_domain_rl_var_k_data.py',
    'src/decider_usersim/sidreasoner_var_k_rerank.py',
    'src/decider_usersim/sidreasoner_rerank.py',
    'src/decider_usersim/sidreasoner_tiger.py',
    'src/decider_usersim/amazon_natural_rerank.py',
    'vendor/decider/decider/prompt.py')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'source-cache', 'scores', 'model', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    data, source, scores, model, out = map(lambda path: Path(path).resolve(),
        (args.data, args.source_cache, args.scores, args.model, args.out))
    original = OriginalTrainingDataset(source)
    domain = original.manifest['domain']
    author, _ = read_seal(data)
    require(author['domain'] == domain and author['counts']['train'] == len(original) == TRAIN_COUNTS[domain]
            and author['max_history'] == 10 and author['split_rows_unchanged'] is True,
            'Wrong or incomplete author training corpus')
    score, _ = read_seal(scores, 'score_manifest.json')
    require(score['schema'] == SCORE_SCHEMA and score['domain'] == domain
            and score['n_questions'] == len(original)
            and score['rank_signal_source'] == RANK_SIGNAL_SOURCE
            and score['metric_supervision_not_parsed'] is True
            and score['full_vocabulary_softmax'] is True and score['includes_eos'] is True
            and score['length_normalization'] is False
            and score['source_cache_manifest_sha256'] == digest(source / 'manifest.json')
            and score['source_cache_complete_sha256'] == digest(source / 'COMPLETE')
            and score['source_records_sha256'] == digest(source / 'records.jsonl')
            and score['queries_sha256'] == digest(data / 'queries_train.jsonl')
            and score['catalog_sha256'] == digest(data / 'catalog.json')
            and score['predictions_sha256'] == digest(scores / 'predictions.jsonl')
            and score['beam_score_max_abs_error'] < 2e-4,
            'True candidate scoring evidence does not bind these exact choices')
    for name, expected in score['source_sha256'].items():
        require(digest(ROOT / name) == expected, 'Scoring source changed after evidence freeze')
    evidence = {'score_manifest_sha256': digest(scores / 'score_manifest.json'),
        'score_complete_sha256': digest(scores / 'COMPLETE'),
        'score_predictions_sha256': digest(scores / 'predictions.jsonl'),
        'checkpoint_complete_sha256': score['checkpoint_complete_sha256'],
        'checkpoint_model_sha256': score['checkpoint_model_sha256']}
    sources = {name: digest(ROOT / name) for name in SOURCE_FILES}
    tokenizer_pins = {name: digest(model / name) for name in ('tokenizer.json', 'tokenizer_config.json')}
    require(tokenizer_pins == original.manifest['tokenizer_files_sha256'], 'Tokenizer changed')
    if out.exists():
        require(args.resume, 'Existing output requires --resume')
        result = TrainingDataset(out).manifest
        require(result['score_evidence_sha256'] == evidence and result['rank_source_sha256'] == sources
                and result['source_original_complete_sha256'] == digest(source / 'COMPLETE'),
                'Existing rank cache binds different inputs or source')
    else:
        from transformers import AutoTokenizer
        query_rows = list(rows(data / 'queries_train.jsonl'))
        raw_rows = list(rows(data / 'train.jsonl'))
        require(len(query_rows) == len(raw_rows) == len(original)
                and all(project_query(raw) == query for raw, query in zip(raw_rows, query_rows)),
                'GT-free training queries differ from their original official rows')
        result = write_training_cache(original, query_rows, json.loads((data / 'catalog.json').read_text()),
            rows(scores / 'predictions.jsonl'), AutoTokenizer.from_pretrained(model, local_files_only=True),
            out, score_evidence=evidence, source_evidence=sources)
    print(json.dumps({'status': 'PASS', 'schema': SCHEMA, 'domain': domain,
        'n_questions': result['n_questions'], 'k_counts': result['k_counts'],
        'injected_target_tiger_rank_counts': result['injected_target_tiger_rank_counts'],
        'manifest_sha256': digest(out / 'manifest.json'), 'out': str(out)}), flush=True)


if __name__ == '__main__': main()
