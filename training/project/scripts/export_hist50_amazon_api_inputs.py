#!/usr/bin/env python3
"""Export exact visible Amazon hist50 contexts for an unspecified rating API, offline.

This does not load model weights, read credentials, or contact a provider.
Only requests.jsonl state/instructions/criteria are intended as decision input;
labels.jsonl stays local for later scoring. Transport and model selection belong
to a separate caller.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/processed/decider_rating_ood_hist50_capped10k_8k_v1'
CACHE_SHA256 = '80817a949031ed7c416e365190d8810fe5667fd6045fbd2b3a4a6e88ff0563e8'
DOMAINS = {'amazon_movies': 3510, 'amazon_books': 2985}
RATINGS = [1, 2, 3, 4, 5]
TARGET_FIELDS = {'item_id', 'title', 'categories', 'attributes'}
HISTORY_FIELDS = TARGET_FIELDS | {'timestamp', 'rating'}
ATTRIBUTE_FIELDS = {'main_category', 'directors', 'starring', 'studio', 'authors'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def native_question_suffix(question):
    return ('\n\nQuestion: ' + question + '\nOptions:'
            + ''.join(f'\n({chr(65 + index)}) {rating}' for index, rating in enumerate(RATINGS))
            + '\nAnswer: (')


def inspect_context(context, metadata):
    """Parse existing visible JSON lines to prove temporal and label isolation."""
    lines = context.split('\n')
    require(len(lines) >= 53 and lines[0] == 'Context:' and lines[1].startswith('Target item: ')
            and lines[2] == "User's prior interactions (oldest to newest):", 'Unexpected native context structure')
    target = json.loads(lines[1][len('Target item: '):])
    require(isinstance(target, dict) and set(target) == TARGET_FIELDS, 'Target contains unexpected fields or a rating/review')
    require(target['item_id'] == metadata['target']['item_id'] and target['title'] == metadata['target']['title']
            and target['categories'] == metadata['target_categories_rendered']
            and target['attributes'] == metadata['target_attributes_rendered'], 'Decoded target differs from frozen visible target')
    require(set(target['attributes']) <= ATTRIBUTE_FIELDS, 'Unexpected target attributes')
    history = [json.loads(line) for line in lines[3:]]
    require(len(history) == metadata['history_kept_count'] and len(history) >= 50
            and metadata['history_original_count'] >= len(history), 'Visible history count differs or is below 50')
    for event in history:
        require(isinstance(event, dict) and set(event) == HISTORY_FIELDS, 'Historical event has extra fields or is incomplete')
        require(isinstance(event['attributes'], dict) and set(event['attributes']) <= ATTRIBUTE_FIELDS,
                'Historical event contains nonstatic attributes')
        require(event['rating'] in RATINGS, 'Historical rating is outside the fixed five options')
        require(event['timestamp'] < metadata['target']['timestamp'], 'History includes target-time or future information')
    times = [event['timestamp'] for event in history]
    require(times == sorted(times) and times[0] == metadata['earliest_retained_timestamp']
            and times[-1] == metadata['latest_history_timestamp'], 'History chronology or retained endpoints changed')
    return {'original_count': metadata['history_original_count'], 'visible_count': len(history),
            'earliest_retained_timestamp': times[0], 'latest_history_timestamp': times[-1],
            'target_timestamp': metadata['target']['timestamp']}


def make_request(row, ids, tokenizer, question, suffix_ids):
    """Never uses row gold or answer_index; every input comes from frozen tokens."""
    require(row['domain'] in DOMAINS and row['rating_values'] == RATINGS, 'Unexpected domain or rating scale')
    require(ids[-len(suffix_ids):] == suffix_ids, 'Native question/options/empty answer slot differ')
    context_ids = ids[:-len(suffix_ids)]
    context = tokenizer.decode(context_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    require(tokenizer.encode(context, add_special_tokens=False) == context_ids,
            'Context cannot be decoded and re-encoded without changing native tokens')
    evidence = inspect_context(context, row['metadata'])
    question_options = native_question_suffix(question).removesuffix('\nAnswer: (')
    decision = {'state': context, 'instructions': question, 'criteria': {str(value): str(value) for value in RATINGS}}
    return {'schema_version': 1, 'id': row['id'], 'index': row['index'], 'domain': row['domain'],
            'user_id': row['user_id'], **decision, 'rating_values': RATINGS,
            'source_input_ids_sha256': row['metadata']['input_ids_sha256'],
            'native_n_tokens': len(ids), 'context_n_tokens': len(context_ids),
            'state_sha256': text_sha256(context), 'input_sha256': json_hash(decision),
            'history_kept_count': evidence['visible_count'], 'history_evidence': evidence,
            'native_question_options_text': question_options}


def make_label(row):
    require(row['answer_index'] in range(5) and row['gold_rating'] == RATINGS[row['answer_index']],
            'Ground truth and canonical rating option disagree')
    return {'id': row['id'], 'index': row['index'], 'domain': row['domain'], 'user_id': row['user_id'],
            'gold_rating': row['gold_rating'], 'answer_index': row['answer_index'], 'rating_values': RATINGS}


def export(cache_path, tokenizer_path, output):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    sys.path.insert(0, str(ROOT / 'scripts'))
    from transformers import AutoTokenizer
    from evaluate_decider_rating_ood import QUESTION, RatingCache

    require(sha256(cache_path / 'manifest.json') == CACHE_SHA256, 'Export requires the existing fixed hist50 cache')
    require(not output.exists(), 'Output already exists; refusing to replace any export')
    require(all(protected != output and protected not in output.parents
                for protected in (cache_path, tokenizer_path)), 'Export must be outside source cache and tokenizer')
    cache = RatingCache(cache_path, verify=True)
    temporary = output.with_name(output.name + f'.tmp.{os.getpid()}')
    require(not temporary.exists(), 'Temporary output already exists')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary.mkdir()
    try:
        for name, expected in cache.manifest['tokenizer_files_sha256'].items():
            require(sha256(tokenizer_path / name) == expected, 'Tokenizer differs from the frozen native inputs')
        for name, expected in cache.manifest['source_sha256'].items():
            require(sha256(ROOT / name) == expected, 'Native prompt implementation differs from frozen cache')
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
        suffix_ids = tokenizer.encode(native_question_suffix(QUESTION), add_special_tokens=False)
        domains = {domain: {'n_questions': 0, 'class_counts': Counter(), 'minimum_visible_history': None,
                            'maximum_visible_history': None, 'total_visible_history': 0,
                            'minimum_native_tokens': None, 'maximum_native_tokens': None,
                            'total_native_tokens': 0} for domain in DOMAINS}
        seen_ids = set(); identities = []; n = 0
        with (temporary / 'requests.jsonl').open('w') as requests, (temporary / 'labels.jsonl').open('w') as labels:
            for index in range(len(cache)):
                row = cache.row(index)
                if row['domain'] not in DOMAINS:
                    continue
                expected_domain = 'amazon_movies' if n < DOMAINS['amazon_movies'] else 'amazon_books'
                require(index == n and row['domain'] == expected_domain, 'Movies/Books source ordering differs from the fixed cohort')
                require(row['id'] not in seen_ids, 'Duplicate source example identity')
                seen_ids.add(row['id'])
                ids = cache.item(index)['ids']  # Recomputes each frozen native input hash.
                request = make_request(row, ids, tokenizer, QUESTION, suffix_ids)
                label = make_label(row)
                requests.write(json.dumps(request, ensure_ascii=False, allow_nan=False) + '\n')
                labels.write(json.dumps(label, ensure_ascii=False, allow_nan=False) + '\n')
                identities.append([index, row['id'], row['domain'], row['user_id']])
                stats = domains[row['domain']]; stats['n_questions'] += 1; stats['class_counts'][str(row['gold_rating'])] += 1
                count = request['history_evidence']['visible_count']
                for prefix, value in [('visible_history', count), ('native_tokens', len(ids))]:
                    low, high = 'minimum_' + prefix, 'maximum_' + prefix
                    stats[low] = value if stats[low] is None else min(stats[low], value)
                    stats[high] = value if stats[high] is None else max(stats[high], value)
                    stats['total_' + prefix] += value
                n += 1
                if n % 500 == 0:
                    print(json.dumps({'event': 'export_progress', 'n_questions': n}), flush=True)
            requests.flush(); os.fsync(requests.fileno()); labels.flush(); os.fsync(labels.fileno())
        for domain, expected_n in DOMAINS.items():
            stats = domains[domain]
            require(stats['n_questions'] == expected_n and stats['class_counts'] == {str(r): expected_n // 5 for r in RATINGS},
                    'Export count or per-domain balance differs from the existing Amazon cohort')
        require(n == sum(DOMAINS.values()), 'Unexpected Amazon total')
        sources = (Path(__file__).resolve(), ROOT / 'scripts/evaluate_decider_rating_ood.py',
                   ROOT / 'scripts/evaluate_decider_benchmarks.py', ROOT / 'vendor/decider/decider/prompt.py')
        manifest = {'schema_version': 1, 'created_at': datetime.now().astimezone().isoformat(), 'status': 'PASS',
                    'n_questions': n, 'domains': domains, 'source_cache': str(cache_path),
                    'cache_manifest_sha256': CACHE_SHA256, 'cache_complete_sha256': sha256(cache_path / 'COMPLETE'),
                    'tokenizer': str(tokenizer_path), 'tokenizer_files_sha256': cache.manifest['tokenizer_files_sha256'],
                    'source_files_sha256': {str(path): sha256(path) for path in sources},
                    'ordered_identity_sha256': json_hash(identities),
                    'protocol': {'provider': 'transport-neutral native choice decision fields',
                        'provider_payload_fields': ['state', 'instructions', 'criteria'],
                        'provider_payload_note': 'Only these three fields form the decision input; all other request fields are local provenance',
                        'context': 'Exact frozen native context; decode/encode token identity checked for every row',
                        'question_and_options': 'Instructions are the exact original question; ordered criteria keys and values are the original five numeric option strings',
                        'native_wrapper_change': 'Question/Options/letter labels become structured choice fields; the empty Decider answer slot is omitted',
                        'added_generation_instruction': None,
                        'response_contract': {'type': 'native choice among the five numeric rating strings', 'allowed_values': RATINGS},
                        'labels': 'labels.jsonl only; do not send this file to a provider',
                        'probability_output': 'No probabilities are fabricated or consumed during export; caller validates the provider response',
                        'provider_context_limit_verified': False,
                        'selection': 'Movies 3510 first, then Books 2985; original cache order/index/IDs; Google omitted',
                        'history': 'No row added, removed or rewritten; original static-content clipping preserved',
                        'leakage_guard': 'Decoded target strictly limited to item_id/title/categories/attributes; no target rating/review',
                        'provider_wrapper': 'Structured native choice transport can use these fields; no request has been sent'},
                    'audit': {'rows_token_identity_checked': n, 'rows_context_roundtrip_checked': n,
                              'rows_visible_history_and_temporal_structure_checked': n,
                              'rows_target_field_whitelist_checked': n, 'model_weights_loaded': False,
                              'credentials_accessed': False, 'network_calls': False, 'gpu_used': False},
                    'files': {name: {'bytes': (temporary / name).stat().st_size, 'sha256': sha256(temporary / name), 'n_rows': n}
                              for name in ('requests.jsonl', 'labels.jsonl')}}
        write_json(temporary / 'manifest.json', manifest)
        write_json(temporary / 'COMPLETE', {'status': 'PASS', 'n_questions': n, 'manifest_sha256': sha256(temporary / 'manifest.json')})
        os.rename(temporary, output)
        print(json.dumps({'event': 'export_complete', 'output': str(output), 'n_questions': n,
                          'manifest_sha256': sha256(output / 'manifest.json')}), flush=True)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    finally:
        cache.handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--tokenizer', type=Path, default=ROOT / 'data/models/decider_2b_v8')
    parser.add_argument('--out', type=Path, default=ROOT / 'data/processed/hist50_amazon_api_inputs_v1')
    args = parser.parse_args()
    export(args.cache.resolve(), args.tokenizer.resolve(), args.out.resolve())


if __name__ == '__main__':
    main()
