#!/usr/bin/env python3
"""Validate every teacher input with the production renderer, using CPUs only."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import difflib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import unicodedata

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
sys.dont_write_bytecode = True

import collect_qwen35_option_probabilities as collector

TOKENIZER = None


def text_differences(original, normalized):
    changes = []
    matcher = difflib.SequenceMatcher(None, original, normalized, autojunk=False)
    for operation, a, b, c, d in matcher.get_opcodes():
        if operation == 'equal':
            continue
        before, after = original[a:b], normalized[c:d]
        changes.append({
            'operation': operation,
            'original_offset': [a, b], 'normalized_offset': [c, d],
            'original': before, 'normalized': after,
            'original_codepoints': [f'U+{ord(x):04X} {unicodedata.name(x, "UNNAMED")}' for x in before],
            'normalized_codepoints': [f'U+{ord(x):04X} {unicodedata.name(x, "UNNAMED")}' for x in after],
            'original_utf8_hex': before.encode().hex(),
            'normalized_utf8_hex': after.encode().hex(),
            'context': original[max(0, a - 70):b + 70],
        })
    return changes


def check_row(entry):
    index, row = entry
    result = {
        'index_zero_based': index, 'line_one_based': index + 1,
        'sample_id': row['sample_id'], 'domain': row.get('domain', 'unknown'),
    }
    try:
        prompt, choice_ids, n_tokens = collector.render(row, TOKENIZER)
        normalizer = TOKENIZER.backend_tokenizer.normalizer
        normalized = normalizer.normalize_str(prompt) if normalizer else prompt
        result.update({'status': 'PASS', 'prompt_tokens': n_tokens,
                       'normalized_text_differs': normalized != prompt})
        if normalized != prompt:
            original_ids = TOKENIZER.encode(prompt, add_special_tokens=False)
            normalized_ids = TOKENIZER.encode(normalized, add_special_tokens=False)
            decoded = TOKENIZER.decode(original_ids, skip_special_tokens=False,
                                       clean_up_tokenization_spaces=False)
            collector.require(original_ids == normalized_ids,
                              'Normalization changed effective token IDs')
            collector.require(decoded == normalized,
                              'Independent normalized roundtrip failed')
            result['normalization_detail'] = {
                'native_prompt_sha256': collector.text_hash(row['prompt']),
                'teacher_prompt_sha256': collector.text_hash(prompt),
                'normalized_teacher_prompt_sha256': collector.text_hash(normalized),
                'original_length': len(prompt), 'normalized_length': len(normalized),
                'unicode_nfc_matches_tokenizer_normalization':
                    unicodedata.normalize('NFC', prompt) == normalized,
                'normalized_token_ids_unchanged': original_ids == normalized_ids,
                'normalized_roundtrip_pass': decoded == normalized,
                'native_differences': text_differences(
                    row['prompt'], normalizer.normalize_str(row['prompt'])),
                'teacher_differences': text_differences(prompt, normalized),
            }
        result['option_token_ids'] = choice_ids
    except Exception as exc:
        result.update({'status': 'FAIL', 'error_type': type(exc).__name__, 'error': str(exc)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--workers', default=8, type=int)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.out.exists():
        parser.error('--out must be a new report path')

    from transformers import AutoTokenizer
    global TOKENIZER
    TOKENIZER = AutoTokenizer.from_pretrained(str(args.model.resolve()), local_files_only=True)
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    input_sha = collector.digest(args.input)
    tokenizer_files = {
        name: collector.digest(args.model / name)
        for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')
        if (args.model / name).exists()
    }
    normalizer = TOKENIZER.backend_tokenizer.normalizer
    report = {
        'status': 'RUNNING', 'started_at': started_at,
        'source_input': str(args.input.resolve()), 'source_input_sha256': input_sha,
        'input_sha256': input_sha,
        'collector_source': str(Path(collector.__file__).resolve()),
        'collector_source_sha256': collector.digest(Path(collector.__file__)),
        'preflight_script_sha256': collector.digest(Path(__file__)),
        'model': str(args.model.resolve()), 'tokenizer_class': type(TOKENIZER).__name__,
        'tokenizer_files_sha256': tokenizer_files,
        'tokenizer_normalizer': json.loads(normalizer.__getstate__()) if normalizer else None,
        'runtime': {name: importlib.metadata.version(name) for name in ('transformers', 'tokenizers')},
        'cpu_workers': args.workers, 'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
        'protocol': collector.PROTOCOL,
        'checks': ['source JSONL completeness, sample ID uniqueness and input hashes',
                   'production render for every row, including normalized text roundtrip',
                   'exact single-token option letters and distinct option token IDs',
                   'prompt tokens + analysis budget + 32 <= max_model_len',
                   'unchanged effective token IDs for every normalization-affected row'],
    }
    checked = 0
    domains = Counter()
    normalization_domains = Counter()
    maxima = {}
    maximum = None
    affected = []
    errors = []
    option_counts = Counter()
    fatal = None
    try:
        with multiprocessing.get_context('fork').Pool(args.workers) as pool:
            for result in pool.imap_unordered(check_row, collector.source_rows(args.input), chunksize=16):
                checked += 1
                domains[result['domain']] += 1
                if result['status'] != 'PASS':
                    errors.append(result)
                else:
                    domain = result['domain']
                    option_counts[len(result['option_token_ids'])] += 1
                    if domain not in maxima or result['prompt_tokens'] > maxima[domain]['prompt_tokens']:
                        maxima[domain] = {k: result[k] for k in ('index_zero_based', 'sample_id', 'prompt_tokens')}
                    if maximum is None or result['prompt_tokens'] > maximum['prompt_tokens']:
                        maximum = {k: result[k] for k in ('index_zero_based', 'sample_id', 'domain', 'prompt_tokens')}
                    if result['normalized_text_differs']:
                        normalization_domains[domain] += 1
                        affected.append(result)
                if checked % 5000 == 0:
                    print(json.dumps({'checked': checked, 'errors': len(errors),
                                      'elapsed_seconds': round(time.monotonic() - started, 2)}), flush=True)
    except Exception as exc:
        fatal = {'error_type': type(exc).__name__, 'error': str(exc)}

    source_unchanged = collector.digest(args.input) == input_sha
    report.update({
        'status': 'PASS' if not errors and fatal is None and source_unchanged else 'FAIL',
        'completed_at': datetime.now(timezone.utc).isoformat(),
        'elapsed_seconds': round(time.monotonic() - started, 3),
        'n_records': checked, 'n_records_checked': checked, 'domain_counts': dict(domains),
        'n_errors': len(errors), 'errors': sorted(errors, key=lambda x: x['index_zero_based']),
        'fatal_error': fatal, 'source_input_unchanged': source_unchanged,
        'max_prompt_tokens': maximum['prompt_tokens'] if maximum else None,
        'maximum_prompt_record': maximum, 'domain_maximum_prompt_records': maxima,
        'maximum_budget_used': maximum['prompt_tokens'] + collector.PROTOCOL['analysis_max_tokens'] + 32 if maximum else None,
        'n_normalization_affected_records': len(affected),
        'NFC_changed_count': len(affected),
        'NFC_changed_indices': sorted(x['index_zero_based'] for x in affected),
        'min_option_count': min(option_counts) if option_counts else None,
        'max_option_count': max(option_counts) if option_counts else None,
        'option_count_distribution': dict(sorted(option_counts.items())),
        'normalization_affected_domain_counts': dict(normalization_domains),
        'normalization_affected_records': sorted(affected, key=lambda x: x['index_zero_based']),
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    collector.atomic_json(args.out, report)
    print(json.dumps({k: report[k] for k in ('status', 'n_records_checked', 'n_errors',
                                           'max_prompt_tokens', 'maximum_budget_used',
                                           'n_normalization_affected_records', 'elapsed_seconds')},
                     ensure_ascii=False), flush=True)
    print(str(args.out.resolve()), flush=True)
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
