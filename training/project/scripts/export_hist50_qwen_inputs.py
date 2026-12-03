#!/usr/bin/env python3
"""CPU-only, lossless hist50 context export for two local Qwen generators.

Labels remain a separate local file. Both models always use the same two-stage
analysis-then-constrained-rating protocol; this script does not run inference.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from export_hist50_amazon_api_inputs import (
    CACHE, CACHE_SHA256, RATINGS, inspect_context, json_hash, make_label,
    native_question_suffix, require, sha256, text_sha256, write_json,
)

DOMAINS = {'amazon_movies': 3510, 'amazon_books': 2985,
           'google_local_2021_new_york': 10000}
MODELS = {
    'qwen25_7b_instruct': Path('/data1/public/models/Qwen2.5-7B-Instruct'),
    'qwen3_8b_base': Path('/data1/public/models/Qwen3-8B-Base'),
}
MAX_MODEL_LEN = 16384
ANALYSIS_MAX_TOKENS = 512
RATING_MAX_TOKENS = 32
FINAL_PREFIX = '\n\nFinal rating: '
RATING_CHOICES = [f'<rating>{value}</rating>' for value in RATINGS]
SYSTEM = "Predict a user's rating using only their prior interactions and the target item's information."
ANALYSIS_INSTRUCTION = (
    'First provide a brief analysis of the user\'s preferences and how the target item fits them. '
    'Aim for no more than 256 tokens. Only provide the analysis now; do not output a final rating. '
    'A separate continuation will ask for the final rating.'
)
PROVENANCE_FIELDS = (
    'schema_version', 'index', 'id', 'domain', 'user_id', 'rating_values',
    'source_input_ids_sha256', 'state_sha256', 'native_n_tokens',
    'context_n_tokens', 'history_kept_count',
)


def make_request(row, ids, tokenizer, question, suffix_ids):
    """Input is derived only from frozen token IDs, never the row's gold."""
    require(row['domain'] in DOMAINS and row['rating_values'] == RATINGS,
            'Unexpected domain or rating support')
    require(ids[-len(suffix_ids):] == suffix_ids, 'Native question/options/slot changed')
    context_ids = ids[:-len(suffix_ids)]
    state = tokenizer.decode(context_ids, skip_special_tokens=False,
                             clean_up_tokenization_spaces=False)
    require(tokenizer.encode(state, add_special_tokens=False) == context_ids,
            'Native context decode/encode roundtrip changed token IDs')
    evidence = inspect_context(state, row['metadata'])
    return {
        'schema_version': 1, 'index': row['index'], 'id': row['id'],
        'domain': row['domain'], 'user_id': row['user_id'],
        'state': state, 'instructions': question, 'rating_values': RATINGS,
        'source_input_ids_sha256': row['metadata']['input_ids_sha256'],
        'state_sha256': text_sha256(state), 'native_n_tokens': len(ids),
        'context_n_tokens': len(context_ids),
        'history_kept_count': evidence['visible_count'], 'history_evidence': evidence,
    }


def render_prompt(request, tokenizer, model_key):
    """Fixed prompt adapters. Model keys, never labels, select the wrapper."""
    require(model_key in MODELS, 'Unknown model adapter')
    require(request['rating_values'] == RATINGS, 'Unexpected rating support')
    require(text_sha256(request['state']) == request['state_sha256'], 'State hash mismatch')
    body = (request['state'] + '\n\nQuestion: ' + request['instructions']
            + '\nAllowed ratings: 1, 2, 3, 4, 5.\n\n' + ANALYSIS_INSTRUCTION)
    if model_key == 'qwen25_7b_instruct':
        require(bool(tokenizer.chat_template), 'Qwen2.5 Instruct requires its local chat template')
        prompt = tokenizer.apply_chat_template(
            [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': body}],
            tokenize=False, add_generation_prompt=True)
    else:
        # This Base tokenizer ships a chat template, but Base is not an
        # instruction/thinking model. Use plain continuation deliberately.
        prompt = SYSTEM + '\n\n' + body + '\n\nAnalysis:\n'
    require(request['state'] in prompt, 'Prompt adapter changed or removed visible context')
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    require(tokenizer.decode(ids, skip_special_tokens=False,
                             clean_up_tokenization_spaces=False) == prompt,
            'Qwen prompt is not text-lossless under its local tokenizer')
    prefix_tokens = len(tokenizer.encode(FINAL_PREFIX, add_special_tokens=False))
    # A fixed extra two-token margin covers token boundaries between pieces;
    # runner also checks the fully concatenated stage-two prompt at execution.
    budget = len(ids) + ANALYSIS_MAX_TOKENS + prefix_tokens + RATING_MAX_TOKENS + 2
    require(budget <= MAX_MODEL_LEN,
            f'{model_key} index {request["index"]} exceeds {MAX_MODEL_LEN}: {budget}; no truncation allowed')
    return {**{key: request[key] for key in PROVENANCE_FIELDS},
            'model_key': model_key, 'prompt': prompt, 'prompt_sha256': text_sha256(prompt),
            'prompt_n_tokens': len(ids), 'max_total_token_budget': budget,
            'final_rating_prefix': FINAL_PREFIX, 'rating_choices': RATING_CHOICES}


def token_stats(lengths):
    values = sorted(lengths)
    return {'minimum': values[0], 'maximum': values[-1],
            'mean': sum(values) / len(values),
            'median': values[len(values) // 2],
            'p95': values[int((len(values) - 1) * .95)]}


def export(cache_path, native_tokenizer_path, model_paths, output, inventory_path):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    from transformers import AutoTokenizer
    import transformers
    import tokenizers as tokenizers_package
    from evaluate_decider_rating_ood import QUESTION, RatingCache

    require(sha256(cache_path / 'manifest.json') == CACHE_SHA256, 'Frozen cache SHA mismatch')
    inventory_sha = sha256(inventory_path)
    inventory = json.loads(inventory_path.read_text())
    require(inventory['status'] == 'PASS' and set(inventory['models']) == set(model_paths),
            'Model inventory is incomplete')
    require(not output.exists(), 'Refusing to overwrite an existing export')
    for protected in [cache_path, native_tokenizer_path, *model_paths.values()]:
        require(output != protected and protected not in output.parents, 'Output must not modify sources')
    cache = RatingCache(cache_path, verify=True)
    source_paths = {
        Path(__file__).resolve(), ROOT / 'scripts/export_hist50_amazon_api_inputs.py',
        ROOT / 'scripts/evaluate_decider_rating_ood.py',
        ROOT / 'scripts/evaluate_decider_benchmarks.py', ROOT / 'vendor/decider/decider/prompt.py',
    }
    for name, expected in cache.manifest['source_sha256'].items():
        path = ROOT / name
        require(sha256(path) == expected, f'Frozen native implementation changed: {name}')
        source_paths.add(path)
    for name, expected in cache.manifest['tokenizer_files_sha256'].items():
        require(sha256(native_tokenizer_path / name) == expected, f'Native tokenizer changed: {name}')
    source_hashes = {str(p): sha256(p) for p in sorted(source_paths)}
    native_tokenizer = AutoTokenizer.from_pretrained(str(native_tokenizer_path), local_files_only=True)
    suffix_ids = native_tokenizer.encode(native_question_suffix(QUESTION), add_special_tokens=False)
    tokenizers = {}; models = {}
    for key, path in model_paths.items():
        sealed = inventory['models'][key]
        require(Path(sealed['path']).resolve() == path, 'Inventory model path differs')
        for name, stat in sealed['files_stat'].items():
            current = (path / name).stat()
            require(current.st_size == stat['size'] and current.st_mtime_ns == stat['mtime_ns'],
                    f'Inventory model file stat changed: {key}/{name}')
        tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        tokenizers[key] = tok
        names = ['config.json', 'tokenizer_config.json', 'tokenizer.json', 'merges.txt', 'vocab.json']
        config = json.loads((path / 'config.json').read_text())
        require(config['max_position_embeddings'] >= MAX_MODEL_LEN, 'Local model context window too small')
        require(all((path / name).is_file() for name in names), 'Local tokenizer file missing')
        models[key] = {
            'model_path': str(path), 'request_file': key + '_requests.jsonl',
            'wrapper': 'native_chat_template' if key == 'qwen25_7b_instruct' else 'plain_completion',
            'chat_template_present': bool(tok.chat_template),
            'chat_template_used': key == 'qwen25_7b_instruct', 'thinking_mode_enabled': False,
            'tokenizer_files_sha256': {name: sha256(path / name) for name in names},
            'model_files_sha256': sealed['files_sha256'],
            'model_max_position_embeddings': config['max_position_embeddings'],
            'max_model_len': MAX_MODEL_LEN, 'n_questions': 0,
        }
        require(all(models[key]['tokenizer_files_sha256'][name] == sealed['files_sha256'][name]
                    for name in names), 'Tokenizer differs from model inventory')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f'.tmp.{os.getpid()}')
    require(not temporary.exists(), 'Temporary export exists')
    temporary.mkdir()
    files = ['requests.jsonl', 'labels.jsonl'] + [v['request_file'] for v in models.values()]
    handles = {}
    try:
        handles = {name: (temporary / name).open('w', encoding='utf-8') for name in files}
        identities = []; seen = set(); lengths = {k: [] for k in models}
        stats = {k: {'n_questions': 0, 'class_counts': Counter(), 'history_kept_counts': [],
                     'native_lengths': []} for k in DOMAINS}
        require(len(cache) == sum(DOMAINS.values()), 'Unexpected frozen cohort size')
        cumulative = []; offset = 0
        for domain, count in DOMAINS.items():
            cumulative.append((offset, offset + count, domain)); offset += count
        for index in range(len(cache)):
            row = cache.row(index)
            expected_domain = next(domain for low, high, domain in cumulative if low <= index < high)
            require(row['index'] == index and row['domain'] == expected_domain, 'Source order changed')
            require(row['id'] not in seen, 'Duplicate source ID')
            seen.add(row['id'])
            ids = cache.item(index)['ids']  # independently rehashes actual native IDs
            request = make_request(row, ids, native_tokenizer, QUESTION, suffix_ids)
            label = make_label(row)
            handles['requests.jsonl'].write(json.dumps(request, ensure_ascii=False, allow_nan=False) + '\n')
            handles['labels.jsonl'].write(json.dumps(label, ensure_ascii=False, allow_nan=False) + '\n')
            for key, tok in tokenizers.items():
                rendered = render_prompt(request, tok, key)
                handles[models[key]['request_file']].write(json.dumps(rendered, ensure_ascii=False, allow_nan=False) + '\n')
                lengths[key].append(rendered['prompt_n_tokens'])
                models[key]['n_questions'] += 1
            identities.append([index, row['id'], row['domain'], row['user_id']])
            s = stats[row['domain']]; s['n_questions'] += 1
            s['class_counts'][str(label['gold_rating'])] += 1
            s['history_kept_counts'].append(request['history_kept_count']); s['native_lengths'].append(len(ids))
            if (index + 1) % 500 == 0:
                print(json.dumps({'event': 'export_progress', 'n_questions': index + 1,
                                  'max_prompt_tokens': {k: max(v) for k, v in lengths.items()}}), flush=True)
        for handle in handles.values():
            handle.flush(); os.fsync(handle.fileno()); handle.close()
        for domain, expected in DOMAINS.items():
            s = stats[domain]
            require(s['n_questions'] == expected and s['class_counts'] == {str(v): expected // 5 for v in RATINGS},
                    f'Frozen domain balance/count differs: {domain}')
            s['visible_history'] = token_stats(s.pop('history_kept_counts'))
            s['native_n_tokens'] = token_stats(s.pop('native_lengths'))
        for key in models:
            models[key]['prompt_n_tokens'] = token_stats(lengths[key])
            models[key]['final_prefix_n_tokens'] = len(tokenizers[key].encode(FINAL_PREFIX, add_special_tokens=False))
            models[key]['maximum_total_token_budget'] = (max(lengths[key]) + ANALYSIS_MAX_TOKENS
                + models[key]['final_prefix_n_tokens'] + RATING_MAX_TOKENS + 2)
        require(all(sha256(Path(p)) == h for p, h in source_hashes.items()), 'Source changed during export')
        require(sha256(inventory_path) == inventory_sha, 'Model inventory changed during export')
        for key, spec in models.items():
            require(all(sha256(model_paths[key] / n) == h for n, h in spec['tokenizer_files_sha256'].items()),
                    'Qwen tokenizer changed during export')
            for name, stat in inventory['models'][key]['files_stat'].items():
                current = (model_paths[key] / name).stat()
                require(current.st_size == stat['size'] and current.st_mtime_ns == stat['mtime_ns'],
                        'Model inventory file stat changed during export')
        n = len(cache)
        manifest = {
            'schema_version': 1, 'status': 'PASS', 'created_at': datetime.now().astimezone().isoformat(),
            'n_questions': n, 'domains': stats, 'rating_values': RATINGS, 'models': models,
            'source_cache': str(cache_path), 'cache_manifest_sha256': CACHE_SHA256,
            'cache_complete_sha256': sha256(cache_path / 'COMPLETE'),
            'native_tokenizer': str(native_tokenizer_path),
            'native_tokenizer_files_sha256': cache.manifest['tokenizer_files_sha256'],
            'model_inventory': str(inventory_path), 'model_inventory_sha256': inventory_sha,
            'software': {'python': sys.version, 'executable': sys.executable,
                         'transformers': transformers.__version__, 'tokenizers': tokenizers_package.__version__},
            'source_files_sha256': source_hashes, 'ordered_identity_sha256': json_hash(identities),
            'protocol': {
                'name': 'fixed_two_stage_analysis_then_constrained_rating_v1',
                'context': 'Exact decoded frozen native visible context, all 16495 rows; native token roundtrip checked',
                'history': 'No new selection, extra clipping, truncation or history rewriting',
                'native_question': QUESTION, 'analysis_instruction': ANALYSIS_INSTRUCTION, 'system_instruction': SYSTEM,
                'analysis_recommended_tokens': 256, 'analysis_max_tokens': ANALYSIS_MAX_TOKENS,
                'final_rating_prefix': FINAL_PREFIX, 'rating_choices': RATING_CHOICES,
                'rating_max_tokens': RATING_MAX_TOKENS, 'max_model_len': MAX_MODEL_LEN,
                'stages': 'Every row: stage1 completion; stage2 original prompt + generated analysis text + fixed prefix, guided exact rating choice',
                'special_tokens': 'Rendered prompts already include the selected wrapper; completions must use add_special_tokens=false',
                'budget': 'prompt + 512 analysis + separately encoded prefix + 32 final + 2 boundary margin <= 16384; runtime must recheck full stage2 input',
                'qwen3_base': 'Plain completion deliberately; local chat_template exists but is not used; no thinking mode claimed',
                'labels': 'Only labels.jsonl contains GT; never pass labels to inference',
                'model_comparison': 'Same visible context text and original question; model token IDs/wrappers differ',
                'probabilities': 'Generated rating is a hard prediction; token generation scores are not native five-rating probabilities',
            },
            'audit': {'rows_native_input_sha_checked': n, 'rows_native_context_roundtrip_checked': n,
                      'rows_history_temporal_and_target_whitelist_checked': n,
                      'rows_qwen_prompt_text_roundtrip_checked': n * len(models),
                      'rows_qwen_budget_checked': n * len(models), 'target_labels_used_in_prompts': False,
                      'gpu_used': False, 'model_weights_loaded': False, 'network_calls': False,
                      'credentials_accessed': False},
            'files': {name: {'sha256': sha256(temporary / name), 'bytes': (temporary / name).stat().st_size,
                             'n_rows': n} for name in files},
        }
        write_json(temporary / 'manifest.json', manifest)
        write_json(temporary / 'COMPLETE', {'status': 'PASS', 'n_questions': n,
                                           'manifest_sha256': sha256(temporary / 'manifest.json')})
        os.rename(temporary, output)
        print(json.dumps({'event': 'export_complete', 'output': str(output), 'n_questions': n,
                          'manifest_sha256': sha256(output / 'manifest.json'),
                          'models': models}), flush=True)
    except BaseException:
        for handle in handles.values():
            handle.close()
        shutil.rmtree(temporary)
        raise
    finally:
        cache.handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--native-tokenizer', type=Path, default=ROOT / 'data/models/decider_2b_v8')
    parser.add_argument('--qwen25-tokenizer', type=Path, default=MODELS['qwen25_7b_instruct'])
    parser.add_argument('--qwen3-tokenizer', type=Path, default=MODELS['qwen3_8b_base'])
    parser.add_argument('--out', type=Path, default=ROOT / 'data/processed/hist50_qwen_generation_inputs_v1')
    parser.add_argument('--model-inventory', type=Path,
                        default=ROOT / 'runs/qwen_hist50_ood_after_stage2_20260930/model_inventory.json')
    args = parser.parse_args()
    export(args.cache.resolve(), args.native_tokenizer.resolve(),
           {'qwen25_7b_instruct': args.qwen25_tokenizer.resolve(), 'qwen3_8b_base': args.qwen3_tokenizer.resolve()},
           args.out.resolve(), args.model_inventory.resolve())


if __name__ == '__main__':
    main()
