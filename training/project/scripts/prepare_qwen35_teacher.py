#!/usr/bin/env python3
"""CPU-only model inventory and lossless fixed-cohort teacher input export."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from collect_qwen35_option_probabilities import (
    REVISION, PROTOCOL, atomic_json, digest, option_hash, render, require, text_hash,
)

SOURCE = ROOT / 'data/processed/hist50_qwen_generation_inputs_v1'
CACHE_SHA = '80817a949031ed7c416e365190d8810fe5667fd6045fbd2b3a4a6e88ff0563e8'
SOURCE_MANIFEST_SHA = 'c05080b3983f30f36a3008e5a744a84c294745626a124cf0835e25031570e618'


def inventory(model, destination):
    index = json.loads((model / 'model.safetensors.index.json').read_text())
    names = sorted(set(index['weight_map'].values()) | {
        'config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja',
        'merges.txt', 'vocab.json', 'model.safetensors.index.json'})
    hashes, stats = {}, {}
    for name in names:
        path = model / name
        require(path.is_file() and not path.is_symlink(), f'Model file missing/nonregular: {name}')
        hashes[name] = digest(path)
        stat = path.stat(); stats[name] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
        metadata = model / '.cache/huggingface/download' / (name + '.metadata')
        require(metadata.exists() and metadata.read_text().splitlines()[0] == REVISION,
                f'Unpinned model download: {name}')
        etag = metadata.read_text().splitlines()[1].strip('"')
        if len(etag) == 64:
            require(hashes[name] == etag, f'Official LFS SHA256 mismatch: {name}')
        elif len(etag) == 40 and not name.endswith('.safetensors'):
            value = path.read_bytes()
            git_blob = hashlib.sha1(f'blob {len(value)}\0'.encode() + value).hexdigest()
            require(git_blob == etag, f'Official Git blob SHA1 mismatch: {name}')
        else:
            raise ValueError(f'Unsupported official ETag: {name}')
    config = json.loads((model / 'config.json').read_text())
    require(config['model_type'] == 'qwen3_5' and config['text_config']['hidden_size'] == 4096,
            'Unexpected Qwen3.5 model architecture')
    result = {'status': 'PASS', 'repo': 'Qwen/Qwen3.5-9B', 'revision': REVISION,
              'directory': str(model.resolve()), 'files_sha256': hashes, 'files_stat': stats,
              'runtime': {key: importlib.metadata.version(key)
                          for key in ('vllm', 'torch', 'transformers', 'tokenizers')},
              'probability_semantics': PROTOCOL}
    if destination.exists():
        require(json.loads(destination.read_text()) == result, 'Existing inventory changed')
    else:
        atomic_json(destination, result)
    return result


def export(model, destination):
    from transformers import AutoTokenizer
    require(digest(SOURCE / 'manifest.json') == SOURCE_MANIFEST_SHA, 'Original input export changed')
    source = json.loads((SOURCE / 'manifest.json').read_text())
    require(source['cache_manifest_sha256'] == CACHE_SHA, 'Wrong frozen OOD cohort')
    for name in ('requests.jsonl', 'labels.jsonl'):
        require(digest(SOURCE / name) == source['files'][name]['sha256'], 'Original input or GT changed')
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    path = destination / 'teacher_ood_inputs.jsonl'
    manifest_path = destination / 'teacher_ood_inputs_manifest.json'
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        require(digest(path) == saved['input_sha256'] and saved['protocol'] == PROTOCOL
                and saved['source_manifest_sha256'] == SOURCE_MANIFEST_SHA
                and saved['cache_manifest_sha256'] == CACHE_SHA
                and saved['source_requests_sha256'] == digest(SOURCE / 'requests.jsonl')
                and saved['labels_sha256'] == digest(SOURCE / 'labels.jsonl')
                and saved['n_questions'] == 16495, 'Completed teacher OOD inputs/protocol/source changed')
        # inventory() has already rehashed tokenizer files against official
        # revision-bound Git/LFS ETags before this resume path is reached.
        return saved
    require(not path.exists(), 'Refusing to overwrite unsealed OOD input file')
    temporary = path.with_suffix('.tmp')
    count = 0; lengths = []; domains = {}
    with temporary.open('w') as handle, (SOURCE / 'requests.jsonl').open() as original:
        for line in original:
            row = json.loads(line)
            require(row['history_kept_count'] >= 50 and row['rating_values'] == [1, 2, 3, 4, 5],
                    'OOD history/rating support changed')
            require(text_hash(row['state']) == row['state_sha256'], 'Original visible context hash mismatch')
            prompt = row['state'] + '\n\nQuestion: ' + row['instructions']
            options = [str(value) for value in row['rating_values']]
            public = {'sample_id': row['id'], 'domain': row['domain'], 'phase': 'ood',
                      'prompt': prompt, 'prompt_sha256': text_hash(prompt), 'options': options,
                      'options_sha256': option_hash(options), 'source_index': row['index'],
                      'source_input_ids_sha256': row['source_input_ids_sha256'],
                      'state_sha256': row['state_sha256'],
                      'visible_history_count': row['history_kept_count']}
            _, _, length = render(public, tokenizer); lengths.append(length)
            handle.write(json.dumps(public, ensure_ascii=False) + '\n')
            count += 1; domains[row['domain']] = domains.get(row['domain'], 0) + 1
        handle.flush(); os.fsync(handle.fileno())
    require(count == 16495 and domains == {'amazon_movies': 3510, 'amazon_books': 2985,
            'google_local_2021_new_york': 10000}, 'OOD cohort changed')
    temporary.replace(path)
    result = {'status': 'PASS', 'n_questions': count, 'domain_counts': domains,
              'input_sha256': digest(path), 'cache_manifest_sha256': CACHE_SHA,
              'source_manifest_sha256': SOURCE_MANIFEST_SHA,
              'source_requests_sha256': digest(SOURCE / 'requests.jsonl'),
              'labels_path': str(SOURCE / 'labels.jsonl'), 'labels_sha256': digest(SOURCE / 'labels.jsonl'),
              'prompt_tokens': {'min': min(lengths), 'max': max(lengths), 'mean': sum(lengths) / len(lengths)},
              'protocol': PROTOCOL}
    atomic_json(manifest_path, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT / 'models/Qwen3.5-9B')
    p.add_argument('--out', type=Path, default=ROOT / 'runs/decider_mixed_hist20_distill_20261001')
    args = p.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    inventory(args.model, args.out / 'teacher_model_inventory.json')
    result = export(args.model, args.out)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
