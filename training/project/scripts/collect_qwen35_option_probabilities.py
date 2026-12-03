#!/usr/bin/env python3
"""Label-free Qwen3.5 inference: brief analysis, then exact option probabilities.

Requires vLLM --logprobs-mode processed_logprobs --generation-config vllm.
At the answer step only the single-token option letters are permitted. All
valid option logprobs must be returned, with T=1 and no top-k/p filtering or
penalties. The sampled token is ignored; argmax determines the hard decision.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import string
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from evaluate_qwen_hist50_ood import atomic_json, digest, json_hash, require, text_hash

REVISION = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'
METHOD = 'conditional_option_log_likelihood'
FINAL_PREFIX = '\n\nFinal answer choice: '
PROTOCOL = {
    'method': METHOD, 'model_repo': 'Qwen/Qwen3.5-9B', 'revision': REVISION,
    'enable_thinking': False, 'analysis_max_tokens': 512,
    'analysis_temperature': 0.0, 'option_temperature': 1.0,
    'max_model_len': 16384, 'final_prefix': FINAL_PREFIX,
    'logprobs_mode': 'processed_logprobs', 'top_p': 1.0, 'top_k': -1,
    'min_p': 0.0, 'presence_penalty': 0.0, 'frequency_penalty': 0.0,
    'repetition_penalty': 1.0, 'seed': 42,
    'hard_decision': 'argmax of complete conditional option distribution',
}
SYSTEM = 'Use only the supplied context and question to assess the answer options.'
MMLU_SYSTEM = 'Answer the multiple-choice question using relevant knowledge and the supplied information.'
INSTRUCTION = ('Briefly analyze the question and evidence, aiming for at most 256 tokens. '
               'Do not output the final choice yet. A separate continuation will ask '
               'for one answer-choice letter from the Decision options mapping.')


def option_hash(options):
    return text_hash(json.dumps(options, ensure_ascii=False, separators=(',', ':')))


def validate_input(row):
    require(not {'label', 'correct_index', 'gold', 'gold_rating', 'answer_index',
                 'target_rating', 'original_label'} & set(row), 'GT in inference input')
    require(isinstance(row.get('sample_id'), str) and row['sample_id'], 'Missing sample ID')
    require(isinstance(row.get('prompt'), str) and row['prompt']
            and row.get('prompt_sha256') == text_hash(row['prompt']), 'Input prompt hash mismatch')
    options = row.get('options')
    require(isinstance(options, list) and 2 <= len(options) <= 26
            and all(isinstance(x, str) and x for x in options)
            and row.get('options_sha256') == option_hash(options), 'Invalid ordered options')
    require(row.get('phase') in (None, 'soft', 'ood'), 'Hard-phase row sent to teacher')


def verify_tokenizer_roundtrip(prompt, token_ids, tokenizer):
    """Respect the tokenizer's normalization without changing the request text."""
    normalizer = getattr(getattr(tokenizer, 'backend_tokenizer', None), 'normalizer', None)
    expected = normalizer.normalize_str(prompt) if normalizer is not None else prompt
    decoded = tokenizer.decode(token_ids, skip_special_tokens=False,
                               clean_up_tokenization_spaces=False)
    require(decoded == expected, 'Teacher tokenizer normalized text roundtrip failed')
    require(tokenizer.encode(decoded, add_special_tokens=False) == token_ids,
            'Teacher tokenizer normalized token IDs are not stable')


def render(row, tokenizer):
    validate_input(row)
    letters = string.ascii_uppercase[:len(row['options'])]
    options = '\n'.join(f'{letter}. {value}' for letter, value in zip(letters, row['options']))
    body = row['prompt'] + '\n\nDecision options:\n' + options + '\n\n' + INSTRUCTION
    system = MMLU_SYSTEM if row.get('domain') == 'mmlu' else SYSTEM
    prompt = tokenizer.apply_chat_template(
        [{'role': 'system', 'content': system}, {'role': 'user', 'content': body}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    require(row['prompt'] in prompt, 'Teacher wrapper changed native visible context')
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    verify_tokenizer_roundtrip(prompt, token_ids, tokenizer)
    choice_ids = []
    for letter in letters:
        ids = tokenizer.encode(letter, add_special_tokens=False)
        require(len(ids) == 1 and tokenizer.decode(ids) == letter, 'Option is not one exact token')
        choice_ids.append(ids[0])
    require(len(set(choice_ids)) == len(choice_ids), 'Option token collision')
    budget = len(token_ids) + PROTOCOL['analysis_max_tokens'] + 32
    require(budget <= PROTOCOL['max_model_len'], 'Teacher prompt exceeds budget; truncation forbidden')
    return prompt, choice_ids, len(token_ids)


def decode_probabilities(response, choice_ids):
    choices = response.get('choices')
    require(isinstance(choices, list) and len(choices) == 1, 'Exactly one completion required')
    choice = choices[0]
    require(choice.get('finish_reason') in ('length', 'stop'), 'Unexpected answer completion finish')
    info = choice.get('logprobs') or {}
    top = info.get('top_logprobs')
    require(isinstance(top, list) and len(top) == 1 and isinstance(top[0], dict),
            'Expected one token with all conditional option logprobs')
    wanted = [f'token_id:{i}' for i in choice_ids]
    require(set(top[0]) == set(wanted), 'Missing option probabilities or unmasked vocabulary returned')
    logs = [top[0][key] for key in wanted]
    require(all(isinstance(x, (int, float)) and math.isfinite(x) and x <= 1e-5 for x in logs),
            'Invalid option log probabilities')
    mass = math.fsum(math.exp(x) for x in logs)
    require(abs(mass - 1.0) < 2e-5, 'Returned logprobs not normalized over all legal options')
    maximum = max(logs)
    weights = [math.exp(x - maximum) for x in logs]
    total = math.fsum(weights)
    probabilities = [x / total for x in weights]
    return probabilities, logs


def now():
    return datetime.now().astimezone().isoformat()


def source_rows(path, pilot_per_domain=0):
    counts = Counter(); seen = set()
    with Path(path).open(encoding='utf-8') as handle:
        for index, line in enumerate(handle):
            require(line.endswith('\n'), 'Truncated source JSONL')
            row = json.loads(line); validate_input(row)
            require(row['sample_id'] not in seen, 'Repeated inference ID')
            seen.add(row['sample_id'])
            domain = row.get('domain', 'unknown'); counts[domain] += 1
            if not pilot_per_domain or counts[domain] <= pilot_per_domain:
                yield index, row


async def run(args):
    import httpx
    from transformers import AutoTokenizer
    endpoint = urlsplit(args.base_url)
    require(endpoint.scheme == 'http' and endpoint.hostname in ('localhost', '127.0.0.1')
            and endpoint.path.rstrip('/') == '/v1' and not endpoint.username
            and not endpoint.password and not endpoint.query and not endpoint.fragment,
            'Teacher must be a local /v1 server')
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    lock = (out / '.collector.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    proof = json.loads(args.model_proof.read_text())
    require(proof['status'] == 'PASS' and proof['repo'] == PROTOCOL['model_repo']
            and proof['revision'] == REVISION
            and Path(proof['directory']).resolve() == args.model.resolve(), 'Wrong teacher model identity')
    require(all(importlib.metadata.version(name) == version for name, version in proof['runtime'].items()),
            'Teacher runtime differs from the inventoried environment')
    for name, expected in proof['files_stat'].items():
        stat = (args.model / name).stat()
        require(stat.st_size == expected['size'] and stat.st_mtime_ns == expected['mtime_ns'],
                'Teacher files changed after inventory')
    config = {'protocol': PROTOCOL, 'input': str(args.input.resolve()),
              'input_sha256': digest(args.input), 'model_proof_sha256': digest(args.model_proof),
              'model': str(args.model.resolve()), 'served_model_name': args.served_model_name,
              'base_url': args.base_url,
              'rows_sha256': digest(args.rows) if args.rows else None,
              'pilot_per_domain': args.pilot_per_domain, 'source_sha256': digest(Path(__file__)),
              'helper_sha256': digest(ROOT / 'scripts/evaluate_qwen_hist50_ood.py')}
    if (out / 'run_config.json').exists():
        require(json.loads((out / 'run_config.json').read_text()) == config, 'Resume config changed')
    else:
        atomic_json(out / 'run_config.json', config)
    if (out / 'COMPLETE').exists():
        complete = json.loads((out / 'COMPLETE').read_text())
        saved_manifest = json.loads((out / 'manifest.json').read_text())
        require(complete['probabilities_sha256'] == digest(out / 'probabilities.jsonl')
                and complete['manifest_sha256'] == digest(out / 'manifest.json')
                and saved_manifest['run_config_sha256'] == digest(out / 'run_config.json')
                and saved_manifest['stage_manifest_sha256'] == digest(out / 'stage_manifest.json'),
                'Completed output changed')
        sealed_stages = json.loads((out / 'stage_manifest.json').read_text())
        require(len(sealed_stages) == 3 * complete['n_records'], 'Completed stage coverage changed')
        for name, expected in sealed_stages.items():
            require(re.fullmatch(r'[0-9]{8}\.(analysis|options|probabilities)\.json', name), 'Invalid sealed stage path')
            path = out / 'stages' / name
            require(not path.is_symlink() and digest(path) == expected, 'Completed stage provenance changed')
        return
    (out / 'stages').mkdir(exist_ok=True)
    queue = asyncio.Queue(maxsize=args.concurrency * 2)
    counts = {'completed': 0, 'analysis_empty': 0, 'analysis_length_limit': 0}
    selected = []; stage_records = {}
    timeout = httpx.Timeout(1800.0, connect=30.0)
    async with httpx.AsyncClient(timeout=timeout, limits=httpx.Limits(max_connections=args.concurrency), trust_env=False) as client:
        async def request(index, stage, row, body):
            path = out / 'stages' / f'{index:08d}.{stage}.json'
            request_sha = json_hash(body)
            if path.exists():
                saved = json.loads(path.read_text())
                require(saved['request_sha256'] == request_sha and saved['sample_id'] == row['sample_id']
                        and saved['response_sha256'] == json_hash(saved['response']), 'Resumed stage differs')
            else:
                for attempt in range(3):
                    try:
                        response = await client.post(args.base_url.rstrip('/') + '/completions', json=body)
                        if response.status_code in (408, 429, 500, 502, 503, 504) and attempt < 2:
                            await asyncio.sleep(2 ** attempt); continue
                        response.raise_for_status(); parsed = response.json(); break
                    except (httpx.TimeoutException, httpx.ConnectError):
                        if attempt == 2: raise
                        await asyncio.sleep(2 ** attempt)
                require(parsed.get('model') == args.served_model_name, 'Unexpected server model')
                saved = {'sample_id': row['sample_id'], 'request_sha256': request_sha,
                         'response': parsed, 'response_sha256': json_hash(parsed), 'time': now()}
                atomic_json(path, saved)
            stage_records[path.name] = digest(path)
            return saved['response']

        async def worker():
            while True:
                entry = await queue.get()
                if entry is None:
                    queue.task_done(); return
                index, row = entry
                prompt, choice_ids, n_tokens = render(row, tokenizer)
                base = {'model': args.served_model_name, 'seed': 42, 'top_p': 1.0,
                        'top_k': -1, 'min_p': 0.0, 'presence_penalty': 0.0,
                        'frequency_penalty': 0.0, 'repetition_penalty': 1.0,
                        'add_special_tokens': False, 'n': 1}
                response = await request(index, 'analysis', row, {**base, 'prompt': prompt,
                    'temperature': 0.0, 'max_tokens': PROTOCOL['analysis_max_tokens']})
                require(response['usage']['prompt_tokens'] == n_tokens, 'Server tokenizer mismatch')
                choice = response['choices'][0]
                require(choice['finish_reason'] in ('length', 'stop'), 'Bad analysis finish reason')
                analysis = choice['text']; require(isinstance(analysis, str), 'No analysis text')
                counts['analysis_empty'] += int(not analysis.strip())
                counts['analysis_length_limit'] += int(choice['finish_reason'] == 'length')
                final_prompt = prompt + analysis + FINAL_PREFIX
                final_tokens = len(tokenizer.encode(final_prompt, add_special_tokens=False))
                require(final_tokens + 1 <= PROTOCOL['max_model_len'], 'Final prompt exceeds context budget')
                result = await request(index, 'options', row, {**base, 'prompt': final_prompt,
                    'temperature': 1.0, 'max_tokens': 1, 'allowed_token_ids': choice_ids,
                    'logprobs': len(choice_ids), 'return_tokens_as_token_ids': True})
                require(result['usage']['prompt_tokens'] == final_tokens, 'Answer tokenizer mismatch')
                probabilities, logs = decode_probabilities(result, choice_ids)
                answer = {'sample_id': row['sample_id'], 'domain': row.get('domain'),
                          'prompt_sha256': row['prompt_sha256'], 'options_sha256': row['options_sha256'],
                          'probabilities': probabilities, 'temperature': 1.0,
                          'option_logprobs': logs, 'option_token_ids': choice_ids,
                          'predicted_index': max(range(len(probabilities)), key=probabilities.__getitem__),
                          'teacher_prompt_sha256': text_hash(prompt),
                          'analysis_sha256': text_hash(analysis),
                          'final_prompt_sha256': text_hash(final_prompt)}
                atomic_json(out / 'stages' / f'{index:08d}.probabilities.json', answer)
                counts['completed'] += 1
                if counts['completed'] % 25 == 0:
                    atomic_json(out / 'status.json', {'state': 'evaluating', 'time': now(), **counts})
                queue.task_done()

        async def producer():
            for index, row in source_rows(args.input, args.pilot_per_domain):
                selected.append((index, row['sample_id']))
                await queue.put((index, row))
            for _ in range(args.concurrency): await queue.put(None)

        tasks = [asyncio.create_task(producer())] + [asyncio.create_task(worker()) for _ in range(args.concurrency)]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks: task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
    require(selected and len(selected) == counts['completed'], 'Incomplete source coverage')
    temporary = out / 'probabilities.jsonl.tmp'
    with temporary.open('w') as handle:
        for index, sid in selected:
            path = out / 'stages' / f'{index:08d}.probabilities.json'
            row = json.loads(path.read_text()); require(row['sample_id'] == sid, 'Output ordering changed')
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stage_records[path.name] = digest(path)
        handle.flush(); os.fsync(handle.fileno())
    temporary.replace(out / 'probabilities.jsonl')
    atomic_json(out / 'stage_manifest.json', stage_records)
    manifest = {'status': 'complete', 'time': now(), 'teacher_model': proof,
                'method': METHOD, 'protocol': PROTOCOL, 'temperature': 1.0,
                'n_records': len(selected), 'probabilities_sha256': digest(out / 'probabilities.jsonl'),
                'rows_sha256': config['rows_sha256'], 'input_sha256': config['input_sha256'],
                'run_config_sha256': digest(out / 'run_config.json'),
                'stage_manifest_sha256': digest(out / 'stage_manifest.json'), 'diagnostics': counts}
    atomic_json(out / 'manifest.json', manifest)
    atomic_json(out / 'COMPLETE', {'status': 'PASS', 'n_records': len(selected),
        'probabilities_sha256': manifest['probabilities_sha256'], 'manifest_sha256': digest(out / 'manifest.json')})
    atomic_json(out / 'status.json', {'state': 'complete', 'time': now(), **counts})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--rows', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--model-proof', type=Path, required=True)
    p.add_argument('--served-model-name', default='qwen35_9b_instruct')
    p.add_argument('--base-url', default='http://127.0.0.1:18304/v1')
    p.add_argument('--concurrency', type=int, default=32)
    p.add_argument('--pilot-per-domain', type=int, default=0)
    args = p.parse_args()
    require(1 <= args.concurrency <= 64 and args.pilot_per_domain >= 0, 'Invalid concurrency/pilot size')
    asyncio.run(run(args))


if __name__ == '__main__':
    main()
