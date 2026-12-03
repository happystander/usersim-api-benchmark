#!/usr/bin/env python3
"""Evaluate sealed, label-free Qwen prompts through a local vLLM completions server.

Every successful example uses the same analysis -> constrained rating protocol.
No labels, credentials, calibration, default ratings or rating probabilities are
read or produced. Interrupted runs reuse only checksummed, matching stages.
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
import os
from pathlib import Path
import re
import signal
import sys
import time
from urllib.parse import urlsplit

import httpx

ROOT = Path(__file__).resolve().parents[1]
CACHE_SHA = '80817a949031ed7c416e365190d8810fe5667fd6045fbd2b3a4a6e88ff0563e8'
DOMAINS = ('amazon_movies', 'amazon_books', 'google_local_2021_new_york')
MODEL_KEYS = ('qwen25_7b_instruct', 'qwen3_8b_base')
FINAL_PREFIX = '\n\nFinal rating: '
CHOICES = [f'<rating>{rating}</rating>' for rating in range(1, 6)]
GENERATION = {'temperature': 0, 'seed': 42, 'analysis_max_tokens': 512, 'final_max_tokens': 32,
              'final_prefix': FINAL_PREFIX, 'structured_outputs': {'choice': CHOICES},
              'add_special_tokens': False, 'max_model_len': 16384, 'all_samples_two_stages': True,
              'endpoint': '/v1/completions', 'probabilities': 'not requested or inferred'}
TRANSIENT_HTTP = {408, 409, 425, 429, 500, 502, 503, 504}


class SystemicError(RuntimeError):
    """Stop the campaign rather than converting infrastructure failures to ratings."""


def now():
    return datetime.now().astimezone().isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def text_hash(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def json_hash(value):
    return text_hash(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False))


def read(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path); temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def local_base_url(value):
    url = urlsplit(value)
    require(url.scheme == 'http' and url.hostname in ('127.0.0.1', 'localhost', '::1')
            and not url.username and not url.password and not url.query and not url.fragment
            and url.path.rstrip('/') == '/v1', 'Only a local, unauthenticated /v1 vLLM endpoint is allowed')
    return value.rstrip('/')


def load_inputs(input_path, manifest_path, model_key, pilot_per_domain=None):
    manifest = read(manifest_path)
    require(manifest.get('status') == 'PASS' and manifest['cache_manifest_sha256'] == CACHE_SHA,
            'A PASS export of the fixed hist50 cache is required')
    spec = manifest['models'][model_key]
    require(Path(spec['request_file']).name == input_path.name, 'Input is not this model export')
    info = manifest['files'][input_path.name]
    require(input_path.stat().st_size == info['bytes'] and digest(input_path) == info['sha256'], 'Export input bytes changed')
    rows = []; ids = set(); counts = Counter(); n_read = 0
    with input_path.open() as handle:
        for index, line in enumerate(handle):
            row = json.loads(line)
            require(row['index'] == index and row['id'] not in ids and row['domain'] in DOMAINS,
                    'Input IDs, indices or domains are not the complete unique cohort')
            require(not {'gold_rating', 'answer_index', 'target_rating', 'label'} & set(row), 'Inference input contains a label field')
            require(row['rating_values'] == [1, 2, 3, 4, 5] and row['history_kept_count'] >= 50,
                    'Incorrect options or insufficient visible history')
            require(isinstance(row['prompt'], str) and text_hash(row['prompt']) == row['prompt_sha256'], 'Prompt SHA mismatch')
            require(isinstance(row['prompt_n_tokens'], int) and 0 < row['prompt_n_tokens'] < GENERATION['max_model_len'],
                    'Invalid prompt token count')
            for field in ('source_input_ids_sha256', 'state_sha256'):
                require(re.fullmatch('[0-9a-f]{64}', row[field]) is not None, f'Missing source identity: {field}')
            ids.add(row['id']); counts[row['domain']] += 1
            n_read += 1
            if pilot_per_domain is None or counts[row['domain']] <= pilot_per_domain:
                rows.append(row)
    require(n_read == info['n_rows'] == manifest['n_questions'] == 16495, 'Full input must contain the fixed 16495 examples')
    require(counts == {'amazon_movies': 3510, 'amazon_books': 2985, 'google_local_2021_new_york': 10000}, 'Cohort domain sizes changed')
    return manifest, spec, rows


def model_provenance(spec, model_key, proof_path=None):
    proof = read(proof_path) if proof_path else {'status': 'PASS', 'model_key': model_key,
        'model_path': spec['model_path'], 'files_sha256': spec.get('model_files_sha256', {})}
    require(proof.get('status') == 'PASS' and proof.get('model_key') == model_key
            and Path(proof['model_path']).resolve() == Path(spec['model_path']).resolve(), 'Model provenance does not match exported prompts')
    hashes = proof['files_sha256']
    weight_files = sorted(p.name for p in Path(spec['model_path']).glob('*.safetensors'))
    require(weight_files and all(name in hashes for name in weight_files) and 'config.json' in hashes,
            'Model provenance must bind every actual safetensors shard and configuration')
    require(all(re.fullmatch('[0-9a-f]{64}', value) for value in hashes.values()), 'Malformed model digest')
    for name, expected in spec['tokenizer_files_sha256'].items():
        require(digest(Path(spec['model_path']) / name) == expected, 'Export tokenizer changed')
    return proof


def make_payload(row, stage, model, analysis=None):
    require(stage in ('analysis', 'final'), 'Unknown inference stage')
    prompt = row['prompt'] if stage == 'analysis' else row['prompt'] + analysis + FINAL_PREFIX
    payload = {'model': model, 'prompt': prompt, 'temperature': 0, 'seed': 42,
               'max_tokens': 512 if stage == 'analysis' else 32, 'n': 1, 'stream': False,
               'echo': False, 'add_special_tokens': False, 'skip_special_tokens': True}
    if stage == 'final':
        payload['structured_outputs'] = {'choice': CHOICES}
    return payload


def decode_completion(body, model, expected_prompt_tokens):
    try:
        response = json.loads(body)
        choices, usage = response['choices'], response['usage']
        require(response['model'] == model and len(choices) == 1 and choices[0].get('index', 0) == 0,
                'Unexpected served model or completion cardinality')
        choice = choices[0]
        require(isinstance(choice['text'], str) and choice['finish_reason'] in ('stop', 'length'), 'Invalid completion text or finish reason')
        require(all(isinstance(usage[k], int) and usage[k] >= 0 for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')),
                'Missing token usage')
        require(usage['prompt_tokens'] == expected_prompt_tokens, 'Server input token count differs: template duplication or truncation')
        require(usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'], 'Inconsistent token accounting')
        return {'text': choice['text'], 'finish_reason': choice['finish_reason'], 'usage': usage,
                'response_id': response.get('id'), 'response_model': response['model']}
    except (ValueError, KeyError, TypeError, IndexError) as error:
        raise SystemicError(f'Invalid completions protocol response: {error}') from error


def parse_rating(text):
    value = text.strip()
    return CHOICES.index(value) + 1 if value in CHOICES else None


class Journal:
    def __init__(self, path, config_sha, rows):
        self.path, self.config_sha = Path(path), config_sha
        self.rows = {r['index']: r for r in rows}; self.events = []
        if self.path.exists():
            data = self.path.read_bytes(); offset = 0
            for line in data.splitlines(keepends=True):
                if not line.endswith(b'\n'):
                    # Only an unfinished final write can be repaired; preserve its bytes.
                    tail = self.path.with_name(self.path.name + f'.incomplete.{time.time_ns()}')
                    tail.write_bytes(data[offset:])
                    with self.path.open('r+b') as handle:
                        handle.truncate(offset); handle.flush(); os.fsync(handle.fileno())
                    break
                event = json.loads(line)
                check = dict(event); recorded = check.pop('event_sha256')
                require(json_hash(check) == recorded and event['config_sha256'] == config_sha, 'Journal integrity/config changed')
                require(event['index'] in self.rows and event['id'] == self.rows[event['index']]['id'], 'Journal identity is outside this cohort')
                require(event['sequence'] == len(self.events), 'Journal sequence changed')
                self.events.append(event); offset += len(line)
        self.handle = self.path.open('a')

    def append(self, value):
        event = {'config_sha256': self.config_sha, 'sequence': len(self.events), 'time': now(), **value}
        event['event_sha256'] = json_hash(event)
        self.handle.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
        self.handle.flush(); os.fsync(self.handle.fileno()); self.events.append(event)
        return event

    def close(self):
        self.handle.close()


class Evaluator:
    def __init__(self, client, out, config, rows, encode):
        self.client, self.out, self.config = client, Path(out), config
        self.config_sha = json_hash(config); self.encode = encode
        self.journal = Journal(self.out / 'journal.jsonl', self.config_sha, rows)
        self.previous = {}
        for event in self.journal.events:
            self.previous[(event['index'], event['stage'])] = event
        (self.out / 'stages').mkdir(exist_ok=True)

    async def stage(self, row, stage, analysis=None):
        payload = make_payload(row, stage, self.config['model'], analysis)
        expected_tokens = row['prompt_n_tokens'] if stage == 'analysis' else len(self.encode(payload['prompt']))
        require(expected_tokens + payload['max_tokens'] <= GENERATION['max_model_len'], 'Final prompt would exceed model capacity; truncation is forbidden')
        request_sha = json_hash(payload)
        path = self.out / 'stages' / f"{row['index']:08d}.{stage}.json"
        if path.exists():
            saved = read(path); unsigned = dict(saved); recorded = unsigned.pop('record_sha256')
            require(json_hash(unsigned) == recorded and saved['config_sha256'] == self.config_sha
                    and saved['request_sha256'] == request_sha and saved['index'] == row['index']
                    and saved['id'] == row['id'] and saved['stage'] == stage, 'Saved stage identity/config/request changed')
            require(decode_completion(saved['response_text'], self.config['model'], expected_tokens) == saved['result'],
                    'Saved stage parsed content differs from raw response')
            return saved
        previous = self.previous.get((row['index'], stage))
        if previous is not None:
            require(previous['request_sha256'] == request_sha, 'Uncommitted stage request changed')
        event = previous if previous and previous.get('http_status') == 200 else None
        if event is None:
            for attempt in range(1, 4):
                started = time.monotonic()
                entry = {'index': row['index'], 'id': row['id'], 'stage': stage, 'attempt': attempt,
                         'request_sha256': request_sha, 'expected_prompt_tokens': expected_tokens,
                         'http_status': None, 'response_text': None, 'transport_error': None}
                try:
                    response = await self.client.post(self.config['base_url'] + '/completions', json=payload)
                    entry.update(http_status=response.status_code, response_text=response.text,
                                 response_body_sha256=hashlib.sha256(response.content).hexdigest())
                    retryable = response.status_code in TRANSIENT_HTTP
                except httpx.TransportError as error:
                    entry['transport_error'] = type(error).__name__ + ': ' + str(error)
                    retryable = True
                entry.update(elapsed_seconds=time.monotonic() - started, retryable=retryable)
                event = self.journal.append(entry)
                if entry['http_status'] == 200:
                    break
                if not retryable:
                    raise SystemicError(f"HTTP {entry['http_status']} at {stage}; refusing to convert protocol failure into sample ratings")
                if attempt == 3:
                    raise SystemicError(f'{stage} exhausted three transient attempts; stopping for infrastructure recovery')
                await asyncio.sleep(min(2 ** (attempt - 1), 4))
        result = decode_completion(event['response_text'], self.config['model'], expected_tokens)
        if result['usage']['completion_tokens'] > payload['max_tokens']:
            raise SystemicError('Server exceeded the requested completion budget')
        saved = {'config_sha256': self.config_sha, 'index': row['index'], 'id': row['id'], 'stage': stage,
                 'request_sha256': request_sha, 'request_parameters': {k: v for k, v in payload.items() if k != 'prompt'},
                 'request_prompt_sha256': text_hash(payload['prompt']), 'expected_prompt_tokens': expected_tokens,
                 'journal_event_sha256': event['event_sha256'], 'response_text': event['response_text'], 'result': result}
        saved['record_sha256'] = json_hash(saved); atomic_json(path, saved)
        return saved

    async def one(self, row):
        analysis = await self.stage(row, 'analysis')
        # Even an empty or truncated analysis uses the same second stage.
        # Rating validity depends solely on the final answer, not prose style.
        final = await self.stage(row, 'final', analysis['result']['text'])
        rating = parse_rating(final['result']['text'])
        status = 'ok' if rating is not None else 'invalid_final_rating'
        return {**{key: row[key] for key in ('index', 'id', 'domain', 'user_id', 'source_input_ids_sha256',
                                            'prompt_sha256', 'state_sha256', 'rating_values')},
                'predicted_rating': rating, 'parse_status': status,
                'analysis_empty': not bool(analysis['result']['text'].strip()),
                'analysis_text': analysis['result']['text'], 'final_text': final['result']['text'],
                'analysis_finish_reason': analysis['result']['finish_reason'], 'final_finish_reason': final['result']['finish_reason'],
                'analysis_usage': analysis['result']['usage'], 'final_usage': final['result']['usage'],
                'stage_record_paths': {stage: f"stages/{row['index']:08d}.{stage}.json" for stage in ('analysis', 'final')},
                'error': None if status == 'ok' else status}


async def evaluate_rows(client, out, config, rows, encode, concurrency):
    evaluator = Evaluator(client, out, config, rows, encode); predictions = {}; queue = asyncio.Queue()
    for row in rows:
        queue.put_nowait(row)
    async def worker():
        while not queue.empty():
            row = queue.get_nowait(); prediction = await evaluator.one(row)
            predictions[row['index']] = prediction
            if len(predictions) % 25 == 0 or len(predictions) == len(rows):
                value = {'stage': 'evaluating', 'time': now(), 'completed': len(predictions), 'total': len(rows),
                         'valid': sum(p['parse_status'] == 'ok' for p in predictions.values())}
                atomic_json(Path(out) / 'status.json', value); print(json.dumps(value), flush=True)
    tasks = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(rows)))]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        evaluator.journal.close()
    return [predictions[row['index']] for row in rows]


def seal_results(out, config, rows, predictions):
    require(len(predictions) == len(rows), 'Incomplete predictions cannot be sealed')
    temporary = out / f'predictions.jsonl.tmp.{os.getpid()}'
    with temporary.open('w') as handle:
        for row, prediction in zip(rows, predictions):
            require(prediction['index'] == row['index'] and prediction['id'] == row['id'], 'Prediction order changed')
            handle.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + '\n')
        handle.flush(); os.fsync(handle.fileno())
    temporary.replace(out / 'predictions.jsonl')
    expected = {name for p in predictions for name in p['stage_record_paths'].values()}
    actual = {str(path.relative_to(out)) for path in (out / 'stages').glob('*.json')}
    require(actual == expected, 'Unexpected or missing stage files')
    atomic_json(out / 'stage_manifest.json', {'config_sha256': json_hash(config),
        'n_stages': len(expected), 'files_sha256': {name: digest(out / name) for name in sorted(expected)}})
    names = ('run_config.json', 'predictions.jsonl', 'journal.jsonl', 'stage_manifest.json')
    hashes = {name: digest(out / name) for name in names}
    valid = sum(p['parse_status'] == 'ok' for p in predictions)
    atomic_json(out / 'COMPLETE', {'status': 'PASS', 'config_sha256': json_hash(config), 'n_questions': len(rows),
        'n_valid': valid, 'n_failed': len(rows) - valid, 'predictions_sha256': hashes['predictions.jsonl'],
        'files_sha256': hashes, 'meaning': 'Every selected sample attempted with the fixed protocol; failures remain in the denominator'})
    atomic_json(out / 'status.json', {'stage': 'complete', 'time': now(), 'n_questions': len(rows), 'n_valid': valid, 'n_failed': len(rows) - valid})


async def main_async(args):
    input_path, manifest_path, out = args.input.resolve(), args.manifest.resolve(), args.out.resolve()
    require(all(out != source and source not in out.parents for source in (input_path.parent, manifest_path.parent)),
            'Evaluation output must be outside frozen input directories')
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'controller.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest, spec, rows = load_inputs(input_path, manifest_path, args.model_key, args.pilot_per_domain)
        model_path = Path(spec['model_path']).resolve()
        require(out != model_path and model_path not in out.parents, 'Evaluation output must be outside model weights')
        proof = model_provenance(spec, args.model_key, args.model_provenance)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(spec['model_path'], local_files_only=True)
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
        prefix_tokens = len(encode(FINAL_PREFIX))
        require(all(r['prompt_n_tokens'] + 512 + prefix_tokens + 32 <= 16384 for r in rows), 'Insufficient analysis/final headroom; refusing truncation')
        timeout = httpx.Timeout(args.timeout, connect=10, pool=30)
        async with httpx.AsyncClient(timeout=timeout, trust_env=False, limits=httpx.Limits(max_connections=args.concurrency + 2)) as client:
            base_url = local_base_url(args.base_url)
            models_response = await client.get(base_url + '/models'); models_response.raise_for_status()
            models = models_response.json()
            served = [item for item in models['data'] if item['id'] == args.model]
            require(len(served) == 1 and Path(served[0]['root']).resolve() == Path(spec['model_path']).resolve(), 'Served model is not the requested local checkpoint')
            version_response = await client.get(base_url.removesuffix('/v1') + '/version'); version_response.raise_for_status()
            version = version_response.json()['version']
            config = {'schema_version': 1, 'stage': 'qwen_hist50_ood', 'model_key': args.model_key, 'model': args.model,
                'model_spec': spec, 'model_provenance': proof,
                'model_provenance_path': str(args.model_provenance.resolve()) if args.model_provenance else None,
                'model_provenance_sha256': digest(args.model_provenance) if args.model_provenance else None,
                'input_path': str(input_path), 'input_sha256': digest(input_path), 'manifest_path': str(manifest_path),
                'manifest_sha256': digest(manifest_path), 'cache_manifest_sha256': CACHE_SHA, 'base_url': base_url,
                'server_version': version, 'n_questions': len(rows), 'n_available_questions': manifest['n_questions'],
                'pilot_per_domain': args.pilot_per_domain, 'generation': GENERATION, 'concurrency': args.concurrency,
                'http_timeout_seconds': args.timeout, 'transient_attempts_per_stage_per_invocation': 3,
                'source_files_sha256': {str(Path(__file__).resolve()): digest(__file__)},
                'packages': {name: importlib.metadata.version(name) for name in ('httpx', 'transformers')}}
            config_path = out / 'run_config.json'
            if config_path.exists():
                require(args.resume and read(config_path) == config, 'Use --resume with exactly the same frozen configuration')
            else:
                require(not args.resume, 'Cannot resume without a frozen run configuration')
                atomic_json(config_path, config)
            if (out / 'COMPLETE').exists():
                marker = read(out / 'COMPLETE')
                require(marker['config_sha256'] == json_hash(config), 'Completed configuration changed')
                for name, expected in marker['files_sha256'].items():
                    require(digest(out / name) == expected, 'Completed artifact changed')
                for name, expected in read(out / 'stage_manifest.json')['files_sha256'].items():
                    require(digest(out / name) == expected, 'Completed stage changed')
                return
            atomic_json(out / 'server_preflight.json', {'time': now(), 'models_response': models, 'version': version,
                'model_provenance_sha256': config['model_provenance_sha256'], 'config_sha256': json_hash(config)})
            loop = asyncio.get_running_loop(); task = asyncio.current_task()
            for signum in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(signum, task.cancel)
            try:
                predictions = await evaluate_rows(client, out, config, rows, encode, args.concurrency)
                require(digest(input_path) == config['input_sha256'] and digest(manifest_path) == config['manifest_sha256']
                        and digest(__file__) == config['source_files_sha256'][str(Path(__file__).resolve())],
                        'Frozen input, manifest or evaluator changed during inference')
                seal_results(out, config, rows, predictions)
            except BaseException as error:
                atomic_json(out / 'status.json', {'stage': 'interrupted' if isinstance(error, asyncio.CancelledError) else 'failed',
                            'time': now(), 'error': type(error).__name__ + ': ' + str(error), 'resumable': True})
                raise
    finally:
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--model-key', choices=MODEL_KEYS, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--model-provenance', type=Path)
    parser.add_argument('--base-url', default='http://127.0.0.1:18300/v1')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--concurrency', type=int, default=32)
    parser.add_argument('--timeout', type=float, default=600)
    parser.add_argument('--pilot-per-domain', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    require(1 <= args.concurrency <= 64 and args.timeout > 0, 'Concurrency must be 1..64 and timeout positive')
    require(args.pilot_per_domain is None or 1 <= args.pilot_per_domain <= 10, 'Pilot selects 1..10 first examples per domain')
    asyncio.run(main_async(args))


if __name__ == '__main__':
    main()
