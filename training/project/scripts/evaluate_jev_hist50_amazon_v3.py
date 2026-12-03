#!/usr/bin/env python3
"""TypeSafe v3: probability-argmax decisions; provider choice consistency recorded."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
ENDPOINT = 'https://api.typesafe.ai/v1/systemone'
DOMAINS = ('amazon_movies', 'amazon_books')
RATINGS = [1, 2, 3, 4, 5]
REFERENCE = ROOT / 'runs/decider_stage2_step3000_hist50_ood_20260929'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now().astimezone().isoformat()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def payload_for(row, model):
    require(row['domain'] in DOMAINS and row['rating_values'] == RATINGS, 'Unexpected input domain or ratings')
    require(row['history_kept_count'] >= 50 and isinstance(row['state'], str), 'Missing long-history state')
    require(set(row['criteria']) == set(map(str, RATINGS)), 'Expected exactly five rating criteria')
    require(not ({'gold_rating', 'answer_index', 'label', 'labels'} & row.keys()), 'Labels appeared in the request file')
    # Explicit whitelist: no metadata, identity, file paths, credentials, or GT enter the request body.
    return {'model': model, 'state': row['state'], 'questions': {'rating': {
        'type': 'choice', 'instructions': row['instructions'],
        'criteria': {str(r): row['criteria'][str(r)] for r in RATINGS}}}}


def validate_response(value):
    require(isinstance(value, dict) and isinstance(value.get('model'), str) and value['model'], 'Missing returned model')
    require(set(value.get('answers', {})) == {'rating'}, 'Unexpected answer names')
    answer = value['answers']['rating']
    require(answer.get('type') == 'choice', 'The API did not return a choice answer')
    probabilities = answer.get('probabilities', {})
    require(set(probabilities) == set(map(str, RATINGS)), 'Missing or extra rating probabilities')
    values = [probabilities[str(r)] for r in RATINGS]
    require(all(type(p) in (int, float) and math.isfinite(p) and 0 <= p <= 1 for p in values), 'Invalid probability')
    raw_values = list(values)
    raw_sum = math.fsum(values)
    cents = all(abs(p * 100 - round(p * 100)) <= 1e-8 for p in values)
    require(raw_sum > 0 and (abs(raw_sum - 1) <= 1e-5 or
            (cents and abs(raw_sum - 1) <= 0.025 + 1e-12)),
            'Probability sum exceeds bounded two-decimal rounding error')
    choice = answer.get('choice')
    require(isinstance(choice, str) and choice in probabilities, 'API choice is outside rating criteria')
    choice_is_argmax = abs(probabilities[choice] - max(values)) <= 1e-12
    confidence = answer.get('confidence')
    require(type(confidence) in (int, float) and math.isfinite(confidence) and 0 <= confidence <= 1, 'Invalid API confidence')
    usage = value.get('usage', {})
    require(all(type(usage.get(k)) is int and usage[k] >= 0 for k in ('input_tokens', 'output_tokens')), 'Missing token usage')
    values = [p / raw_sum for p in raw_values]
    guess = max(range(5), key=values.__getitem__)  # first maximum, matching Decider metric tie policy
    return {'raw_probabilities': raw_values, 'raw_probability_sum': raw_sum,
            'probabilities': values, 'predicted_rating': RATINGS[guess],
            'expected_rating': math.fsum(r * p for r, p in zip(RATINGS, values)),
            'api_choice': int(choice), 'api_choice_is_argmax': choice_is_argmax, 'api_confidence': confidence,
            'returned_model': value['model'],
            'usage': {k: usage[k] for k in ('input_tokens', 'output_tokens')}}


def retry_after_seconds(value):
    if not value:
        return 0.0
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(0.0, parsedate_to_datetime(value).timestamp() - datetime.now(timezone.utc).timestamp())
        except (TypeError, ValueError, OverflowError):
            return 0.0


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Client:
    def __init__(self, credential, timeout, max_attempts, event):
        require(credential and '\n' not in credential and '\r' not in credential, 'Invalid credential file format')
        self.credential = credential
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.event = event
        self.stop = threading.Event()
        self.backoff_lock = threading.Lock()
        self.next_allowed = 0.0
        self.local = threading.local()

    def delay(self, seconds):
        if self.stop.wait(seconds):
            raise RuntimeError('Campaign stopped after another request failed')

    def request(self, row, model):
        body = canonical(payload_for(row, model)); began = time.monotonic()
        if not hasattr(self.local, 'opener'):
            self.local.opener = urllib.request.build_opener(NoRedirect())
        for attempt in range(1, self.max_attempts + 1):
            require(not self.stop.is_set(), 'Campaign stopped')
            with self.backoff_lock:
                remaining = self.next_allowed - time.monotonic()
            if remaining > 0:
                self.delay(remaining)
            request = urllib.request.Request(ENDPOINT, data=body, method='POST', headers={
                'Authorization': 'Bearer ' + self.credential, 'Content-Type': 'application/json', 'Accept': 'application/json'})
            status = None
            try:
                with self.local.opener.open(request, timeout=self.timeout) as response:
                    status = response.status
                    raw = response.read(1024 * 1024)
                require(status == 200, 'Unexpected success status')
                # A credential echo must never enter journal files or logs.
                require(self.credential.encode() not in raw, 'Unexpected credential echo in response')
                value = json.loads(raw)
                validated = validate_response(value)
                self.event('request_success', index=row['index'], attempt=attempt, status=status,
                           returned_model=validated['returned_model'], usage=validated['usage'])
                return {k: row[k] for k in ('index', 'id', 'domain', 'user_id', 'source_input_ids_sha256')} | {
                    'api_input_sha256': row['input_sha256'], 'api_payload_sha256': hashlib.sha256(body).hexdigest(),
                    'requested_model': model, **validated, 'response': value,
                    'attempts': attempt, 'latency_s': time.monotonic() - began, 'completed_at': now()}
            except urllib.error.HTTPError as error:
                status = error.code
                # Do not log request headers or response bodies; errors may echo submitted content.
                delay = max(retry_after_seconds(error.headers.get('Retry-After')), min(60, 2 ** attempt))
                self.event('request_http_error', index=row['index'], attempt=attempt, status=status,
                           retry_after_s=delay if status in (408, 429, 500, 502, 503, 504) else None)
                if status not in (408, 429, 500, 502, 503, 504) or attempt == self.max_attempts:
                    self.stop.set()
                    raise RuntimeError(f'HTTP {status} for sample {row["index"]}; no input truncation or label changes applied') from None
                with self.backoff_lock:
                    self.next_allowed = max(self.next_allowed, time.monotonic() + delay)
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
                self.event('request_transport_error', index=row['index'], attempt=attempt, error_type=type(error).__name__)
                if attempt == self.max_attempts:
                    self.stop.set()
                    raise RuntimeError(f'Transport failure for sample {row["index"]} after {attempt} attempts') from None
                self.delay(min(60, 2 ** attempt))
            except Exception:
                self.stop.set()
                self.event('invalid_response', index=row['index'], attempt=attempt, status=status)
                raise RuntimeError(f'Invalid API response for sample {row["index"]}; stopped without changing inputs') from None
        raise RuntimeError('Retry loop exhausted')


def inspect_inputs(directory):
    manifest, complete = read(directory / 'manifest.json'), read(directory / 'COMPLETE')
    require(manifest['status'] == complete['status'] == 'PASS', 'Input export is not PASS')
    require(complete['manifest_sha256'] == sha(directory / 'manifest.json'), 'Export manifest changed')
    for name, info in manifest['files'].items():
        require(sha(directory / name) == info['sha256'], 'Input export file changed: ' + name)
    with (directory / 'requests.jsonl').open() as f:
        rows = [json.loads(line) for line in f]
    require(len(rows) == manifest['n_questions'] == complete['n_questions'] == 6495, 'Expected all 6495 Amazon inputs')
    require([r['index'] for r in rows] == list(range(6495)), 'Missing, duplicate, or unordered inputs')
    require({d: sum(r['domain'] == d for r in rows) for d in DOMAINS} == {'amazon_movies': 3510, 'amazon_books': 2985}, 'Wrong domain counts')
    for row in rows:
        payload_for(row, 'jev-latest')
    return manifest, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=ROOT / 'data/processed/hist50_amazon_api_inputs_v1')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/jev_hist50_amazon_20260929_v3')
    parser.add_argument('--key-file', type=Path, default=ROOT / 'jev_apikey')
    parser.add_argument('--model', default='jev-latest')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--timeout', type=int, default=120)
    parser.add_argument('--max-attempts', type=int, default=6)
    parser.add_argument('--pilot', action='store_true', help='Ten length-stratified samples per domain; completed requests reused in the full run')
    args = parser.parse_args()
    require(1 <= args.workers <= 16 and 1 <= args.max_attempts <= 8, 'Invalid concurrency/retry budget')
    inputs, out = args.inputs.resolve(), args.out.resolve()
    require(out != inputs and inputs not in out.parents and out != ROOT, 'Unsafe output directory')
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest, rows = inspect_inputs(inputs)
        config = {'schema_version': 3, 'endpoint': ENDPOINT, 'requested_model': args.model,
                  'inputs': str(inputs), 'n_questions': len(rows), 'domains': list(DOMAINS),
                  'input_manifest_sha256': sha(inputs / 'manifest.json'),
                  'input_files_sha256': {name: sha(inputs / name) for name in ('requests.jsonl', 'labels.jsonl', 'COMPLETE')},
                  'source_cache_manifest_sha256': manifest['cache_manifest_sha256'],
                  'runner_sha256': sha(Path(__file__)), 'openapi_sha256': sha(ROOT / 'results/jev_api_research_20260929/openapi.json'),
                  'reused_predictions_manifest_sha256': sha(out / 'reused_predictions_manifest.json') if (out / 'reused_predictions_manifest.json').exists() else None,
                  'reference_campaign': str(REFERENCE), 'reference_comparison_sha256': sha(REFERENCE / 'comparison.json'),
                  'reference_audit_sha256': sha(REFERENCE / 'paired_audit.json'),
                  'reference_complete_sha256': sha(REFERENCE / 'COMPLETE'),
                  'protocol': {'primitive': 'choice', 'question_name': 'rating', 'rating_values': RATINGS,
                      'decision': 'first_argmax_in_ascending_rating_order', 'expected_rating': 'sum(rating * normalized_probability)',
                      'probability_sum_tolerance': 1e-5, 'probabilities_renormalized': True,
                      'two_decimal_probability_sum_tolerance': 0.025,
                      'two_decimal_probability_grid_tolerance': 1e-8,
                      'two_decimal_sum_numeric_tolerance': 1e-12,
                      'normalization': 'p / sum(raw_probabilities); raw values and response preserved',
                      'rounding_basis': 'observed two-decimal API outputs; five times half of 0.01; only cent-grid values receive this tolerance',
                      'api_confidence_is_not_assumed_equal_to_max_probability': True,
                      'api_choice_consistency': 'record whether provider choice is a probability maximum; evaluate first probability argmax regardless',
                      'state': 'exact_decoded_Decider_context', 'history_truncated_for_API': False,
                      'ground_truth_sent_to_API': False, 'provider_temperature': 'not exposed in documented API'}}
        if (out / 'run_config.json').exists():
            require(read(out / 'run_config.json') == config, 'Frozen evaluation configuration changed')
        else:
            atomic(out / 'run_config.json', config)
        config_sha = sha(out / 'run_config.json')
        completed = {}
        journal = out / 'predictions.jsonl'
        if journal.exists():
            with journal.open() as f:
                for line in f:
                    require(line.endswith('\n'), 'Truncated prediction journal; preserve and repair before resuming')
                    record = json.loads(line); index = record['index']
                    require(type(index) is int and 0 <= index < len(rows), 'Invalid saved sample index')
                    row = rows[index]
                    require(index not in completed and record['id'] == row['id'] and record['domain'] == row['domain'], 'Wrong or duplicate saved result')
                    require(record['user_id'] == row['user_id'] and record['requested_model'] == args.model,
                            'Saved user identity or requested model differs')
                    require(record['api_input_sha256'] == row['input_sha256']
                            and record['source_input_ids_sha256'] == row['source_input_ids_sha256']
                            and record['api_payload_sha256'] == hashlib.sha256(canonical(payload_for(row, args.model))).hexdigest(), 'Saved request provenance differs')
                    parsed = validate_response(record['response'])
                    require(all(parsed[k] == record[k] for k in parsed), 'Saved API metrics differ from response')
                    completed[index] = record
        returned_models = {record['returned_model'] for record in completed.values()}
        require(len(returned_models) <= 1, 'Saved results mixed provider model versions')
        if (out / 'COMPLETE').exists():
            marker = read(out / 'COMPLETE')
            usage = {k: sum(r['usage'][k] for r in completed.values()) for k in ('input_tokens', 'output_tokens')}
            require(marker['n_questions'] == len(completed) == len(rows)
                    and marker['selected_count'] == len(rows)
                    and marker['config_sha256'] == config_sha
                    and marker['predictions_sha256'] == sha(journal)
                    and marker['returned_models'] == sorted(returned_models) and marker['usage'] == usage,
                    'Completed result seal differs; refusing to reseal changed predictions')
            print(json.dumps({'time': now(), 'stage': 'already_complete', 'n_questions': len(rows)}), flush=True)
            return
        if args.pilot:
            selected = set()
            for domain in DOMAINS:
                ordered = sorted((row for row in rows if row['domain'] == domain), key=lambda row: (row['native_n_tokens'], row['index']))
                selected.update(ordered[round(i * (len(ordered) - 1) / 9)]['index'] for i in range(10))
        else:
            selected = set(range(len(rows)))
        remaining = [index for index in sorted(selected) if index not in completed]
        event_lock = threading.Lock()
        with (out / 'events.jsonl').open('a', buffering=1) as events, journal.open('a', buffering=1) as predictions:
            def event(kind, **values):
                with event_lock:
                    events.write(json.dumps({'time': now(), 'event': kind, **values}, ensure_ascii=False, allow_nan=False) + '\n')
            def status(stage, **extra):
                value = {'time': now(), 'pid': os.getpid(), 'stage': stage, 'pilot': args.pilot,
                         'completed': len(completed), 'expected': len(rows), 'target_count': len(selected),
                         'workers': args.workers, 'counts_by_domain': {d: sum(r['domain'] == d for r in completed.values()) for d in DOMAINS}, **extra}
                atomic(out / 'status.json', value)
                print(json.dumps(value, ensure_ascii=False), flush=True)
            credential = args.key_file.read_text().strip()
            client = Client(credential, args.timeout, args.max_attempts, event)
            event('launch', config_sha256=config_sha, workers=args.workers, pilot=args.pilot,
                  timeout_s=args.timeout, max_attempts=args.max_attempts,
                  selected_indices=sorted(selected) if args.pilot else None, already_completed=len(completed))
            status('evaluating')
            failure = None
            iterator = iter(remaining)
            last_status = time.monotonic()
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                pending = {}
                def submit():
                    index = next(iterator, None)
                    if index is not None:
                        pending[pool.submit(client.request, rows[index], args.model)] = index
                for _ in range(args.workers):
                    submit()
                while pending:
                    done, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
                    for future in done:
                        index = pending.pop(future)
                        try:
                            record = future.result()
                            if returned_models and record['returned_model'] not in returned_models:
                                raise RuntimeError('Provider model version changed during this evaluation')
                            returned_models.add(record['returned_model'])
                            predictions.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                            predictions.flush(); os.fsync(predictions.fileno())
                            completed[index] = record
                        except Exception as error:
                            client.stop.set()
                            failure = {'index': index, 'error_type': type(error).__name__,
                                       'message': str(error).replace(credential, '[REDACTED]')[:300]}
                            event('fatal', **failure)
                        if failure is None:
                            submit()
                    if time.monotonic() - last_status >= 20:
                        status('draining_after_failure' if failure else 'evaluating')
                        last_status = time.monotonic()
            usage = {k: sum(r['usage'][k] for r in completed.values()) for k in ('input_tokens', 'output_tokens')}
            if failure:
                status('failed', error=failure, saved_usage=usage)
                raise SystemExit(1)
            require(selected <= set(completed), 'Incomplete requested sample coverage')
            marker = {'completed_at': now(), 'n_questions': len(completed), 'selected_count': len(selected),
                      'config_sha256': config_sha, 'predictions_sha256': sha(journal),
                      'returned_models': sorted(returned_models), 'usage': usage,
                      'usage_scope': 'saved successful predictions; retries without a response may incur additional usage'}
            if args.pilot:
                marker['selected_indices'] = sorted(selected)
                atomic(out / 'PILOT_COMPLETE', marker)
                status('pilot_complete', saved_usage=usage, returned_models=sorted(returned_models))
            else:
                require(len(completed) == len(rows), 'Full suite did not complete')
                atomic(out / 'COMPLETE', marker)
                status('complete', saved_usage=usage, returned_models=sorted(returned_models))


if __name__ == '__main__':
    main()
