#!/usr/bin/env python3
"""Offline v3 Jev audit: probability metrics and separately audited API choices.

Never reads credentials, calls a provider, loads weights, or modifies prior runs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import io
import itertools
import json
import math
from pathlib import Path

from report_decider_hist50_ood import (
    ROOT, NAMES, METRICS, require, read, rows, canonical, digest, atomic,
    close, pearson, spearman, table, verify_cache, audit_saved_model,
)
from export_hist50_amazon_api_inputs import inspect_context, native_question_suffix
from report_jev_hist50_amazon_v2 import audit_reused_predictions as audit_v2_migration

DOMAINS = ('amazon_movies', 'amazon_books')
COUNTS = {'amazon_movies': 3510, 'amazon_books': 2985}
RATINGS = [1, 2, 3, 4, 5]
REFERENCES = ('base_zero_shot', 'step2000', 'step3000')
MODELS = (*REFERENCES, 'jev')
LABELS = {'base_zero_shot': 'Decider v8 zero-shot', 'step2000': 'Decider stage2 step 2000',
          'step3000': 'Decider stage2 step 3000', 'jev': 'Jev API'}
NLL_EPSILON = 1e-15
IDENTITY = ('index', 'id', 'domain', 'user_id')


def hash_json(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def validate_api_response(value):
    """Independent validation; confidence is NOT assumed to equal p(choice)."""
    require(isinstance(value, dict) and isinstance(value.get('model'), str) and value['model'], 'Missing returned model')
    require(isinstance(value.get('answers'), dict) and set(value['answers']) == {'rating'}, 'Unexpected answer names')
    answer = value['answers']['rating']
    require(isinstance(answer, dict) and answer.get('type') == 'choice', 'Not a choice answer')
    probabilities = answer.get('probabilities')
    require(isinstance(probabilities, dict) and set(probabilities) == set(map(str, RATINGS)), 'Expected five probability keys')
    probs = [probabilities[str(r)] for r in RATINGS]
    require(all(type(p) in (int, float) and math.isfinite(p) and 0 <= p <= 1 for p in probs), 'Invalid probability')
    raw_probs = list(probs); raw_sum = math.fsum(raw_probs)
    cents = all(abs(p * 100 - round(p * 100)) <= 1e-8 for p in raw_probs)
    require(raw_sum > 0 and (abs(raw_sum - 1) <= 1e-5 or
            (cents and abs(raw_sum - 1) <= .025 + 1e-12)), 'Probability sum is outside bounded rounding tolerance')
    choice = answer.get('choice')
    require(isinstance(choice, str) and choice in probabilities, 'API choice is not a valid rating')
    choice_is_argmax = abs(probabilities[choice] - max(probs)) <= 1e-12
    confidence = answer.get('confidence')
    require(type(confidence) in (int, float) and math.isfinite(confidence) and 0 <= confidence <= 1, 'Invalid API confidence')
    usage = value.get('usage')
    require(isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0
                                         for k in ('input_tokens', 'output_tokens')), 'Invalid token usage')
    probs = [p / raw_sum for p in raw_probs]
    guess = max(range(5), key=probs.__getitem__)
    return {'raw_probabilities': raw_probs, 'raw_probability_sum': raw_sum,
            'probabilities': probs, 'predicted_rating': RATINGS[guess],
            'expected_rating': math.fsum(r * p for r, p in zip(RATINGS, probs)),
            'api_choice': int(choice), 'api_choice_is_argmax': choice_is_argmax,
            'api_confidence': confidence, 'returned_model': value['model'],
            'usage': {k: usage[k] for k in ('input_tokens', 'output_tokens')}}


def compute_api_metrics(records):
    """records: (gold index, validated response); no fabricated logits."""
    require(records, 'Empty domain')
    matrix = [[0] * 5 for _ in RATINGS]
    golds, hard, expected, losses, raw_losses = [], [], [], [], []
    clipped = zero = api_choice_differences = api_choice_correct = api_choice_non_argmax = 0
    raw_sums = []
    for gold, response in records:
        require(type(gold) is int and 0 <= gold < 5, 'Invalid gold option')
        guess = response['predicted_rating'] - 1
        matrix[gold][guess] += 1
        probability = response['probabilities'][gold]
        losses.append(-math.log(max(probability, NLL_EPSILON)))
        if probability > 0:
            raw_losses.append(-math.log(probability))
        clipped += probability < NLL_EPSILON
        zero += probability == 0
        api_choice_differences += response['api_choice'] != response['predicted_rating']
        api_choice_correct += response['api_choice'] == RATINGS[gold]
        api_choice_non_argmax += not response['api_choice_is_argmax']
        raw_sums.append(response['raw_probability_sum'])
        golds.append(RATINGS[gold]); hard.append(RATINGS[guess]); expected.append(response['expected_rating'])
    classes = []
    for c, rating in enumerate(RATINGS):
        tp = matrix[c][c]; support = sum(matrix[c]); predicted = sum(row[c] for row in matrix)
        classes.append({'rating': rating, 'support': support, 'predicted_count': predicted, 'tp': tp,
                        'precision': tp / predicted if predicted else 0,
                        'recall': tp / support if support else 0,
                        'f1': 2 * tp / (support + predicted) if support + predicted else 0})
    n = len(records)
    return {'n_questions': n, 'rating_values': RATINGS, 'confusion_matrix': matrix, 'per_class': classes,
            'accuracy': sum(matrix[c][c] for c in range(5)) / n,
            'macro_f1': math.fsum(c['f1'] for c in classes) / 5,
            'mae': math.fsum(abs(g - h) for g, h in zip(golds, hard)) / n,
            'nll': math.fsum(losses) / n, 'nll_epsilon': NLL_EPSILON, 'nll_clipped_count': clipped,
            'zero_gold_probability_count': zero,
            'raw_probability_nll': math.fsum(raw_losses) / n if not zero else None,
            'raw_probability_nll_definition': 'Unclipped NLL of normalized probabilities; raw refers to no numerical floor, not pre-normalization',
            'raw_probability_sum_min': min(raw_sums), 'raw_probability_sum_max': max(raw_sums),
            'raw_sum_deviates_more_than_1e_minus5_count': sum(abs(v-1) > 1e-5 for v in raw_sums),
            'api_choice_differs_from_metric_argmax_count': api_choice_differences,
            'api_choice_non_argmax_count': api_choice_non_argmax,
            'api_choice_accuracy': api_choice_correct / n,
            'hard_pearson': pearson(golds, hard), 'expected_pearson': pearson(golds, expected),
            'hard_spearman': spearman(golds, hard), 'expected_spearman': spearman(golds, expected)}


def verify_inputs(config):
    directory = Path(config['inputs']).resolve()
    manifest, marker = read(directory / 'manifest.json'), read(directory / 'COMPLETE')
    require(manifest['status'] == marker['status'] == 'PASS', 'Input export is not PASS')
    require(digest(directory / 'manifest.json') == marker['manifest_sha256'] == config['input_manifest_sha256'], 'Changed export manifest')
    total = sum(COUNTS.values())
    require(config['n_questions'] == marker['n_questions'] == manifest['n_questions'] == total, 'Expected complete 6495-example cohort')
    require(set(manifest['files']) == {'requests.jsonl', 'labels.jsonl'}
            and set(config['input_files_sha256']) == {'requests.jsonl', 'labels.jsonl', 'COMPLETE'}, 'Incomplete input seals')
    for name, sha in config['input_files_sha256'].items():
        require(digest(directory / name) == sha, 'Changed input export: ' + name)
    for name, spec in manifest['files'].items():
        require(spec['sha256'] == config['input_files_sha256'][name] and spec['n_rows'] == total
                and (directory / name).stat().st_size == spec['bytes'], 'Input bytes/rows/SHA mismatch')
    for path, sha in manifest['source_files_sha256'].items():
        require(digest(path) == sha, 'Changed frozen export implementation: ' + path)
    require(manifest['audit']['rows_token_identity_checked'] == total
            and manifest['audit']['rows_context_roundtrip_checked'] == total, 'Missing source token/text parity proof')
    cache_dir = Path(manifest['source_cache']).resolve()
    cache, cache_audit = verify_cache(cache_dir, config['source_cache_manifest_sha256'])
    require(manifest['cache_manifest_sha256'] == cache_audit['manifest_sha256']
            and manifest['cache_complete_sha256'] == cache_audit['complete_sha256'], 'Export source cache differs')
    requests, labels, identities, users, ids = {}, {}, [], set(), set()
    counts = {d: Counter() for d in DOMAINS}
    source = iter(rows(cache_dir / 'records.jsonl'))
    for index, (request, label) in enumerate(itertools.zip_longest(rows(directory / 'requests.jsonl'), rows(directory / 'labels.jsonl'))):
        require(request is not None and label is not None and index < total, 'Input/label coverage differs')
        original = next(source)
        require(request['index'] == index and all(request[k] == label[k] == original[k] for k in IDENTITY), 'Input/label/source identity differs')
        domain = request['domain']; require(domain in COUNTS, 'Unexpected API domain')
        require(not ({'gold_rating', 'answer_index', 'label', 'labels'} & set(request)), 'Gold leaked into request object')
        require(request['rating_values'] == label['rating_values'] == RATINGS
                and list(request['criteria'].items()) == [(str(r), str(r)) for r in RATINGS], 'Rating choices/order changed')
        require(type(label['answer_index']) is int and 0 <= label['answer_index'] < 5
                and label['gold_rating'] == RATINGS[label['answer_index']]
                and label['answer_index'] == original['answer_index']
                and label['gold_rating'] == original['gold_rating'], 'Gold mapping differs')
        require((domain, request['user_id']) not in users and request['id'] not in ids, 'Duplicate API user/question')
        users.add((domain, request['user_id'])); ids.add(request['id'])
        require(request['source_input_ids_sha256'] == original['metadata']['input_ids_sha256']
                and request['native_n_tokens'] == original['metadata']['n_tokens'], 'Different native source input')
        require(type(request['context_n_tokens']) is int and 0 < request['context_n_tokens'] < request['native_n_tokens'],
                'Invalid source context token count')
        require(hashlib.sha256(request['state'].encode()).hexdigest() == request['state_sha256']
                and hash_json({k: request[k] for k in ('state', 'instructions', 'criteria')}) == request['input_sha256'], 'State/input hash mismatch')
        require(inspect_context(request['state'], original['metadata']) == request['history_evidence']
                and request['history_kept_count'] == original['metadata']['history_kept_count'] >= 50, 'History/target audit differs')
        require(request['native_question_options_text'] == native_question_suffix(request['instructions']).removesuffix('\nAnswer: ('), 'Question/options text differs')
        counts[domain][str(label['gold_rating'])] += 1
        identities.append([request[k] for k in IDENTITY]); requests[index], labels[index] = request, label
    require(len(requests) == total and hash_json(identities) == manifest['ordered_identity_sha256'], 'Export coverage/identity hash differs')
    for domain, n in COUNTS.items():
        require(counts[domain] == {str(r): n // 5 for r in RATINGS}
                and dict(counts[domain]) == manifest['domains'][domain]['class_counts']
                and manifest['domains'][domain]['n_questions'] == n, 'Domain balance/count changed')
    return requests, labels, cache, cache_audit, {'status': 'PASS', 'directory': str(directory),
        'n_questions': total, 'manifest_sha256': digest(directory / 'manifest.json'),
        'files_sha256': config['input_files_sha256'], 'independently_checked_state_hashes': total,
        'independently_checked_visible_history_and_target_structure': total,
        'sealed_export_token_text_parity_rows': total, 'actual_API_token_ids_available': False}


def audit_reused_predictions(campaign, config):
    """Bind all migrated responses to their original journal or captured rejection."""
    path = campaign / 'reused_predictions_manifest.json'
    require(digest(path) == config['reused_predictions_manifest_sha256'], 'Changed reused-prediction manifest')
    manifest = read(path); source = Path(manifest['source_campaign']).resolve()
    require(manifest['schema_version'] == 2, 'Unexpected migration schema')
    required = {str(source / name) for name in ('predictions.jsonl', 'run_config.json', 'status.json')}
    require(required <= set(manifest['source_files']), 'Missing original-run migration seals')
    for file, sha in manifest['source_files'].items():
        require(digest(file) == sha, 'Changed migration source: ' + file)
    old_config = read(source / 'run_config.json')
    require(old_config['schema_version'] == 2, 'Migration source is not v2')
    prior_snapshot, prior_audit = audit_v2_migration(source, old_config)
    require(manifest['previous_migration_manifest_sha256'] == old_config['reused_predictions_manifest_sha256']
            == digest(source / 'reused_predictions_manifest.json'), 'Previous migration manifest differs')
    require(str(source / 'reused_predictions_manifest.json') in manifest['source_files']
            and str(source / 'reused_predictions_snapshot.jsonl') in manifest['source_files'], 'Missing nested v2 migration seals')
    require(all(manifest['source_files'].get(file) == sha for file, sha in prior_audit['source_files_sha256'].items()),
            'Missing recursive original migration sources')
    for key in ('endpoint', 'requested_model', 'inputs', 'input_manifest_sha256', 'input_files_sha256',
                'source_cache_manifest_sha256', 'reference_campaign', 'reference_comparison_sha256',
                'reference_audit_sha256', 'reference_complete_sha256'):
        require(old_config[key] == config[key], 'Migration changed request/reference configuration: ' + key)
    original = {}
    for pred in rows(source / 'predictions.jsonl'):
        require(pred['index'] not in original, 'Duplicate original saved prediction')
        original[pred['index']] = pred
    require(len(original) == manifest['source_valid_count'], 'Original saved-prediction count differs')
    require(all(original.get(index) == pred for index, pred in prior_snapshot.items()), 'Original v2 journal differs from its sealed migration snapshot')
    snapshot_path = Path(manifest['migration_snapshot']).resolve()
    require(snapshot_path.parent == campaign and digest(snapshot_path) == manifest['migrated_predictions_sha256'], 'Changed migration snapshot')
    snapshot_list = list(rows(snapshot_path)); records = manifest['records']; indices = manifest['reused_indices']
    require(len(indices) == len(set(indices)) == len(snapshot_list) == len(records) == manifest['n_reused']
            and [r['index'] for r in snapshot_list] == [r['index'] for r in records] == indices, 'Migration index coverage differs')
    diagnostics, valid_indices = [], set()
    for pred, proof in zip(snapshot_list, records):
        file = str(Path(proof['source_file']).resolve()); kind = proof['source_kind']
        require(proof['source_file_sha256'] == manifest['source_files'].get(file)
                and pred['reuse_provenance'] == {k: proof[k] for k in ('source_kind', 'source_file', 'source_file_sha256')}, 'Migration row provenance differs')
        parsed = validate_api_response(pred['response'])
        require(all(pred[k] == v for k, v in parsed.items()), 'Migrated probability fields differ from source response')
        if kind == 'valid_v2_prediction':
            require(file == str(source / 'predictions.jsonl') and pred['index'] in original, 'Wrong original journal binding')
            before = original[pred['index']]
            preserved = set(before) - set(parsed) - {'reuse_provenance'}
            require(all(pred[k] == before[k] for k in preserved), 'Migration changed original response/request/timing')
            if pred['latency_s'] is None:
                require(pred['index'] in prior_snapshot and before == prior_snapshot[pred['index']],
                        'Null latency is not backed by the original captured response')
            valid_indices.add(pred['index'])
        elif kind == 'observed_rejected_response':
            before = read(file)
            require(pred['response'] == before['response'] and pred['id'] == before['id']
                    and pred['index'] == before['index'] and pred['api_payload_sha256'] == before['api_payload_sha256']
                    and pred['completed_at'] == before['time'] and pred['attempts'] == 1 and pred['latency_s'] is None,
                    'Captured rejection differs from migration row')
            diagnostics.append(pred['index'])
        else:
            raise ValueError('Unknown migration source kind')
    require(valid_indices == set(original) and sorted(diagnostics) == sorted(manifest['diagnostic_reused_indices'])
            and not valid_indices.intersection(diagnostics), 'Migration omitted/duplicated saved responses')
    return {p['index']: p for p in snapshot_list}, {'status': 'PASS', 'n_reused': len(indices),
        'source_valid_count': len(original), 'diagnostic_reused_indices': diagnostics,
        'manifest_sha256': digest(path), 'migration_snapshot_sha256': digest(snapshot_path),
        'source_files_sha256': manifest['source_files'], 'nested_v2_migration': prior_audit,
        'original_index31_failure_reason': manifest.get('original_index31_failure_reason', prior_audit['original_index31_failure_reason'])}


def audit_api(campaign, config, requests, labels, reused):
    require((campaign / 'COMPLETE').is_file(), 'Full API COMPLETE required; pilot/partial results cannot be reported as final')
    marker = read(campaign / 'COMPLETE'); total = len(requests)
    require(marker['n_questions'] == marker['selected_count'] == config['n_questions'] == total, 'Incomplete API coverage')
    require(marker['config_sha256'] == digest(campaign / 'run_config.json')
            and marker['predictions_sha256'] == digest(campaign / 'predictions.jsonl'), 'API completion seal differs')
    seen, returned = set(), Counter()
    accum = {d: [] for d in DOMAINS}; decisions = {}
    usage = {k: 0 for k in ('input_tokens', 'output_tokens')}
    domain_usage = {d: dict(usage) for d in DOMAINS}
    attempts, extra_attempts, latencies, sums = Counter(), 0, [], []
    for pred in rows(campaign / 'predictions.jsonl'):
        index = pred['index']
        require(type(index) is int and index in requests and index not in seen, 'Duplicate/out-of-range API prediction')
        seen.add(index); request = requests[index]; label = labels[index]
        require(all(pred[k] == request[k] for k in IDENTITY) and pred['requested_model'] == config['requested_model'], 'API prediction identity/model differs')
        payload = {'model': config['requested_model'], 'state': request['state'], 'questions': {'rating': {
            'type': 'choice', 'instructions': request['instructions'], 'criteria': request['criteria']}}}
        require(pred['api_payload_sha256'] == hash_json(payload) and pred['api_input_sha256'] == request['input_sha256']
                and pred['source_input_ids_sha256'] == request['source_input_ids_sha256'], 'API payload/source hashes differ')
        response = validate_api_response(pred['response'])
        require(all(pred[k] == value for k, value in response.items()), 'Saved API fields differ from original response')
        require(type(pred['attempts']) is int and pred['attempts'] >= 1, 'Invalid attempt metadata')
        if index in reused:
            require(pred == reused[index], 'Migrated prediction changed after snapshot')
        else:
            require('reuse_provenance' not in pred, 'Unsealed reused prediction')
        if pred['latency_s'] is None:
            require(index in reused, 'Unexplained missing latency')  # recursive source chain audited above
        else:
            require(type(pred['latency_s']) in (int, float) and math.isfinite(pred['latency_s']) and pred['latency_s'] >= 0, 'Invalid latency metadata')
            latencies.append(pred['latency_s'])
        domain = request['domain']; accum[domain].append((label['answer_index'], response))
        decisions[index] = (label['answer_index'], response['predicted_rating'] - 1)
        returned[response['returned_model']] += 1; attempts[pred['attempts']] += 1
        extra_attempts += pred['attempts'] - 1
        sums.append(abs(response['raw_probability_sum'] - 1))
        for key, value in response['usage'].items():
            usage[key] += value; domain_usage[domain][key] += value
    require(seen == set(requests) and len(returned) == 1, 'Missing predictions or mixed provider versions')
    require(marker['returned_models'] == sorted(returned) and marker['usage'] == usage, 'API completion model/usage differs')
    metrics = {domain: compute_api_metrics(accum[domain]) for domain in DOMAINS}
    for domain, n in COUNTS.items():
        require(metrics[domain]['n_questions'] == n and [e['support'] for e in metrics[domain]['per_class']] == [n // 5] * 5, 'API cohort imbalance')
    audit = {'status': 'PASS', 'n_questions': total, 'run_config_sha256': digest(campaign / 'run_config.json'),
             'complete_sha256': digest(campaign / 'COMPLETE'), 'predictions_sha256': digest(campaign / 'predictions.jsonl'),
             'response_probability_checks': total, 'confidence_compared_to_max_probability': False,
             'probabilities_renormalized': True, 'maximum_raw_probability_sum_error': max(sums),
             'raw_sum_deviates_more_than_1e_minus5_count': sum(value > 1e-5 for value in sums),
             'normalization': 'p / sum(raw_probabilities); original response and raw fields independently checked',
             'logits_available': False, 'nll_epsilon': NLL_EPSILON}
    audit['api_choice_non_argmax_count'] = sum(m['api_choice_non_argmax_count'] for m in metrics.values())
    audit['api_choice_differs_from_metric_argmax_count'] = sum(m['api_choice_differs_from_metric_argmax_count'] for m in metrics.values())
    usage_info = {'tokens': usage, 'by_domain': domain_usage, 'returned_models': dict(returned),
                  'successful_prediction_attempts_distribution': dict(sorted(attempts.items())),
                  'extra_attempts_before_saved_success': extra_attempts,
                  'mean_request_latency_s': math.fsum(latencies) / len(latencies) if latencies else None,
                  'latency_observed_count': len(latencies), 'latency_missing_count': total - len(latencies),
                  'usage_scope': marker['usage_scope'], 'money_cost_computed': False,
                  'note': 'Saved successful-response token usage; failed/timeout requests may incur extra billing. Latencies include retries and concurrency means their sum is not wall time.'}
    return {'domains': metrics, 'requested_model': config['requested_model'], 'returned_models': dict(returned),
            'nll_method': 'negative log normalized gold probability, floor 1e-15; raw probabilities preserved; no invented logits'}, audit, decisions, usage_info


def audit_references(config, cache, cache_audit):
    directory = Path(config['reference_campaign']).resolve()
    for name, key in [('comparison.json', 'reference_comparison_sha256'), ('paired_audit.json', 'reference_audit_sha256'),
                      ('COMPLETE', 'reference_complete_sha256')]:
        require(digest(directory / name) == config[key], 'Changed frozen Decider reference: ' + name)
    report, old_audit, complete = (read(directory / name) for name in ('comparison.json', 'paired_audit.json', 'COMPLETE'))
    require(report['audit'] == old_audit and old_audit['status'] == 'PASS' and complete['evaluation_complete']
            and old_audit['all_available_models_complete'] and old_audit['all_paired_identities_equal']
            and old_audit['stage2_evaluation_complete'] and report['candidate_step'] == 3000
            and not report.get('self_check_only', False) and old_audit['cache'] == cache_audit, 'Reference audit is not the same complete cache')
    require(digest(directory / 'campaign.json') == old_audit['campaign_sha256'], 'Changed Decider campaign')
    source_config, evaluation = read(directory / 'campaign.json'), read(directory / 'EVALUATION_COMPLETE')
    require(evaluation['paired_audit_sha256'] == config['reference_audit_sha256']
            and evaluation['n_questions_per_model'] == cache['n_questions']
            and evaluation['models'] == source_config['queue']
            and evaluation['reference_models'] == source_config['reference_models'], 'Decider final evaluation chain differs')
    specs = {s['role']: s for s in source_config['reference_models']}
    require(set(specs) == {'base_zero_shot', 'step2000'} and len(source_config['queue']) == 1, 'Unexpected reference model queue')
    candidate = source_config['queue'][0]
    require(candidate['role'] == 'candidate' and candidate['step'] == 3000, 'Wrong stage2 checkpoint')
    directories = {role: Path(spec['directory']).resolve() for role, spec in specs.items()}
    directories['step3000'] = directory / candidate['label']
    models, audits, decisions = {}, {}, {}
    for role in REFERENCES:
        old_role = 'candidate' if role == 'step3000' else role
        proof = old_audit['models'][old_role]; path = directories[role]
        require(path.resolve() == Path(proof['directory']).resolve()
                and digest(path / 'run_config.json') == proof['run_config_sha256']
                and digest(path / 'COMPLETE') == proof['complete_sha256'], 'Reference config/complete provenance differs')
        for name, sha in proof['result_files_sha256'].items():
            require(digest(path / name) == sha, 'Changed reference prediction/metrics')
        model, audit, decision = audit_saved_model(path, Path(cache_audit['path']), cache, cache_audit['manifest_sha256'])
        require(model == report['models'][old_role] and audit == proof, 'Recomputed reference differs from sealed report')
        if role == 'base_zero_shot':
            require(model['adapter'] is None, 'Zero-shot reference has an adapter')
        else:
            require(model['adapter']['progress']['update'] == {'step2000': 2000, 'step3000': 3000}[role], 'Wrong reference checkpoint step')
        models[role] = {**model, 'domains': {d: model['domains'][d] for d in DOMAINS}}
        audits[role] = {**audit, 'n_questions_in_API_comparison': sum(COUNTS.values()), 'historical_inference_reused': True}
        decisions[role] = decision
    require(all(models[role]['base'] == models['base_zero_shot']['base'] for role in REFERENCES), 'Decider base provenance differs')
    return models, audits, decisions, {'directory': str(directory),
        'comparison_sha256': config['reference_comparison_sha256'], 'paired_audit_sha256': config['reference_audit_sha256'],
        'complete_sha256': config['reference_complete_sha256'], 'old_weights_read_or_loaded': False,
        'all_old_predictions_independently_recomputed': True}


def audit_campaign(campaign):
    require((campaign / 'COMPLETE').is_file(), 'Full API COMPLETE required; not a pilot report')
    config = read(campaign / 'run_config.json')
    require(config['schema_version'] == 3 and config['endpoint'] == 'https://api.typesafe.ai/v1/systemone'
            and config['requested_model'] == 'jev-latest' and config['domains'] == list(DOMAINS), 'Unexpected API configuration')
    protocol = config['protocol']
    require(protocol['primitive'] == 'choice' and protocol['question_name'] == 'rating' and protocol['rating_values'] == RATINGS
            and protocol['decision'] == 'first_argmax_in_ascending_rating_order'
            and protocol['expected_rating'] == 'sum(rating * normalized_probability)'
            and protocol['probability_sum_tolerance'] == 1e-5 and protocol['probabilities_renormalized'] is True
            and protocol['two_decimal_probability_sum_tolerance'] == .025
            and protocol['two_decimal_probability_grid_tolerance'] == 1e-8
            and protocol['two_decimal_sum_numeric_tolerance'] == 1e-12
            and protocol['normalization'] == 'p / sum(raw_probabilities); raw values and response preserved'
            and protocol['api_confidence_is_not_assumed_equal_to_max_probability'] is True
            and protocol['api_choice_consistency'] == 'record whether provider choice is a probability maximum; evaluate first probability argmax regardless'
            and protocol['history_truncated_for_API'] is False and protocol['ground_truth_sent_to_API'] is False,
            'API scoring/input protocol changed')
    require(digest(ROOT / 'scripts/evaluate_jev_hist50_amazon_v3.py') == config['runner_sha256']
            and digest(ROOT / 'results/jev_api_research_20260929/openapi.json') == config['openapi_sha256'], 'Runner/OpenAPI changed')
    requests, labels, cache, cache_audit, input_audit = verify_inputs(config)
    reused, reuse_audit = audit_reused_predictions(campaign, config)
    api_model, api_audit, api_decisions, usage = audit_api(campaign, config, requests, labels, reused)
    models, audits, decisions, reference_audit = audit_references(config, cache, cache_audit)
    models['jev'], audits['jev'] = api_model, api_audit
    comparisons = {}
    for reference in REFERENCES:
        comparisons[reference] = {}
        for domain in DOMAINS:
            indices = [i for i, row in requests.items() if row['domain'] == domain]
            left, right = decisions[reference], api_decisions
            require(all(left[i][0] == right[i][0] == labels[i]['answer_index'] for i in indices), 'Paired API/reference gold differs')
            comparisons[reference][domain] = {'n_questions': len(indices),
                'changed_predictions': sum(left[i][1] != right[i][1] for i in indices),
                'reference_wrong_jev_correct': sum(left[i][0] != left[i][1] and right[i][0] == right[i][1] for i in indices),
                'reference_correct_jev_wrong': sum(left[i][0] == left[i][1] and right[i][0] != right[i][1] for i in indices),
                'delta': {k: (models['jev']['domains'][domain][k] - models[reference]['domains'][domain][k]
                             if models['jev']['domains'][domain][k] is not None and models[reference]['domains'][domain][k] is not None else None)
                          for k in METRICS}}
    created = datetime.now().astimezone().isoformat(); total = sum(COUNTS.values())
    audit = {'status': 'PASS', 'created_at': created, 'n_questions': total, 'all_available_models_complete': True,
             'all_paired_identities_equal': True, 'same_source_native_input_hashes': True,
             'same_actual_provider_tokenization_claimed': False, 'inputs': input_audit, 'cache': cache_audit,
             'models': audits, 'reference_provenance': reference_audit,
             'migration': reuse_audit,
             'source_implementation_sha256': {str(Path(__file__)): digest(Path(__file__)),
                 str(ROOT / 'scripts/report_decider_hist50_ood.py'): digest(ROOT / 'scripts/report_decider_hist50_ood.py'),
                 str(ROOT / 'scripts/report_jev_hist50_amazon_v2.py'): digest(ROOT / 'scripts/report_jev_hist50_amazon_v2.py'),
                 str(ROOT / 'scripts/export_hist50_amazon_api_inputs.py'): digest(ROOT / 'scripts/export_hist50_amazon_api_inputs.py')},
             'new_inference_models': ['jev'], 'network_called_by_report': False, 'credentials_accessed_by_report': False}
    labels = {**LABELS, 'jev': ', '.join(usage['returned_models']) + ' (requested jev-latest)'}
    return {'created_at': created, 'campaign': str(campaign), 'n_questions': total, 'domains': COUNTS,
            'models': models, 'model_labels': labels, 'comparisons': comparisons, 'usage': usage,
            'protocol': protocol, 'audit': audit, 'self_check_only': False}


def render_report(payload):
    models = payload['models']; labels = payload['model_labels']; fmt = lambda value: 'NA' if value is None else f'{value:.4f}'
    lines = ['# Jev 与 Decider：相同长历史 Amazon 用户评测', '',
        'Movies 3,510 条、Books 2,985 条，共 6,495 条；每域 1～5 分等量，每用户一个最后交互 GT，实际输入历史至少 50 条。Jev 新请求使用冻结 Decider 上下文原文、原问题和评分选项；三个 Decider 对照复用已完成预测并独立复算。', '',
        'API 使用结构化 choice 字段，内部 tokenizer、包装、温度和模型训练数据不可见，因此这里只保证相同用户、GT、上下文内容和评分语义，不声称输入 token 或运行条件完全相同。目标评分留在本地 labels 文件，不发送 API。', '']
    table(lines, ['域', '模型', 'N', 'Accuracy', 'Macro-F1', 'MAE ↓', 'NLL ↓'],
        [[NAMES[d], labels[m], models[m]['domains'][d]['n_questions'], f"{models[m]['domains'][d]['accuracy']:.2%}",
          f"{models[m]['domains'][d]['macro_f1']:.2%}", fmt(models[m]['domains'][d]['mae']), fmt(models[m]['domains'][d]['nll'])]
         for d in DOMAINS for m in MODELS])
    lines += ['## 概率处理与相关系数', '', 'v3 沿用 v2 的有界归一化：保留原始响应及五个原始概率，指标统一使用 p / Σp。原始总和误差 ≤1e-5 时接受；若全部概率位于两位小数网格（数值容差 1e-8），允许总和误差 ≤0.025+1e-12，对应五项各四舍五入半个 0.01 的界。缺项、非有限值、负值、越界和更大的误差仍拒绝。该规则根据已记录的 0.99 总和响应制定，不使用 GT 或效果选取答案。', '', '主要 Accuracy、F1、MAE 和硬评分相关系数均采用按 1～5 顺序的第一个最大概率；期望评分为 Σ(评分×归一化概率)。v3 将 API choice 作为独立字段，只要求属于合法评分，单独报告其准确率及非最大概率选择次数，不用它覆盖主指标。confidence 仅验证范围，不假定等于最大概率。Spearman 并列值使用平均秩。每用户一个 GT，相关系数描述跨用户评分关联，并非用户内列表排序。', '']
    table(lines, ['域', '模型', '硬 Pearson', '期望 Pearson', '硬 Spearman', '期望 Spearman'],
        [[NAMES[d], labels[m], *[fmt(models[m]['domains'][d][k]) for k in
             ('hard_pearson', 'expected_pearson', 'hard_spearman', 'expected_spearman')]] for d in DOMAINS for m in MODELS])
    lines += ['## API choice 与概率预测的一致性', '', '以下 choice 准确率仅作供应商字段诊断；主对比表始终使用概率 argmax。choice 与首个 argmax 不同也可能来自平票，因此另列严格非最大概率 choice 次数。', '']
    table(lines, ['域', 'API choice Accuracy', '非最大概率 choice 数', '与首个 argmax 不同数'],
        [[NAMES[d], f"{models['jev']['domains'][d]['api_choice_accuracy']:.2%}",
          models['jev']['domains'][d]['api_choice_non_argmax_count'],
          models['jev']['domains'][d]['api_choice_differs_from_metric_argmax_count']] for d in DOMAINS])
    lines += ['## Jev 相对对照的变化', '']
    table(lines, ['域', '对照', 'Accuracy/百分点', 'F1/百分点', 'MAE Δ', '期望 Pearson Δ', '期望 Spearman Δ'],
        [[NAMES[d], labels[m], *[f"{100*payload['comparisons'][m][d]['delta'][k]:+.2f}" for k in ('accuracy', 'macro_f1')],
          *[fmt(payload['comparisons'][m][d]['delta'][k]) for k in ('mae', 'expected_pearson', 'expected_spearman')]]
         for d in DOMAINS for m in REFERENCES])
    for domain in DOMAINS:
        lines += ['## ' + NAMES[domain] + ' 各评分档', '']
        table(lines, ['评分', '模型', 'GT 数', '预测数', 'Precision', 'Recall', 'F1'],
            [[entry['rating'], labels[m], entry['support'], entry['predicted_count'], f"{entry['precision']:.2%}",
              f"{entry['recall']:.2%}", f"{entry['f1']:.2%}"] for c in range(5) for m in MODELS
             for entry in [models[m]['domains'][domain]['per_class'][c]]])
    usage = payload['usage']
    lines += ['## API 用量与核验', '',
        f"请求别名 `{models['jev']['requested_model']}`；实际返回模型：`{', '.join(usage['returned_models'])}`。保存的成功响应合计 input tokens {usage['tokens']['input_tokens']:,}、output tokens {usage['tokens']['output_tokens']:,}；成功前额外重试 {usage['extra_attempts_before_saved_success']:,} 次。超时/失败请求可能另计用量，此处不估算账单金额。", '',
        f'Jev NLL 为 −log(max(p_normalized(GT), {NLL_EPSILON:g}))，未伪造 logits；Books/Movies 裁剪题数分别为 {models["jev"]["domains"]["amazon_books"]["nll_clipped_count"]}/{models["jev"]["domains"]["amazon_movies"]["nll_clipped_count"]}。JSON 另存归一化概率的未裁剪 NLL；出现零概率时其值为 null（数学结果为正无穷）。Decider NLL 使用原生 logits 复算，其概率参数化与 API 不同。', '',
        '审核 PASS：完整 API COMPLETE 和 config/prediction 哈希、原始与归一化五档概率、明确的小数网格与总和边界、choice 合法性与一致性标志、逐题身份/GT/源输入 SHA、用量汇总均核验；旧三模型的封存文件、逐题 logits/softmax/NLL 和全部指标重新核验。历史权重未读取或加载。输入原文/历史边界独立核查，token 与文本一致性使用已封存导出的全量证明；不声称 API 内部 token 相同。', '',
        f"v1 曾因严格总和检查停止；index 56 原始概率 [0, 0, 0.03, 0.56, 0.40] 总和 0.99。v2 又记录 index 1200 的 choice=3，但概率 [0.19, 0.22, 0.21, 0.21, 0.17] 的最大项为 2；v3 保留该原响应，主指标仍预测 2。更早 index 31 的首个拒绝响应未保存，其具体原因未知。此次复用 v2 已保存的 {payload['audit']['migration']['source_valid_count']} 条有效响应及 {len(payload['audit']['migration']['diagnostic_reused_indices'])} 条捕获响应，并核验其中继承的 v1 迁移链。迁移快照与原响应逐条核验，没有改变请求文本或使用 GT 重选响应。归一化不等于恢复供应商未公布的全精度概率。", '',
        '本结果针对五档均衡的长历史用户群体，不代表自然评分分布。供应商模型训练语料未知，不能据此证明 Jev 未见过这些数据；未做差异显著性检验。', '',
        f"源缓存 manifest SHA：`{payload['audit']['cache']['manifest_sha256']}`。生成时间：{payload['created_at']}。", '']
    return '\n'.join(lines)


def write_reports(campaign, payload, stem):
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    text = render_report(payload)
    atomic(campaign / 'paired_audit.json', json.dumps(payload['audit'], ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    atomic(campaign / 'comparison.json', serialized); atomic(campaign / 'report.md', text)
    atomic(stem.with_suffix('.json'), serialized); atomic(stem.with_suffix('.md'), text)
    stream = io.StringIO(); fields = ['domain', 'model', 'rating', 'support', 'predicted_count', 'precision', 'recall', 'f1', *METRICS]
    writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
    for domain in DOMAINS:
        for model in MODELS:
            metrics = payload['models'][model]['domains'][domain]
            for entry in metrics['per_class']:
                writer.writerow({'domain': domain, 'model': model, **{k: entry[k] for k in fields if k in entry},
                                 **{k: metrics[k] for k in METRICS}})
    atomic(stem.with_suffix('.csv'), stream.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=ROOT / 'runs/jev_hist50_amazon_20260929_v3')
    args = parser.parse_args(); campaign = args.campaign.resolve()
    payload = audit_campaign(campaign)
    write_reports(campaign, payload, ROOT / 'results/jev_hist50_amazon')
    print(json.dumps({'status': 'PASS', 'n_questions': payload['n_questions'], 'models': list(MODELS),
                      'report': str(campaign / 'report.md')}), flush=True)


if __name__ == '__main__':
    main()
