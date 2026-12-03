#!/usr/bin/env python3
"""Independent final CPU audit. No credentials, network, models, or GPU access."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / 'runs/jev_hist50_amazon_20260929_v3'
PRIOR = ROOT / 'results/decider_hist50_step3000_final_independent_audit.json'
PRIOR_SHA = '71371043b235ecc26a1ce143edd8e48145dec28f1dd50ba8a40e5c1fd0b2f94b'
MIGRATION_AUDIT = ROOT / 'results/jev_hist50_amazon_v3_independent_preflight.json'
MIGRATION_SHA = '3cecb600506f67964fea264830b7dc26c270d470ea6fbd99022fd953d529bc5e'
DOMAINS = {'amazon_movies': 3510, 'amazon_books': 2985}
METRICS = ('accuracy', 'macro_f1', 'mae', 'nll', 'hard_pearson', 'expected_pearson', 'hard_spearman', 'expected_spearman')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    with Path(path).open() as handle:
        for line in handle:
            check(line.endswith('\n'), 'Truncated JSONL record')
            yield json.loads(line)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def close(a, b, tolerance=1e-12):
    if a is None or b is None:
        check(a is b, 'Undefined correlation differs')
    else:
        check(math.isfinite(a) and math.isfinite(b) and abs(a-b) <= tolerance, f'Metric mismatch: {a} vs {b}')


def pearson(x, y):
    mx, my = math.fsum(x)/len(x), math.fsum(y)/len(y)
    a, b = [v-mx for v in x], [v-my for v in y]
    denominator = math.sqrt(math.fsum(v*v for v in a) * math.fsum(v*v for v in b))
    return math.fsum(u*v for u, v in zip(a, b))/denominator if denominator else None


def average_ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.] * len(values)
    left = 0
    while left < len(values):
        right = left + 1
        while right < len(values) and values[order[right]] == values[order[left]]:
            right += 1
        for index in order[left:right]:
            ranks[index] = (left+right+1)/2
        left = right
    return ranks


def compute(records):
    matrix = [[0]*5 for _ in range(5)]
    gold, hard, soft, losses, raw_sums = [], [], [], [], []
    clipped = zero = tie_choice_difference = nonmax_choice = api_choice_correct = 0
    for label, record in records:
        answer = record['response']['answers']['rating']
        raw = [answer['probabilities'][str(r)] for r in range(1, 6)]
        check(set(answer['probabilities']) == set(map(str, range(1, 6))), 'Probability key mismatch')
        check(all(type(p) in (int, float) and math.isfinite(p) and 0 <= p <= 1 for p in raw), 'Invalid raw probability')
        total = math.fsum(raw)
        cents = all(abs(p*100-round(p*100)) <= 1e-8 for p in raw)
        check(total > 0 and (abs(total-1) <= 1e-5 or cents and abs(total-1) <= .025+1e-12), 'Rounding tolerance exceeded')
        normalized = [p/total for p in raw]
        check(record['raw_probabilities'] == raw and record['raw_probability_sum'] == total
              and record['probabilities'] == normalized, 'Normalized/raw fields differ from original response')
        close(math.fsum(normalized), 1)
        guess = max(range(5), key=normalized.__getitem__)
        expected = math.fsum(r*p for r, p in zip(range(1, 6), normalized))
        check(answer['type'] == 'choice' and isinstance(answer['choice'], str)
              and answer['choice'] in answer['probabilities'], 'Invalid API choice')
        is_argmax = abs(answer['probabilities'][answer['choice']]-max(raw)) <= 1e-12
        check(type(record['api_choice_is_argmax']) is bool and record['api_choice_is_argmax'] == is_argmax, 'Choice diagnostic flag mismatch')
        nonmax_choice += not is_argmax
        api_choice_correct += int(answer['choice']) == label['gold_rating']
        check(type(answer['confidence']) in (int, float) and math.isfinite(answer['confidence'])
              and 0 <= answer['confidence'] <= 1, 'Invalid confidence')
        check(record['predicted_rating'] == guess+1 and record['api_choice'] == int(answer['choice'])
              and record['api_confidence'] == answer['confidence'], 'Derived choice/confidence mismatch')
        close(record['expected_rating'], expected)
        actual = label['answer_index']
        check(type(actual) is int and 0 <= actual < 5 and label['gold_rating'] == actual+1, 'Invalid GT')
        matrix[actual][guess] += 1
        gold.append(actual+1); hard.append(guess+1); soft.append(expected)
        p = normalized[actual]
        losses.append(-math.log(max(p, 1e-15))); clipped += p < 1e-15; zero += p == 0
        raw_sums.append(total); tie_choice_difference += int(answer['choice']) != guess+1
    n = len(records); per_class = []
    for c in range(5):
        tp = matrix[c][c]; support = sum(matrix[c]); predicted = sum(row[c] for row in matrix)
        per_class.append({'rating': c+1, 'support': support, 'predicted_count': predicted, 'tp': tp,
                          'precision': tp/predicted if predicted else 0, 'recall': tp/support,
                          'f1': 2*tp/(support+predicted)})
    metrics = {'accuracy': sum(matrix[c][c] for c in range(5))/n,
               'macro_f1': math.fsum(c['f1'] for c in per_class)/5,
               'mae': math.fsum(abs(g-h) for g, h in zip(gold, hard))/n,
               'nll': math.fsum(losses)/n, 'hard_pearson': pearson(gold, hard),
               'expected_pearson': pearson(gold, soft),
               'hard_spearman': pearson(average_ranks(gold), average_ranks(hard)),
               'expected_spearman': pearson(average_ranks(gold), average_ranks(soft))}
    return {'n_questions': n, 'metrics': metrics, 'per_class': per_class, 'confusion_matrix': matrix,
            'nll_clipped_count': clipped, 'zero_gold_probability_count': zero,
            'raw_probability_sum_min': min(raw_sums), 'raw_probability_sum_max': max(raw_sums),
            'raw_sum_deviates_more_than_1e_minus5_count': sum(abs(s-1) > 1e-5 for s in raw_sums),
            'api_choice_differs_from_metric_argmax_count': tie_choice_difference,
            'api_choice_non_argmax_count': nonmax_choice, 'api_choice_accuracy': api_choice_correct/n}


def audit(campaign):
    for name in ('COMPLETE', 'comparison.json', 'paired_audit.json'):
        check((campaign/name).is_file(), 'Await full API results and final report: '+name)
    config, marker, report, paired = [read(campaign/name) for name in
        ('run_config.json', 'COMPLETE', 'comparison.json', 'paired_audit.json')]
    check(config['schema_version'] == 3 and config['n_questions'] == marker['n_questions'] == marker['selected_count'] == 6495, 'Not the full v3 cohort')
    check(marker['config_sha256'] == digest(campaign/'run_config.json')
          and marker['predictions_sha256'] == digest(campaign/'predictions.jsonl'), 'API seal mismatch')
    check(paired['status'] == 'PASS' and paired['all_available_models_complete']
          and report['audit'] == paired and report['n_questions'] == 6495 and not report['self_check_only'], 'Final report is incomplete')
    for name, sha in paired['source_implementation_sha256'].items():
        check(digest(name) == sha, 'Report implementation changed: '+name)
    check(digest(PRIOR) == PRIOR_SHA and digest(MIGRATION_AUDIT) == MIGRATION_SHA, 'Prior independent audit changed')
    prior, migration = read(PRIOR), read(MIGRATION_AUDIT)
    check(prior['status'] == migration['status'] == 'PASS', 'Prior audit not PASS')
    check(digest(ROOT/'scripts/evaluate_jev_hist50_amazon_v3.py') == config['runner_sha256'] == migration['runner_sha256'], 'Runner changed')
    check(digest(campaign/'run_config.json') == migration['source_bindings']['run_config_sha256'], 'v3 configuration changed')
    reuse = read(campaign/'reused_predictions_manifest.json')
    check(digest(campaign/'reused_predictions_manifest.json') == config['reused_predictions_manifest_sha256']
          == migration['migration']['manifest_sha256'], 'Migration manifest changed')
    for name, sha in reuse['source_files'].items():
        check(digest(name) == sha, 'Migration source changed: '+name)
    snapshot = Path(reuse['migration_snapshot'])
    check(digest(snapshot) == reuse['migrated_predictions_sha256'], 'Migration snapshot changed')
    reused = {r['index']: r for r in lines(snapshot)}
    inputs = Path(config['inputs']); manifest = read(inputs/'manifest.json')
    check(digest(inputs/'manifest.json') == config['input_manifest_sha256'], 'Export manifest changed')
    for name, sha in config['input_files_sha256'].items():
        check(digest(inputs/name) == sha, 'Export file changed: '+name)
    requests, labels = list(lines(inputs/'requests.jsonl')), list(lines(inputs/'labels.jsonl'))
    check(len(requests) == len(labels) == 6495, 'Input/label count mismatch')
    source = list(itertools.islice(lines(Path(manifest['source_cache'])/'records.jsonl'), 6495))
    predictions = list(lines(campaign/'predictions.jsonl')); by_index = {p['index']: p for p in predictions}
    check(len(predictions) == len(by_index) == 6495 and set(by_index) == set(range(6495)), 'Missing or duplicate API prediction')
    usage = Counter(); returned = Counter(); latency = []; grouped = {d: [] for d in DOMAINS}
    for index, (request, label, native) in enumerate(zip(requests, labels, source)):
        pred = by_index[index]
        check(all(pred[k] == request[k] == label[k] == native[k] for k in ('index', 'id', 'domain', 'user_id')), 'Paired identity mismatch')
        check(label['answer_index'] == native['answer_index'] and label['gold_rating'] == native['gold_rating'], 'Native GT mismatch')
        check(pred['source_input_ids_sha256'] == request['source_input_ids_sha256'] == native['metadata']['input_ids_sha256'], 'Native input SHA mismatch')
        check(pred['requested_model'] == config['requested_model'] and pred['api_input_sha256'] == request['input_sha256'], 'Request model/input mismatch')
        body = {'model': config['requested_model'], 'state': request['state'], 'questions': {'rating': {
            'type': 'choice', 'instructions': request['instructions'], 'criteria': request['criteria']}}}
        check(hashlib.sha256(canonical(body)).hexdigest() == pred['api_payload_sha256'], 'Payload SHA mismatch')
        check(set(pred['response']['answers']) == {'rating'} and pred['response']['model'] == pred['returned_model'], 'Response model/questions mismatch')
        check(pred['usage'] == pred['response']['usage'] and all(type(pred['usage'][k]) is int and pred['usage'][k] >= 0 for k in ('input_tokens', 'output_tokens')), 'Usage mismatch')
        if index in reused:
            check(pred == reused[index], 'Migrated row changed after snapshot')
        else:
            check('reuse_provenance' not in pred, 'Unsealed migration row')
        if pred['latency_s'] is None:
            check(index in reused and index in migration['migration']['unknown_latency_indices'], 'Unexplained missing latency')
        else:
            check(math.isfinite(pred['latency_s']) and pred['latency_s'] >= 0, 'Invalid latency')
            latency.append(pred['latency_s'])
        usage.update(pred['usage']); returned[pred['returned_model']] += 1
        grouped[request['domain']].append((label, pred))
    check(len(returned) == 1 and sorted(returned) == marker['returned_models']
          and dict(usage) == marker['usage'] == report['usage']['tokens'], 'Model/version/token totals differ')
    check(report['usage']['latency_observed_count'] == len(latency)
          and report['usage']['latency_missing_count'] == 6495-len(latency), 'Latency count mismatch')
    close(report['usage']['mean_request_latency_s'], math.fsum(latency)/len(latency))
    models = {'jev': {d: compute(grouped[d]) for d in DOMAINS}}
    source_files = {}; reference_decisions = {}
    old_campaign = ROOT/'runs/decider_stage2_step2000_hist50_ood_20260929'
    directories = {'base_zero_shot': old_campaign/'base', 'step2000': old_campaign/'step_00002000',
                   'step3000': Path(config['reference_campaign'])/'step_00003000'}
    for role, directory in directories.items():
        prior_role = 'candidate' if role == 'step3000' else role
        proof = prior['source_files'][prior_role]
        for name, key in (('run_config.json', 'run_config_sha256'), ('COMPLETE', 'suite_complete_sha256'),
                          ('metrics.json', 'suite_metrics_sha256'), ('predictions.jsonl', 'suite_predictions_sha256')):
            check(digest(directory/name) == proof[key], 'Frozen reference file changed')
        models[role] = {d: prior['models'][prior_role][d] for d in DOMAINS}
        reference_decisions[role] = {}
        for domain in DOMAINS:
            for suffix, key in (('predictions.jsonl', 'predictions_sha256'), ('metrics.json', 'metrics_sha256'), ('COMPLETE', 'complete_sha256')):
                check(digest(directory/'domains'/f'{domain}.{suffix}') == proof['domains'][domain][key], 'Frozen domain file changed')
            for pred in lines(directory/'domains'/f'{domain}.predictions.jsonl'):
                i = pred['index']; q, label = requests[i], labels[i]
                check(all(pred[k] == q[k] for k in ('index', 'id', 'domain', 'user_id'))
                      and pred['answer_index'] == label['answer_index'] and pred['input_ids_sha256'] == q['source_input_ids_sha256'], 'Reference/API pairing differs')
                reference_decisions[role][i] = pred['prediction']
        source_files[role] = proof
    maximum_error = 0.
    for role, domains in models.items():
        for domain, own in domains.items():
            saved = report['models'][role]['domains'][domain]
            check(own['n_questions'] == saved['n_questions'] == DOMAINS[domain]
                  and own['confusion_matrix'] == saved['confusion_matrix'], 'Domain count/confusion mismatch')
            check([e['support'] for e in own['per_class']] == [DOMAINS[domain]//5]*5, 'Class balance mismatch')
            for k, v in own['metrics'].items():
                close(v, saved[k])
                if v is not None: maximum_error = max(maximum_error, abs(v-saved[k]))
            for left, right in zip(own['per_class'], saved['per_class']):
                for key, value in left.items(): close(value, right[key])
            if role == 'jev':
                for key in ('nll_clipped_count', 'zero_gold_probability_count', 'raw_probability_sum_min', 'raw_probability_sum_max',
                            'raw_sum_deviates_more_than_1e_minus5_count', 'api_choice_differs_from_metric_argmax_count',
                            'api_choice_non_argmax_count', 'api_choice_accuracy'):
                    close(own[key], saved[key])
    comparisons = {}
    for role in directories:
        comparisons[role] = {}
        for domain in DOMAINS:
            indices = [i for i, q in enumerate(requests) if q['domain'] == domain]
            old = reference_decisions[role]
            result = {'n_questions': len(indices),
                      'changed_predictions': sum(old[i] != by_index[i]['predicted_rating']-1 for i in indices),
                      'reference_wrong_jev_correct': sum(old[i] != labels[i]['answer_index'] == by_index[i]['predicted_rating']-1 for i in indices),
                      'reference_correct_jev_wrong': sum(old[i] == labels[i]['answer_index'] != by_index[i]['predicted_rating']-1 for i in indices),
                      'delta': {k: models['jev'][domain]['metrics'][k]-models[role][domain]['metrics'][k]
                                if models['jev'][domain]['metrics'][k] is not None and models[role][domain]['metrics'][k] is not None else None for k in METRICS}}
            sealed = report['comparisons'][role][domain]
            for k, value in result.items():
                if k == 'delta':
                    for metric, delta in value.items(): close(delta, sealed[k][metric])
                else: check(value == sealed[k], 'Paired decision count mismatch')
            comparisons[role][domain] = result
    stem = ROOT/'results/jev_hist50_amazon'
    check(digest(stem.with_suffix('.json')) == digest(campaign/'comparison.json')
          and digest(stem.with_suffix('.md')) == digest(campaign/'report.md'), 'Report copies differ')
    with stem.with_suffix('.csv').open() as handle: exported = list(csv.DictReader(handle))
    check(len(exported) == 40, 'CSV class coverage differs')
    seen = set()
    for row in exported:
        role, domain, rating = row['model'], row['domain'], int(row['rating'])
        check((role, domain, rating) not in seen, 'Duplicate CSV row'); seen.add((role, domain, rating))
        own = models[role][domain]
        for k in ('support', 'predicted_count', 'precision', 'recall', 'f1'):
            close(float(row[k]), own['per_class'][rating-1][k])
        for k, value in own['metrics'].items(): close(float(row[k]) if row[k] else None, value)
    files = [campaign/name for name in ('run_config.json', 'COMPLETE', 'predictions.jsonl', 'comparison.json', 'paired_audit.json', 'report.md')]
    files += [stem.with_suffix(suffix) for suffix in ('.json', '.md', '.csv')]
    return {'status': 'PASS', 'created_at': datetime.now().astimezone().isoformat(), 'campaign': str(campaign),
            'n_questions': 6495, 'method': 'Independent math.fsum metrics; Spearman is Pearson of average ranks, including ties; no SciPy or report metric imports.',
            'all_eight_metrics_all_eight_model_domains_match': True, 'maximum_metric_absolute_difference': maximum_error,
            'all_same_cohort_identity_GT_native_source_hashes_and_API_payload_hashes_match': True,
            'models': models, 'comparisons': comparisons,
            'sample_weighted_overall': {role: {k: math.fsum(v[d]['metrics'][k]*DOMAINS[d] for d in DOMAINS)/6495
                                            for k in ('accuracy', 'nll')} for role, v in models.items()},
            'usage': dict(usage), 'returned_models': dict(returned), 'latency_unknown_count': 6495-len(latency),
            'reference_files': source_files, 'final_files_sha256': {str(p.relative_to(ROOT)): digest(p) for p in files},
            'prior_independent_audits': {str(PRIOR): PRIOR_SHA, str(MIGRATION_AUDIT): MIGRATION_SHA},
            'audit_script_sha256': digest(Path(__file__)),
            'limitations': ['NLL uses normalized gold probability with the documented 1e-15 floor.',
                           'Provider internal tokenization and hidden full-precision probabilities are unavailable.',
                           'Historical reference metrics reused only after full sealed-file hashes matched their independent final audit.'],
            'operations': {'network_calls': 0, 'credentials_read': False, 'GPU': False, 'training_changes': False, 'frozen_file_mutations': False}}


def self_test():
    close(pearson([1, 2, 3], [3, 2, 1]), -1)
    check(average_ranks([2, 1, 2, 3]) == [2.5, 1., 2.5, 4.], 'Average ranks failed')
    close(pearson(average_ranks([1, 1, 2, 3]), average_ranks([2, 1, 2, 3])), 5/6)
    check(pearson([1, 2, 3], [2, 2, 2]) is None, 'Constant correlation failed')
    samples = []
    for gold in range(5):
        probabilities = [float(i == gold) for i in range(5)]
        choice = 1 if gold == 1 else gold+1
        answer = {'type': 'choice', 'choice': str(choice), 'confidence': .17,
                  'probabilities': {str(i+1): p for i, p in enumerate(probabilities)}}
        record = {'response': {'answers': {'rating': answer}}, 'raw_probabilities': probabilities,
                  'raw_probability_sum': 1., 'probabilities': probabilities,
                  'predicted_rating': gold+1, 'expected_rating': float(gold+1), 'api_choice': choice,
                  'api_choice_is_argmax': choice == gold+1, 'api_confidence': .17}
        samples.append(({'answer_index': gold, 'gold_rating': gold+1}, record))
    computed = compute(samples)
    for metric in ('accuracy', 'macro_f1', 'hard_pearson', 'expected_pearson', 'hard_spearman', 'expected_spearman'):
        close(computed['metrics'][metric], 1.)
    close(computed['metrics']['mae'], 0); close(computed['metrics']['nll'], 0)
    close(computed['api_choice_accuracy'], .8)
    check(computed['api_choice_non_argmax_count'] == 1, 'Provider choice diagnostic failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=CAMPAIGN)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args(); self_test()
    if args.self_test:
        print('PASS: independent Pearson/average-rank/constant-correlation CPU checks')
        return
    result = audit(args.campaign.resolve())
    output = ROOT/'results/jev_hist50_amazon_v3_final_independent_audit.json'
    check(not output.exists(), 'Independent audit already exists; preserve its seal')
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'status': 'PASS', 'path': str(output), 'sha256': digest(output), 'jev': result['models']['jev']}))


if __name__ == '__main__':
    main()
