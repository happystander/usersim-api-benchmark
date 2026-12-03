#!/usr/bin/env python3
"""Independent CPU audit of the completed step6000 hist50 campaign.

Uses only the standard library: no report metric helpers, model load, network,
credentials, GPU or training control. Writes its own artifact only after both
evaluation and the original stage2 training resume are proved complete.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / 'runs/decider_stage2_step6000_hist50_ood_20260930'
CAMPAIGN_SHA = 'c96d52ce0f134f7b6b8e73575103ca9584a55dd89e7fcffcf81467f9e1de3eb1'
PRIOR = ROOT / 'results/decider_hist50_step3000_final_independent_audit.json'
PRIOR_SHA = '71371043b235ecc26a1ce143edd8e48145dec28f1dd50ba8a40e5c1fd0b2f94b'
PREFLIGHT = ROOT / 'results/decider_step6000_hist50_independent_preflight.json'
PREFLIGHT_SHA = 'b97a466c76c5ab1cf2787199ae1dec9dfa11caf8a6cb7d05de8b453b6a0a1c73'
DOMAINS = {'amazon_movies': 3510, 'amazon_books': 2985, 'google_local_2021_new_york': 10000}
STEPS = {'base_zero_shot': 0, 'step2000': 2000, 'step3000': 3000, 'candidate': 6000}
IDENTITY = ('index', 'id', 'domain', 'benchmark', 'subject', 'user_id', 'answer_index',
            'gold_rating', 'rating_values', 'metadata')
METRICS = ('accuracy', 'macro_f1', 'mae', 'nll', 'hard_pearson', 'expected_pearson',
           'hard_spearman', 'expected_spearman')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as handle:
        for line in handle:
            check(line.endswith('\n'), 'Truncated JSONL record: ' + str(path))
            yield json.loads(line)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def close(left, right, tolerance=1e-12):
    if left is None or right is None:
        check(left is right, 'Undefined metric differs')
    else:
        check(math.isfinite(left) and math.isfinite(right) and abs(left-right) <= tolerance,
              f'Metric mismatch: {left} vs {right}')


def pearson(x, y):
    check(len(x) == len(y) and len(x) > 0, 'Invalid correlation inputs')
    mx, my = math.fsum(x)/len(x), math.fsum(y)/len(y)
    a, b = [v-mx for v in x], [v-my for v in y]
    denominator = math.sqrt(math.fsum(v*v for v in a) * math.fsum(v*v for v in b))
    return math.fsum(u*v for u, v in zip(a, b))/denominator if denominator else None


def average_ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks, left = [0.] * len(values), 0
    while left < len(values):
        right = left+1
        while right < len(values) and values[order[right]] == values[order[left]]:
            right += 1
        for index in order[left:right]:
            ranks[index] = (left+right+1)/2
        left = right
    return ranks


def compute(predictions):
    matrix = [[0]*5 for _ in range(5)]
    gold, hard, soft, losses = [], [], [], []
    for row in predictions:
        actual, guess = row['answer_index'], row['prediction']
        check(type(actual) is int and type(guess) is int and 0 <= actual < 5 and 0 <= guess < 5, 'Invalid class index')
        logits, probabilities = row['logits'], row['probabilities']
        check(len(logits) == len(probabilities) == 5 and all(type(v) in (int, float) and math.isfinite(v) for v in logits), 'Invalid logits')
        peak = max(logits)
        logz = peak + math.log(math.fsum(math.exp(v-peak) for v in logits))
        for logit, probability in zip(logits, probabilities):
            check(type(probability) in (int, float) and math.isfinite(probability) and 0 <= probability <= 1, 'Invalid probability')
            close(probability, math.exp(logit-logz), 2e-6)
        close(math.fsum(probabilities), 1., 2e-6)
        check(guess == max(range(5), key=logits.__getitem__), 'Noncanonical argmax')
        expected = math.fsum((i+1)*p for i, p in enumerate(probabilities))
        check(row['rating_values'] == [1, 2, 3, 4, 5] and row['gold_rating'] == actual+1
              and row['predicted_rating'] == guess+1 and row['correct'] == (actual == guess), 'Derived rating mismatch')
        close(row['expected_rating'], expected, 2e-6)
        close(row['nll'], logz-logits[actual], 2e-6)
        matrix[actual][guess] += 1
        gold.append(actual+1); hard.append(guess+1); soft.append(expected); losses.append(row['nll'])
    n = len(predictions); check(n > 0, 'Empty domain')
    per_class = []
    for c in range(5):
        tp, support, predicted = matrix[c][c], sum(matrix[c]), sum(row[c] for row in matrix)
        per_class.append({'rating': c+1, 'support': support, 'predicted_count': predicted, 'tp': tp,
                          'precision': tp/predicted if predicted else 0., 'recall': tp/support if support else 0.,
                          'f1': 2*tp/(support+predicted) if support+predicted else 0.})
    metrics = {'accuracy': sum(matrix[c][c] for c in range(5))/n,
               'macro_f1': math.fsum(v['f1'] for v in per_class)/5,
               'mae': math.fsum(abs(g-h) for g, h in zip(gold, hard))/n, 'nll': math.fsum(losses)/n,
               'hard_pearson': pearson(gold, hard), 'expected_pearson': pearson(gold, soft),
               'hard_spearman': pearson(average_ranks(gold), average_ranks(hard)),
               'expected_spearman': pearson(average_ranks(gold), average_ranks(soft))}
    return {'n_questions': n, 'metrics': metrics, 'per_class': per_class, 'confusion_matrix': matrix}


def compare_metrics(own, saved):
    check(own['n_questions'] == saved['n_questions'] and own['confusion_matrix'] == saved['confusion_matrix'], 'Saved count/confusion differs')
    for key, value in own['metrics'].items():
        if key in saved:
            close(value, saved[key])
    check(len(saved['per_class']) == 5, 'Missing class')
    for left, right in zip(own['per_class'], saved['per_class']):
        for key, value in left.items():
            close(value, right[key])


def audit_model(directory, cache, manifest, cache_sha):
    config, marker, saved = [read(directory/n) for n in ('run_config.json', 'COMPLETE', 'metrics.json')]
    fingerprint = hashlib.sha256(canonical(config)).hexdigest()
    check(marker['config_sha256'] == saved['config_sha256'] == fingerprint, 'Suite configuration seal mismatch')
    check(config['cache_manifest'] == manifest and config['cache_manifest_sha256'] == saved['cache_manifest_sha256'] == cache_sha,
          'Different evaluation cache')
    check(config['protocol'] == saved['protocol'] == manifest['protocol'], 'Protocol changed')
    check(config['base'] == saved['base'] and config['adapter'] == saved['adapter'], 'Model provenance mismatch')
    check(config['n_questions'] == marker['n_questions'] == saved['n_questions'] == 16495, 'Incomplete suite')
    check(set(marker['files_sha256']) == {'predictions.jsonl', 'metrics.json'}, 'Unexpected suite seals')
    for name, sha in marker['files_sha256'].items():
        check(digest(directory/name) == sha, 'Suite file changed: '+name)
    predictions = list(rows(directory/'predictions.jsonl'))
    check(len(predictions) == len(cache), 'Prediction coverage differs')
    grouped = {d: [] for d in DOMAINS}
    for expected, pred in zip(cache, predictions):
        check(all(pred[k] == expected[k] for k in IDENTITY), 'Paired identity/GT/metadata mismatch')
        check(pred['input_ids_sha256'] == expected['metadata']['input_ids_sha256']
              and pred['n_tokens'] == expected['metadata']['n_tokens'], 'Native input mismatch')
        grouped[pred['domain']].append(pred)
    source = {'run_config_sha256': digest(directory/'run_config.json'), 'suite_complete_sha256': digest(directory/'COMPLETE'),
              'suite_metrics_sha256': marker['files_sha256']['metrics.json'],
              'suite_predictions_sha256': marker['files_sha256']['predictions.jsonl'], 'domains': {}}
    computed = {}
    for domain, count in DOMAINS.items():
        prefix = directory/'domains'/domain
        seal, metrics = read(prefix.with_suffix('.COMPLETE')), read(prefix.with_suffix('.metrics.json'))
        check(seal['n_questions'] == count and seal['config_sha256'] == fingerprint, 'Domain seal mismatch')
        for suffix, key in (('.predictions.jsonl', 'predictions_sha256'), ('.metrics.json', 'metrics_sha256')):
            check(digest(prefix.with_suffix(suffix)) == seal[key], 'Domain file changed')
        check(list(rows(prefix.with_suffix('.predictions.jsonl'))) == grouped[domain], 'Suite/domain rows differ')
        check(saved['domains'][domain] == metrics, 'Suite/domain metrics differ')
        computed[domain] = compute(grouped[domain]); compare_metrics(computed[domain], metrics)
        check(computed[domain]['n_questions'] == count and [e['support'] for e in computed[domain]['per_class']] == [count//5]*5,
              'Class balance differs')
        source['domains'][domain] = {'predictions_sha256': seal['predictions_sha256'], 'metrics_sha256': seal['metrics_sha256'],
                                     'complete_sha256': digest(prefix.with_suffix('.COMPLETE'))}
    overall = {k: math.fsum(computed[d]['metrics'][k]*DOMAINS[d] for d in DOMAINS)/16495 for k in ('accuracy', 'nll')}
    close(overall['accuracy'], saved['overall_accuracy']); close(overall['nll'], saved['overall_nll'])
    return computed, source, {p['index']: (p['answer_index'], p['prediction']) for p in predictions}, overall, config


def audit_resume(campaign, config):
    complete, proof, launched = [read(campaign/n) for n in ('COMPLETE', 'training_resume_confirmed.json', 'training_resume_launched.json')]
    check(complete['evaluation_complete'] is True and complete['training_resumed'] is True
          and complete['resume_proof_sha256'] == digest(campaign/'training_resume_confirmed.json'), 'Campaign resume seal differs')
    paused = config['paused']; checkpoint = Path(paused['checkpoint']); step = paused['progress']['update']
    check(step == 6059 and read(checkpoint/'progress.json') == paused['progress'], 'Wrong paused checkpoint/progress')
    for name, sha in config['checkpoint_sha256'].items():
        check(digest(checkpoint/name) == sha, 'Resume checkpoint file changed: '+name)
    check(read(checkpoint/'run_config.json')['stage'] == 'movielens32m_enriched_stage2', 'Resume checkpoint is wrong stage')
    state = config['full_resume_state_audit']
    check(proof['full_resume_state_audit'] == state and state['status'] == 'PASS' and state['optimizer_states'] == 372
          and state['scheduler_last_epoch'] == step and state['rng_ranks'] == len(state['rng_fingerprints']) == 4, 'Full resume state proof mismatch')
    resume, backward, train = [proof[k] for k in ('resume_event', 'first_backward_validation', 'first_train_event')]
    check(Path(resume['resume']).resolve() == checkpoint.resolve() and resume['progress'] == paused['progress']
          and resume['world_size'] == 4 and resume['physical_devices'] == '0,5,6,7'
          and resume['total_updates'] == train['total_updates'] == 6250 and resume['effective_question_batch'] == 32,
          'Resume progress/device/original completion plan differs')
    check(backward['update'] == step+1 and backward['trainable_tensors'] == backward['gradient_tensors'] == 372
          and backward['frozen_gradient_tensors'] == 0 and train['update'] > step
          and train['questions_seen'] == train['update']*32, 'No valid subsequent training update')
    check(all(math.isfinite(train[k]) for k in ('ce', 'grad_norm', 'lr')) and resume['pid'] == backward['pid'] == train['pid'], 'Invalid resumed training health/process')
    found = {k: False for k in ('resume_event', 'first_backward_validation', 'first_train_event')}
    log_snapshot = (Path(config['training_run'])/'training.jsonl').read_text()
    complete_lines = log_snapshot.splitlines() if log_snapshot.endswith('\n') else log_snapshot.splitlines()[:-1]
    for line in complete_lines:
        row = json.loads(line)
        for key in found:
            found[key] |= row == proof[key]
    check(all(found.values()), 'Resume proof missing from actual training log')
    check(datetime.fromisoformat(resume['time']) <= datetime.fromisoformat(backward['time'])
          <= datetime.fromisoformat(train['time']) <= datetime.fromisoformat(proof['confirmed_at']), 'Resume event chronology differs')
    check(launched['resume'] == str(checkpoint) and launched['argv'] == config['training_resume_command']
          and proof['restores_movielens_final_best_test_chain'] is True
          and launched['restores_movielens_final_best_test_chain'] is True, 'Original final/best test chain not restored')
    recovery = Path(launched['recovery_evidence'])
    recovery_audit = read(recovery/'ood_resume_audit.json')
    check(recovery_audit['paused'] == paused and recovery_audit['checkpoint_sha256'] == config['checkpoint_sha256']
          and recovery_audit['full_resume_state_audit'] == state and read(recovery/'resume_confirmed.json') == proof,
          'Recovery evidence differs')
    return {'status': 'PASS', 'resume_checkpoint_step': step, 'observed_first_train_update': train['update'],
            'resume_proof_sha256': digest(campaign/'training_resume_confirmed.json'),
            'campaign_COMPLETE_sha256': digest(campaign/'COMPLETE'), 'actual_training_log_events_match': True,
            'original_6250_final_best_test_chain_preserved': True}


def audit(campaign):
    for name in ('COMPLETE', 'EVALUATION_COMPLETE', 'comparison.json', 'paired_audit.json', 'training_resume_confirmed.json'):
        check((campaign/name).is_file(), 'Await complete evaluation, report and actual resume: '+name)
    config, report, paired, done = [read(campaign/n) for n in ('campaign.json', 'comparison.json', 'paired_audit.json', 'EVALUATION_COMPLETE')]
    check(digest(campaign/'campaign.json') == CAMPAIGN_SHA, 'Frozen post-pause campaign changed')
    check(digest(PREFLIGHT) == PREFLIGHT_SHA and digest(PRIOR) == PRIOR_SHA, 'Independent prior audit changed')
    preflight, prior = read(PREFLIGHT), read(PRIOR)
    check(preflight['status'] == prior['status'] == 'PASS' and config['stage'] == 'movielens_stage2', 'Wrong stage or non-PASS preflight')
    check(len(config['queue']) == 1 and config['queue'][0]['role'] == 'candidate' and config['queue'][0]['step'] == 6000, 'Wrong inference queue')
    check(paired == report['audit'] and paired['status'] == 'PASS' and paired['all_available_models_complete'] is True
          and report['candidate_step'] == 6000 and report['n_questions'] == config['n_questions'] == 16495
          and report['self_check_only'] is False and set(report['models']) == set(STEPS), 'Final comparison incomplete')
    check(done['paired_audit_sha256'] == digest(campaign/'paired_audit.json') and done['n_questions_per_model'] == 16495
          and done['models'] == config['queue'] and done['reference_models'] == config['reference_models'], 'Evaluation completion proof differs')
    check(paired['campaign_sha256'] == digest(campaign/'campaign.json'), 'Report campaign seal changed')
    for group in ('code_sha256', 'reference_files_sha256', 'data_frozen_files_sha256'):
        for name, sha in config[group].items():
            check(digest(name) == sha, group+' file changed: '+name)
    for name, sha in preflight['code_review']['files_sha256'].items():
        check(digest(ROOT/name) == sha, 'Reviewed code changed: '+name)
    cache_dir = Path(config['cache']); manifest = read(cache_dir/'manifest.json'); cache_sha = digest(cache_dir/'manifest.json')
    check(cache_sha == config['cache_manifest_sha256'] == preflight['dataset']['cache_manifest_sha256']
          == prior['cache_manifest_sha256'], 'Not the same frozen hist50 cache')
    cache = list(rows(cache_dir/'records.jsonl'))
    check(len(cache) == 16495 and [r['index'] for r in cache] == list(range(16495)), 'Cache ordering differs')
    for domain, count in DOMAINS.items():
        cohort = [r for r in cache if r['domain'] == domain]
        check(len(cohort) == count and len({r['user_id'] for r in cohort}) == count
              and Counter(r['gold_rating'] for r in cohort) == {r: count//5 for r in range(1, 6)}, 'Cohort identity/balance differs')
        check(all(r['metadata']['history_kept_count'] >= 50 and r['metadata']['latest_history_timestamp'] < r['metadata']['target']['timestamp']
                  and r['metadata']['n_tokens'] <= 8192 for r in cohort), 'Visible/past history constraint differs')
    directories = {s['role']: Path(s['directory']) for s in config['reference_models']}
    directories['candidate'] = campaign/config['queue'][0]['label']
    check(set(directories) == set(STEPS), 'Wrong model roles')
    models, sources, decisions, overall, model_configs = {}, {}, {}, {}, {}
    for role, directory in directories.items():
        models[role], sources[role], decisions[role], overall[role], model_configs[role] = audit_model(directory, cache, manifest, cache_sha)
        if role != 'candidate':
            old_role = 'candidate' if role == 'step3000' else role
            check(sources[role] == prior['source_files'][old_role], 'Historical source seal changed')
            for domain in DOMAINS:
                old = prior['models'][old_role][domain]
                compare_metrics(models[role][domain], {**old['metrics'], **old})
        for domain in DOMAINS:
            check(all(k in report['models'][role]['domains'][domain] for k in METRICS), 'Missing reported metric')
            compare_metrics(models[role][domain], report['models'][role]['domains'][domain])
        print(json.dumps({'event': 'independent_metrics_verified', 'role': role, 'n_questions': 16495}), flush=True)
    check(model_configs['base_zero_shot']['adapter'] is None
          and all(v['base'] == model_configs['base_zero_shot']['base'] for v in model_configs.values()), 'Base model identity changed')
    archive = Path(config['candidate_adapter']); candidate = model_configs['candidate']['adapter']
    check(Path(candidate['path']).resolve() == archive.resolve() and candidate['progress']['update'] == 6000
          and candidate['files_sha256'] == config['archive_file_sha256'] == preflight['evaluation_archive']['files_sha256'], 'Candidate archive binding mismatch')
    for name, sha in config['archive_file_sha256'].items():
        check(digest(archive/name) == sha == digest(Path(config['candidate_source_checkpoint'])/name), 'Candidate source/archive changed')
    check(done['model_complete_sha256'][config['queue'][0]['label']] == sources['candidate']['suite_complete_sha256'], 'Candidate completion seal differs')
    comparisons = {}
    for reference in ('base_zero_shot', 'step2000', 'step3000'):
        comparisons[reference] = {}
        for domain in DOMAINS:
            indices = [r['index'] for r in cache if r['domain'] == domain]
            left, right = decisions[reference], decisions['candidate']
            value = {'n_questions': len(indices), 'changed_predictions': sum(left[i][1] != right[i][1] for i in indices),
                     'reference_wrong_candidate_correct': sum(left[i][0] != left[i][1] and right[i][0] == right[i][1] for i in indices),
                     'reference_correct_candidate_wrong': sum(left[i][0] == left[i][1] and right[i][0] != right[i][1] for i in indices),
                     'delta': {k: models['candidate'][domain]['metrics'][k]-models[reference][domain]['metrics'][k]
                               if models['candidate'][domain]['metrics'][k] is not None and models[reference][domain]['metrics'][k] is not None else None for k in METRICS}}
            for key, actual in value.items():
                if key == 'delta':
                    for metric, delta in actual.items(): close(delta, report['comparisons'][reference][domain][key][metric])
                else: check(actual == report['comparisons'][reference][domain][key], 'Paired decision count differs')
            comparisons[reference][domain] = value
    stem = ROOT/'results/decider_stage2_step6000_hist50_ood'
    check(digest(stem.with_suffix('.json')) == digest(campaign/'comparison.json')
          and digest(stem.with_suffix('.md')) == digest(campaign/'report.md'), 'Report copies differ')
    with stem.with_suffix('.csv').open() as handle: exported = list(csv.DictReader(handle))
    check(len(exported) == 60, 'CSV does not cover four models/three domains/five classes')
    seen = set()
    for row in exported:
        role = next((r for r, step in STEPS.items() if step == int(row['step'])), None)
        key = (role, row['domain'], int(row['rating']))
        check(role and key not in seen and row['model'] == report['model_labels'][role], 'CSV duplicate/model mismatch'); seen.add(key)
        value = models[role][row['domain']]
        for metric in METRICS: close(float(row[metric]) if row[metric] else None, value['metrics'][metric])
        for field in ('support', 'predicted_count', 'precision', 'recall', 'f1'):
            close(float(row[field]), value['per_class'][key[2]-1][field])
    resume = audit_resume(campaign, config)
    return {'status': 'PASS', 'created_at': datetime.now().astimezone().isoformat(), 'campaign': str(campaign),
            'method': 'Standard-library independent confusion, fsum Pearson and average-rank Spearman; no report metric imports',
            'cache_manifest_sha256': cache_sha, 'samples_per_model': 16495, 'saved_predictions_audited': 65980,
            'all_suites_and_domains_COMPLETE_and_SHA_verified': True, 'all_paired_identities_GT_metadata_native_inputs_equal': True,
            'all_eight_metrics_all_twelve_domains_match_final_comparison': True,
            'native_full_decode_prior_audit_reused_after_file_SHA_check': True,
            'candidate_6000_archive_hashes_bound_to_frozen_campaign': True,
            'candidate_archive_files_sha256': config['archive_file_sha256'], 'models': models,
            'comparisons': comparisons, 'sample_weighted_overall': overall, 'source_files': sources,
            'prior_audits': {str(PRIOR): PRIOR_SHA, str(PREFLIGHT): PREFLIGHT_SHA}, 'resume_evidence': resume,
            'final_report_files': {str(p.relative_to(ROOT)): digest(p) for p in
                [campaign/'campaign.json', campaign/'comparison.json', campaign/'paired_audit.json', campaign/'report.md',
                 campaign/'EVALUATION_COMPLETE', stem.with_suffix('.json'), stem.with_suffix('.md'), stem.with_suffix('.csv')]},
            'audit_script_sha256': digest(__file__), 'operations': {'CPU_only': True, 'network': False, 'GPU': False, 'training_control': False}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=CAMPAIGN)
    parser.add_argument('--output', type=Path, default=ROOT/'results/decider_hist50_step6000_final_independent_audit.json')
    args = parser.parse_args()
    check(not args.output.exists(), 'Refusing to overwrite an existing independent final audit')
    result = audit(args.campaign.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as handle:
        handle.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'status': 'PASS', 'output': str(args.output), 'sha256': digest(args.output)}))


if __name__ == '__main__':
    main()
