#!/usr/bin/env python3
"""Offline hist50 generative-rating report with sealed, failure-aware metrics.

No GPU, model loading, generation, credentials or network access.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RATINGS = (1, 2, 3, 4, 5)
DOMAIN_COUNTS = {'amazon_movies': 3510, 'amazon_books': 2985,
                 'google_local_2021_new_york': 10000}
QWEN_MODELS = ('qwen25_7b_instruct', 'qwen3_8b_base')
FINAL_PREFIX = '\n\nFinal rating: '
CHOICES = [f'<rating>{r}</rating>' for r in RATINGS]
GENERATION = {'temperature':0,'seed':42,'analysis_max_tokens':512,'final_max_tokens':32,
              'final_prefix':FINAL_PREFIX,'structured_outputs':{'choice':CHOICES},
              'add_special_tokens':False,'max_model_len':16384,'all_samples_two_stages':True,
              'endpoint':'/v1/completions','probabilities':'not requested or inferred'}
REFERENCES = ('base_zero_shot', 'step2000', 'step3000', 'step6000')
NAMES = {'amazon_movies': 'Amazon Movies', 'amazon_books': 'Amazon Books',
         'google_local_2021_new_york': 'Google Local · New York'}
LABELS = {'base_zero_shot': 'Decider v8 zero-shot', 'step2000': 'Decider step2000',
          'step3000': 'Decider step3000', 'step6000': 'Decider step6000',
          'qwen25_7b_instruct': 'Qwen2.5-7B-Instruct', 'qwen3_8b_base': 'Qwen3-8B-Base'}
IDENTITY = ('index', 'id', 'domain', 'user_id')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as handle:
        for line in handle:
            require(line.endswith('\n'), 'Truncated JSONL: '+str(path))
            yield json.loads(line)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4*1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def text_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def json_hash(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def close(actual, expected, tolerance=1e-12):
    if actual is None or expected is None:
        require(actual is expected, 'Undefined metric differs')
    else:
        require(math.isfinite(actual) and math.isfinite(expected) and abs(actual-expected) <= tolerance,
                f'Metric mismatch: {actual} vs {expected}')


def atomic(path, content):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(content); temporary.replace(path)


def safe_relative(directory, name):
    require(isinstance(name, str) and not Path(name).is_absolute(), 'Expected relative sealed path')
    path = (directory/name).resolve()
    require(directory.resolve() in path.parents and not (directory/name).is_symlink(), 'Sealed file outside run directory')
    return path


def pearson(x, y):
    require(len(x) == len(y), 'Correlation lengths differ')
    if len(x) < 2:
        return None
    mx, my = math.fsum(x)/len(x), math.fsum(y)/len(y)
    xx, yy = math.fsum((v-mx)**2 for v in x), math.fsum((v-my)**2 for v in y)
    if not xx or not yy:
        return None
    return math.fsum((a-mx)*(b-my) for a, b in zip(x, y))/math.sqrt(xx*yy)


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


def compute_metrics(records):
    """Pairs of true 1..5 rating and predicted 1..5 rating or None.

    Full-cohort accuracy/F1 treat failures as incorrect/FN for the gold class.
    MAE and correlations use successful parses only and explicitly carry N.
    A sixth confusion-matrix column records parse failure, never a new class.
    """
    records = list(records)
    require(records, 'Empty evaluation cohort')
    matrix = [[0]*6 for _ in RATINGS]
    gold_valid, pred_valid = [], []
    for gold, pred in records:
        require(type(gold) is int and gold in RATINGS, 'Invalid gold rating')
        require(pred is None or type(pred) is int and pred in RATINGS, 'Invalid predicted rating')
        matrix[gold-1][5 if pred is None else pred-1] += 1
        if pred is not None:
            gold_valid.append(gold); pred_valid.append(pred)
    classes = []
    for c, rating in enumerate(RATINGS):
        support, predicted, tp = sum(matrix[c]), sum(row[c] for row in matrix), matrix[c][c]
        classes.append({'rating': rating, 'support': support, 'predicted_count': predicted,
                        'tp': tp, 'fp': predicted-tp, 'fn': support-tp, 'parse_failure_count': matrix[c][5],
                        'precision': tp/predicted if predicted else 0., 'recall': tp/support if support else 0.,
                        'f1': 2*tp/(support+predicted) if support+predicted else 0.})
    total, valid, correct = len(records), len(gold_valid), sum(matrix[c][c] for c in range(5))
    return {'n_questions': total, 'valid_count': valid, 'parse_failure_count': total-valid,
            'coverage': valid/total, 'failure_rate': (total-valid)/total,
            'correct': correct, 'accuracy': correct/total,
            'macro_f1': math.fsum(c['f1'] for c in classes)/5,
            'valid_metric_n': valid, 'mae_valid': math.fsum(abs(g-p) for g,p in zip(gold_valid,pred_valid))/valid if valid else None,
            'hard_pearson_valid': pearson(gold_valid, pred_valid),
            'hard_spearman_valid': pearson(average_ranks(gold_valid), average_ranks(pred_valid)),
            'rating_values': list(RATINGS), 'confusion_prediction_columns': [*RATINGS, 'parse_failure'],
            'confusion_matrix': matrix, 'per_class': classes}


def paired_comparison(gold, predictions, reference):
    require(len(gold) == len(predictions) == len(reference), 'Paired sample counts differ')
    full = compute_metrics(zip(gold, predictions))
    ref_full = compute_metrics(zip(gold, reference))
    require(ref_full['parse_failure_count'] == 0, 'Frozen Decider reference has failed prediction')
    indices = [i for i, p in enumerate(predictions) if p is not None]
    subset = compute_metrics((gold[i], reference[i]) for i in indices) if indices else None
    delta = lambda k: full[k]-subset[k] if subset is not None and full[k] is not None and subset[k] is not None else None
    return {'n_questions': len(gold), 'valid_subset_n': len(indices),
            'all_sample_delta_accuracy': full['accuracy']-ref_full['accuracy'],
            'all_sample_delta_macro_f1': full['macro_f1']-ref_full['macro_f1'],
            'changed_or_failed_predictions': sum(p != r for p,r in zip(predictions,reference)),
            'reference_wrong_qwen_correct': sum(r != g and p == g for g,p,r in zip(gold,predictions,reference)),
            'reference_correct_qwen_wrong_or_failed': sum(r == g and p != g for g,p,r in zip(gold,predictions,reference)),
            'reference_same_valid_subset': subset,
            'valid_subset_delta_mae': delta('mae_valid'),
            'valid_subset_delta_hard_pearson': delta('hard_pearson_valid'),
            'valid_subset_delta_hard_spearman': delta('hard_spearman_valid')}


def aggregate_domains(domains):
    require(domains, 'No domain results')
    total = sum(v['n_questions'] for v in domains.values())
    valid = sum(v['valid_count'] for v in domains.values())
    return {'n_questions': total, 'valid_count': valid, 'parse_failure_count': total-valid,
            'coverage': valid/total, 'accuracy': sum(v['correct'] for v in domains.values())/total,
            'sample_weighted_domain_macro_f1': math.fsum(v['n_questions']*v['macro_f1'] for v in domains.values())/total,
            'valid_metric_n': valid,
            'mae_valid': math.fsum(v['valid_count']*v['mae_valid'] for v in domains.values() if v['valid_count'])/valid if valid else None,
            'correlations': 'Reported separately by domain; no average or pooled correlation.'}


def audit_inputs(directory, expected_sha, counts=DOMAIN_COUNTS):
    manifest, complete = read(directory/'manifest.json'), read(directory/'COMPLETE')
    total = sum(counts.values())
    require(digest(directory/'manifest.json') == expected_sha == complete['manifest_sha256'], 'Export manifest seal differs')
    require(manifest['status'] == complete['status'] == 'PASS' and manifest['n_questions'] == complete['n_questions'] == total,
            'Export incomplete')
    require(set(manifest['models']) == set(QWEN_MODELS) and set(manifest['domains']) == set(counts), 'Export models/domains differ')
    require(digest(manifest['model_inventory']) == manifest['model_inventory_sha256'], 'Model inventory seal changed')
    inventory = read(manifest['model_inventory'])
    require(inventory['status'] == 'PASS' and set(inventory['models']) == set(QWEN_MODELS), 'Model inventory incomplete')
    for model, spec in manifest['models'].items():
        require(Path(spec['model_path']).resolve() == Path(inventory['models'][model]['path']).resolve()
                and spec['model_files_sha256'] == inventory['models'][model]['files_sha256'], 'Export model inventory binding differs')
    required_files = {'requests.jsonl', 'labels.jsonl', *[manifest['models'][m]['request_file'] for m in QWEN_MODELS]}
    require(required_files <= set(manifest['files']), 'Export lacks required file seals')
    for name, spec in manifest['files'].items():
        path = safe_relative(directory, name)
        require(digest(path) == spec['sha256'] and path.stat().st_size == spec['bytes'] and spec['n_rows'] == total,
                'Export file changed: '+name)
    requests, labels = list(rows(directory/'requests.jsonl')), list(rows(directory/'labels.jsonl'))
    prompts = {m: list(rows(directory/manifest['models'][m]['request_file'])) for m in QWEN_MODELS}
    require(len(requests) == len(labels) == total and all(len(v) == total for v in prompts.values()), 'Export count differs')
    cache_dir = Path(manifest['source_cache'])
    require(digest(cache_dir/'manifest.json') == manifest['cache_manifest_sha256']
            and digest(cache_dir/'COMPLETE') == manifest['cache_complete_sha256'], 'Native source cache seal differs')
    source_manifest = read(cache_dir/'manifest.json')
    require(digest(cache_dir/'records.jsonl') == source_manifest['files']['records.jsonl']['sha256'], 'Native source records changed')
    native = list(rows(cache_dir/'records.jsonl'))
    require(len(native) == total, 'Native source count differs')
    seen = set(); grouped = {d: [] for d in counts}
    for index, (request, label, source) in enumerate(zip(requests, labels, native)):
        require(type(request['index']) is int and request['index'] == index
                and all(request[k] == label[k] == source[k] for k in IDENTITY), 'Input/GT/source identity mismatch')
        require(request['domain'] in grouped and (request['domain'], request['user_id']) not in seen, 'Duplicate or unknown-domain user')
        seen.add((request['domain'], request['user_id']))
        require(label['gold_rating'] == source['gold_rating'] and type(label['gold_rating']) is int
                and type(label['answer_index']) is int and label['answer_index'] == source['answer_index'] == label['gold_rating']-1,
                'Native GT mismatch')
        require(request['rating_values'] == label['rating_values'] == list(RATINGS)
                and request['source_input_ids_sha256'] == source['metadata']['input_ids_sha256']
                and request['history_kept_count'] == source['metadata']['history_kept_count'] >= 50,
                'Native input/history mismatch')
        require(text_hash(request['state']) == request['state_sha256'] and not {'gold_rating', 'answer_index'} & request.keys(),
                'State changed or GT present in inference request')
        for model in QWEN_MODELS:
            prompt = prompts[model][index]
            require(all(prompt[k] == request[k] for k in (*IDENTITY, 'state_sha256', 'source_input_ids_sha256', 'history_kept_count'))
                    and prompt['model_key'] == model and prompt['rating_values'] == list(RATINGS), 'Model prompt provenance mismatch')
            require(text_hash(prompt['prompt']) == prompt['prompt_sha256'] and request['state'] in prompt['prompt']
                    and not {'gold_rating', 'answer_index'} & prompt.keys(), 'Prompt changed or GT present')
            require(prompt['final_rating_prefix'] == '\n\nFinal rating: '
                    and prompt['rating_choices'] == [f'<rating>{r}</rating>' for r in RATINGS]
                    and prompt['max_total_token_budget'] <= 16384, 'Prompt protocol changed')
        grouped[request['domain']].append(label['gold_rating'])
    for domain, values in grouped.items():
        require(len(values) == counts[domain] and Counter(values) == {r:counts[domain]//5 for r in RATINGS}, 'Domain count/balance differs')
    return manifest, requests, labels, prompts, {'status':'PASS', 'n_questions':total,
        'manifest_sha256':expected_sha, 'cache_manifest_sha256':manifest['cache_manifest_sha256'],
        'all_rows_identity_GT_source_input_SHA_checked':True, 'labels_only_from_separate_labels_jsonl':True}


def audit_references(config, labels, requests, cache_sha, counts=DOMAIN_COUNTS):
    path = Path(config['reference_audit'])
    require(digest(path) == config['reference_audit_sha256'], 'Prior independent audit seal changed')
    prior = read(path); total = len(labels)
    require(prior['status'] == 'PASS' and prior['samples_per_model'] == total
            and prior['cache_manifest_sha256'] == cache_sha, 'Prior audit cohort differs')
    campaign = Path(prior['campaign']); old_config_path = campaign/'campaign.json'
    config_key = str(old_config_path.relative_to(ROOT)) if old_config_path.is_relative_to(ROOT) else str(old_config_path)
    require(digest(old_config_path) == prior['final_report_files'][config_key], 'Reference campaign changed')
    old_config = read(old_config_path)
    directories = {v['role']:Path(v['directory']) for v in old_config['reference_models']}
    directories['step6000'] = campaign/old_config['queue'][0]['label']
    require(set(directories) == set(REFERENCES) and old_config['queue'][0]['step'] == 6000, 'Unexpected Decider references')
    results, decisions, proofs = {}, {}, {}
    for role, directory in directories.items():
        old_role = 'candidate' if role == 'step6000' else role
        proof = prior['source_files'][old_role]
        for filename, field in [('COMPLETE','suite_complete_sha256'),('run_config.json','run_config_sha256'),
                                ('predictions.jsonl','suite_predictions_sha256')]:
            require(digest(directory/filename) == proof[field], 'Reference result changed: '+role+'/'+filename)
        predictions = list(rows(directory/'predictions.jsonl'))
        require(len(predictions) == total, 'Reference prediction count differs')
        by_domain = {d:[] for d in counts}; decisions[role] = {}
        for label, request, pred in zip(labels, requests, predictions):
            require(all(label[k] == pred[k] for k in IDENTITY) and label['gold_rating'] == pred['gold_rating']
                    and label['answer_index'] == pred['answer_index'], 'Reference paired ID/GT mismatch')
            require(pred['input_ids_sha256'] == request['source_input_ids_sha256'], 'Reference native input SHA differs')
            require(type(pred['prediction']) is int and pred['predicted_rating'] == pred['prediction']+1 in RATINGS, 'Invalid reference rating')
            by_domain[label['domain']].append((label['gold_rating'],pred['predicted_rating']))
            decisions[role][label['index']] = {'rating':pred['predicted_rating'],'input_sha256':pred['input_ids_sha256']}
        results[role] = {'domains':{d:compute_metrics(v) for d,v in by_domain.items()}}
        for domain, value in results[role]['domains'].items():
            saved = prior['models'][old_role][domain]
            require(value['n_questions'] == counts[domain] == saved['n_questions'], 'Reference domain coverage changed')
            for ours, old in [('accuracy','accuracy'),('macro_f1','macro_f1'),('mae_valid','mae'),
                              ('hard_pearson_valid','hard_pearson'),('hard_spearman_valid','hard_spearman')]:
                close(value[ours], saved['metrics'][old])
        results[role]['overall'] = aggregate_domains(results[role]['domains'])
        proofs[role] = {'directory':str(directory),'source_audit_sha256':config['reference_audit_sha256'],
                        'predictions_sha256':proof['suite_predictions_sha256'],'weights_reloaded':False}
    return results, decisions, proofs


def generation_payload(prompt, model, stage, analysis):
    require(stage in ('analysis','final'), 'Unknown stage')
    value = {'model':model,'prompt':prompt if stage == 'analysis' else prompt+analysis+FINAL_PREFIX,
             'temperature':0,'seed':42,'max_tokens':512 if stage == 'analysis' else 32,
             'n':1,'stream':False,'echo':False,'add_special_tokens':False,'skip_special_tokens':True}
    if stage == 'final': value['structured_outputs'] = {'choice':CHOICES}
    return value


def validate_completion(stage, body, expected_model):
    value = json.loads(body)
    require(value['model'] == expected_model and len(value['choices']) == 1, 'Unexpected completion model/count')
    choice, usage = value['choices'][0], value['usage']
    require(choice.get('index',0) == 0 and isinstance(choice['text'],str) and choice['finish_reason'] in ('stop','length'),
            'Invalid raw completion')
    require(all(type(usage[k]) is int and usage[k] >= 0 for k in ('prompt_tokens','completion_tokens','total_tokens'))
            and usage['total_tokens'] == usage['prompt_tokens']+usage['completion_tokens'], 'Invalid completion token counts')
    require(usage['prompt_tokens'] == stage['expected_prompt_tokens'], 'Recorded server prompt token count differs')
    expected = {'text':choice['text'],'finish_reason':choice['finish_reason'],'usage':usage,
                'response_id':value.get('id'),'response_model':value['model']}
    require(stage['result'] == expected, 'Stage result differs from raw response')
    return expected


def audit_qwen_model(directory, model, input_dir, manifest, prompts, labels, counts=DOMAIN_COUNTS):
    config, complete = read(directory/'run_config.json'), read(directory/'COMPLETE')
    fingerprint = json_hash(config); total = len(labels); spec = manifest['models'][model]
    require(complete['status'] == 'PASS' and complete['config_sha256'] == fingerprint
            and complete['n_questions'] == config['n_questions'] == config['n_available_questions'] == total
            and config['pilot_per_domain'] is None, 'Model incomplete or pilot-only')
    require(config['model_key'] == config['model'] == model and config['model_spec'] == spec
            and config['stage'] == 'qwen_hist50_ood', 'Model identity/configuration differs')
    require(config['generation'] == GENERATION, 'Generation protocol differs')
    require(Path(config['manifest_path']).resolve() == (input_dir/'manifest.json').resolve()
            and config['manifest_sha256'] == digest(input_dir/'manifest.json')
            and config['cache_manifest_sha256'] == manifest['cache_manifest_sha256']
            and Path(config['input_path']).resolve() == (input_dir/spec['request_file']).resolve()
            and config['input_sha256'] == manifest['files'][spec['request_file']]['sha256'], 'Inference input binding differs')
    provenance = config['model_provenance']
    require(provenance['status'] == 'PASS' and provenance['model_key'] == model
            and Path(provenance['model_path']).resolve() == Path(spec['model_path']).resolve()
            and provenance['files_sha256'] == spec['model_files_sha256']
            and any(k.endswith('.safetensors') for k in provenance['files_sha256'])
            and 'config.json' in provenance['files_sha256'], 'Local model weights provenance differs')
    if config['model_provenance_path'] is not None:
        require(digest(config['model_provenance_path']) == config['model_provenance_sha256']
                and read(config['model_provenance_path']) == provenance, 'External model provenance changed')
    for name, sha in config['source_files_sha256'].items():
        require(digest(name) == sha, 'Evaluator implementation changed')
    required_files = {'run_config.json','predictions.jsonl','journal.jsonl','stage_manifest.json'}
    require(required_files <= set(complete['files_sha256']), 'Model COMPLETE lacks required seals')
    for name, sha in complete['files_sha256'].items():
        require(digest(safe_relative(directory,name)) == sha, 'Sealed model file changed: '+name)
    require(complete['predictions_sha256'] == complete['files_sha256']['predictions.jsonl'], 'Prediction seals disagree')
    predictions = list(rows(directory/'predictions.jsonl'))
    require(len(predictions) == total and all(type(p['index']) is int for p in predictions), 'Incomplete prediction count/indices')
    by_index = {p['index']:p for p in predictions}
    require(len(by_index) == total and set(by_index) == set(range(total)), 'Missing or duplicate prediction')
    stages = read(directory/'stage_manifest.json')
    require(stages['config_sha256'] == fingerprint and stages['n_stages'] == len(stages['files_sha256']) == 2*total,
            'Stage seal coverage differs from uniform two-stage protocol')
    journal = {}
    for sequence, event in enumerate(rows(directory/'journal.jsonl')):
        unsigned = dict(event); event_sha = unsigned.pop('event_sha256')
        require(json_hash(unsigned) == event_sha and event['config_sha256'] == fingerprint
                and event['sequence'] == sequence and event_sha not in journal, 'Journal hash/sequence differs')
        require(type(event['index']) is int and event['index'] in by_index and event['stage'] in ('analysis','final'), 'Journal index/stage invalid')
        row = prompts[event['index']]; prediction = by_index[event['index']]
        payload = generation_payload(row['prompt'],model,event['stage'],prediction['analysis_text'])
        require(event['id'] == row['id'] and event['request_sha256'] == json_hash(payload), 'Journal request changed')
        journal[event_sha] = event
    require(journal, 'Missing durable raw response journal')
    grouped = {d:[] for d in counts}; diagnostics = {d:Counter() for d in counts}
    visited = set(); statuses = Counter(); usage = Counter(); finishes = Counter()
    for label, prompt in zip(labels,prompts):
        pred = by_index[label['index']]
        require(all(pred[k] == label[k] == prompt[k] for k in IDENTITY)
                and all(pred[k] == prompt[k] for k in ('source_input_ids_sha256','prompt_sha256','state_sha256','rating_values')),
                'Prediction/input/GT identity mismatch')
        require(not {'gold_rating','answer_index','probabilities','confidence','nll','expected_rating'} & pred.keys(),
                'Prediction contains labels or fabricated distribution metrics')
        require(set(pred['stage_record_paths']) == {'analysis','final'}, 'Sample skipped one of the fixed stages')
        for stage_name in ('analysis','final'):
            name = pred['stage_record_paths'][stage_name]
            require(name == f"stages/{pred['index']:08d}.{stage_name}.json" and name not in visited
                    and name in stages['files_sha256'], 'Stage path/index binding differs')
            visited.add(name); path = safe_relative(directory,name)
            require(digest(path) == stages['files_sha256'][name], 'Stage file changed')
            stage = read(path); unsigned = dict(stage); recorded = unsigned.pop('record_sha256')
            require(json_hash(unsigned) == recorded and stage['config_sha256'] == fingerprint
                    and stage['index'] == pred['index'] and stage['id'] == pred['id'] and stage['stage'] == stage_name,
                    'Stage content/identity seal differs')
            payload = generation_payload(prompt['prompt'],model,stage_name,pred['analysis_text'])
            require(stage['request_sha256'] == json_hash(payload) and stage['request_prompt_sha256'] == text_hash(payload['prompt'])
                    and stage['request_parameters'] == {k:v for k,v in payload.items() if k != 'prompt'}, 'Stage request protocol differs')
            event = journal[stage['journal_event_sha256']]
            require(event['http_status'] == 200 and event['index'] == pred['index'] and event['stage'] == stage_name
                    and event['response_text'] == stage['response_text'] and event['request_sha256'] == stage['request_sha256']
                    and event['expected_prompt_tokens'] == stage['expected_prompt_tokens'], 'Stage not bound to successful raw journal response')
            result = validate_completion(stage,stage['response_text'],model)
            require(pred[stage_name+'_text'] == result['text'] and pred[stage_name+'_usage'] == result['usage']
                    and pred[stage_name+'_finish_reason'] == result['finish_reason'], 'Prediction derived completion differs')
            require(result['usage']['completion_tokens'] <= payload['max_tokens']
                    and result['usage']['prompt_tokens']+payload['max_tokens'] <= 16384, 'Completion budget exceeded')
            if stage_name == 'analysis':
                require(stage['expected_prompt_tokens'] == prompt['prompt_n_tokens'], 'Exported prompt was truncated or duplicated')
            usage.update({stage_name+'_'+k:v for k,v in result['usage'].items() if k in ('prompt_tokens','completion_tokens','total_tokens')})
            finishes[stage_name+'_'+result['finish_reason']] += 1
        parsed = CHOICES.index(pred['final_text'].strip())+1 if pred['final_text'].strip() in CHOICES else None
        status = 'ok' if parsed is not None else 'invalid_final_rating'
        analysis_empty = not pred['analysis_text'].strip()
        require(type(pred['analysis_empty']) is bool and pred['analysis_empty'] == analysis_empty, 'Empty-analysis diagnostic differs')
        require(pred['parse_status'] == status and pred['predicted_rating'] == parsed
                and (parsed is None or type(pred['predicted_rating']) is int)
                and pred['error'] == (None if status == 'ok' else status), 'Parsing outcome differs from original text')
        statuses[status] += 1; grouped[label['domain']].append((label['gold_rating'],parsed))
        diagnostics[label['domain']].update({'analysis_empty_count':int(analysis_empty),
            'analysis_length_count':int(pred['analysis_finish_reason'] == 'length'),
            'final_length_count':int(pred['final_finish_reason'] == 'length')})
    require(visited == set(stages['files_sha256']), 'Unexpected sealed stage')
    domains = {d:compute_metrics(v) for d,v in grouped.items()}
    for domain, value in domains.items():
        require(value['n_questions'] == counts[domain]
                and [p['support'] for p in value['per_class']] == [counts[domain]//5]*5, 'Prediction class coverage differs')
        for key, count in diagnostics[domain].items():
            value[key] = count; value[key.replace('_count','_rate')] = count/value['n_questions']
    overall = aggregate_domains(domains)
    require(complete['n_valid'] == overall['valid_count'] and complete['n_failed'] == overall['parse_failure_count'], 'COMPLETE coverage counts disagree')
    value = {'domains':domains,'overall':overall,'parse_status_counts':dict(statuses),'token_usage':dict(usage),
             'finish_reason_counts':dict(finishes),'decisions':{i:p['predicted_rating'] for i,p in by_index.items()}}
    for key in ('analysis_empty_count','analysis_length_count','final_length_count'):
        value[key] = sum(v[key] for v in diagnostics.values())
        value[key.replace('_count','_rate')] = value[key]/total
    proof = {'status':'PASS','n_questions':total,'directory':str(directory),'config_sha256':fingerprint,
             'run_config_sha256':digest(directory/'run_config.json'),'complete_sha256':digest(directory/'COMPLETE'),
             'files_sha256':complete['files_sha256'],'sealed_stages_audited':len(visited),'journal_events_audited':len(journal),
             'model_provenance':provenance,'server_version':config['server_version'],'valid_count':overall['valid_count'],
             'failure_count':overall['parse_failure_count'],'model_weights_rehashed':False}
    return value, proof


def audit_campaign(campaign, counts=DOMAIN_COUNTS):
    config = read(campaign/'campaign.json')
    require(config['n_questions'] == sum(counts.values()), 'Campaign question count differs')
    specs = {s['key']:s for s in config['models']}
    require(len(config['models']) == len(specs) == 2 and set(specs) == set(QWEN_MODELS), 'Unexpected Qwen model list')
    for name, sha in config.get('files_sha256',{}).items():
        require(digest(name) == sha, 'Prepared campaign source changed: '+name)
    input_dir = Path(config['inputs'])
    manifest,requests,labels,prompts,input_audit = audit_inputs(input_dir,config['input_manifest_sha256'],counts)
    qwen, audits = {}, {}
    for model in QWEN_MODELS:
        require(Path(specs[model]['model_path']).resolve() == Path(manifest['models'][model]['model_path']).resolve(), 'Campaign model path differs')
        qwen[model],audits[model] = audit_qwen_model(Path(specs[model]['directory']),model,input_dir,manifest,prompts[model],labels,counts)
    references,decisions,proofs = audit_references(config,labels,requests,manifest['cache_manifest_sha256'],counts)
    return make_payload(campaign,config,manifest,labels,qwen,references,decisions,input_audit,audits,proofs)


def make_payload(campaign, config, manifest, labels, qwen, references, decisions, input_audit, model_audits, reference_proofs):
    comparisons = {}
    for model in QWEN_MODELS:
        comparisons[model] = {}
        for reference in REFERENCES:
            comparisons[model][reference] = {}
            for domain in manifest['domains']:
                cohort = [row for row in labels if row['domain'] == domain]
                comparisons[model][reference][domain] = paired_comparison(
                    [r['gold_rating'] for r in cohort],
                    [qwen[model]['decisions'][r['index']] for r in cohort],
                    [decisions[reference][r['index']]['rating'] for r in cohort])
    models = {**references, **{key:{k:v for k,v in value.items() if k != 'decisions'} for key,value in qwen.items()}}
    return {'created_at':datetime.now().astimezone().isoformat(), 'campaign':str(campaign),
            'n_questions':len(labels), 'model_labels':LABELS, 'models':models, 'comparisons':comparisons,
            'metric_definitions':{
                'accuracy':'All fixed cohort rows; invalid/missing parsed ratings are incorrect.',
                'macro_f1':'Mean F1 across all five rating classes; failed parses count as FN for their gold class.',
                'mae_valid':'MAE only on valid parsed predictions; valid_metric_n is explicitly reported.',
                'hard_pearson_valid':'Pearson of gold vs hard predicted rating on valid parses only; undefined/constant returns null.',
                'hard_spearman_valid':'Pearson of average ranks, with ties; valid parses only.',
                'comparisons':'Full-sample accuracy/F1 deltas; MAE/correlation deltas use the identical Qwen-valid subset for both models.',
                'no_option_distribution':'Generated ratings have no native five-rating probability distribution; no expected rating/Pearson, NLL or confidence is synthesized.'},
            'audit':{'status':'PASS','n_questions':len(labels),'all_available_models_complete':True,
                     'all_paired_identities_GT_source_native_inputs_equal':True,'inputs':input_audit,
                     'models':model_audits,'reference_results':reference_proofs,
                     'campaign_sha256':digest(campaign/'campaign.json'),
                     'report_implementation_sha256':digest(Path(__file__)),
                     'all_qwen_parses_valid':all(m['overall']['parse_failure_count'] == 0 for m in qwen.values()),
                     'GPU':False,'network':False,'model_weights_loaded':False},
            'self_check_only':False}


def table(lines, headers, data):
    lines.extend(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |'])
    lines.extend('| '+' | '.join(map(str,row))+' |' for row in data)
    lines.append('')


def render_report(payload):
    models = payload['models']; domains = tuple(DOMAIN_COUNTS)
    number = lambda value: 'NA' if value is None else f'{value:.4f}'
    lines = ['# Qwen 生成式评分：相同长历史三域评测', '',
        f"固定同一份 {payload['n_questions']:,} 个用户、最后真实交互 GT、至少50条实际可见历史；每域五档等量。",
        'Qwen2.5-7B-Instruct 使用本地聊天模板，Qwen3-8B-Base 使用纯文本续写。所有样本采用相同两阶段流程：先生成分析（最多512 tokens），再通过固定前缀和五个完整标签约束生成评分（最多32 tokens）；temperature=0、seed=42。', '',
        '这里只比较硬评分。Qwen 没有原生五档概率分布，因此不生成期望评分相关系数、NLL 或置信度。Decider 对照采用 argmax 硬评分，历史推理结果复用封存记录。', '',
        'Accuracy 与 Macro-F1 的分母包含全部样本；解析失败计错，并成为真实评分档的 FN。MAE、Pearson、Spearman 仅在有效预测上计算，标注有效 N；相关系数未定义时记 NA。', '']
    if not payload['audit']['all_qwen_parses_valid']:
        lines += ['**存在解析失败：下表相关系数的样本范围可能不同。模型差值表已在同一个 Qwen 有效子集上重算 Decider，不能直接比较不同有效 N 的相关系数。**', '']
    table(lines, ['域','模型','总N','有效N','覆盖率','Accuracy','Macro-F1','MAE(有效)','Pearson(有效)','Spearman(有效)'],
          [[NAMES[d],LABELS[m],v['n_questions'],v['valid_metric_n'],f"{v['coverage']:.2%}",f"{v['accuracy']:.2%}",
            f"{v['macro_f1']:.2%}",number(v['mae_valid']),number(v['hard_pearson_valid']),number(v['hard_spearman_valid'])]
           for d in domains for m in (*REFERENCES,*QWEN_MODELS) for v in [models[m]['domains'][d]]])
    lines += ['## 同样本范围的变化', '', 'Accuracy/F1 为全量差值（百分点）；MAE/Pearson/Spearman 为双方相同有效子集上的绝对差值。', '']
    table(lines,['域','Qwen','对照','有效N','Accuracy Δ/pp','F1 Δ/pp','MAE Δ','Pearson Δ','Spearman Δ'],
          [[NAMES[d],LABELS[q],LABELS[r],v['valid_subset_n'],f"{100*v['all_sample_delta_accuracy']:+.2f}",
            f"{100*v['all_sample_delta_macro_f1']:+.2f}",number(v['valid_subset_delta_mae']),
            number(v['valid_subset_delta_hard_pearson']),number(v['valid_subset_delta_hard_spearman'])]
           for d in domains for q in QWEN_MODELS for r in REFERENCES for v in [payload['comparisons'][q][r][d]]])
    for domain in domains:
        lines += ['## '+NAMES[domain]+' 各评分档', '']
        table(lines,['评分','模型','GT数','预测数','解析失败','Precision','Recall','F1'],
              [[c['rating'],LABELS[m],c['support'],c['predicted_count'],c['parse_failure_count'],
                f"{c['precision']:.2%}",f"{c['recall']:.2%}",f"{c['f1']:.2%}"]
               for rating in range(5) for m in (*REFERENCES,*QWEN_MODELS) for c in [models[m]['domains'][domain]['per_class'][rating]]])
    lines += ['## 生成过程诊断', '', '分析为空仍执行评分阶段；最终合法评分计入有效预测。空分析及达到长度上限分别统计，不改变评分有效性。', '']
    table(lines,['域','模型','空分析数/率','分析length数/率','评分length数/率'],
          [[NAMES[d],LABELS[m],*[f"{v[key]} / {v[key.replace('_count','_rate')]:.2%}" for key in
             ('analysis_empty_count','analysis_length_count','final_length_count')]]
           for d in domains for m in QWEN_MODELS for v in [models[m]['domains'][d]]])
    lines += ['## 覆盖与来源', '',
        '每用户一个目标评分，相关系数表示跨用户评分关联，不等同于用户内推荐列表排序指标。未做模型差异显著性检验。相同可见历史并不意味着各模型使用相同 tokenizer、提示包装或推理预算。', '',
        f"缓存 manifest SHA：`{payload['audit']['inputs']['cache_manifest_sha256']}`。导出 manifest SHA：`{payload['audit']['inputs']['manifest_sha256']}`。",
        f"报告生成：{payload['created_at']}。仅在全部请求均有封存结果后生成报告；COMPLETE 表示覆盖完整，不代表解析失败率为零。", '']
    return '\n'.join(lines)


def write_reports(campaign, payload, stem):
    serialized = json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    report = render_report(payload)
    atomic(campaign/'comparison.json',serialized); atomic(campaign/'report.md',report)
    atomic(campaign/'paired_audit.json',json.dumps(payload['audit'],ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    atomic(stem.with_suffix('.json'),serialized); atomic(stem.with_suffix('.md'),report)
    stream = io.StringIO()
    metric_fields = ['n_questions','valid_count','parse_failure_count','coverage','accuracy','macro_f1',
                     'valid_metric_n','mae_valid','hard_pearson_valid','hard_spearman_valid']
    fields = ['domain','model','rating','support','predicted_count','class_parse_failure_count','precision','recall','f1',*metric_fields]
    writer = csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
    for domain in DOMAIN_COUNTS:
        for model in (*REFERENCES,*QWEN_MODELS):
            metrics = payload['models'][model]['domains'][domain]
            for entry in metrics['per_class']:
                writer.writerow({'domain':domain,'model':LABELS[model],
                    **{k:entry[k] for k in ('rating','support','predicted_count','precision','recall','f1')},
                    'class_parse_failure_count':entry['parse_failure_count'],**{k:metrics[k] for k in metric_fields}})
    atomic(stem.with_suffix('.csv'),stream.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True)
    args = parser.parse_args(); campaign = args.campaign.resolve()
    payload = audit_campaign(campaign)
    write_reports(campaign,payload,ROOT/'results/qwen_hist50_ood')
    print(json.dumps({'status':'PASS','n_questions':payload['n_questions'],
        'all_qwen_parses_valid':payload['audit']['all_qwen_parses_valid'],'report':str(campaign/'report.md')}),flush=True)


if __name__ == '__main__':
    main()
