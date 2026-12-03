#!/usr/bin/env python3
"""Read-only, sealed natural-retrieval and Decider reranking comparison.

Selection is audited against validation-only trial evidence before any test
metrics are joined. This command never starts inference or appends Markdown.
"""
from __future__ import annotations
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
import amazon_rerank_campaign_common as c
import evaluate_decider_amazon_natural_rerank as evaluator
from decider_usersim.amazon_natural_rerank import ranking_metrics, paired_user_bootstrap

TRIAL_IDS = ('bce_lr1e3', 'bce_lr3e4', 'softmax16_lr1e3')
TRIAL_RECIPES = {'bce_lr1e3': ('bce', .001, 1), 'bce_lr3e4': ('bce', .0003, 1),
                 'softmax16_lr1e3': ('sampled_softmax', .001, 16)}
POLICIES = ('sft4375', 'rl2084')
METRICS = ('recall_at_1', 'recall_at_5', 'recall_at_10', 'ndcg_at_5', 'ndcg_at_10', 'mrr_at_10', 'pool_recall')
SOURCES = ('scripts/report_amazon_sasrec_decider_rerank_v2.py', 'scripts/amazon_rerank_campaign_common.py',
           *evaluator.SOURCES)


def rows(path):
    with Path(path).open() as handle:
        for line in handle:
            c.require(bool(line.strip()), 'Blank report input record')
            yield json.loads(line)


def bind(path, evidence, expected=None):
    path = Path(path).resolve()
    actual = c.digest(path)
    c.require(expected is None or actual == expected, 'Report evidence changed: ' + str(path))
    c.require(str(path) not in evidence or evidence[str(path)] == actual, 'Conflicting report evidence digest')
    evidence[str(path)] = actual
    return actual


def bind_seal(directory, evidence):
    directory = Path(directory).resolve(); marker = c.verify_seal(directory)
    bind(directory / 'COMPLETE', evidence)
    if marker.get('manifest_sha256'):
        bind(directory / 'manifest.json', evidence, marker['manifest_sha256'])
    for name, sha in marker.get('files_sha256', {}).items():
        bind(directory / name, evidence, sha)
    for name, sha in marker.get('evidence_sha256', {}).items():
        bind(name, evidence, sha)
    return marker


def validation_key(trial):
    metrics = trial['best_validation']
    for key in ('ndcg_at_10', 'recall_at_10'):
        value = metrics[key]
        c.require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1,
                  'Trial selection requires finite all-cohort validation metrics')
    c.require(type(trial['order']) is int and trial['order'] >= 0, 'Missing frozen trial order')
    return metrics['ndcg_at_10'], metrics['recall_at_10'], -trial['order']


def select_validation_trial(trials):
    c.require(len(trials) == 3 and {trial['trial_id'] for trial in trials} == set(TRIAL_IDS)
              and len({trial['order'] for trial in trials}) == len(trials), 'Need all three unique completed trials')
    return max(trials, key=validation_key)


def verify_selected_models(path, campaign, data, evidence):
    path, campaign, data = Path(path).resolve(), Path(campaign).resolve(), Path(data).resolve()
    payload = c.read(path)
    c.require(payload.get('schema') == 'amazon_sasrec_v2_val_selected_models_v1'
              and payload.get('status') == 'PASS' and payload.get('selection_metric') == 'all_cohort_ndcg_at_10'
              and payload.get('test_used_for_selection') is False
              and set(payload['domains']) == set(c.DOMAINS), 'Model selection must be validation-only and cover all domains')
    c.require(bool(payload.get('evidence_sha256')), 'Selection lacks immutable trial evidence')
    for name, sha in payload['evidence_sha256'].items(): bind(name, evidence, sha)
    bind(path, evidence)
    for domain, chosen in payload['domains'].items():
        trials = chosen['trial_results']; best = select_validation_trial(trials)
        c.require(chosen['trial_id'] == best['trial_id'] and chosen['best_validation'] == best['best_validation']
                  and Path(chosen['checkpoint']).resolve() == Path(best['best_checkpoint']).resolve(),
                  'Chosen trial is not validation NDCG/Recall/order winner')
        data_manifest_sha = bind(data / domain / 'manifest.json', evidence)
        dataset_manifest = c.read(data / domain / 'manifest.json')
        for trial in trials:
            out = Path(trial['out']).resolve(); checkpoint = Path(trial['best_checkpoint']).resolve()
            c.require(out.is_relative_to(campaign) and checkpoint.is_relative_to(out / 'checkpoints'),
                      'Selected trial/checkpoint is outside its campaign')
            bind(out / 'FINISHED.json', evidence, trial['finished_sha256'])
            bind(out / 'run_config.json', evidence, trial['config_sha256'])
            bind(checkpoint / 'COMPLETE', evidence, trial['best_checkpoint_complete_sha256'])
            c.require(all(str(file.resolve()) in payload['evidence_sha256'] for file in
                          (out / 'FINISHED.json', out / 'run_config.json', checkpoint / 'COMPLETE')),
                      'Selection seal omitted a completed trial/config/best checkpoint')
            finished, config = c.read(out / 'FINISHED.json'), c.read(out / 'run_config.json')
            marker = bind_seal(checkpoint, evidence)
            c.require(set(marker.get('files_sha256', {})) == {'model.pt', 'config.json', 'progress.json', 'training_state.pt'},
                      'Selected SASRec requires its full model/optimizer/RNG checkpoint seal')
            c.require(c.read(checkpoint / 'config.json') == config and config.get('schema') == 'amazon_sasrec_v2_training_v1'
                      and config.get('domain') == domain and config.get('smoke') is False
                      and Path(config['out']).resolve() == out and Path(config['data']).resolve() == data / domain
                      and config['data_identity']['manifest_sha256'] == data_manifest_sha,
                      'Trial checkpoint belongs to another fit dataset/configuration')
            c.require((config['objective'], config['lr'], config['n_negatives']) == TRIAL_RECIPES[trial['trial_id']]
                      and config['model']['hidden_dim'] == 128 and config['model']['num_layers'] == 2
                      and config['model']['num_heads'] == 2 and config['model']['max_length'] == 200,
                      'Trial recipe differs from its frozen experiment label')
            c.require(finished.get('status') == 'PASS' and finished.get('test_used_for_selection') is False
                      and finished.get('selection_metric') == 'all_cohort_ndcg_at_10'
                      and finished['best_validation'] == trial['best_validation']
                      and Path(finished['best_checkpoint']).resolve() == checkpoint
                      and finished['best_checkpoint_complete_sha256'] == trial['best_checkpoint_complete_sha256']
                      and finished['config_sha256'] == trial['config_sha256']
                      and finished['progress']['epoch'] == trial['completed_epochs']
                      and trial['completed_epochs'] >= config['min_epochs']
                      and trial['best_validation']['n_questions'] == dataset_manifest['counts']['validation'],
                      'Trial completion/validation cohort differs from selected proof')
            progress = c.read(checkpoint / 'progress.json')
            c.require(progress['best_validation'] == trial['best_validation']
                      and progress['last_validation'] == trial['best_validation'], 'Best checkpoint has another validation score')
            c.require(bool(config.get('source_sha256')) and finished['source_sha256'] == config['source_sha256'],
                      'Trial source identity is absent or different')
            for name, sha in config['source_sha256'].items():
                bind(name if Path(name).is_absolute() else ROOT / name, evidence, sha)
    return payload


def ranking_record(label, candidates):
    c.require(isinstance(candidates, list) and all(isinstance(item, str) and item for item in candidates)
              and len(candidates) == len(set(candidates)), 'Ranking candidates must be distinct raw item IDs')
    return {'sample_id': label['sample_id'], 'domain': label['domain'], 'user_id': label['user_id'],
            'candidate_item_ids': list(candidates), 'reranked_item_ids': list(candidates)}


def verify_labels_against_data(labels, data, evidence):
    expected = {}
    for domain in c.DOMAINS:
        directory = Path(data) / domain; manifest = c.read(directory / 'manifest.json')
        path = directory / 'test.jsonl'; bind(path, evidence, manifest['files']['test.jsonl']['sha256'])
        records = list(rows(path))
        c.require(len(records) == manifest['counts']['test'], 'Frozen domain test cohort count changed')
        for row in records:
            c.require(row['sample_id'] not in expected, 'Duplicate frozen data test target')
            expected[row['sample_id']] = row
    c.require(len(labels) == len({row['sample_id'] for row in labels}) == len(expected)
              and {row['sample_id'] for row in labels} == set(expected), 'Independent metric labels dropped or changed test queries')
    for label in labels:
        frozen = expected[label['sample_id']]
        c.require(all(label[key] == frozen[key] for key in ('domain', 'user_id', 'target_timestamp', 'split'))
                  and label['target_item_id'] == frozen['raw_target_item_id']
                  and label['target_source_id'] == frozen['raw_target_source_id'], 'Independent metric physical GT differs from original frozen source')


def convert_legacy_rankings(records, vocab_items, labels, k=10):
    """Map old local indices to raw item IDs before comparing the fixed GTs."""
    c.require(vocab_items and vocab_items[0] is None and len(set(vocab_items[1:])) == len(vocab_items) - 1,
              'Legacy vocabulary lacks unique raw IDs/PAD0')
    truth = {label['sample_id']: label for label in labels}
    c.require(len(truth) == len(labels), 'Duplicate legacy comparison labels')
    selected = {}; seen = set()
    for record in records:
        sample = record['sample_id']
        c.require(sample not in seen, 'Duplicate legacy ranked query'); seen.add(sample)
        if sample not in truth: continue
        indices = record['top_item_indices'][:k]
        c.require(len(indices) == len(set(indices)) == k
                  and all(type(index) is int and 0 < index < len(vocab_items) for index in indices),
                  'Invalid legacy Top-K indices')
        selected[sample] = ranking_record(truth[sample], [vocab_items[index] for index in indices])
    c.require(set(selected) == set(truth), 'Legacy ranking omitted one of the fixed test queries')
    return [selected[label['sample_id']] for label in labels]


def check_identical_inputs(left, right):
    c.require(len(left) == len(right) and len({row['sample_id'] for row in left}) == len(left),
              'Paired inputs must have identical unique coverage')
    keys = ('sample_id', 'domain', 'user_id', 'index', 'input_ids_sha256', 'candidate_item_ids',
            'prompt_candidate_item_ids', 'n_options', 'permutation_seed')
    for old, new in zip(left, right):
        c.require(all(old[key] == new[key] for key in keys), 'SFT/RL changed input hashes, candidate pool, or prompt order')


def summary_values(group, model):
    n = len(group)
    return {'n_questions': n, 'gt_absent_count': sum(not row[model]['pool_recall'] for row in group),
            **{key: math.fsum(row[model][key] for row in group) / n for key in METRICS}}


def normalized_metrics(predictions, labels):
    result = ranking_metrics(predictions, labels)
    records = result['per_query']
    for row in records:
        for model in ('sasrec', 'decider'):
            rank = row[model]['gt_rank']
            row[model]['mrr_at_10'] = 1 / rank if rank is not None and rank <= 10 else 0.
    return {'overall': summary_values(records, 'decider'),
            'by_domain': {domain: summary_values([row for row in records if row['domain'] == domain], 'decider')
                          for domain in sorted({row['domain'] for row in records})}, 'per_query': records}


def paired_comparison(left, right, *, resamples=2000, seed=42, same_pool=True):
    c.require(len(left) == len(right) and bool(left), 'Paired comparison requires equal nonempty cohorts')
    c.require(len({row['sample_id'] for row in left}) == len(left), 'Paired comparison has duplicate IDs')
    pairs = []
    for old, new in zip(left, right):
        c.require(all(old[key] == new[key] for key in ('sample_id', 'domain', 'user_id')),
                  'Paired comparison target/query order differs')
        if same_pool:
            c.require(old['pool_size'] == new['pool_size'] and old['decider']['pool_recall'] == new['decider']['pool_recall'],
                      'Paired reranking changed pool size/GT inclusion')
        a, b = deepcopy(old['decider']), deepcopy(new['decider'])
        # Reuse the tested cluster sampler, explicitly restricting its MRR channel to @10.
        a['mrr_at_pool'], b['mrr_at_pool'] = a['mrr_at_10'], b['mrr_at_10']
        pairs.append({'sample_id': old['sample_id'], 'domain': old['domain'], 'user_id': old['user_id'],
                      'sasrec': a, 'decider': b})
    def summarize(group):
        bootstrap = paired_user_bootstrap(group, resamples=resamples, seed=seed)
        bootstrap['intervals']['mrr_at_10'] = bootstrap['intervals'].pop('mrr_at_pool')
        return {'n_questions': len(group), 'delta_right_minus_left': {
            key: math.fsum(row['decider'][key] - row['sasrec'][key] for row in group) / len(group) for key in METRICS},
            'paired_ci95': bootstrap, 'same_candidate_pool': same_pool}
    return {'overall': summarize(pairs), 'by_domain': {
        domain: summarize([row for row in pairs if row['domain'] == domain]) for domain in sorted({row['domain'] for row in pairs})}}


def load_rankings(directory, labels, domain, data_manifest, evidence, *, checkpoint=None, policy='sasrec', k=10):
    directory = Path(directory).resolve(); marker = bind_seal(directory, evidence)
    manifest = c.read(directory / 'ranking_manifest.json')
    c.require(manifest.get('schema') == 'amazon_sasrec_v2_rank_v1' and manifest.get('status') == 'PASS'
              and manifest.get('domain') == domain and manifest.get('k') == k and manifest.get('policy') == policy
              and manifest['n_questions'] == len(labels) and manifest['data_manifest_sha256'] == c.digest(data_manifest)
              and manifest['predictions_sha256'] == c.digest(directory / 'predictions.jsonl')
              and marker['ranking_manifest_sha256'] == c.digest(directory / 'ranking_manifest.json'),
              'Natural rankings use another fit dataset/K/query cohort')
    c.require(set(marker['files_sha256']) == {'ranking_manifest.json', 'predictions.jsonl'},
              'Ranking seal omitted raw model predictions')
    source = c.read(data_manifest)
    c.require(manifest['vocab_sha256'] == source['files']['vocab.json']['sha256']
              and manifest['queries_sha256'] == source['files']['queries_test.jsonl']['sha256']
              and manifest['popularity_sha256'] == source['files']['popularity.json']['sha256'],
              'Natural ranks use another fit vocabulary/query history/popularity')
    if checkpoint is not None:
        identity = manifest['checkpoint']
        c.require(Path(identity['path']).resolve() == Path(checkpoint).resolve()
                  and identity['complete_sha256'] == c.digest(Path(checkpoint) / 'COMPLETE')
                  and identity['files_sha256'] == c.read(Path(checkpoint) / 'COMPLETE')['files_sha256']
                  and identity['config'] == c.read(Path(checkpoint) / 'config.json')
                  and identity['progress'] == c.read(Path(checkpoint) / 'progress.json'),
                  'Test ranking checkpoint differs from validation-selected checkpoint')
        bind_seal(checkpoint, evidence)
    else:
        c.require(manifest['checkpoint'] is None, 'Popularity must not borrow a test-selected model')
    for name, sha in manifest['source_sha256'].items(): bind(name if Path(name).is_absolute() else ROOT / name, evidence, sha)
    original = list(rows(directory / 'predictions.jsonl'))
    queries_path = Path(data_manifest).parent / 'queries_test.jsonl'
    bind(queries_path, evidence, manifest['queries_sha256'])
    queries = {row['sample_id']: row for row in rows(queries_path)}
    catalog = set(c.read(Path(data_manifest).parent / 'vocab.json')['items'][1:])
    expected = {label['sample_id']: label for label in labels}; found = {}
    for row in original:
        c.require(row['sample_id'] in expected and row['sample_id'] not in found and row['domain'] == domain,
                  'Natural ranking omitted/duplicated/misassigned a fixed test query')
        found[row['sample_id']] = ranking_record(expected[row['sample_id']], row['candidate_item_ids'])
        c.require(len(row['candidate_scores']) == len(row['candidate_item_ids']) <= k
                  and all(type(score) in (float, int) and math.isfinite(score) for score in row['candidate_scores'])
                  and row['candidate_scores'] == sorted(row['candidate_scores'], reverse=True),
                  'Natural ranking score/pool length invalid')
        query = queries[row['sample_id']]; seen = set(query['history_item_ids'])
        available = len(catalog) - sum(item in catalog for item in seen)
        c.require(set(row['candidate_item_ids']) <= catalog and not set(row['candidate_item_ids']) & seen
                  and len(row['candidate_item_ids']) == min(k, available)
                  and row['known_history_count'] == len(query['history'])
                  and row['fitted_catalog_candidate_count'] == available,
                  'Natural ranks contain unknown/seen items or drop available candidates')
        if checkpoint is not None:
            c.require(row['checkpoint_sha256'] == manifest['checkpoint']['files_sha256']['model.pt'],
                      'Ranking row belongs to another actual SASRec tensor file')
    c.require(set(found) == set(expected), 'Missing fixed test questions, including absent GTs')
    return [found[label['sample_id']] for label in labels]


def legacy_rankings(old_campaign, prepared, labels, evidence):
    result = {}
    selected_sha = bind(Path(prepared) / 'targets.jsonl', evidence)
    for domain in c.DOMAINS:
        prior = Path(prepared) / 'sasrec_input' / domain
        rank_dir = Path(old_campaign) / 'ranked'
        manifest_path = rank_dir / f'ranked.{domain}.manifest.json'; manifest = c.read(manifest_path)
        bind(manifest_path, evidence)
        c.require(manifest.get('status') == 'PASS' and manifest.get('domain') == domain
                  and manifest.get('no_future_decider_target') is True and manifest['selection_sha256'] == selected_sha
                  and manifest['fit_max_timestamp'] < manifest['cutoff'], 'Legacy prior/selection is not frozen past-only retrieval')
        identity = manifest['prior_identity']
        c.require(Path(identity['path']).resolve(strict=True) == prior.resolve(strict=True)
                  and identity['vocab_sha256'] == bind(prior / 'vocab.json', evidence)
                  and identity['manifest_sha256'] == bind(prior / 'manifest.json', evidence), 'Legacy prior path/vocab changed')
        bind(prior / 'sequences.jsonl', evidence, identity['sequences_sha256'])
        prior_manifest = c.read(prior / 'manifest.json')
        c.require(manifest['train_item_ids'] == prior_manifest['fit_item_ids']
                  and manifest['fit_max_timestamp'] == prior_manifest['fit_max_timestamp']
                  and manifest['cutoff'] == prior_manifest['cutoff'], 'Legacy rank used another fitted item/time pool')
        checkpoint = Path(manifest['checkpoint_directory']).resolve()
        marker = bind_seal(checkpoint, evidence)
        c.require(set(marker['files_sha256']) == {'model.pt', 'config.json', 'progress.json'}
                  and marker['files_sha256'] == manifest['checkpoint_files_sha256']
                  and marker['files_sha256']['model.pt'] == manifest['checkpoint_sha256']
                  and c.digest(checkpoint / 'COMPLETE') == manifest['checkpoint_complete_sha256'], 'Legacy SASRec checkpoint changed')
        config = c.read(checkpoint / 'config.json')
        c.require(config['prior'] == identity and config['source_sha256'] == manifest['source_sha256'], 'Legacy fitted source differs')
        finished_path = Path(old_campaign) / 'sasrec' / domain / 'FINISHED.json'
        bind(finished_path, evidence); finished = c.read(finished_path)
        c.require(finished.get('status') == 'PASS' and Path(finished['best_checkpoint']).resolve() == checkpoint
                  and finished['prior'] == identity and finished['best_checkpoint_complete_sha256'] == manifest['checkpoint_complete_sha256'],
                  'Legacy reference differs from its completed prior-validation-selected best model')
        bind(finished_path.with_name('run_config.json'), evidence, finished['config_sha256'])
        for name, sha in config['source_sha256'].items(): bind(name, evidence, sha)
        rank_path = rank_dir / f'ranked.{domain}.jsonl'; bind(rank_path, evidence, manifest['ranked_sha256'])
        subset = [label for label in labels if label['domain'] == domain]
        ranked_rows = list(rows(rank_path)); fit_pool = set(prior_manifest['fit_item_ids'])
        c.require(all(set(row['top_item_indices']) <= fit_pool and len(row['scores']) == len(row['top_item_indices'])
                      and all(type(score) in (int, float) and math.isfinite(score) for score in row['scores'])
                      and row['scores'] == sorted(row['scores'], reverse=True) for row in ranked_rows),
                  'Legacy candidate IDs/scores are outside the actual fitted catalog')
        result.update({row['sample_id']: row for row in convert_legacy_rankings(ranked_rows, c.read(prior / 'vocab.json')['items'], subset)})
    c.require(set(result) == {label['sample_id'] for label in labels}, 'Legacy fixed test cohort is incomplete')
    return [result[label['sample_id']] for label in labels]


def case_examples(labels, sft, rl, limit=3):
    truth = {row['sample_id']: row for row in labels}; examples = []
    pairs = []
    for old, new in zip(sft, rl):
        gt = truth[old['sample_id']]['target_item_id']
        a = old['reranked_item_ids'].index(gt) + 1 if gt in old['reranked_item_ids'] else None
        b = new['reranked_item_ids'].index(gt) + 1 if gt in new['reranked_item_ids'] else None
        pairs.append((old, new, gt, a, b))
    categories = {'rl_rank_improved': [row for row in pairs if row[3] is not None and row[4] < row[3]],
                  'rl_rank_worsened': [row for row in pairs if row[3] is not None and row[4] > row[3]],
                  'gt_absent_from_natural_pool': [row for row in pairs if row[3] is None]}
    for kind, group in categories.items():
        for old, new, gt, a, b in sorted(group, key=lambda row: row[0]['sample_id'])[:limit]:
            examples.append({'kind': kind, 'sample_id': old['sample_id'], 'domain': old['domain'], 'gt_item_id': gt,
                'sasrec_item_ids': old['candidate_item_ids'], 'sft_item_ids': old['reranked_item_ids'],
                'rl_item_ids': new['reranked_item_ids'], 'sft_gt_rank': a, 'rl_gt_rank': b})
    return examples


def build_report(campaign=c.OUT, data=c.DATA, *, resamples=2000, seed=42):
    campaign, data = Path(campaign).resolve(), Path(data).resolve(); evidence = {}
    plan = c.read(campaign / 'plan.json'); bind(campaign / 'plan.json', evidence)
    k = plan.get('candidate_k', plan.get('requested_k', plan.get('k')))
    c.require(type(k) is int and k in (10, 20, 50), 'Report requires frozen natural Top-K (10/20/50)')
    data_path = plan.get('data', plan.get('dataset'))
    if data_path is not None: c.require(Path(data_path).resolve() == data, 'Campaign plan points to another dataset')
    for field in ('source_sha256', 'evidence_sha256'):
        c.require(bool(plan.get(field)), 'Campaign plan lacks source/data evidence')
        for name, sha in plan[field].items(): bind(name if Path(name).is_absolute() else ROOT / name, evidence, sha)
    bind_seal(data, evidence)
    c.require(isinstance(plan.get('dataset'), dict) and plan['dataset'] == c.read(data / 'manifest.json'),
              'Collection manifest differs from its immutable campaign plan')
    selection = verify_selected_models(campaign / 'selected_models.json', campaign, data, evidence)
    native = campaign / 'native/test'; label_dir = campaign / 'labels/test'
    bind_seal(native, evidence); bind_seal(label_dir, evidence)
    native_manifest = c.read(native / 'manifest.json'); label_manifest = c.read(label_dir / 'manifest.json')
    c.require(native_manifest['requested_k'] == k and native_manifest['split'] == label_manifest['split'] == 'test'
              and label_manifest['native_manifest_sha256'] == c.digest(native / 'manifest.json'), 'Labels/native bind another natural pool')
    c.require(bool(native_manifest.get('source_evidence_sha256'))
              and native_manifest['source_evidence_sha256'] == label_manifest['source_evidence_sha256'],
              'Independent labels/native came from different source evidence')
    for name, sha in native_manifest['source_evidence_sha256'].items(): bind(name, evidence, sha)
    label_path = (label_dir / label_manifest['labels_file']).resolve()
    c.require(label_path.parent == label_dir, 'Labels escaped independent supervision directory')
    bind(label_path, evidence, label_manifest['labels_sha256']); labels = list(rows(label_path))
    c.require(len(labels) == len({label['sample_id'] for label in labels}) == 5000
              and label_manifest['n_questions'] == native_manifest['n_questions'] == 5000
              and {label['domain'] for label in labels} == set(c.DOMAINS), 'Fixed 5000 test questions were dropped or changed')
    verify_labels_against_data(labels, data, evidence)
    original, popularity = {}, {}; popularity_ready = all((campaign / 'popularity/test' / domain / 'COMPLETE').exists() for domain in c.DOMAINS)
    for domain in c.DOMAINS:
        subset = [label for label in labels if label['domain'] == domain]
        mapped = load_rankings(campaign / 'ranked/test' / domain, subset, domain, data / domain / 'manifest.json', evidence,
                              checkpoint=selection['domains'][domain]['checkpoint'], k=k)
        original.update({row['sample_id']: row for row in mapped})
        if popularity_ready:
            mapped = load_rankings(campaign / 'popularity/test' / domain, subset, domain, data / domain / 'manifest.json', evidence,
                                  policy='popularity', k=k)
            popularity.update({row['sample_id']: row for row in mapped})
    original = [original[label['sample_id']] for label in labels]
    configs, predictions = {}, {}
    for policy in POLICIES:
        directory = campaign / 'inference' / policy
        configs[policy], predictions[policy] = evaluator.audit_evaluation(directory)
        bind_seal(directory, evidence)
        c.require(configs[policy]['policy'] == policy and configs[policy]['data_manifest_sha256'] == c.digest(native / 'manifest.json')
                  and Path(configs[policy]['data']).resolve() == native and configs[policy]['n_questions'] == 5000,
                  'Scored checkpoint/data differs from the fixed campaign')
    check_identical_inputs(predictions['sft4375'], predictions['rl2084'])
    c.require(configs['sft4375']['base'] == configs['rl2084']['base']
              and configs['sft4375']['source_sha256'] == configs['rl2084']['source_sha256']
              and configs['sft4375']['packages'] == configs['rl2084']['packages'], 'Compared models used different scoring protocols')
    original_by_id = {row['sample_id']: row for row in original}
    for policy in POLICIES:
        for record in predictions[policy]:
            c.require(record['candidate_item_ids'] == original_by_id[record['sample_id']]['candidate_item_ids'],
                      'Decider candidate pool differs from selected SASRec natural pool')
    first_manifest = c.read(data / c.DOMAINS[0] / 'manifest.json')
    prepared = Path(first_manifest['original_target_identity']['prepared'])
    old_campaign = Path(plan.get('old_campaign', c.PREVIOUS))
    legacy = legacy_rankings(old_campaign, prepared, labels, evidence)
    all_predictions = {'legacy_early_sasrec': legacy, 'sasrec_v2': original, **predictions}
    if popularity_ready: all_predictions['fit_popularity'] = [popularity[label['sample_id']] for label in labels]
    metrics = {name: normalized_metrics(records, labels) for name, records in all_predictions.items()}
    comparisons = {}
    for left, right in (('sasrec_v2', 'sft4375'), ('sasrec_v2', 'rl2084'), ('sft4375', 'rl2084')):
        comparisons[right + '_minus_' + left] = paired_comparison(metrics[left]['per_query'], metrics[right]['per_query'],
                                                                 resamples=resamples, seed=seed)
    comparisons['sasrec_v2_minus_legacy_early_sasrec'] = paired_comparison(
        metrics['legacy_early_sasrec']['per_query'], metrics['sasrec_v2']['per_query'],
        resamples=resamples, seed=seed, same_pool=False)
    if popularity_ready:
        comparisons['sasrec_v2_minus_fit_popularity'] = paired_comparison(
            metrics['fit_popularity']['per_query'], metrics['sasrec_v2']['per_query'],
            resamples=resamples, seed=seed, same_pool=False)
    for name in ('sft4375', 'rl2084'):
        for old, new in zip(metrics['sasrec_v2']['per_query'], metrics[name]['per_query']):
            c.require(old['decider']['pool_recall'] == new['decider']['pool_recall']
                      and (k > 10 or old['decider']['recall_at_10'] == new['decider']['recall_at_10']), 'Pool recall conservation failed')
    per_query = []
    for i, label in enumerate(labels):
        per_query.append({**label, 'models': {name: records['per_query'][i]['decider'] for name, records in metrics.items()},
                          'new_pool_size': metrics['sasrec_v2']['per_query'][i]['pool_size']})
    for name in dict.fromkeys(SOURCES): bind(ROOT / name, evidence)
    for result in metrics.values(): result.pop('per_query')
    return {'status': 'PASS', 'schema': 'amazon_sasrec_decider_natural_rerank_report_v2',
        'campaign': str(campaign), 'data': str(data), 'requested_k': k, 'n_questions': len(labels),
        'selected_models': selection, 'metrics': metrics, 'comparisons': comparisons,
        'popularity_baseline_available': popularity_ready, 'pool_recall_invariant': True,
        'same_inputs_and_candidate_pools': True, 'gt_injection': False, 'cold_and_absent_gt_in_denominator': True,
        'confidence_intervals': {'resamples': resamples, 'seed': seed, 'unit': 'global user_id clustered paired query-weighted'},
        'legacy_comparison_limitation': 'Old/new SASRec differ in cutoff, eligible users, catalog size, optimizer exposure and selector; not a pure architecture/training ablation.',
        'case_examples': case_examples(labels, predictions['sft4375'], predictions['rl2084']),
        'per_query': per_query, 'evidence_sha256': evidence,
        'paths': {'native': str(native), 'labels': str(label_dir), 'selected_models': str(campaign / 'selected_models.json'),
                  'inference': {policy: str(campaign / 'inference' / policy) for policy in POLICIES}}}


def fmt(value):
    return 'NA' if value is None else f'{value:.4f}'


def report_markdown(payload):
    lines = ['# Amazon 自然候选召回与 Decider 概率重排', '',
        f'固定原始 **5,000 条测试问题**，SASRec 自然 Top-{payload["requested_k"]}；不补 GT，GT 缺失和冷商品均保留在分母。',
        '任务 GT 是下一条实际记录的 review item；这里测量该目标在召回及重排中的位置。',
        '每个 query 对完整候选池只进行一次 joint softmax，使用对应 item 概率排序；SFT4375 与 RL2084 的输入 token、候选 item 与顺序完全一致。', '',
        '三个 SASRec trial 只使用原验证集的全样本 NDCG@10 选权重；并列时依次比较验证 Recall@10、预定 trial 顺序。test 不参与选择。', '',
        '| 范围 | 方法 | N | Recall/Hit@1 | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | MRR@10 | 候选池召回 | GT缺失 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    order = ('legacy_early_sasrec', 'fit_popularity', 'sasrec_v2', 'sft4375', 'rl2084')
    for scope in ('overall', *c.DOMAINS):
        for name in order:
            if name not in payload['metrics']: continue
            group = payload['metrics'][name]['overall'] if scope == 'overall' else payload['metrics'][name]['by_domain'][scope]
            lines.append(f'| {scope} | {name} | {group["n_questions"]} | ' +
                         ' | '.join(fmt(group[key]) for key in METRICS) + f' | {group["gt_absent_count"]} |')
    lines += ['', 'Recall@K 与 Hit@K 在单一 GT 的任务中相同。MRR@10 对 rank>10 或未召回的 GT 记 0。',
        '候选池召回在重排前后严格相同；当池大小为10时，Recall@10也严格相同。重排的收益来自前列排名变化。',
        '旧 SASRec 的拟合截止、目录大小、用户集合、训练量和验证权重选择均与新版不同，因此旧/新结果不是单因素训练消融。', '',
        '## 配对提升与95%区间', '', '| 范围 | 比较（右减左） | 指标 | Δ | 95%区间 |', '|---|---|---|---:|---|']
    for name, comparison in payload['comparisons'].items():
        for scope in ('overall', *c.DOMAINS):
            group = comparison['overall'] if scope == 'overall' else comparison['by_domain'][scope]
            for metric, limits in group['paired_ci95']['intervals'].items():
                lines.append(f'| {scope} | {name} | {metric} | {fmt(group["delta_right_minus_left"][metric])} | '
                             f'[{fmt(limits["low"])}, {fmt(limits["high"])}] |')
    lines += ['', f'配对 bootstrap：{payload["confidence_intervals"]["resamples"]} 次，seed={payload["confidence_intervals"]["seed"]}；'
        '按全局 user_id 成组抽样，保留同一用户跨域问题，指标按问题数加权。', '', '## 权重选择', '']
    for domain, selected in payload['selected_models']['domains'].items():
        lines.append(f'- {domain}：{selected["trial_id"]}；验证 NDCG@10={fmt(selected["best_validation"]["ndcg_at_10"])}，'
                     f'Recall@10={fmt(selected["best_validation"]["recall_at_10"])}；checkpoint `{selected["checkpoint"]}`。')
    lines += ['', '## 示例', '', '这些示例用于展示 GT 的名次变化，不能替代全量结果；不展示用户原始历史。', '']
    for case in payload['case_examples']:
        lines.append(f'- {case["kind"]} / {case["domain"]} / `{case["sample_id"]}`：GT `{case["gt_item_id"]}`，'
                     f'SFT rank={case["sft_gt_rank"]} → RL rank={case["rl_gt_rank"]}。')
    if not payload['popularity_baseline_available']:
        lines += ['', '本次封存报告尚未包含 popularity baseline，避免把未完成结果记为0。']
    lines += ['', '所有汇总从完整原始预测重算；comparison.json 保存验证选择和SHA证据，per_query.jsonl 保存逐问题GT名次与指标。',
        '候选 item 是名义类别；此处不计算随机位置的 Pearson/Spearman，也不把 GT 人工插入后的选择题准确率作为端到端召回。', '']
    return '\n'.join(lines)


def write_report(directory, payload):
    directory = Path(directory).resolve()
    c.require(payload.get('status') == 'PASS' and bool(payload.get('evidence_sha256'))
              and len(payload['per_query']) == payload['n_questions'], 'Only a complete audited PASS report may be sealed')
    records = payload['per_query']; public = {key: value for key, value in payload.items() if key != 'per_query'}
    fingerprint = hashlib.sha256(json.dumps(public, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    if (directory / 'COMPLETE').exists():
        marker = c.verify_seal(directory)
        c.require(marker.get('payload_sha256') == fingerprint and c.read(directory / 'comparison.json') == public
                  and list(rows(directory / 'per_query.jsonl')) == records, 'Refusing changed immutable report')
        return marker
    c.require(not directory.exists(), 'Partial or other final report already exists')
    directory.mkdir(parents=True)
    c.atomic_json(directory / 'comparison.json', public)
    with (directory / 'per_query.jsonl').open('x') as handle:
        for row in records: handle.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
    (directory / 'report.md').write_text(report_markdown(public))
    marker = {'status': 'PASS', 'schema': public['schema'], 'payload_sha256': fingerprint,
        'files_sha256': {name: c.digest(directory / name) for name in ('comparison.json', 'per_query.jsonl', 'report.md')},
        'evidence_sha256': public['evidence_sha256']}
    c.atomic_json(directory / 'COMPLETE', marker); c.verify_seal(directory)
    return marker


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=c.OUT); parser.add_argument('--data', type=Path, default=c.DATA)
    parser.add_argument('--out', type=Path); parser.add_argument('--bootstrap-resamples', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv); campaign = args.campaign.resolve(); out = (args.out or campaign / 'final_report').resolve()
    c.require(out == campaign / 'final_report', 'Report must use its separate campaign/final_report directory')
    payload = build_report(campaign, args.data, resamples=args.bootstrap_resamples, seed=args.seed)
    write_report(out, payload); print(json.dumps({'status': 'PASS', 'out': str(out), 'n_questions': payload['n_questions']}))


if __name__ == '__main__': main()
