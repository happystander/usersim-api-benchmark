#!/usr/bin/env python3
"""Audit migrated multi-GPU TIGER retrieval and paired Decider Top-10 rerank.

No fitting, inference, GPU allocation, or document append occurs in this command.
Only complete immutable held-out predictions are joined to metric supervision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
import amazon_rerank_campaign_common as c
import report_amazon_sasrec_decider_rerank_v2 as shared
import evaluate_decider_amazon_natural_rerank_four_gpu as evaluator
from amazon_tiger_four_gpu_runtime import identity_equal
from decider_usersim.amazon_natural_rerank import require_gt_free

POLICIES = shared.POLICIES
METRICS = shared.METRICS
LEGACY_ROOT = Path('/data2/lyq/laya_sim')
LEGACY_PROJECT_ROOT = Path('/data2/lyq/laya_usersim/laya_usersim')
ARCHIVE_ROOT = ROOT / 'archives/l20_return_20261015/root'
SOURCES = ('scripts/report_amazon_tiger_decider_rerank_migrated.py',
           'scripts/evaluate_decider_amazon_natural_rerank_four_gpu.py',
           'scripts/amazon_tiger_four_gpu_runtime.py',
           'scripts/report_amazon_tiger_decider_rerank.py',
           'scripts/build_amazon_tiger_natural_rerank.py', *shared.SOURCES,
           'scripts/build_decider_amazon_natural_rerank.py')
rows = shared.rows


def historical_path(path, *, archive_root=None):
    """Resolve an explicitly historical path; never remap current runtime paths."""
    archive = Path(archive_root or ARCHIVE_ROOT).resolve(); raw = Path(path)
    if raw.resolve().is_relative_to(archive):
        return raw.resolve()
    for prefix in (LEGACY_ROOT, LEGACY_PROJECT_ROOT):
        if raw.is_relative_to(prefix):
            return (archive / raw.relative_to(prefix)).resolve()
    return raw.resolve()


def historical_identity(value, *, archive_root=None):
    if isinstance(value, dict):
        return {key: str(historical_path(child, archive_root=archive_root))
                if key == 'path' and isinstance(child, str)
                else historical_identity(child, archive_root=archive_root) for key, child in value.items()}
    if isinstance(value, list):
        return [historical_identity(child, archive_root=archive_root) for child in value]
    return value


def base_content(identity):
    """All base identity fields except the two explicitly relocated filenames."""
    c.require(isinstance(identity, dict) and bool(identity.get('files_sha256')),
              'Missing frozen Decider base model identity')
    return {key: value for key, value in identity.items() if key not in ('path', 'model_lock_path')}


def bind(path, evidence, expected=None, *, historical=False):
    path = historical_path(path) if historical else Path(path).resolve()
    return shared.bind(path, evidence, expected)


def bind_seal(directory, evidence):
    """Validate seals with explicit archive-local resolution of historical pins."""
    directory = Path(directory).resolve(); marker = c.read(directory / 'COMPLETE')
    c.require(marker.get('status') == 'PASS', 'Incomplete artifact: ' + str(directory))
    historical = directory.is_relative_to(ARCHIVE_ROOT.resolve()); covered = False
    bind(directory / 'COMPLETE', evidence)
    if marker.get('manifest_sha256'):
        bind(directory / 'manifest.json', evidence, marker['manifest_sha256']); covered = True
    for name, sha in marker.get('files_sha256', {}).items():
        path = (directory / name).resolve()
        c.require(not Path(name).is_absolute() and path.is_relative_to(directory) and path != directory,
                  'Artifact seal escaped its directory')
        bind(path, evidence, sha); covered = True
    for name, sha in marker.get('evidence_sha256', {}).items():
        bind(name, evidence, sha, historical=historical); covered = True
    c.require(covered, 'Completion has no content evidence')
    return marker


def verify_selected_models(path, campaign, data, evidence, *, original_campaign=None, physical_devices=None):
    """Require validation-only selection and the actual sealed trained endpoints."""
    campaign, data, path = Path(campaign).resolve(), Path(data).resolve(), Path(path).resolve()
    selection = c.read(path); bind(path, evidence)
    original_campaign = Path(original_campaign).resolve() if original_campaign is not None else None
    c.require(selection.get('schema') == 'amazon_tiger_migrated_val_selected_models_v1'
              and selection.get('status') == 'PASS' and selection.get('test_used_for_selection') is False
              and selection.get('selection_metric') == 'all_cohort_ndcg_at_10'
              and set(selection.get('domains', {})) == set(c.DOMAINS)
              and bool(selection.get('evidence_sha256')), 'TIGER selection must be complete and validation-only')
    for name, sha in selection['evidence_sha256'].items(): bind(name, evidence, sha)
    for domain, chosen in selection['domains'].items():
        checkpoint = Path(chosen['checkpoint']).resolve()
        out = Path(chosen.get('out', checkpoint.parents[1])).resolve()
        historical = original_campaign is not None and out.is_relative_to(original_campaign)
        resolved = historical_path if historical else lambda value: Path(value).resolve()
        c.require((out.is_relative_to(campaign) or (original_campaign is not None
                  and out.is_relative_to(original_campaign))) and checkpoint.is_relative_to(out / 'checkpoints'),
                  'Selected TIGER checkpoint escaped its independent domain training run')
        finish_path, config_path = out / 'FINISHED.json', out / 'run_config.json'
        best_path = out / 'best_checkpoint.json'
        for member in (finish_path, config_path, checkpoint / 'COMPLETE', best_path):
            c.require(str(member) in selection['evidence_sha256'], 'Selection omitted completed model-selection evidence')
        bind(finish_path, evidence, chosen['finished_sha256']); bind(config_path, evidence, chosen['config_sha256'])
        bind(checkpoint / 'COMPLETE', evidence, chosen['best_checkpoint_complete_sha256']); bind(best_path, evidence)
        finished, config, best = c.read(finish_path), c.read(config_path), c.read(best_path)
        marker = bind_seal(checkpoint, evidence)
        c.require(set(marker.get('files_sha256', {})) == {'model.pt', 'config.json', 'progress.json', 'training_state.pt'},
                  'TIGER selected model must seal its full optimizer/RNG checkpoint')
        data_sha = bind(data / domain / 'manifest.json', evidence)
        c.require(config.get('schema') == 'amazon_tiger_training_v1' and config.get('domain') == domain
                  and config.get('smoke') is False and config == c.read(checkpoint / 'config.json')
                  and not config.get('train_limit') and not config.get('validation_limit')
                  and config['data_identity']['manifest_sha256'] == data_sha
                  and resolved(config['data']) == data / domain and resolved(config['out']) == out,
                  'TIGER was fitted on another domain/configuration or smoke experiment')
        if out.is_relative_to(campaign):
            verify_migrated_training(out, config, checkpoint, evidence, original_campaign=original_campaign,
                                     physical_devices=physical_devices)
        else:
            c.require(config.get('world_size') == 2 and not config.get('migration'),
                      'Original completed TIGER models must preserve their actual two-rank source/configuration')
        metrics = chosen['best_validation']
        c.require(metrics.get('n_questions') == c.read(data / domain / 'manifest.json')['counts']['validation']
                  and all(type(metrics.get(key)) in (int, float) and math.isfinite(metrics[key])
                          and 0 <= metrics[key] <= 1 for key in ('ndcg_at_10', 'recall_at_10')),
                  'TIGER selection omitted cold/absent targets from validation')
        c.require(finished.get('status') == 'PASS' and finished.get('test_used_for_selection') is False
                  and finished.get('selection_metric') == 'all_cohort_ndcg_at_10'
                  and finished['best_validation'] == metrics
                  and resolved(finished['best_checkpoint']) == checkpoint
                  and finished['best_checkpoint_complete_sha256'] == chosen['best_checkpoint_complete_sha256']
                  and finished['config_sha256'] == chosen['config_sha256']
                  and resolved(best['path']) == checkpoint and best['validation'] == metrics,
                  'Published TIGER endpoint differs from validation-selected completed training')
        completed_epoch = finished['progress']['epoch']
        c.require(type(completed_epoch) is int and config['min_epochs'] <= completed_epoch <= config['max_epochs']
                  and finished['progress']['queries_seen'] == completed_epoch * config['training_queries_per_epoch']
                  and config['n_questions'] == config['training_queries_per_epoch']
                  and finished['progress']['next_batch'] == 0,
                  'TIGER completed training omitted strict queries or stopped within an epoch')
        c.require(bool(config.get('source_sha256')) and finished['source_sha256'] == config['source_sha256'],
                  'TIGER fitted source identity is absent or inconsistent')
        for name, sha in config['source_sha256'].items():
            bind(name if Path(name).is_absolute() else ROOT / name, evidence, sha, historical=historical)
        semantic = Path(chosen['semantic_path']).resolve()
        bind(semantic / 'COMPLETE', evidence, chosen['semantic_complete_sha256'])
        semantic_marker = bind_seal(semantic, evidence)
        semantic_identity = config['semantic_identity']
        c.require(resolved(config['semantic']) == resolved(semantic_identity['path']) == semantic
                  and semantic_identity['complete_sha256'] == chosen['semantic_complete_sha256']
                  and semantic_identity['files_sha256'] == semantic_marker['files_sha256']
                  and semantic_identity['semantic_manifest_sha256'] == semantic_marker['semantic_manifest_sha256']
                  and identity_equal(finished['semantic_identity'], semantic_identity)
                  and identity_equal(c.read(semantic / 'semantic_manifest.json')['identity']['data_identity'], config['data_identity']),
                  'Selected TIGER semantic IDs differ from the actual fitted model or fixed train corpus')
    return selection



def verify_migration_plan(plan, campaign, evidence):
    """Bind migration evidence without rewriting historical source or test seals."""
    c.require(plan.get('schema') == 'amazon_tiger_decider_natural_rerank_migrated_campaign_v1'
              and plan.get('physical_devices') in ([3, 6, 7], [0, 3, 6, 7])
              and plan.get('world_size') == len(plan['physical_devices'])
              and plan.get('gt_injection') is False and plan.get('max_native_tokens') == 10000,
              'Migrated experiment must preserve the authorized GPUs and the original natural test protocol')
    original = Path(plan['original_campaign']).resolve()
    c.require(original != Path(campaign).resolve(), 'Migration must preserve the original campaign separately')
    original_plan = original / 'plan.json'
    bind(original_plan, evidence, plan['original_plan_sha256'])
    previous = c.read(original_plan)
    c.require(previous.get('world_size') == 2 and previous.get('physical_devices') == [6, 7]
              and identity_equal(previous.get('dataset'), plan.get('dataset'))
              and identity_equal(historical_identity(previous.get('policies')), plan.get('policies'))
              and base_content(previous.get('base')) == base_content(plan.get('base'))
              and previous.get('candidate_k') == plan.get('candidate_k') == 10,
              'Migration changed heldout data, original Decider controls, or candidate count')
    manifest_path = Path(plan['migration_manifest_path']).resolve()
    bind(manifest_path, evidence, plan['migration_manifest_sha256'])
    manifest = c.read(manifest_path); archive = Path(manifest['archive_root']).resolve()
    c.require(manifest.get('schema') == 'l20_return_migration_manifest_v1'
              and manifest.get('status') == 'PASS' and manifest.get('preserves_all_source_bytes') is True
              and manifest.get('source_root') == str(LEGACY_ROOT)
              and archive == ARCHIVE_ROOT.resolve()
              and Path(manifest['source_root']).resolve() == archive
              and original.is_relative_to(archive) and bool(manifest.get('files_sha256')),
              'Original L20 files require a verified complete byte-preserving migration and preserved absolute alias')
    for name, sha in manifest['files_sha256'].items():
        c.require(not Path(name).is_absolute() and (archive / name).resolve().is_relative_to(archive)
                  and len(sha) == 64 and all(char in '0123456789abcdef' for char in sha),
                  'Migration manifest contains invalid or escaped file evidence')
    return {'original_campaign': str(original), 'original_plan_sha256': plan['original_plan_sha256'],
            'migration_manifest_path': str(manifest_path), 'migration_manifest_sha256': plan['migration_manifest_sha256'],
            'archive_root': str(archive), 'original_world_size': 2, 'continued_world_size': plan['world_size'],
            'physical_devices': plan['physical_devices'], 'old_cpu_and_smoke_proofs_reinterpreted': False}


def verify_archive_evidence(migration, evidence):
    """Every reused archive byte must be one of the independently copied originals."""
    archive = Path(migration['archive_root']).resolve()
    manifest = c.read(migration['migration_manifest_path']); covered = 0
    for name, sha in evidence.items():
        path = Path(name).resolve()
        if path.is_relative_to(archive):
            relative = str(path.relative_to(archive))
            c.require(manifest['files_sha256'].get(relative) == sha,
                      'Report reused an archive file not sealed by the quiescent host migration: ' + relative)
            covered += 1
    c.require(covered > 0, 'Migrated report lacks original archive evidence')
    return covered


def verify_migrated_training(out, config, checkpoint, evidence, *, original_campaign, physical_devices=None):
    """Strict host/world-size bridge; exact original sealed lineage remains visible."""
    c.require(config.get('physical_devices') in ([3, 6, 7], [0, 3, 6, 7])
              and config.get('world_size') == len(config['physical_devices'])
              and isinstance(config.get('migration'), dict) and original_campaign is not None,
              'Continued TIGER run lacks an explicit migrated-rank lineage')
    c.require(physical_devices is None or config['physical_devices'] == physical_devices,
              'Continued TIGER topology differs from the frozen migrated plan')
    # The importer owns the bridge format. Its CPU-only validator checks original
    # sealed sources, both original best/latest checkpoints, optimizer identity,
    # epoch coverage, and the disclosed rank-RNG remapping.
    import amazon_tiger_four_gpu_runtime as bridge
    checked = bridge.verify_migration(out, config=config)
    c.require(isinstance(checked, dict) and checked.get('status') == 'PASS',
              'Continued TIGER migration evidence did not pass independent verification')
    c.require(historical_path(checked['original_out']).is_relative_to(original_campaign),
              'TIGER continuation source escaped its preserved original campaign')
    for name, sha in checked['evidence_sha256'].items():
        bind(name, evidence, sha)
    c.require(bool(checked['evidence_sha256']), 'Migration validator omitted sealed source evidence')
    for role in ('original_latest_checkpoint', 'original_best_checkpoint'):
        source = config['migration'][role]
        source_path = Path(source['path']).resolve()
        c.require(source_path.is_relative_to(historical_path(checked['original_out']) / 'checkpoints'),
                  'Migration source checkpoint escaped its actual original training run')
        marker = bind_seal(source_path, evidence)
        c.require(marker['files_sha256'] == source['files_sha256']
                  and c.digest(source_path / 'COMPLETE') == source['complete_sha256'],
                  'Migration source checkpoint differs from its independently archived seal')


def verify_ranking_topology(directory, physical_devices, evidence):
    """Bind every actual rank shard, independent of the final merged pool seal."""
    directory = Path(directory).resolve(); path = directory / 'run_config.json'
    config = c.read(path); config_sha = bind(path, evidence); world = len(physical_devices)
    c.require(config.get('world_size') == world and config.get('physical_devices') == physical_devices
              and config.get('cpu') is False and config.get('smoke') is False,
              'TIGER test rankings did not use the frozen migrated GPU topology')
    queries_path = Path(config['queries_path']).resolve()
    bind(queries_path, evidence, config['queries_sha256']); queries = list(rows(queries_path))
    expected_markers = {f'predictions.rank{rank}.COMPLETE.json' for rank in range(world)}
    c.require({path.name for path in directory.glob('predictions.rank*.COMPLETE.json')} == expected_markers,
              'TIGER ranking rank markers differ from the frozen topology')
    merged = {}
    for rank in range(world):
        marker_path = directory / f'predictions.rank{rank}.COMPLETE.json'
        marker = c.read(marker_path); bind(marker_path, evidence)
        shard_path = directory / f'predictions.rank{rank}.jsonl'
        bind(shard_path, evidence, marker['sha256']); records = list(rows(shard_path))
        c.require(marker.get('status') == 'PASS' and marker.get('config_sha256') == config_sha
                  and marker.get('n_questions') == len(records)
                  and [row['sample_id'] for row in records] == [row['sample_id'] for row in queries[rank::world]],
                  'TIGER migrated rank omitted, duplicated, or changed its assigned original queries')
        for row in records:
            c.require(row['sample_id'] not in merged, 'Duplicate TIGER migrated ranking sample')
            merged[row['sample_id']] = row
    c.require(list(rows(directory / 'predictions.jsonl')) == [merged[row['sample_id']] for row in queries],
              'Merged TIGER predictions differ from the complete migrated rank outputs')
    return config


def load_rankings(directory, labels, domain, data_manifest, evidence, *, checkpoint, k=10):
    """Validate real item identities and unchanged complete, strictly past-only pools."""
    directory, data_manifest, checkpoint = Path(directory).resolve(), Path(data_manifest).resolve(), Path(checkpoint).resolve()
    marker = bind_seal(directory, evidence); manifest = c.read(directory / 'ranking_manifest.json')
    source = c.read(data_manifest); actual_model = c.read(checkpoint / 'COMPLETE')
    c.require(manifest.get('schema') == 'amazon_tiger_rank_v1' and manifest.get('status') == 'PASS'
              and manifest.get('domain') == domain and manifest.get('split') == 'test' and manifest.get('k') == k
              and manifest.get('masked_seen') is True and manifest.get('n_questions') == len(labels)
              and manifest['data_manifest_sha256'] == c.digest(data_manifest)
              and manifest['vocab_sha256'] == source['files']['vocab.json']['sha256']
              and manifest['queries_sha256'] == source['files']['queries_test.jsonl']['sha256']
              and manifest['predictions_sha256'] == c.digest(directory / 'predictions.jsonl')
              and marker.get('ranking_manifest_sha256') == c.digest(directory / 'ranking_manifest.json')
              and set(marker.get('files_sha256', {})) == {'ranking_manifest.json', 'predictions.jsonl'},
              'TIGER ranking binds another fit dataset/K/test cohort or changed predictions')
    identity = manifest['checkpoint']
    c.require(Path(identity['path']).resolve() == checkpoint
              and identity['complete_sha256'] == c.digest(checkpoint / 'COMPLETE')
              and identity['files_sha256'] == actual_model['files_sha256']
              and identity['config'] == c.read(checkpoint / 'config.json')
              and identity['progress'] == c.read(checkpoint / 'progress.json'),
              'TIGER test ranks were not produced by the validation-selected checkpoint')
    bind_seal(checkpoint, evidence)
    for name, sha in manifest['source_sha256'].items(): bind(name if Path(name).is_absolute() else ROOT / name, evidence, sha)
    query_path = data_manifest.parent / 'queries_test.jsonl'; bind(query_path, evidence, manifest['queries_sha256'])
    queries = {row['sample_id']: row for row in rows(query_path)}
    catalog = set(c.read(data_manifest.parent / 'vocab.json')['items'][1:])
    expected = {label['sample_id']: label for label in labels}; found = {}
    for row in rows(directory / 'predictions.jsonl'):
        require_gt_free(row)
        sample = row['sample_id']
        c.require(sample in expected and sample not in found and row['domain'] == domain
                  and row['user_id'] == expected[sample]['user_id'], 'TIGER duplicated, dropped, or reassigned heldout queries')
        query = queries[sample]; require_gt_free(query)
        seen = set(query['history_item_ids']); available = len(catalog - seen)
        ids, scores = row['candidate_item_ids'], row['candidate_scores']
        c.require(len(ids) == len(set(ids)) == len(scores) == min(k, available)
                  and set(ids) <= catalog and not set(ids) & seen
                  and all(type(value) in (float, int) and math.isfinite(value) for value in scores)
                  and scores == sorted(scores, reverse=True)
                  and row['known_history_count'] == len(query['history'])
                  and row['fitted_catalog_candidate_count'] == available
                  and row['checkpoint_sha256'] == actual_model['files_sha256']['model.pt'],
                  'TIGER pool added GT/seen/unknown items, dropped candidates, or used another model')
        found[sample] = shared.ranking_record(expected[sample], ids)
    c.require(set(found) == set(expected), 'Every fixed test question, including cold/absent GT, must remain')
    return [found[label['sample_id']] for label in labels]


def load_sasrec_reference(directory, labels, data, evidence):
    """Optional already-completed SASRec report, paired on identical physical GTs."""
    directory = Path(directory).resolve(); bind_seal(directory, evidence)
    payload = c.read(directory / 'comparison.json')
    c.require(payload.get('status') == 'PASS' and payload.get('schema') == 'amazon_sasrec_decider_natural_rerank_report_v2'
              and payload.get('requested_k') == 10 and payload.get('gt_injection') is False
              and payload.get('n_questions') == len(labels) and historical_path(payload['data']) == Path(data).resolve(),
              'SASRec comparison does not use the identical original heldout cohort')
    reference = list(rows(directory / 'per_query.jsonl'))
    truth = {row['sample_id']: row for row in labels}
    c.require(len(reference) == len(truth) and {row['sample_id'] for row in reference} == set(truth),
              'SASRec reference selected or omitted test targets')
    mapped = {}
    for row in reference:
        label = truth[row['sample_id']]
        c.require(all(row[key] == label[key] for key in ('domain', 'user_id', 'target_item_id', 'target_source_id', 'target_timestamp')),
                  'SASRec reference changed physical target identities')
        mapped[row['sample_id']] = row
    return payload, [mapped[label['sample_id']] for label in labels]


def build_report(campaign, data, *, resamples=2000, seed=42):
    campaign, data = Path(campaign).resolve(), Path(data).resolve(); evidence = {}
    plan = c.read(campaign / 'plan.json'); bind(campaign / 'plan.json', evidence)
    c.require(plan.get('candidate_k') == 10 and plan.get('dataset') == c.read(data / 'manifest.json'),
              'TIGER campaign must freeze the original data and natural Top-10')
    for field in ('source_sha256', 'evidence_sha256'):
        c.require(bool(plan.get(field)), 'TIGER plan lacks immutable source/data evidence')
        for name, sha in plan[field].items(): bind(name if Path(name).is_absolute() else ROOT / name, evidence, sha)
    bind_seal(data, evidence)
    migration = verify_migration_plan(plan, campaign, evidence)
    selection = verify_selected_models(campaign / 'selected_models.json', campaign, data, evidence,
                                       original_campaign=migration['original_campaign'],
                                       physical_devices=plan['physical_devices'])
    native, label_dir = campaign / 'native/test', campaign / 'labels/test'
    bind_seal(native, evidence); bind_seal(label_dir, evidence)
    native_manifest, label_manifest = c.read(native / 'manifest.json'), c.read(label_dir / 'manifest.json')
    c.require(native_manifest.get('retriever') == 'tiger' and native_manifest['requested_k'] == 10
              and native_manifest['split'] == label_manifest['split'] == 'test'
              and label_manifest['native_manifest_sha256'] == c.digest(native / 'manifest.json')
              and bool(native_manifest.get('source_evidence_sha256'))
              and native_manifest['source_evidence_sha256'] == label_manifest['source_evidence_sha256'],
              'TIGER labels/native inputs do not bind the same GT-free natural pools')
    for name, sha in native_manifest['source_evidence_sha256'].items(): bind(name, evidence, sha)
    label_path = (label_dir / label_manifest['labels_file']).resolve()
    c.require(label_path.parent == label_dir, 'Metric labels escaped their separate directory')
    bind(label_path, evidence, label_manifest['labels_sha256']); labels = list(rows(label_path))
    c.require(len(labels) == len({row['sample_id'] for row in labels}) == 5000
              and native_manifest['n_questions'] == label_manifest['n_questions'] == 5000
              and {row['domain'] for row in labels} == set(c.DOMAINS), 'Original 5000 physical test questions were changed')
    shared.verify_labels_against_data(labels, data, evidence)
    original = {}
    for domain in c.DOMAINS:
        subset = [label for label in labels if label['domain'] == domain]
        verify_ranking_topology(campaign / 'ranked/test' / domain, plan['physical_devices'], evidence)
        ranked = load_rankings(campaign / 'ranked/test' / domain, subset, domain,
                               data / domain / 'manifest.json', evidence,
                               checkpoint=selection['domains'][domain]['checkpoint'])
        original.update({row['sample_id']: row for row in ranked})
    original = [original[label['sample_id']] for label in labels]
    configs, predictions = {}, {}
    for policy in POLICIES:
        directory = campaign / 'inference' / policy
        configs[policy], predictions[policy] = evaluator.audit_evaluation(directory); bind_seal(directory, evidence)
        c.require(configs[policy]['policy'] == policy and configs[policy]['data_manifest_sha256'] == c.digest(native / 'manifest.json')
                  and Path(configs[policy]['data']).resolve() == native and configs[policy]['n_questions'] == 5000
                  and configs[policy]['physical_devices'] == plan['physical_devices']
                  and configs[policy]['world_size'] == plan['world_size']
                  and base_content(configs[policy]['base']) == base_content(plan['base'])
                  and identity_equal(configs[policy]['adapter'], plan['policies'][policy]),
                  'TIGER reranker scored another checkpoint or selected query subset')
    shared.check_identical_inputs(predictions['sft4375'], predictions['rl2084'])
    c.require(configs['sft4375']['base'] == configs['rl2084']['base']
              and configs['sft4375']['source_sha256'] == configs['rl2084']['source_sha256']
              and configs['sft4375']['packages'] == configs['rl2084']['packages'], 'SFT/RL scoring protocols differ')
    original_map = original_by_id(original)
    for policy in POLICIES:
        for record in predictions[policy]:
            c.require(record['candidate_item_ids'] == original_map[record['sample_id']]['candidate_item_ids'],
                      'Decider changed the natural TIGER pool')
    metrics = {name: shared.normalized_metrics(records, labels)
               for name, records in {'tiger': original, **predictions}.items()}
    comparisons = {}
    for left, right in (('tiger', 'sft4375'), ('tiger', 'rl2084'), ('sft4375', 'rl2084')):
        comparisons[right + '_minus_' + left] = shared.paired_comparison(
            metrics[left]['per_query'], metrics[right]['per_query'], resamples=resamples, seed=seed)
    sasrec_reference = None
    if plan.get('sasrec_campaign'):
        reference_path = Path(plan['sasrec_campaign']) / 'final_report'
        sasrec_reference, reference_rows = load_sasrec_reference(reference_path, labels, data, evidence)
        for name in ('sasrec_v2', 'sft4375', 'rl2084'):
            reference_metrics = []
            for row in reference_rows:
                reference_metrics.append({'sample_id': row['sample_id'], 'domain': row['domain'], 'user_id': row['user_id'],
                                          'pool_size': row['new_pool_size'], 'decider': row['models'][name]})
            right = 'tiger' if name == 'sasrec_v2' else name
            comparisons[right + '_minus_sasrec_' + name] = shared.paired_comparison(
                reference_metrics, metrics[right]['per_query'], resamples=resamples, seed=seed, same_pool=False)
    per_query = []
    for i, label in enumerate(labels):
        per_query.append({**label, 'models': {name: records['per_query'][i]['decider'] for name, records in metrics.items()},
                          'tiger_pool_size': metrics['tiger']['per_query'][i]['pool_size']})
    conditional = {name: conditional_pool_metrics(records['per_query']) for name, records in metrics.items()}
    for policy in POLICIES:
        c.require(conditional['tiger']['overall']['n_gt_in_pool'] == conditional[policy]['overall']['n_gt_in_pool'],
                  'Conditional reranker comparisons use different GT-in-pool cohorts')
    for source in dict.fromkeys(SOURCES): bind(ROOT / source, evidence)
    migration['reused_archived_evidence_files'] = verify_archive_evidence(migration, evidence)
    for result in metrics.values(): result.pop('per_query')
    cases = shared.case_examples(labels, predictions['sft4375'], predictions['rl2084'])
    for case in cases: case['tiger_item_ids'] = case.pop('sasrec_item_ids')
    return {'status': 'PASS', 'schema': 'amazon_tiger_decider_natural_rerank_migrated_report_v1',
            'campaign': str(campaign), 'data': str(data), 'requested_k': 10, 'n_questions': len(labels),
            'selected_models': selection, 'migration': migration, 'metrics': metrics, 'comparisons': comparisons,
            'conditional_gt_in_pool': conditional,
            'sasrec_reference_metrics': sasrec_reference['metrics'] if sasrec_reference else None,
            'gt_injection': False, 'cold_and_absent_gt_in_denominator': True,
            'pool_recall_invariant': True, 'top10_recall_invariant': True,
            'same_inputs_and_candidate_pools': True,
            'confidence_intervals': {'resamples': resamples, 'seed': seed, 'unit': 'global user_id clustered paired query-weighted'},
            'retrieval_limitation': 'TIGER uses constrained semantic-ID beam search; original order is finite joint sequence log probability, not exhaustive exact full-catalog scoring.',
            'case_examples': cases, 'per_query': per_query, 'evidence_sha256': evidence,
            'paths': {'native': str(native), 'labels': str(label_dir), 'selected_models': str(campaign / 'selected_models.json')}}


def original_by_id(records): return {row['sample_id']: row for row in records}


def conditional_pool_metrics(records):
    """Auxiliary reranking diagnosis, never the primary all-query denominator."""
    def summary(group):
        in_pool = [row for row in group if row['decider']['pool_recall']]
        n = len(in_pool)
        return {'n_questions': len(group), 'n_gt_in_pool': n,
                'hit_at_1_given_gt_in_pool': math.fsum(row['decider']['recall_at_1'] for row in in_pool) / n if n else None,
                'hit_at_5_given_gt_in_pool': math.fsum(row['decider']['recall_at_5'] for row in in_pool) / n if n else None}
    return {'overall': summary(records), 'by_domain': {
        domain: summary([row for row in records if row['domain'] == domain])
        for domain in sorted({row['domain'] for row in records})}}


def report_markdown(payload):
    world = payload['migration']['continued_world_size']
    devices = '、'.join(str(value) for value in payload['migration']['physical_devices'])
    lines = ['# Amazon TIGER 自然召回与 Decider 重排（迁移后）', '',
             f'Industrial、Games 保留原两卡训练完成的权重；Office 从已封存的检查点保留 epoch 内游标迁移后以 {world} 卡继续，验证选择可保留迁移前最佳权重。',
             f'跨服务器迁移保留模型和优化器，新增 rank 使用独立确定性 RNG；不声称与原两卡轨迹逐位等价。所有测试和 Decider 重排使用 {devices} 卡。',
             'Industrial、Games、Office 分别训练 TIGER；固定原始 5,000 条测试问题。自然 Top-10，不插入 GT，不按命中筛样本。',
             'TIGER 只使用过去训练交互及静态商品语义编码，验证全样本 NDCG@10 选择权重。测试不参与训练和权重选择。',
             '商品元数据使用现有静态快照，仅采用标题、类别及商品属性等内容；没有历史 as-of 快照，因此不声称文本元数据具有严格历史时间版本。',
             'SFT4375 与最终 RL2084 对同一候选池、同一随机顺序、同一最长完整历史后缀（最多 10,000 token）计算一次 T=1 joint softmax，按 item 概率重排。', '',
             '| 范围 | 方法 | N | Recall@1 | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | MRR@10 | 池召回 | GT缺失 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for scope in ('overall', *c.DOMAINS):
        for name in ('tiger', *POLICIES):
            group = payload['metrics'][name]['overall'] if scope == 'overall' else payload['metrics'][name]['by_domain'][scope]
            lines.append(f'| {scope} | {name} | {group["n_questions"]} | ' +
                         ' | '.join(shared.fmt(group[key]) for key in METRICS) + f' | {group["gt_absent_count"]} |')
    lines += ['', '候选池固定为10时，Recall@10 在重排前后必须相同；提升应体现在 Recall@1/@5、NDCG@5/@10 和 MRR@10。',
              '单一真实目标下 Recall@K 等于 Hit@K。冷商品与未召回 GT 均记0并保留分母。',
              payload['retrieval_limitation']]
    if payload.get('conditional_gt_in_pool'):
        lines += ['', '## GT 已被召回时的辅助重排指标', '',
                  '此表仅在 GT 位于同一个 TIGER 候选池的样本上计算 Hit@1/@5，用于区分召回瓶颈与重排能力。主指标始终保留全部5,000题，不能用本表替代端到端结果。',
                  '同一候选池下三个方法的子集完全相同；没有命中样本的域记 NA。', '',
                  '| 范围 | 方法 | 全部题数 | GT在候选池的题数 | 条件Hit@1 | 条件Hit@5 |',
                  '|---|---|---:|---:|---:|---:|']
        for scope in ('overall', *c.DOMAINS):
            for name in ('tiger', *POLICIES):
                diagnostic = payload['conditional_gt_in_pool'][name]
                group = diagnostic['overall'] if scope == 'overall' else diagnostic['by_domain'][scope]
                lines.append(f'| {scope} | {name} | {group["n_questions"]} | {group["n_gt_in_pool"]} | '
                             f'{shared.fmt(group["hit_at_1_given_gt_in_pool"])} | {shared.fmt(group["hit_at_5_given_gt_in_pool"])} |')
    lines += ['', '## 配对提升及95%区间', '',
              '| 范围 | 比较（右减左） | 指标 | Δ | 95%区间 |', '|---|---|---|---:|---|']
    for name, comparison in payload['comparisons'].items():
        for scope in ('overall', *c.DOMAINS):
            group = comparison['overall'] if scope == 'overall' else comparison['by_domain'][scope]
            for metric, limits in group['paired_ci95']['intervals'].items():
                lines.append(f'| {scope} | {name} | {metric} | {shared.fmt(group["delta_right_minus_left"][metric])} | '
                             f'[{shared.fmt(limits["low"])}, {shared.fmt(limits["high"])}] |')
    if payload.get('sasrec_reference_metrics'):
        lines += ['', '## 同一测试集上的 SASRec 参照', '',
                  '此表中的 SFT/RL 使用 SASRec 候选池；上表使用 TIGER 候选池。跨检索器结果是端到端策略比较，不能视为相同候选下的重排消融。', '',
                  '| 范围 | SASRec候选下方法 | Recall@1 | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | MRR@10 |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        for scope in ('overall', *c.DOMAINS):
            for name in ('sasrec_v2', *POLICIES):
                group = payload['sasrec_reference_metrics'][name]['overall'] if scope == 'overall' else payload['sasrec_reference_metrics'][name]['by_domain'][scope]
                lines.append(f'| {scope} | {name} | ' + ' | '.join(shared.fmt(group[key]) for key in METRICS[:-1]) + ' |')
    lines += ['', f'配对 bootstrap {payload["confidence_intervals"]["resamples"]} 次，seed={payload["confidence_intervals"]["seed"]}；'
              '按全局 user_id 成组抽样并按问题数加权，报告总体及每域区间。', '',
              '候选 item 是名义类别；不对任意候选位置计算 Pearson/Spearman。所有指标从原始预测重算并绑定完整 SHA 证据。', '']
    return '\n'.join(lines)


def write_report(directory, payload):
    directory = Path(directory).resolve()
    c.require(payload.get('status') == 'PASS' and bool(payload.get('evidence_sha256'))
              and len(payload['per_query']) == payload['n_questions'], 'Only complete audited TIGER comparisons may be sealed')
    records = payload['per_query']; public = {key: value for key, value in payload.items() if key != 'per_query'}
    fingerprint = hashlib.sha256(json.dumps(public, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    if (directory / 'COMPLETE').exists():
        marker = c.verify_seal(directory)
        c.require(marker.get('payload_sha256') == fingerprint and c.read(directory / 'comparison.json') == public
                  and list(rows(directory / 'per_query.jsonl')) == records, 'Refusing changed immutable TIGER report')
        return marker
    c.require(not directory.exists(), 'Partial or other TIGER report already exists')
    directory.mkdir(parents=True); c.atomic_json(directory / 'comparison.json', public)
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
    parser.add_argument('--campaign', type=Path, required=True); parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path); parser.add_argument('--bootstrap-resamples', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv); campaign = args.campaign.resolve(); out = (args.out or campaign / 'final_report').resolve()
    c.require(out == campaign / 'final_report', 'TIGER final report must be separate from immutable model/data directories')
    payload = build_report(campaign, args.data, resamples=args.bootstrap_resamples, seed=args.seed)
    write_report(out, payload)
    print(json.dumps({'status': 'PASS', 'out': str(out), 'n_questions': payload['n_questions']}))


if __name__ == '__main__': main()
