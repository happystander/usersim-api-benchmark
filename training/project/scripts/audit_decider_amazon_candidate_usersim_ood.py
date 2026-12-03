"""Read-only two-rank Amazon usersim audit; historical four-rank audit stays immutable."""
from collections import defaultdict
from pathlib import Path
from amazon_candidate_resources import PHYSICAL_DEVICES, WORLD_SIZE
from usersim_ood4_common import ROOT, PROTOCOL, common, require, rows, task_metrics, validate_prediction
from report_decider_usersim_ood4_rl_pair import read, bind, close

def verify_saved_evaluation(path, cache, evidence):
    """Audit immutable outputs, all rank shards, task/domain metrics and loading."""
    path = Path(path).resolve()
    cfg, done = read(path / 'run_config.json'), read(path / 'COMPLETE')
    fingerprint = common.json_hash(cfg)
    require(cfg['cache_manifest_sha256'] == cache.manifest_sha256 and cfg['protocol'] == PROTOCOL
            and Path(cfg['cache']).resolve() == cache.path and cfg['n_questions'] == len(cache),
            'Evaluation uses a different input cache/protocol')
    require(type(cfg['world_size']) is int and cfg['world_size'] == WORLD_SIZE
            and cfg['physical_devices'] == list(PHYSICAL_DEVICES), 'Expected two inference ranks on 6,7')
    require(not any((path / f'{label}_rank{rank}.json').exists()
                    for label in ('FAILED', 'STOPPED') for rank in range(WORLD_SIZE)),
            'Current usersim result contains an unresolved failure/stop marker')
    require(done['config_sha256'] == fingerprint and done['n_questions'] == len(cache)
            and set(done['files_sha256']) == {'metrics.json', 'predictions.jsonl'}, 'Incomplete evaluation seal')
    for name, expected in done['files_sha256'].items():
        bind(path / name, evidence, expected)
    for name in ('run_config.json', 'COMPLETE'):
        bind(path / name, evidence)
    for source, expected in cfg['source_sha256'].items():
        bind(ROOT / source, evidence, expected)
    records = list(rows(path / 'predictions.jsonl'))
    require(len(records) == len(cache) and [r['index'] for r in records] == list(range(len(cache))),
            'Missing, duplicate or reordered question predictions')
    groups = defaultdict(list)
    for record in records:
        validate_prediction(record, cache.row(record['index']))
        groups[record['benchmark']].append(record)
    require(set(groups) == set(cache.manifest['tasks']), 'Missing/extra evaluated tasks')
    saved = read(path / 'metrics.json')
    for key, expected in {'base': cfg['base'], 'adapter': cfg['adapter'], 'config_sha256': fingerprint,
                          'cache_manifest_sha256': cache.manifest_sha256, 'n_questions': len(cache),
                          'protocol': PROTOCOL}.items():
        require(saved.get(key) == expected, 'Result identity differs from config: ' + key)
    require(set(saved['tasks']) == set(groups), 'Task metric coverage differs')
    for rank in range(WORLD_SIZE):
        loading_path = path / f'loading_info.rank{rank}.json'
        loading = read(loading_path)
        require(all(not loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
                and loading.get('adapter_tensors_exactly_verified') == 372
                and loading.get('released_base_without_adapter') is not True,
                'Each SFT/RL rank must completely verify all 372 adapter tensors')
        bind(loading_path, evidence)
    for task, group in groups.items():
        spec = cache.manifest['tasks'][task]
        expected_indices = list(range(spec['first_index'], spec['first_index'] + spec['n_questions']))
        require([r['index'] for r in group] == expected_indices, 'Task grouping differs from cache')
        rebuilt = {'domain': spec['domain'], 'task': spec['task'], **task_metrics(group)}
        require(close(saved['tasks'][task], rebuilt), 'Recomputed task metric differs: ' + task)
        task_metrics_path = path / 'tasks' / f'{task}.metrics.json'
        task_predictions_path = path / 'tasks' / f'{task}.predictions.jsonl'
        require(close(read(task_metrics_path), rebuilt) and list(rows(task_predictions_path)) == group,
                'Task files differ from suite predictions/metrics')
        bind(task_metrics_path, evidence)
        bind(task_predictions_path, evidence)
        merged = []
        for rank in range(WORLD_SIZE):
            shard = path / 'shards' / f'{task}.rank{rank}.jsonl'
            marker = shard.with_suffix('.COMPLETE.json')
            seal = read(marker)
            local = list(rows(shard))
            require(seal['config_sha256'] == fingerprint and seal['n_questions'] == len(local), 'Rank task seal differs')
            bind(shard, evidence, seal['sha256'])
            bind(marker, evidence)
            # Native microbatches sort by length. Journals are execution-ordered,
            # while task/suite exports are globally index-ordered.
            require(sorted(r['index'] for r in local) == [i for i in expected_indices if i % WORLD_SIZE == rank],
                    'Rank shard contains missing/extra/duplicate/unassigned indices')
            for record in local:
                validate_prediction(record, cache.row(record['index']))
            merged.extend(local)
        require(sorted(merged, key=lambda r: r['index']) == group, 'Rank shards differ from published suite')
    domains = {}
    for domain in cache.manifest['domains']:
        domain_rows = [r for r in records if r['domain'] == domain]
        domain_tasks = [v for v in saved['tasks'].values() if v['domain'] == domain]
        domains[domain] = {'n_questions': len(domain_rows),
                           'accuracy': sum(r['correct'] for r in domain_rows) / len(domain_rows),
                           'task_macro_f1': sum(v['macro_f1'] for v in domain_tasks) / len(domain_tasks),
                           'nll': sum(r['nll'] for r in domain_rows) / len(domain_rows)}
    require(close(saved['domains'], domains), 'Recomputed domain metrics differ')
    return cfg, saved, records

