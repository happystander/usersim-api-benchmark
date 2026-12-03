"""CPU-only publication from immutable, sealed epoch aggregates (never raw GT)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from datetime import datetime
from pathlib import Path, PurePosixPath

ARMS = ('no_rhfc', 'no_tiger_soft_prior', 'no_extra_kl', 'injected_weight_1')
DOMAINS = {'amazon_books': 2985, 'amazon_movies': 3510,
           'google_local_2021_new_york': 10000, 'kuairand': 4000,
           'kuairec': 4800, 'mind': 4000, 'tenrec': 2400}
NATIVE = {'amazon_industrial': {'validation': 4532, 'test': 4533},
          'amazon_games': {'validation': 6142, 'test': 6142},
          'amazon_office': {'validation': 4866, 'test': 4866}}
EXPECTED_STEPS = {1: 2590, 2: 5180, 3: 7770, 4: 10360}
METRICS = ('accuracy', 'macro_f1', 'micro_f1', 'nll', 'brier_multiclass_sum',
           'hard_pearson', 'hard_spearman', 'expected_pearson', 'expected_spearman',
           'expected_mae', 'expected_rmse', 'hard_mae', 'rps_normalized',
           'recall_at_1', 'recall_at_5', 'recall_at_10', 'ndcg_at_5',
           'ndcg_at_10', 'mrr_at_10')
CORE_FILES = {'comparison.json', 'metrics.csv', 'report.md'}


def now():
    return datetime.now().astimezone().isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    if isinstance(value, (dict, list)):
        value = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    tmp.write_text(value)
    os.replace(tmp, path)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def safe_relative(value):
    p = PurePosixPath(value)
    require(isinstance(value, str) and value and not p.is_absolute()
            and '..' not in p.parts and '\\' not in value,
            'Unsafe relative artifact path: ' + repr(value))
    return p


def scalar(value):
    if value is None or value in ('', 'NA', 'N/A', 'null'):
        return None
    number = float(value)
    require(math.isfinite(number), 'Nonfinite published metric')
    return number


def normalized_metrics(value):
    out = {k: scalar(value.get(k)) for k in METRICS if k in value}
    for key in ('accuracy', 'macro_f1', 'micro_f1', 'recall_at_1', 'recall_at_5',
                'recall_at_10', 'ndcg_at_5', 'ndcg_at_10', 'mrr_at_10'):
        require(out.get(key) is None or 0 <= out[key] <= 1,
                'Probability/ranking metric outside [0,1]')
    return out


def decider_native_metrics(value):
    overall = value.get('overall', {}).get('models', {}).get('decider')
    top = value.get('models', {}).get('decider')
    require(overall is not None or top is not None, 'Missing Decider native metrics')
    if overall is not None and top is not None:
        require(normalized_metrics(overall) == normalized_metrics(top),
                'Conflicting native metric hierarchies')
    return overall if overall is not None else top


def validate_epoch_bundle(directory, arm, epoch, expected_seal_sha=None):
    directory = Path(directory)
    require(arm in ARMS and epoch in EXPECTED_STEPS, 'Unknown fixed arm/epoch')
    seal_path = directory / 'COMPLETE'
    require(not seal_path.is_symlink(), 'Seal cannot be a symlink')
    seal = read(seal_path)
    require(expected_seal_sha is None or sha(seal_path) == expected_seal_sha,
            'Event and collected seal hash differ')
    require(seal.get('status') == 'PASS' and seal.get('arm') == arm
            and seal.get('epoch') == epoch, 'Wrong epoch seal identity/status')
    require(set(seal['files_sha256']) == CORE_FILES,
            'Epoch report seal has an unexpected artifact allowlist')
    for name, expected in seal['files_sha256'].items():
        safe_relative(name)
        p = directory / name
        require(not p.is_symlink() and p.is_file() and sha(p) == expected,
                'Epoch artifact missing, linked or hash mismatch: ' + name)
    payload = read(directory / 'comparison.json')
    require(payload.get('status') == 'PASS' and payload.get('arm') == arm
            and payload.get('epoch') == epoch and payload.get('n_inference_stages') == 14,
            'Incomplete/wrong aggregate identity')
    rows, domains_seen, native_seen, kinds, tasks_seen = [], set(), set(), set(), set()
    require(len(payload.get('results', [])) == 14, 'Expected all14 scientific stages')
    for entry in payload['results']:
        stage, metric = entry['stage'], entry['metrics']
        require(stage['arm'] == arm and stage['epoch'] == epoch,
                'Stage identity does not match epoch aggregate')
        require(metric.get('status') == 'PASS', 'A stage has not passed scoring')
        common = {'arm': arm, 'epoch': epoch, 'optimizer_step': EXPECTED_STEPS[epoch],
                  'source': str(directory / 'comparison.json'),
                  'epoch_seal_sha256': sha(seal_path), 'origin': 'new_ablation',
                  'world_size': 2, 'global_batch': 48}
        if stage['protocol'] == 'ood':
            require(stage['kind'] in ('rating', 'usersim') and stage['kind'] not in kinds,
                    'Missing/duplicate/unknown OOD stage kind')
            kinds.add(stage['kind'])
            config = metric.get('config', {})
            require(config.get('kind') == stage['kind'] and config.get('epoch') == epoch,
                    'Wrong OOD config kind/epoch')
            require(config.get('training_policy', {}).get('ablation') == arm,
                    'OOD scores belong to another ablation checkpoint')
            for domain, m in metric['domains'].items():
                require(domain in DOMAINS and domain not in domains_seen
                        and int(m['n_questions']) == DOMAINS[domain],
                        'OOD fixed domain coverage differs')
                domains_seen.add(domain)
                values = dict(m, macro_f1=m.get('task_mean_macro_f1'))
                rows.append({**common, 'panel': 'ood_domain', 'domain': domain,
                             'n': DOMAINS[domain], **normalized_metrics(values)})
            for key, m in metric['tasks'].items():
                require(key not in tasks_seen, 'Duplicate OOD task')
                tasks_seen.add(key)
                rows.append({**common, 'panel': 'ood_task', 'domain': m['domain'],
                             'task': m['task'], 'n': int(m['n_questions']),
                             **normalized_metrics(m)})
        else:
            require(stage['protocol'] == 'tiger_sid', 'Unknown native evaluation protocol')
            key = (stage['domain'], stage['variant'], stage['split'])
            require(key not in native_seen and key[0] in NATIVE
                    and key[1] in ('A', 'C') and key[2] in ('validation', 'test'),
                    'Duplicate/unknown native evaluation condition')
            native_seen.add(key)
            require(int(metric['n_questions']) == NATIVE[key[0]][key[2]]
                    and metric.get('epoch') == epoch, 'Native fixed cohort or epoch differs')
            rows.append({**common, 'panel': 'native_tiger_sid', 'domain': key[0],
                         'variant': key[1], 'split': key[2],
                         'n': NATIVE[key[0]][key[2]],
                         **normalized_metrics(decider_native_metrics(metric))})
    expected_native = {(d, v, s) for d in NATIVE for v in ('A', 'C')
                       for s in ('validation', 'test')}
    require(domains_seen == set(DOMAINS) and native_seen == expected_native
            and kinds == {'rating', 'usersim'}, 'Epoch is not a complete fixed suite')
    require(len(tasks_seen) == 15 and sum(r['n'] for r in rows if r['panel'] == 'ood_task') == 31695,
            'OOD fixed15 tasks/31695 questions differ')
    return seal, payload, rows


def freeze_original_control(workspace, destination):
    """Freeze published, identity-bound original4GPU control at every fixed epoch."""
    workspace, destination = Path(workspace), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    canonical = workspace / 'laya_usersim'
    run = canonical / 'runs/sidreasoner_joint_rl4_20261021_v2'
    config_path = run / 'train/run_config.json'
    config_sha = 'a935afdab003badd726bd54eb11a8fb7ab3641035e51515ed577594bf746d384'
    require(sha(config_path) == config_sha, 'Canonical original control config changed')
    sources = {str(config_path): config_sha}; checkpoints = {}; rows = []

    def source(path):
        sources[str(path)] = sha(path)
        return read(path)

    def scored_metric(path):
        metric = source(path)
        seal = source(path.parent / 'COMPLETE')
        require(seal.get('status') == 'PASS'
                and seal['files_sha256']['metrics.json'] == sha(path),
                'Original control metric/seal mismatch')
        return metric

    for epoch, step in EXPECTED_STEPS.items():
        checkpoint = run / 'train/checkpoints' / f'step_{step:08d}'
        marker = source(checkpoint / 'COMPLETE')
        require(marker.get('status') == 'PASS' and marker['epoch'] == epoch
                and marker['update'] == step and marker['run_config_sha256'] == config_sha,
                'Original control fixed checkpoint identity mismatch')
        adapter_sha = marker['files_sha256']['adapter_model.safetensors']
        checkpoints[str(epoch)] = {'path': str(checkpoint), 'COMPLETE_sha256': sha(checkpoint / 'COMPLETE'),
                                   'adapter_sha256_from_COMPLETE': adapter_sha,
                                   'update': step, 'data_manifest_sha256': marker['data_sha256']}
        common = {'arm': 'original_scheme_b', 'epoch': epoch, 'optimizer_step': step,
                  'origin': 'canonical_complete_original_control', 'world_size': 4,
                  'global_batch': 48, 'adapter_sha256': adapter_sha}

        def bind_adapter(config):
            observed = config['adapter']['files_sha256']
            require(observed['adapter_model.safetensors'] == adapter_sha
                    and observed['run_config.json'] == config_sha
                    and observed['COMPLETE'] == sha(checkpoint / 'COMPLETE'),
                    'Original control evaluation uses another adapter')

        for kind in ('rating', 'usersim'):
            path = run / 'ood' / f'epoch{epoch}' / kind / 'metrics.json'
            metric = scored_metric(path); config = metric['config']
            require(config['kind'] == kind and config['epoch'] == epoch,
                    'Original OOD kind/epoch mismatch')
            bind_adapter(config)
            for domain, m in metric['domains'].items():
                require(domain in DOMAINS and int(m['n_questions']) == DOMAINS[domain],
                        'Original fixed OOD domain coverage differs')
                values = dict(m, macro_f1=m['task_mean_macro_f1'])
                tasks = [t for t in metric['tasks'].values() if t['domain'] == domain]
                for key in ('nll', 'brier_multiclass_sum'):
                    values[key] = (sum(t[key] * t['n_questions'] for t in tasks) / m['n_questions']
                                   if all(t.get(key) is not None for t in tasks) else None)
                rows.append({**common, 'panel': 'ood_domain', 'domain': domain,
                             'n': DOMAINS[domain], 'source': str(path),
                             'source_json_pointer': '/domains/' + domain,
                             **normalized_metrics(values)})
            for key, m in metric['tasks'].items():
                rows.append({**common, 'panel': 'ood_task', 'domain': m['domain'],
                             'task': m['task'], 'n': int(m['n_questions']),
                             'source': str(path), 'source_json_pointer': '/tasks/' + key,
                             **normalized_metrics(m)})
        for domain in NATIVE:
            for variant in ('A', 'C'):
                for split in ('validation', 'test'):
                    directory = run / 'eval' / f'epoch{epoch}' / 'tiger_sid' / domain / variant / split
                    path = directory / 'metrics/metrics.json'
                    metric = scored_metric(path)
                    config = source(directory / 'run_config.json'); bind_adapter(config)
                    require(metric['epoch'] == epoch and metric['domain'] == domain
                            and metric['variant'] == variant and metric['split'] == split
                            and int(metric['n_questions']) == NATIVE[domain][split],
                            'Original native fixed evaluation identity differs')
                    source(directory / 'COMPLETE')
                    require(metric['evaluation_complete_sha256'] == sha(directory / 'COMPLETE'),
                            'Original native inference/metric seal link differs')
                    rows.append({**common, 'panel': 'native_tiger_sid', 'domain': domain,
                                 'variant': variant, 'split': split, 'n': NATIVE[domain][split],
                                 'source': str(path), 'source_json_pointer': '/overall/models/decider',
                                 **normalized_metrics(decider_native_metrics(metric))})
    require(len([r for r in rows if r['panel'] == 'ood_domain']) == 28
            and len([r for r in rows if r['panel'] == 'ood_task']) == 60
            and len([r for r in rows if r['panel'] == 'native_tiger_sid']) == 48,
            'Original control fixed four-epoch coverage differs')
    payload = {'schema': 'original_scheme_b_control_published_v1', 'status': 'PASS_FROZEN_PUBLISHED_CONTROL',
               'at': now(), 'sources_sha256': sources, 'fixed_checkpoints': checkpoints,
               'baseline_world_size': 4, 'new_world_size': 2, 'global_batch': 48,
               'not_new_training_or_test_selection': True, 'rows': rows}
    path = destination / 'original_control.json'
    if path.exists():
        previous = read(path)
        require(previous['rows'] == rows and previous['sources_sha256'] == payload['sources_sha256'],
                'Frozen original control changed; preserve prior publication')
    else:
        atomic(path, payload)
    snapshot = destination / 'CONTROL_SNAPSHOT.json'
    if snapshot.exists():
        require(read(snapshot)['rows'] == rows and read(snapshot)['sources_sha256'] == sources,
                'Existing CONTROL_SNAPSHOT changed')
    else:
        atomic(snapshot, payload)
    return path


def format_metric(value, percent=False):
    if value is None: return 'NA'
    return f'{value * 100:.2f}' if percent else f'{value:.4f}'


def render(campaign, report_path):
    campaign, report_path = Path(campaign), Path(report_path)
    protocol = read(campaign / 'PREDECLARED_PROTOCOL.json')
    original_path = campaign / 'collection/reference/original_control.json'
    original = read(original_path)
    rows = list(original['rows']); completed = {}; receipts = {}
    for arm in ARMS:
        for epoch in EXPECTED_STEPS:
            directory = campaign / 'remote_results/runs' / arm / 'reports' / f'epoch{epoch}'
            if not (directory / 'COMPLETE').exists(): continue
            _, _, new_rows = validate_epoch_bundle(directory, arm, epoch)
            completed[arm, epoch] = directory
            receipts[str(directory / 'COMPLETE')] = sha(directory / 'COMPLETE')
            rows.extend(new_rows)
    require(len(completed) <= 16, 'Exceeded predeclared epoch count')
    final = campaign / 'remote_results/COMPLETE.json'
    final_verified = (campaign / 'collection/FINAL_COLLECTION_COMPLETE.json').exists()
    status = 'COMPLETE' if final.exists() and final_verified and len(completed) == 16 else 'PARTIAL'
    failure = campaign / 'collection/EXIT.json'
    if failure.exists() and read(failure).get('status') == 'FAIL':
        status = 'PARTIAL_WITH_COLLECTION_OR_CAMPAIGN_FAILURE'
    output = campaign / 'collection/published'
    output.mkdir(parents=True, exist_ok=True)
    payload = {'schema': 'component_ablation_paper_tables_v1', 'status': status, 'at': now(),
               'completed_new_arm_epochs': len(completed), 'expected_new_arm_epochs': 16,
               'definitions': protocol['arms'], 'fixed_endpoints': EXPECTED_STEPS,
               'control_source_sha256': sha(original_path), 'epoch_seals_sha256': receipts,
               'topology': protocol['topology'], 'no_test_based_selection': True,
               'no_raw_GT_or_model_calls': True, 'rows': rows}
    atomic(output / 'results.json', payload)
    fields = ['origin', 'arm', 'epoch', 'optimizer_step', 'world_size', 'global_batch', 'panel',
              'domain', 'task', 'variant', 'split', 'n', *METRICS, 'adapter_sha256',
              'source', 'source_json_pointer', 'epoch_seal_sha256']
    buf = io.StringIO(); writer = csv.DictWriter(buf, fieldnames=fields, extrasaction='ignore')
    writer.writeheader(); writer.writerows(rows); atomic(output / 'results.csv', buf.getvalue())
    lines = ['# 当前方案B组件消融', '', f'更新：{now()}；状态：**{status}**。', '',
             f'已收集并通过seal校验的新增训练端点：**{len(completed)}/16**。未完成指标为NA，不填0。', '',
             '四组从同一SFT4375出发，每轮124,316题，4轮共10,360步，global batch48；每轮均完整评测固定七域31,695题及三域自然Top10的A/C验证与测试。',
             '原对照是既有4GPU联合SchemeB逐轮结果；新增消融因当时资源条件使用L40双卡，global batch与优化步数保持不变。硬件拓扑、浮点归约顺序并非完全相同；尚无多随机种子重复。', '',
             '| 组别 | 排名课程 | λ | 额外κ | 补入GT权重 | 已完成epoch |',
             '|---|---|---:|---:|---:|---|',
             '| original_scheme_b（既有对照） | RHFC | 0.5 | 0.001 | 0.1 | 1,2,3,4 |']
    for arm in ARMS:
        definition = next(a for a in protocol['arms'] if a['name'] == arm)
        epochs = ','.join(str(e) for e in EXPECTED_STEPS if (arm, e) in completed) or 'NA（等待完整seal）'
        lines.append(f"| {arm} | {'全程C' if arm == 'no_rhfc' else 'RHFC'} | {definition['reward_scale']} | {definition['extra_kl']} | {definition['injected_sample_weight']} | {epochs} |")
    lines += ['', 'λ=0仅取消非GT的TIGER软奖励，保留冻结SFT在目标构造中的作用；κ=0仅移除额外KL项。所有组的TIGER候选池、GT位置和ρ=.7保持固定。', '',
              '下列每个表使用预声明的同一epoch端点；不按验证或测试分数选择展示端点。Acc/F1及排名指标为%，F1按任务等权。评分相关性只在单一数值任务计算；不对候选字母位置计算Pearson/Spearman。']
    lookup = {(r['arm'], r['epoch'], r['panel'], r['domain'], r.get('variant'), r.get('split'), r.get('task')): r for r in rows}
    labels = {'amazon_books': 'Books', 'amazon_movies': 'Movies', 'google_local_2021_new_york': 'Google Local',
              'kuairand': 'KuaiRand', 'kuairec': 'KuaiRec', 'mind': 'MIND', 'tenrec': 'Tenrec'}
    for epoch in EXPECTED_STEPS:
        lines += ['', f'## 固定epoch{epoch}：七域Acc / Macro-F1', '',
                  '| 方法 | ' + ' | '.join(labels[d] for d in DOMAINS) + ' |',
                  '|---|' + '---:|' * len(DOMAINS)]
        for arm in ('original_scheme_b', *ARMS):
            cells = []
            for domain in DOMAINS:
                r = lookup.get((arm, epoch, 'ood_domain', domain, None, None, None), {})
                cells.append(format_metric(r.get('accuracy'), True) + ' / ' + format_metric(r.get('macro_f1'), True))
            lines.append('| ' + arm + ' | ' + ' | '.join(cells) + ' |')
        lines += ['', f'### epoch{epoch}：三评分域Pearson(E) / Spearman(E)', '',
                  '| 方法 | Books | Movies | Google Local |', '|---|---:|---:|---:|']
        for arm in ('original_scheme_b', *ARMS):
            cells = []
            for domain in list(DOMAINS)[:3]:
                candidates = [r for r in rows if r['arm'] == arm and r['epoch'] == epoch
                              and r['panel'] == 'ood_task' and r['domain'] == domain]
                require(len(candidates) <= 1, 'Multiple rating tasks unexpectedly pooled')
                r = candidates[0] if candidates else {}
                cells.append(format_metric(r.get('expected_pearson')) + ' / ' + format_metric(r.get('expected_spearman')))
            lines.append('| ' + arm + ' | ' + ' | '.join(cells) + ' |')
        lines += ['', f'### epoch{epoch}：自然Top10测试NDCG@5 / NDCG@10', '',
                  '| 方法 | Input | Industrial | Games | Office |', '|---|---|---:|---:|---:|']
        for arm in ('original_scheme_b', *ARMS):
            for variant in ('A', 'C'):
                cells = []
                for domain in NATIVE:
                    r = lookup.get((arm, epoch, 'native_tiger_sid', domain, variant, 'test', None), {})
                    cells.append(format_metric(r.get('ndcg_at_5'), True) + ' / ' + format_metric(r.get('ndcg_at_10'), True))
                lines.append('| ' + arm + ' | ' + variant + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '完整domain/task、H/E相关性、概率质量、Recall/MRR及验证集指标见配套CSV/JSON。当前报告只读取已评分聚合与seal，不读取原始GT或逐题文本，不加载模型。', '',
              '原paper_data.md及其封存表格未覆盖。新增结果仅写此独立报告和本campaign collection/published目录。', '']
    atomic(report_path, '\n'.join(lines))
    atomic(output / 'REPORT_PUBLISHED.json', {'at': now(), 'status': status,
           'report': str(report_path), 'report_sha256': sha(report_path),
           'results_json_sha256': sha(output / 'results.json'), 'results_csv_sha256': sha(output / 'results.csv'),
           'new_arm_epochs': len(completed), 'no_metric_imputation': True})
    return payload
