"""Audit the full training distribution and prepare a fixed representative subset."""
import _bootstrap
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from laya_usersim.distribution import matched_indices, categorical_comparison
from laya_usersim.dataset_schema import load_dataset_schema
from laya_usersim.subset import validate_example_indices


def load_reference(path, population_size, source_manifest_sha256):
    """An optional audit reference must be explicit and belong to this population."""
    if not path:
        return None, None
    path = Path(path)
    indices = validate_example_indices(np.load(path, allow_pickle=False), population_size)
    verified_hash = None
    for filename, field in [('selection.json', 'source_manifest_sha256'),
                            ('run_config.json', 'data_manifest_sha256')]:
        provenance = path.parent / filename
        if provenance.exists():
            recorded = json.loads(provenance.read_text()).get(field)
            if recorded is not None:
                if recorded != source_manifest_sha256:
                    raise ValueError(f'Reference source manifest mismatch: {provenance}')
                verified_hash = recorded
    return indices, {'path': str(path), 'size': len(indices),
                     'source_manifest_sha256_verified': verified_hash}


def include_categories(distribution, categories, reference):
    """Report schema classes with zero support as well as observed categories."""
    existing = {row['category'] for row in distribution['categories']}
    for category in categories:
        if category in existing:
            continue
        row = {'category': category, 'population_count': 0, 'population_rate': 0.,
               'expected_count': 0., 'subset_count': 0, 'subset_rate': 0.,
               'error_percentage_points': 0.}
        if reference is not None:
            row.update(random_count=0, random_rate=0., random_error_percentage_points=0.)
        distribution['categories'].append(row)
    distribution['categories'].sort(key=lambda row: row['category'])


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/processed/kuairand_temporal_v1')
    parser.add_argument('--size', type=int, default=10000)
    parser.add_argument('--out', default='data/processed/kuairand_train_10k_matched_v1')
    parser.add_argument('--time-limit', type=float, default=120)
    parser.add_argument('--random-reference', default='',
                        help='Optional explicit original-train index array for comparison only')
    args = parser.parse_args(argv)
    source = Path(args.data); out = Path(args.out)
    if out.exists():
        raise FileExistsError('Use a new output directory; selection artifacts are immutable')
    manifest_bytes = (source / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_bytes); keys = manifest['action_keys']
    source_hash = hashlib.sha256(manifest_bytes).hexdigest()
    binary, ordinal, _ = load_dataset_schema(source)
    if set(keys) != set(binary) | set(ordinal) or set(binary) & set(ordinal):
        raise ValueError('Dataset action keys and binary/ordinal schema must agree')
    if set(keys) & {'date', 'tab', 'user_activity'}:
        raise ValueError('Action names conflict with distribution covariates')
    targets = np.load(source / 'train_targets.npy', mmap_mode='r', allow_pickle=False)
    if targets.ndim != 2 or targets.shape[1] != 3 or targets.dtype.kind not in 'iu':
        raise ValueError('Expected integer train target rows [event, history_start, history_end]')
    events = targets[:, 0]
    if not 0 < args.size <= len(events):
        raise ValueError('Size must be within the source population')
    reference, reference_info = load_reference(args.random_reference, len(events), source_hash)
    def array(name):
        return np.load(source / (name + '.npy'), mmap_mode='r')[events]
    labels = array('labels'); dates = array('date'); tabs = array('tab')
    if labels.ndim != 2 or labels.shape[1] != len(keys) or labels.dtype.kind not in 'iu':
        raise ValueError('Training label matrix does not match dataset action keys')
    category_names = {}
    for j, key in enumerate(keys):
        names = ['no', 'yes'] if key in binary else ordinal[key][2]
        if np.any(labels[:, j] < -1) or np.any(labels[:, j] >= len(names)):
            raise ValueError(f'Training labels outside schema classes: {key}')
        category_names[key] = {'-1': 'missing', **{str(i): name for i, name in enumerate(names)}}
    users = array('user_id')
    _, user_inverse, counts = np.unique(users, return_inverse=True, return_counts=True)
    activity = np.searchsorted([5, 10, 20, 50, 100, 200, 500], counts[user_inverse], side='right').astype(np.int8)
    del user_inverse
    names = keys + ['date', 'tab', 'user_activity']
    features = np.column_stack([labels, dates, tabs, activity])
    print(json.dumps({'stage': 'optimize', 'population_exposures': len(events), 'subset_size': args.size}), flush=True)
    selected, solver = matched_indices(features, args.size, primary_columns=len(keys), event_ids=events, time_limit=args.time_limit)
    distributions = {name: categorical_comparison(features[:, j], selected, reference) for j, name in enumerate(names)}
    for j, name in enumerate(keys):
        distributions[name]['category_names'] = category_names[name]
        include_categories(distributions[name], [int(k) for k in category_names[name]], reference)
        valid_full = int((labels[:, j] >= 0).sum())
        valid_subset = int((labels[selected, j] >= 0).sum())
        for row in distributions[name]['categories']:
            if row['category'] >= 0:
                row['population_rate_among_valid'] = row['population_count'] / valid_full if valid_full else None
                row['subset_rate_among_valid'] = row['subset_count'] / valid_subset if valid_subset else None
    distributions['user_activity']['category_names'] = {str(i): v for i, v in enumerate(['1–4', '5–9', '10–19', '20–49', '50–99', '100–199', '200–499', '500+'])}
    _, joint = np.unique(labels, axis=0, return_inverse=True)
    joint_comparison = categorical_comparison(joint, selected, reference)
    pairs = []
    for i, key in enumerate(keys):
        if key not in binary: continue
        for j in range(i + 1, len(keys)):
            if keys[j] not in binary: continue
            both = (labels[:, i] == 1) & (labels[:, j] == 1)
            pairs.append({'actions': [key, keys[j]], 'population_rate': float(both.mean()),
                          'subset_rate': float(both[selected].mean()),
                          'error_percentage_points': float(100 * (both[selected].mean() - both.mean()))})
    selection = {
        'method': 'deterministic joint-stratum integer quotas matching full training distribution',
        'source_manifest_sha256': source_hash,
        'indices_sha256': hashlib.sha256(selected.astype('<i8').tobytes()).hexdigest(),
        'size': len(selected), 'seed': 42, 'selection_uses_rng': False, 'algorithm_version': 1,
        'population': 'train only; held-out splits are excluded from selection',
        'source_exposures': len(events), 'selected_questions': int((labels[selected] >= 0).sum()),
        'constraints': names + ['complete joint label vector'], 'solver': solver,
    }
    selected_users, user_counts = np.unique(users[selected], return_counts=True)
    id_bins = np.searchsorted(np.quantile(users, np.linspace(0, 1, 11)[1:-1]), users, side='right')
    report = {**selection, 'dataset': manifest.get('dataset', source.name),
              'random_reference': reference_info,
              'distributions': distributions, 'joint_labels': joint_comparison,
              'binary_cooccurrence': pairs,
              'users': {'population_unique': len(counts), 'subset_unique': len(selected_users),
                        'max_exposures_per_selected_user': int(user_counts.max())},
              'user_id_deciles_audit_only': categorical_comparison(id_bins, selected, reference),
              'rate_denominator': 'all exposures, including a separate missing category',
              'limitations': ['Matching measured categories does not guarantee all content or user-level distributions.',
                             'Classes with fewer than one expected example may be absent; no rare-class oversampling.',
                             'Uniform per-user coverage is not enforced; user-activity exposure proportions are matched.']}
    out.mkdir(parents=True)
    np.save(out / 'indices.npy', selected)
    np.save(out / 'event_ids.npy', events[selected])
    (out / 'selection.json').write_text(json.dumps(selection, indent=2) + '\n')
    (out / 'distribution.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    lines = [f'# {len(selected):,} 条训练曝光的分布匹配', '',
             f'数据集：{manifest.get("dataset", source.name)}。', '',
             f'基准：完整train {len(events):,}条；子集：{len(selected):,}条；行为问题：{selection["selected_questions"]:,}个。',
             '仅使用训练标签构建配额；验证、校准、测试未参与选择。按标签联合组合、日期、入口、用户训练曝光数分层，以整数配额匹配比例；层内按事件ID稳定哈希次序等距取样，不调用随机数发生器。',
             f'所有约束满足floor/ceil配额；最大类别计数偏差 {solver["max_category_count_error"]:.4f} 条。完整联合标签分布TV={joint_comparison["total_variation"]:.6f}。',
             f'比例分母为全部曝光，缺失标签单列；TV为总变差距离。当前子集中每1条为{100 / len(selected):.6g}个百分点。',
             ('显式参考子集：' + str(reference_info['path']) + f'，{reference_info["size"]:,}条；仅作对比。') if reference_info else '未指定参考子集。', '',
             '| 行为正例 | 全量数量 | 全量比例 | 按比例期望数量 | 子集数量 | 子集比例 | 原随机数量 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for key in keys:
        if key not in binary: continue
        row = next(r for r in distributions[key]['categories'] if r['category'] == 1)
        lines.append(f'| {key} | {row["population_count"]} | {row["population_rate"]:.4%} | {row["expected_count"]:.3f} | {row["subset_count"]} | {row["subset_rate"]:.4%} | {row.get("random_count", "—")} |')
    for name, distribution in distributions.items():
        if name in binary: continue
        lines += ['', f'## {name}', '', '| 类别 | 全量数量 | 全量比例 | 子集数量 | 子集比例 | 偏差（百分点） |', '|---|---:|---:|---:|---:|---:|']
        for row in distribution['categories']:
            label = distribution.get('category_names', {}).get(str(row['category']), str(row['category']))
            lines.append(f'| {label} | {row["population_count"]} | {row["population_rate"]:.4%} | {row["subset_count"]} | {row["subset_rate"]:.4%} | {row["error_percentage_points"]:+.5f} |')
    lines += ['', '## 边界与复现', '', f'- 全量用户{len(counts):,}人，子集用户{len(selected_users):,}人；单个用户最多{int(user_counts.max())}条。',
              '- 稀有类别按原比例取整，不强行每类至少一条；期望不足1条的类别可能未被选入。',
              '- 完整JSON保存全部类别、缺失率、联合标签和二元行为共现偏差；不声称未纳入约束的内容分布也完全一致。',
              '- indices.npy为原train_targets.npy的行索引；event_ids.npy为原事件索引；selection.json保存数据及索引哈希。训练复现以固定索引为准；限时求解器重新求解可能返回不同但满足配额的解。',
              f'- 求解器：{solver["message"]}；gap={solver["optimality_gap"]:.6g}。']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(selection, indent=2), flush=True)


if __name__ == '__main__':
    main()
