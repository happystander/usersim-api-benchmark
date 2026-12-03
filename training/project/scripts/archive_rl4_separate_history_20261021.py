#!/usr/bin/env python3
"""Archive the 72 completed tiltsoft epoch1..3 history metric containers."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import archive_rl4_separate_20261021 as existing

SCHEMA = 'independent_domain_rl4_history_metric_archive_20261021_v1'
DEFAULT_OUT = ROOT / 'results/rl4_separate_history_archive_20261021'
FINAL_ARCHIVE = ROOT / 'results/rl4_separate_archive_20261021'
PARENT = ROOT / 'runs/sidreasoner_tiger_prior_soft_20261018'
DOMAINS, COUNTS, OOD_COUNTS = existing.DOMAINS, existing.COUNTS, existing.OOD_COUNTS
read, digest, atomic, require = existing.read, existing.digest, existing.atomic, existing.require


def sources():
    entries = []
    for domain in DOMAINS:
        for epoch in (1, 2, 3):
            for variant in ('C', 'A', 'B'):
                for split in ('validation', 'test'):
                    entries.append({'category': 'history_tiger', 'domain': domain, 'epoch': epoch,
                        'variant': variant, 'split': split, 'retriever': 'tiger',
                        'directory': PARENT / 'eval' / domain / 'tiltsoft' / variant / f'epoch{epoch}' / split / 'metrics'})
            for kind in ('rating', 'usersim'):
                entries.append({'category': 'history_ood', 'domain': domain, 'epoch': epoch, 'kind': kind,
                    'directory': PARENT / 'ood' / domain / 'tiltsoft' / f'epoch{epoch}' / kind})
    require(len(entries) == 72 and Counter(row['category'] for row in entries) == {
        'history_tiger': 54, 'history_ood': 18}, 'Incomplete epoch1..3 history coverage')
    return entries


class HistoryArchive(existing.Archive):
    def __init__(self, out):
        super().__init__(out); self.policies = {}

    def checkpoint(self, directory, domain, epoch):
        directory = Path(directory).resolve(); key = f'{domain}/epoch{epoch}'
        if key in self.policies:
            require(self.policies[key]['path'] == str(directory), 'History metric endpoints disagree')
            return
        seal = read(directory / 'COMPLETE')
        require(seal['schema'] == 'sidreasoner_tiger_prior_checkpoint_v1'
                and seal['domain'] == domain and seal['arm'] == 'tiltsoft'
                and seal['epoch'] == epoch and seal['production_result_eligible'] is True,
                'Wrong original history checkpoint')
        self.copy(directory / 'COMPLETE', role='history_adapter_original_seal')
        for name, expected in seal['files_sha256'].items():
            path = directory / name
            if path.suffix in ('.pt', '.safetensors'):
                self.pin(path, expected, role='retained_history_model_or_optimizer')
            else:
                self.copy(path, expected=expected, role='history_adapter_config_or_progress')
        config = read(directory / 'run_config.json'); progress = read(directory / 'progress.json')
        require(config['domain'] == domain and config['arm'] == 'tiltsoft'
                and config['rho'] == .7 and config['reward_scale'] == .5 and config['extra_kl'] == .001
                and config['n_train'] == COUNTS[domain]['train'] and progress['epoch'] == epoch
                and progress['epoch_endpoint'] is True, 'History model recipe/epoch changed')
        self.policies[key] = {'path': str(directory), 'domain': domain, 'epoch': epoch,
            'adapter_sha256': seal['files_sha256']['adapter_model.safetensors'],
            'complete_sha256': digest(directory / 'COMPLETE'), 'progress': progress,
            'init_adapter': config['init_adapter'], 'objective_revision': config['objective_revision']}

    def add_metrics(self, entry):
        directory = entry['directory']; self.seal(directory, kind='history_metrics')
        m = read(directory / 'metrics.json'); require(m['status'] == 'PASS', 'History metrics not complete')
        result = {key: value for key, value in entry.items() if key != 'directory'}
        result.update(source_directory=str(directory), source_metrics_sha256=digest(directory / 'metrics.json'),
            archived_metrics='snapshots/' + str((directory / 'metrics.json').relative_to(ROOT)))
        if entry['category'] == 'history_tiger':
            domain, epoch, split, variant = (entry[key] for key in ('domain', 'epoch', 'split', 'variant'))
            n = COUNTS[domain][split]
            require(m['arm'] == 'tiltsoft' and m['epoch'] == epoch and m['domain'] == domain
                    and m['rank_hint_variant'] == variant and m['split'] == split
                    and m['n_questions'] == m['overall']['n_questions'] == n
                    and m['metric_unit'] == 'author_sid_exact_match' and m['pool_recall_invariant'] is True
                    and set(m['overall']['models']) == {'tiger', 'decider'}, 'History TIGER protocol changed')
            self.seal(directory.parent, kind='history_inference')
            require(m['evaluation_complete_sha256'] == digest(directory.parent / 'COMPLETE'),
                    'History metrics bind another inference endpoint')
            cfg = read(directory.parent / 'run_config.json')
            require(cfg['domain'] == domain and cfg['epoch'] == epoch and cfg['arm'] == 'tiltsoft'
                    and cfg['n_questions'] == n, 'History inference config changed')
            self.checkpoint(cfg['adapter']['path'], domain, epoch)
            with (directory / 'per_query.jsonl').open() as stream:
                ids = [json.loads(line)['sample_id'] for line in stream]
            require(len(ids) == len(set(ids)) == n and all(sid.startswith(f'{domain}:{split}:') for sid in ids),
                    'History per-query metrics incomplete or duplicate')
            result.update(n_questions=n, metric_unit=m['metric_unit'], overall=m['overall'])
        else:
            cfg = m['config']; domain, epoch, kind = (entry[key] for key in ('domain', 'epoch', 'kind'))
            require(cfg['arm'] == 'tiltsoft' and cfg['epoch'] == epoch and cfg['domain_trained'] == domain
                    and cfg['kind'] == kind, 'History OOD endpoint changed')
            self.checkpoint(cfg['adapter'], domain, epoch)
            wanted = {name: n for name, n in OOD_COUNTS.items()
                      if (name in ('amazon_books', 'amazon_movies', 'google_local_2021_new_york')) == (kind == 'rating')}
            grouped = defaultdict(list)
            for task in m['tasks'].values(): grouped[task['domain']].append(task)
            require(set(grouped) == set(wanted) == set(m['domains']), 'History seven-OOD coverage differs')
            for name, tasks in grouped.items():
                n = sum(task['n_questions'] for task in tasks)
                accuracy = sum(task['accuracy'] * task['n_questions'] for task in tasks) / n
                f1 = sum(task['macro_f1'] for task in tasks) / len(tasks)
                require(n == wanted[name] == m['domains'][name]['n_questions']
                        and math.isclose(accuracy, m['domains'][name]['accuracy'], abs_tol=1e-14)
                        and math.isclose(f1, m['domains'][name]['task_mean_macro_f1'], abs_tol=1e-14),
                        'History OOD count/Accuracy/Macro-F1 aggregation changed')
            require(cfg['n_questions'] == sum(wanted.values()), 'History OOD full count changed')
            result.update(n_questions=cfg['n_questions'], domains=m['domains'], n_tasks=len(m['tasks']),
                          metric_unit='answer option; task-equal domain Macro-F1')
        self.entries.append(result)


def render(state):
    lines = ['# 三域独立方案B RL：第1–3轮历史补充归档', '',
        '本补充封存原 `tiltsoft` 三个独立域权重第1、2、3轮的全部已完成测评。未启动GPU、重新推理或改写旧实验。',
        '原[最终RL4、SFT及五召回器重排104份归档](../rl4_separate_archive_20261021/report.md)保持不变；'
        '本次补充72份，合计**176份完整指标容器**。'
        '可从[exp_res原104份章节](../../exp_res.md#rl4-separate-full-metric-archive-20261021)查看最终轮与共同基线。', '',
        '| 范围 | 完整metrics容器 | 覆盖 |', '|---|---:|---|',
        '| 第1–3轮TIGER | 54 | 三训练域×三轮×A/B/C×验证/测试 |',
        '| 第1–3轮七域外 | 18 | 三训练域×三轮×rating/usersim；包含七个域、15个细任务 |',
        '| 已有最终轮及对照 | 104 | 原独立归档不修改 |', '| 合计 | 176 | 两归档互相引用并封存哈希 |', '',
        '所有测评使用原有固定epoch endpoint；不包含尚未完整运行的 `tilt01`、`uniform`、`current`。'
        '相同样本在权重/提示模式下重复测评，容器数和测评视图数不是独立样本数。', '',
        '完整原始JSON、逐样本明细、config和原始seal为独立小文件副本；prediction/journal、adapter及optimizer保持原位，'
        '按原seal逐项记录路径、大小、SHA256并流式重新校验。原seal副本重命名为`SOURCE_COMPLETE.original.json`。',
        '索引见[metrics_index.json](metrics_index.json)，覆盖见[coverage.json](coverage.json)，全部文件映射见[manifest.json](manifest.json)。', '',
        '## TIGER：每域每轮完整A/B/C验证和测试', '',
        '命中单位为原作者SID；测评自然Top10不补GT，缺失GT仍计入分母。表中为Decider重排后指标，ΔN@10相对同池TIGER。', '',
        '| 训练域 | epoch | 模式 | split | N | R@1 | R@5 | R@10 | N@5 | N@10 | MRR@10 | ΔN@10 |',
        '|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for entry in state.entries:
        if entry['category'] != 'history_tiger': continue
        metrics = entry['overall']['models']['decider']; tiger = entry['overall']['models']['tiger']
        lines.append(f"| {entry['domain']} | {entry['epoch']} | {entry['variant']} | {entry['split']} | {entry['n_questions']} | "
            + ' | '.join([existing.pct(metrics[key]) for key in ('recall_at_1','recall_at_5','recall_at_10')]
                + [existing.num(metrics[key]) for key in ('ndcg_at_5','ndcg_at_10','mrr_at_10')])
            + f" | {metrics['ndcg_at_10'] - tiger['ndcg_at_10']:+.6f} |")
    lines += ['', '## 七个域外：每个训练域、每轮Accuracy和F1', '',
        'Accuracy按题数加权；域Macro-F1是该域各动作任务Macro-F1的等权均值。评级域只有一个任务。'
        '逐动作、逐类别、confusion matrix、NLL/Brier/ECE、硬预测及期望评分Pearson/Spearman等全部原字段保留在JSON。', '',
        '| 训练域 | epoch | 域外数据 | N | Accuracy | Macro-F1 |', '|---|---:|---|---:|---:|---:|']
    for entry in state.entries:
        if entry['category'] != 'history_ood': continue
        for name in OOD_COUNTS:
            if name not in entry['domains']: continue
            value = entry['domains'][name]
            lines.append(f"| {entry['domain']} | {entry['epoch']} | {name} | {value['n_questions']} | "
                         f"{existing.pct(value['accuracy'])} | {existing.pct(value['task_mean_macro_f1'])} |")
    lines += ['', '## 原权重与训练口径', '',
        '三个域均从SFT4375起步并以它作为固定KL参考，Decider v8 LoRA。方案B采用soft方向：ρ=0.7、非GT奖励0.5×TIGER先验、'
        '额外KL=0.001、自然/补入权重1/0.1；课程前三轮分别80/10/10、40/30/30、0/30/70。'
        '这批是分域训练历史，随后三域混合四轮是独立新实验。', '',
        '| 训练域 | epoch | update | adapter SHA256 |', '|---|---:|---:|---|']
    for key, policy in sorted(state.policies.items()):
        lines.append(f"| {policy['domain']} | {policy['epoch']} | {policy['progress']['update']} | `{policy['adapter_sha256']}` |")
    lines += ['', '[返回最终RL4及SFT/transfer完整报告](../rl4_separate_archive_20261021/report.md)。', '']
    (state.out / 'report.md').write_text('\n'.join(lines))


def archive(out):
    out = Path(out).resolve(); require(out.is_relative_to(ROOT / 'results') and not out.exists(), 'Use an independent new archive')
    final = existing.verify(FINAL_ARCHIVE, verify_external=False)
    out.mkdir(parents=True); state = HistoryArchive(out)
    state.copy(Path(__file__), role='history_archive_script_snapshot')
    state.copy(ROOT / 'scripts/archive_rl4_separate_20261021.py', role='read_only_archive_helpers_snapshot')
    state.copy(PARENT / 'experiment_config.json', role='original_parent_config')
    for index, entry in enumerate(sources(), 1):
        state.add_metrics(entry)
        if index % 18 == 0: print(json.dumps({'stage': 'history_metrics', 'completed': index, 'total': 72}), flush=True)
    print(json.dumps({'stage': 'verify_external', 'files': len(state.external),
                      'bytes': sum(value['bytes'] for value in state.external.values())}), flush=True)
    state.verify_external()
    coverage = {'schema': SCHEMA + '_coverage', 'status': 'PASS', 'metrics_containers': 72,
        'category_counts': dict(Counter(entry['category'] for entry in state.entries)),
        'training_domains': list(DOMAINS), 'epochs': [1,2,3], 'arm': 'tiltsoft',
        'ood_domains': OOD_COUNTS, 'ood_task_results_per_weight': 15,
        'evaluated_question_views': sum(entry['n_questions'] for entry in state.entries),
        'checkpoints': len(state.policies), 'previous_final_containers': 104, 'combined_containers': 176,
        'original_final_archive': final, 'gpu_started': False,
        'copied_payload_sha256_verified': True, 'all_external_payload_stream_sha256_verified': True}
    require(len(state.entries) == 72 and len(state.policies) == 9 and coverage['category_counts'] == {
        'history_tiger': 54, 'history_ood': 18}, 'Incomplete history archive coverage')
    atomic(out / 'coverage.json', coverage); atomic(out / 'metrics_index.json', {'entries': state.entries})
    atomic(out / 'model_policies.json', state.policies); render(state)
    for name in ('coverage.json','metrics_index.json','model_policies.json','report.md'):
        state.artifacts[name] = {'source_path': None, 'sha256': digest(out / name),
                                'bytes': (out / name).stat().st_size, 'role': 'generated_history_summary'}
    manifest = {'schema': SCHEMA, 'status': 'PASS', 'archive': str(out),
        'time': datetime.now().astimezone().isoformat(), 'coverage': coverage, 'files': state.artifacts,
        'retained_external_files': state.external, 'final_archive_reference': final,
        'original_final_archive_modified': False, 'incomplete_ablation_arms_included': False}
    atomic(out / 'manifest.json', manifest)
    atomic(out / 'COMPLETE', {'schema': SCHEMA + '_seal', 'status': 'PASS', 'metrics_containers': 72,
        'combined_containers': 176, 'files_sha256': {name: digest(out / name) for name in
        ('manifest.json','coverage.json','metrics_index.json','model_policies.json','report.md')}})
    require(existing.verify(FINAL_ARCHIVE, verify_external=False) == final, 'Original final archive changed')
    return verify(out)


def verify(out, *, external=False):
    out = Path(out).resolve(); done = read(out / 'COMPLETE'); manifest = read(out / 'manifest.json')
    require(done['status'] == manifest['status'] == 'PASS' and manifest['schema'] == SCHEMA
            and manifest['archive'] == str(out) and done['metrics_containers'] == 72
            and done['combined_containers'] == 176, 'Invalid history archive seal')
    for name, expected in done['files_sha256'].items(): require(digest(out / name) == expected, 'History summary changed')
    for name, spec in manifest['files'].items():
        path = (out / name).resolve()
        require(path.is_relative_to(out) and path.stat().st_size == spec['bytes']
                and digest(path) == spec['sha256'], 'History copied payload changed')
    entries = read(out / 'metrics_index.json')['entries']; expected = sources()
    def identity(row): return tuple(row.get(key) for key in ('category','domain','epoch','variant','split','kind'))
    require(len(entries) == 72 and {identity(row) for row in entries} == {identity(row) for row in expected}
            and len({identity(row) for row in entries}) == 72, 'History 72-container semantic coverage differs')
    if external:
        for path, spec in manifest['retained_external_files'].items(): require(digest(path) == spec['sha256'], 'History external payload changed')
    return {'status': 'PASS', 'out': str(out), 'metrics_containers': 72, 'combined_containers': 176,
        'copied_files': len(manifest['files']), 'retained_external_files': len(manifest['retained_external_files']),
        'manifest_sha256': digest(out / 'manifest.json'), 'complete_sha256': digest(out / 'COMPLETE')}


def append(out):
    verify(out)
    from append_mixed_experiment_report import append_immutable_report
    out = Path(out).resolve(); evidence = {str(out / name): digest(out / name)
        for name in ('COMPLETE','manifest.json','coverage.json','report.md')}
    return append_immutable_report(out / 'report.md', 'rl4-separate-history-epochs1to3-20261021',
        '三域独立方案B RL第1–3轮历史完整测评补充：累计176份', evidence, out / 'exp_res_append')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=str(DEFAULT_OUT)); parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--verify-external', action='store_true'); parser.add_argument('--append', action='store_true')
    args = parser.parse_args(); result = verify(args.out, external=args.verify_external) if args.verify_only else archive(args.out)
    if args.append: result['exp_res_append'] = append(args.out)['status']
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__': main()
