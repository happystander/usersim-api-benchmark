#!/usr/bin/env python3
"""Immutable metric archive of the completed independent-domain RL4 policies.

Copy every complete metric JSON/per-query payload and its small provenance
files. Keep large prediction/model payloads in place, with independently checked
streaming SHA256 references. No GPU or mutable training file is touched.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
DEFAULT_OUT = ROOT / 'results/rl4_separate_archive_20261021'
SCHEMA = 'independent_domain_rl4_metric_archive_20261021_v1'
DOMAINS = ('amazon_industrial', 'amazon_games', 'amazon_office')
COUNTS = {'amazon_industrial': {'train': 36259, 'validation': 4532, 'test': 4533},
          'amazon_games': {'train': 49133, 'validation': 6142, 'test': 6142},
          'amazon_office': {'train': 38924, 'validation': 4866, 'test': 4866}}
RUNS = {'parent': ROOT / 'runs/sidreasoner_tiger_prior_soft_20261018',
        'extension': ROOT / 'runs/sidreasoner_tiger_prior_c_extension_20261019',
        'sasrec': ROOT / 'runs/sidreasoner_sasrec_tiger_rl_transfer_20261020',
        'multi': ROOT / 'runs/sidreasoner_multi_retriever_transfer_20261020',
        'letter_v2': ROOT / 'runs/sidreasoner_letter_collision_v2_20261020'}
OOD_COUNTS = {'amazon_books': 2985, 'amazon_movies': 3510,
              'google_local_2021_new_york': 10000, 'mind': 4000,
              'kuairec': 4800, 'tenrec': 2400, 'kuairand': 4000}
OOD_ORDER = tuple(OOD_COUNTS)


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sources():
    """Explicit coverage, independent of whichever queue branches remain active."""
    results = []
    for domain in DOMAINS:
        for variant in ('C', 'A', 'B'):
            for split in ('validation', 'test'):
                for category, root, arm, epoch in (
                    ('rl4_tiger', RUNS['extension'], 'tiltsoft', 4),
                    ('sft_tiger', RUNS['parent'], 'sft', 0)):
                    directory = root / 'eval' / domain / arm / variant / f'epoch{epoch}' / split
                    results.append(dict(category=category, domain=domain, variant=variant,
                                        split=split, retriever='tiger', directory=directory / 'metrics'))
        for retriever, run in [('sasrec', 'sasrec'), ('caser', 'multi'),
                               ('gru4rec', 'multi'), ('hstu', 'multi'), ('letter', 'letter_v2')]:
            for variant in ('C', 'A'):
                for split in ('validation', 'test'):
                    directory = RUNS[run] / 'eval'
                    if retriever != 'sasrec':
                        directory /= retriever
                    directory = directory / domain / variant / split / 'metrics'
                    results.append(dict(category='rl4_transfer', domain=domain, variant=variant,
                                        split=split, retriever=retriever, directory=directory))
        for kind in ('rating', 'usersim'):
            directory = RUNS['extension'] / 'ood' / domain / 'tiltsoft/epoch4' / kind
            results.append(dict(category='rl4_ood', domain=domain, kind=kind, directory=directory))
    for kind in ('rating', 'usersim'):
        results.append(dict(category='sft_ood', domain='shared_sft4375', kind=kind,
                            directory=RUNS['parent'] / 'ood_baseline' / kind))
    require(len(results) == 104, 'Expected 104 complete metric containers')
    require(Counter(row['category'] for row in results) == {
        'rl4_tiger': 18, 'sft_tiger': 18, 'rl4_transfer': 60, 'rl4_ood': 6, 'sft_ood': 2},
        'Metric coverage changed')
    return results


class Archive:
    def __init__(self, out):
        self.out = Path(out).resolve()
        self.artifacts = {}
        self.external = {}
        self.entries = []

    def copy(self, path, *, expected=None, role='provenance'):
        path = Path(path).resolve()
        require(path.is_relative_to(ROOT), 'Only this project can be archived')
        relative = Path('snapshots') / path.relative_to(ROOT)
        if relative.name == 'COMPLETE':
            relative = relative.with_name('SOURCE_COMPLETE.original.json')
        old = self.artifacts.get(str(relative))
        if old:
            require(old['source_path'] == str(path) and (expected is None or old['sha256'] == expected),
                    'Same archived file acquired a different identity')
            return str(relative)
        actual = digest(path)
        require(expected is None or actual == expected, 'Sealed source changed: ' + str(path))
        destination = self.out / relative
        require(not destination.exists(), 'Refuse overwriting an archive payload')
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        require(digest(destination) == actual, 'Archive copy differs from source')
        self.artifacts[str(relative)] = {'source_path': str(path), 'sha256': actual,
                                         'bytes': destination.stat().st_size, 'role': role}
        return str(relative)

    def pin(self, path, expected, *, role):
        path = Path(path).resolve()
        require(path.is_file() and path.is_relative_to(ROOT), 'External payload missing or outside project')
        prior = self.external.get(str(path))
        require(prior is None or prior['sha256'] == expected, 'External file has incompatible sealed hashes')
        if prior is None:
            self.external[str(path)] = {'sha256': expected, 'bytes': path.stat().st_size,
                                        'role': role, 'retention': 'keep original; archive does not delete or rewrite'}

    def seal(self, directory, *, kind):
        """Preserve the complete seal; stream-check large logs once, later."""
        directory = Path(directory).resolve(); path = directory / 'COMPLETE'
        seal = read(path)
        require(seal.get('status') == 'PASS' and isinstance(seal.get('files_sha256'), dict),
                'Unsealed original result: ' + str(directory))
        self.copy(path, role=kind + '_original_seal')
        for name, expected in seal['files_sha256'].items():
            file = (directory / name).resolve()
            require(file.is_relative_to(directory), 'Unsafe original sealed payload')
            if file.name.startswith('predictions') and file.suffix == '.jsonl':
                self.pin(file, expected, role='original_prediction_log')
            else:
                self.copy(file, expected=expected, role=kind + '_payload')
        return seal

    def add_metrics(self, entry):
        directory = entry['directory']; self.seal(directory, kind='metrics')
        metrics = read(directory / 'metrics.json')
        require(metrics.get('status') == 'PASS', 'Metric status is not PASS')
        public = {key: value for key, value in entry.items() if key != 'directory'}
        public.update(source_directory=str(directory),
                      archived_metrics='snapshots/' + str((directory / 'metrics.json').relative_to(ROOT)),
                      source_metrics_sha256=digest(directory / 'metrics.json'))
        if entry['category'].endswith('_ood'):
            cfg = metrics['config']; grouped = defaultdict(list)
            for task, values in metrics['tasks'].items():
                grouped[values['domain']].append(values)
            desired = {name: n for name, n in OOD_COUNTS.items()
                       if (name in OOD_ORDER[:3]) == (entry['kind'] == 'rating')}
            require(set(grouped) == set(desired), 'OOD domain coverage changed')
            for domain, rows in grouped.items():
                n = sum(row['n_questions'] for row in rows)
                require(n == desired[domain], 'OOD question count differs')
                accuracy = sum(row['accuracy'] * row['n_questions'] for row in rows) / n
                macro = sum(row['macro_f1'] for row in rows) / len(rows)
                original = metrics['domains'][domain]
                require(math.isclose(accuracy, original['accuracy'], abs_tol=1e-14)
                        and math.isclose(macro, original['task_mean_macro_f1'], abs_tol=1e-14),
                        'OOD mean is not equal-task Macro-F1 / question-weighted accuracy')
            require(sum(desired.values()) == cfg['n_questions'], 'OOD full count changed')
            public.update(n_questions=cfg['n_questions'], domains=metrics['domains'],
                          n_tasks=len(metrics['tasks']), metric_unit='answer option; task-equal domain Macro-F1')
            if entry['category'] == 'sft_ood':
                require('step_00004375' in cfg['adapter'], 'OOD baseline is not shared SFT4375')
            else:
                require(cfg['cumulative_epoch'] == 4 and cfg['arm'] == 'tiltsoft'
                        and cfg['domain_trained'] == entry['domain'], 'Wrong domain RL4 OOD weight')
        else:
            n = COUNTS[entry['domain']][entry['split']]
            require(metrics['n_questions'] == metrics['overall']['n_questions'] == n
                    and metrics['domain'] == entry['domain'] and metrics['split'] == entry['split']
                    and metrics['rank_hint_variant'] == entry['variant'], 'Natural full-split identity changed')
            require(metrics['pool_recall_invariant'] is True, 'Candidate pool recall changed')
            per = directory / 'per_query.jsonl'
            with per.open() as stream:
                identities = [json.loads(line)['sample_id'] for line in stream]
            require(len(identities) == len(set(identities)) == n, 'Per-query full count or uniqueness differs')
            evaldir = directory.parent; self.seal(evaldir, kind='inference')
            require(metrics['evaluation_complete_sha256'] == digest(evaldir / 'COMPLETE'),
                    'Metric binds another inference result')
            cfg = read(evaldir / 'run_config.json')
            require(cfg['domain'] == entry['domain'] and cfg['n_questions'] == n, 'Wrong inference identity')
            if entry['category'] in ('rl4_tiger', 'sft_tiger'):
                require(metrics['metric_unit'] == 'author_sid_exact_match'
                        and set(metrics['overall']['models']) == {'tiger', 'decider'}, 'Wrong TIGER SID unit')
                require(metrics['epoch'] == (4 if entry['category'] == 'rl4_tiger' else 0), 'Wrong TIGER policy epoch')
            else:
                require(metrics['metric_unit'] == 'exact_catalog_item_id', 'Transfer must use real item IDs')
                require(cfg['training_policy']['cumulative_epoch'] == 4, 'Transfer did not use domain RL4')
                require(cfg['candidate_pool_unchanged'] and not cfg['score_fusion'], 'Transfer protocol changed')
                if entry['retriever'] != 'sasrec':
                    require(metrics['retriever_model'] == cfg['retrieval_model'] == entry['retriever'],
                            'Wrong transfer retriever')
                if entry['retriever'] == 'letter':
                    require(cfg['implementation_revision'] == 'letter_collision_v2', 'Invalid old LETTER is excluded')
                scores = metrics['overall']['models']
                baseline = 'sasrec' if entry['retriever'] == 'sasrec' else 'retriever'
                require(scores[baseline]['recall_at_10'] == scores['decider']['recall_at_10'],
                        'Top10 reranking changed pool recall')
                require(metrics['user_paired_bootstrap']['resamples'] == 2000,
                        'Transfer paired confidence interval absent')
            public.update(n_questions=n, metric_unit=metrics['metric_unit'], overall=metrics['overall'])
        self.entries.append(public)

    def model_provenance(self):
        """Bind original initial weights, all final domain adapters, and recipes."""
        policies = {}
        config = read(RUNS['sasrec'] / 'experiment_config.json')
        for key, run in RUNS.items():
            self.copy(run / 'experiment_config.json', role='frozen_campaign_config')
        for domain in DOMAINS:
            adapter = Path(config['domains'][domain]['rl_adapter'])
            seal = read(adapter / 'COMPLETE')
            self.copy(adapter / 'COMPLETE', role='rl4_adapter_original_seal')
            for name, expected in seal['files_sha256'].items():
                source = adapter / name
                if source.suffix in ('.pt', '.safetensors'):
                    self.pin(source, expected, role='retained_rl4_model_or_optimizer')
                else:
                    self.copy(source, expected=expected, role='rl4_model_config_and_progress')
            cfg, progress = read(adapter / 'run_config.json'), read(adapter / 'progress.json')
            require(cfg['domain'] == domain and cfg['n_train'] == COUNTS[domain]['train']
                    and progress['cumulative_epoch'] == 4, 'RL4 endpoint identity changed')
            require(cfg['rho'] == .7 and cfg['reward_scale'] == .5 and cfg['extra_kl'] == .001,
                    'Archive targets the completed scheme-B soft objective')
            policies[domain] = {'path': str(adapter), 'adapter_sha256': config['domains'][domain]['rl_adapter_sha256'],
                               'progress': progress, 'init_adapter': cfg['init_adapter'],
                               'parent_checkpoint': cfg['parent_checkpoint']}
        initial = Path(policies[DOMAINS[0]]['init_adapter'])
        require(all(row['init_adapter'] == str(initial) for row in policies.values()), 'RL4 initial weights differ')
        initial_seal = read(initial / 'COMPLETE')
        self.copy(initial / 'COMPLETE', role='sft4375_original_seal')
        for name in ('adapter_config.json', 'progress.json', 'run_config.json'):
            self.copy(initial / name, role='sft4375_provenance')
        self.pin(initial / 'adapter_model.safetensors', digest(initial / 'adapter_model.safetensors'), role='retained_sft4375_adapter')
        return policies

    def verify_external(self):
        def verify(item):
            name, expected = item
            require(digest(Path(name)) == expected['sha256'], 'Retained external sealed file changed: ' + name)
            return name
        with ThreadPoolExecutor(max_workers=2) as pool:
            checked = list(pool.map(verify, self.external.items()))
        for name in checked:
            self.external[name]['stream_sha256_verified'] = True


def pct(value):
    return f'{value * 100:.3f}%'


def num(value):
    return '—' if value is None else f'{value:.6f}'


def write_report(archive, policies):
    out = archive.out
    entries = archive.entries
    values = {e['archived_metrics']: read(out / e['archived_metrics']) for e in entries}
    lines = ['# 三域分别训练的方案B RL第4轮：完整测评归档', '',
        '本报告封存已完成的 Industrial、Games、Office 三个独立 RL4 权重，作为之后三域混合四轮训练的历史对照。归档时没有启动训练或推理，也没有修改旧实验源码、权重、划分或指标。', '',
        '## 模型起点与实际训练方法', '',
        '共同起点及KL参考为混合SFT第1轮 `step_00004375`，基模为未RL的 Decider 2B v8，沿用LoRA。三个域分别训练完整作者训练划分：前三轮ABC课程，第4轮全部C（无排名提示），继承前三轮权重和优化器状态；第4轮重新设置一轮学习率计划。', '',
        '该批结果采用已经实现的方案B `tiltsoft`，不是早期的简单0.8期望奖励＋0.2 CE目标。令冻结SFT分布为q、TIGER候选先验为t：GT奖励1，非GT奖励0.5×t；ρ=0.7，额外KL系数0.001。以自适应GT质量约束构造精确KL倾斜soft目标，优化 detached目标的交叉熵＋0.001 KL(policy||原始SFT4375)。自然候选样本权重1，补入GT样本0.1。', '',
        'ABC课程比例为：epoch1 A/B/C=0.8/0.1/0.1，epoch2=0.4/0.3/0.3，epoch3=0/0.3/0.7，epoch4=0/0/1。训练候选K∈[8,14]，global batch48，lr1e-6，最长10000 tokens，seed20261018；完整原配置已逐文件原样归档。', '',
        '| 域 | 训练 | 验证 | 测试 | RL4累计update | 权重SHA256 |',
        '|---|---:|---:|---:|---:|---|']
    for domain in DOMAINS:
        row = policies[domain]; counts = COUNTS[domain]
        lines.append(f"| {domain} | {counts['train']} | {counts['validation']} | {counts['test']} | {row['progress']['cumulative_update']} | `{row['adapter_sha256']}` |")
    lines += ['', '三域合计训练124,316条、验证15,540条、测试15,541条。相同样本在多个提示模式和权重下重复测评，不能将重复视图数解释为独立测试样本数。', '',
        '## 归档覆盖与原始数据位置', '',
        '| 类别 | 完整metrics.json数量 | 说明 |', '|---|---:|---|',
        '| RL4 TIGER | 18 | 三域×A/B/C×验证/测试 |',
        '| 共同SFT4375 TIGER | 18 | 相同候选、划分与A/B/C对照 |',
        '| RL4 七OOD | 6 | 三个训练域×rating/usersim，每任务完整指标都在JSON中 |',
        '| 共同SFT4375 七OOD | 2 | 一组公共评级/行为基线，未把它冒称原始v8 zero-shot |',
        '| SASRec→RL4 | 12 | 三域×A/C×验证/测试 |',
        '| Caser/GRU4Rec/HSTU→RL4 | 36 | 三算法×三域×A/C×验证/测试 |',
        '| LETTER collision_v2→RL4 | 12 | 三域×A/C×验证/测试，排除旧失效编码结果 |',
        '| 合计 | 104 | 全部已封存的完整指标容器 |', '',
        '完整原JSON及逐样本指标保留所有已计算字段，包括per-class、confusion matrix、概率校准、NLL/Brier/ECE、硬预测与期望评分的Pearson/Spearman、ordinal误差及用户聚类配对bootstrap区间；未用少数字段重建或覆盖原指标。', '',
        '索引见 [metrics_index.json](metrics_index.json)，覆盖审计见 [coverage.json](coverage.json)，所有SHA256和原文件路径见 [manifest.json](manifest.json)。小文件为独立副本；原始prediction/journal及模型大文件保留原位，manifest记录路径、大小和SHA256，并在归档时流式重新核验。没有复制巨量预测日志。原始COMPLETE被保存为`SOURCE_COMPLETE.original.json`，避免将不含大日志的副本目录误认为可单独执行的原推理目录。', '',
        '## TIGER原候选：SFT与RL4完整验证/测试指标', '',
        '此节命中单位是作者原始SID；后面的新召回器使用精确商品ID，同SID别名不计命中，两类分数不能当作同一口径直接横比。A显示所有排名，B按原B协议显示部分排名，C不显示排名。自然Top10保持不变，不在测评时补GT，缺失GT保留在分母。', '',
        '| 域 | 模式 | split | 模型 | N | R@1 | R@5 | R@10 | N@5 | N@10 | MRR@10 |',
        '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for e in entries:
        if e['category'] != 'rl4_tiger': continue
        m = values[e['archived_metrics']]
        sft = next(x for x in entries if x['category'] == 'sft_tiger' and all(x[k] == e[k] for k in ('domain', 'variant', 'split')))
        sm = values[sft['archived_metrics']]
        for name, score in [('TIGER', m['overall']['models']['tiger']), ('SFT4375', sm['overall']['models']['decider']), ('RL4', m['overall']['models']['decider'])]:
            lines.append(f"| {e['domain']} | {e['variant']} | {e['split']} | {name} | {e['n_questions']} | "
                         + ' | '.join(pct(score[k]) if k.startswith('recall') else num(score[k])
                                      for k in ('recall_at_1', 'recall_at_5', 'recall_at_10', 'ndcg_at_5', 'ndcg_at_10', 'mrr_at_10')) + ' |')
    lines += ['', '## 五种召回器：冻结对应域RL4的全部A/C验证/测试结果', '',
        'SASRec/Caser/GRU4Rec/HSTU/LETTER均在各自同域作者训练划分训练，验证集选权重；自然全商品召回Top10，测评不补GT、不屏蔽历史已交互商品。冻结Decider原生联合选项概率直接排序，不融合召回分数。A排名来自当前真实召回器，C无排名；A/C使用相同候选排列。每池R@10应保持不变。', '',
        'LETTER仅采用collision_v2：在保留的原tokenizer checkpoint中按metadata nearest碰撞率选择，再做最多20轮官方末级Sinkhorn修复，保留碰撞最少迭代；新代码映射后T5从头训练。未声称是全部已删除历史checkpoint中的最优，也未保证编码绝对无碰撞。', '',
        '| 召回器 | 域 | 模式 | split | N | R@5 原→重排 | N@5 原→重排 | N@10 原→重排 | MRR@10 原→重排 | R@10 | ΔN@10 95%CI |',
        '|---|---|---|---|---:|---:|---:|---:|---:|---:|---|']
    for e in entries:
        if e['category'] != 'rl4_transfer': continue
        m = values[e['archived_metrics']]; baseline = 'sasrec' if e['retriever'] == 'sasrec' else 'retriever'
        a, b = (m['overall']['models'][name] for name in (baseline, 'decider'))
        ci = m['user_paired_bootstrap']['intervals']['ndcg_at_10']
        lines.append(f"| {e['retriever']} | {e['domain']} | {e['variant']} | {e['split']} | {e['n_questions']} | "
                     f"{pct(a['recall_at_5'])}→{pct(b['recall_at_5'])} | {num(a['ndcg_at_5'])}→{num(b['ndcg_at_5'])} | "
                     f"{num(a['ndcg_at_10'])}→{num(b['ndcg_at_10'])} | {num(a['mrr_at_pool'])}→{num(b['mrr_at_pool'])} | "
                     f"{pct(a['recall_at_10'])} | [{num(ci['low'])}, {num(ci['high'])}] |")
    lines += ['', '置信区间为每域用户聚类配对bootstrap，2000次；它只描述当前固定模型、测试集和对比，不代替多seed实验或多重比较修正。其他CI、R@1、全部逐样本值及SID碰撞诊断仍在完整JSON中。SFT对照覆盖原TIGER及七OOD；这些新召回池没有额外补跑SFT，归档不虚构不存在的评测。', '',
        '## 七域外：共同SFT与三域RL4', '',
        '下表每格为Acc% / Macro-F1%。Acc按问题数加权；多任务域的Macro-F1先在任务内按类别平均，再对任务等权平均。尤其KuaiRand含6任务、Tenrec含4任务，不把不同动作标签混在一起计算F1。', '',
        '| OOD域 | N | SFT4375 | Industrial RL4 | Games RL4 | Office RL4 |',
        '|---|---:|---:|---:|---:|---:|']
    ood = defaultdict(dict); tasks = defaultdict(dict)
    for e in entries:
        if not e['category'].endswith('_ood'): continue
        m = values[e['archived_metrics']]; key = 'sft' if e['category'] == 'sft_ood' else e['domain']
        for domain, score in m['domains'].items(): ood[domain][key] = score
        for task, score in m['tasks'].items(): tasks[task][key] = score
    for domain in OOD_ORDER:
        cells = [f"{ood[domain][key]['accuracy'] * 100:.3f} / {ood[domain][key]['task_mean_macro_f1'] * 100:.3f}" for key in ('sft', *DOMAINS)]
        lines.append(f"| {domain} | {OOD_COUNTS[domain]} | " + ' | '.join(cells) + ' |')
    lines += ['', '评级三域合计16,495条（Books2,985、Movies3,510、Google Local10,000），长历史≥50；行为四域合计15,200条（MIND4,000、KuaiRec4,800、Tenrec2,400、KuaiRand4,000），沿用固定均衡长历史缓存。每个权重总计31,695条OOD问题，SFT和三域RL4共享相同缓存hash。此批指标没有因召回器改变而重新定义。', '',
        '| 具体任务 | N | SFT Acc/F1% | Industrial RL4 | Games RL4 | Office RL4 |',
        '|---|---:|---:|---:|---:|---:|']
    for task in sorted(tasks):
        score = tasks[task]
        lines.append(f"| {task} | {score['sft']['n_questions']} | " + ' | '.join(
            f"{score[key]['accuracy'] * 100:.3f} / {score[key]['macro_f1'] * 100:.3f}" for key in ('sft', *DOMAINS)) + ' |')
    lines += ['', '## 评级任务相关系数与误差', '',
        '期望评分按每个rating选项的原生联合概率加权求和；argmax是硬评分。无原始连续值时ordinal字段只解释选项尺度。', '',
        '| 模型 | 任务 | 硬Pearson | 期望Pearson | 硬Spearman | 期望Spearman | 硬MAE | 期望MAE | 期望RMSE | NLL | ECE15 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for task, scores in sorted(tasks.items()):
        if scores['sft']['domain'] not in OOD_ORDER[:3]: continue
        for key in ('sft', *DOMAINS):
            score = scores[key]
            lines.append(f'| {key} | {task} | ' + ' | '.join(num(score.get(name)) for name in (
                'hard_pearson', 'expected_pearson', 'hard_spearman', 'expected_spearman',
                'hard_mae', 'expected_mae', 'expected_rmse', 'nll', 'top_label_ece_15bins')) + ' |')
    lines += ['', '## 审计结论与解释边界', '',
        '所有104个指标容器在归档时已完成；全量验证/测试分母、原模型身份、选项模式、SID/商品计分单位、固定自然候选及R@10不变性均检查。所有复制文件和外部大文件均实际重新计算SHA256，而不是仅抄写旧seal。归档总计624,076条“样本×模型/模式”评测记录，这是重复视图计数，不能当成624,076个独立问题。', '',
        '当前结果支持某些召回器/域的局部收益，但不支持所有召回器或全部域外任务统一提升。OOD中的KuaiRec/Tenrec与MIND/KuaiRand存在不同方向；不根据这些已见域外指标筛选“最佳权重”或删掉不利样本。', '',
        '原作者数据缺少事件时间戳/事件ID，保留既有论文作者划分和最多10条历史；不能额外证明严格时序、原始5-core或将窗口拼成更长历史。', '']
    (out / 'report.md').write_text('\n'.join(lines))


def archive(out):
    out = Path(out).resolve()
    require(out.is_relative_to(ROOT / 'results') and not out.exists(), 'Use a new independent results archive')
    out.mkdir(parents=True)
    state = Archive(out)
    state.copy(Path(__file__), role='archive_script_snapshot')
    for index, entry in enumerate(sources(), 1):
        state.add_metrics(entry)
        if index % 20 == 0:
            print(json.dumps({'stage': 'copy_metrics', 'completed': index, 'total': 104}), flush=True)
    policies = state.model_provenance()
    print(json.dumps({'stage': 'verify_original_large_files', 'n_files': len(state.external),
                      'bytes': sum(row['bytes'] for row in state.external.values())}), flush=True)
    state.verify_external()
    coverage = {'schema': SCHEMA + '_coverage', 'status': 'PASS',
        'metrics_containers': len(state.entries), 'category_counts': dict(Counter(e['category'] for e in state.entries)),
        'retriever_transfer_counts': dict(Counter(e['retriever'] for e in state.entries if e['category'] == 'rl4_transfer')),
        'author_counts': COUNTS, 'author_totals': {split: sum(row[split] for row in COUNTS.values()) for split in ('train', 'validation', 'test')},
        'ood_counts': OOD_COUNTS, 'ood_per_weight': 31695, 'ood_task_results_per_weight': 15,
        'evaluated_question_views': sum(e['n_questions'] for e in state.entries),
        'old_invalid_letter_excluded': True, 'copied_payload_sha256_verified': True,
        'all_external_payload_stream_sha256_verified': True, 'gpu_started': False}
    require(coverage['evaluated_question_views'] == 624076, 'Unexpected total evaluation view count')
    require(coverage['retriever_transfer_counts'] == {name: 12 for name in ('sasrec', 'caser', 'gru4rec', 'hstu', 'letter')},
            'Missing a full retriever/domain/mode/split cohort')
    atomic(out / 'coverage.json', coverage)
    atomic(out / 'metrics_index.json', {'schema': SCHEMA + '_metrics_index', 'entries': state.entries})
    atomic(out / 'model_policies.json', policies)
    write_report(state, policies)
    for name in ('coverage.json', 'metrics_index.json', 'model_policies.json', 'report.md'):
        state.artifacts[name] = {'source_path': None, 'sha256': digest(out / name),
                                 'bytes': (out / name).stat().st_size, 'role': 'generated_archive_summary'}
    manifest = {'schema': SCHEMA, 'status': 'PASS', 'time': datetime.now().astimezone().isoformat(),
        'root': str(ROOT), 'archive': str(out), 'coverage': coverage,
        'files': state.artifacts, 'retained_external_files': state.external,
        'large_log_policy': 'Original predictions/journals/weights stay in place; all references freshly stream-hashed, no bulk copies',
        'original_source_complete_renamed': 'SOURCE_COMPLETE.original.json',
        'exp_res_append_directory_is_separate_transaction': 'exp_res_append'}
    atomic(out / 'manifest.json', manifest)
    atomic(out / 'COMPLETE', {'schema': SCHEMA + '_complete', 'status': 'PASS',
        'metrics_containers': 104, 'files_sha256': {'manifest.json': digest(out / 'manifest.json'),
        'coverage.json': digest(out / 'coverage.json'), 'metrics_index.json': digest(out / 'metrics_index.json'),
        'model_policies.json': digest(out / 'model_policies.json'), 'report.md': digest(out / 'report.md')},
        'all_copied_files_sha256_in_manifest': True, 'all_retained_external_files_stream_verified': True})
    return verify(out, verify_external=False)


def verify(out, *, verify_external=False):
    out = Path(out).resolve(); complete = read(out / 'COMPLETE'); manifest = read(out / 'manifest.json')
    require(complete['status'] == manifest['status'] == 'PASS' and manifest['archive'] == str(out), 'Wrong archive identity')
    for name, expected in complete['files_sha256'].items():
        require(digest(out / name) == expected, 'Archive summary seal changed')
    for name, entry in manifest['files'].items():
        path = (out / name).resolve()
        require(path.is_relative_to(out) and path.stat().st_size == entry['bytes'] and digest(path) == entry['sha256'],
                'Archived complete metric/provenance payload changed')
    require(manifest['coverage']['metrics_containers'] == 104
            and len(read(out / 'metrics_index.json')['entries']) == 104, 'Incomplete metric archive')
    if verify_external:
        for path, entry in manifest['retained_external_files'].items():
            require(digest(path) == entry['sha256'], 'Retained original large payload changed')
    return {'status': 'PASS', 'out': str(out), 'metrics_containers': 104,
            'copied_files': len(manifest['files']), 'retained_external_files': len(manifest['retained_external_files']),
            'complete_sha256': digest(out / 'COMPLETE'), 'manifest_sha256': digest(out / 'manifest.json'),
            'report_sha256': digest(out / 'report.md')}


def append(out):
    verify(out)
    from append_mixed_experiment_report import append_immutable_report
    out = Path(out).resolve()
    evidence = {str(out / name): digest(out / name) for name in ('COMPLETE', 'manifest.json', 'coverage.json', 'report.md')}
    return append_immutable_report(out / 'report.md', 'rl4-separate-full-metric-archive-20261021',
        '三域独立方案B RL4完整测评封存', evidence, out / 'exp_res_append')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=str(DEFAULT_OUT))
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--verify-external', action='store_true')
    parser.add_argument('--append', action='store_true')
    args = parser.parse_args()
    result = verify(args.out, verify_external=args.verify_external) if args.verify_only else archive(args.out)
    if args.append:
        proof = append(args.out)
        result['exp_res_append'] = {'status': proof['status'], 'anchor': proof['anchor'],
                                    'prior_document_preserved_as_exact_prefix': proof['prior_document_preserved_as_exact_prefix']}
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
