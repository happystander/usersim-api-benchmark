#!/usr/bin/env python3
"""Read-only campaign audit and immutable candidate/OOD report; never appends MD."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
import numpy as np
import evaluate_decider_amazon_candidates as candidate
import evaluate_decider_amazon_candidate_epoch_ood as ood
from run_decider_amazon_candidate_campaign import verify_seal
from build_decider_amazon_sasrec_candidates import verify_rank_checkpoint
from decider_usersim.amazon_candidate_data import DOMAINS, AmazonCandidateDataset, verify_amazon_candidate_dataset

common, require = candidate.common, candidate.require
CAMPAIGN = ROOT / 'runs/decider_amazon_sasrec_rl50k_20261011'
DATA = ROOT / 'data/processed/decider_amazon_sasrec_candidates_20261011/native'
LABELS = ('sft_epoch1_step4375', 'rl_epoch1', 'rl_epoch2')
DELTA_KEYS = ('accuracy', 'macro_f1', 'mrr', 'ndcg_at_k', 'nll', 'expected_reward',
              'original_topk_recall', 'end_to_end_top1_accuracy', 'end_to_end_mrr', 'end_to_end_ndcg_at_k')
BOOTSTRAP_KEYS = ('accuracy', 'mrr', 'ndcg_at_k', 'nll', 'expected_reward',
                  'end_to_end_top1_accuracy', 'end_to_end_mrr', 'end_to_end_ndcg_at_k')
SOURCES = ('scripts/report_decider_amazon_candidate_campaign.py', *candidate.SOURCE_NAMES,
           'scripts/evaluate_decider_amazon_candidate_epoch_ood.py',
           'scripts/run_decider_amazon_candidate_campaign.py',
           'scripts/build_decider_amazon_sasrec_candidates.py')


def read(path):
    return json.loads(Path(path).read_text())


def bind(path, evidence, expected=None):
    path = Path(path).resolve()
    digest = common.digest(path)
    require(expected is None or digest == expected, 'Changed report evidence: ' + str(path))
    require(str(path) not in evidence or evidence[str(path)] == digest, 'Conflicting evidence digest')
    evidence[str(path)] = digest
    return digest


def bind_seal(directory, evidence):
    directory = Path(directory).resolve()
    marker = verify_seal(directory)
    require(marker.get('status') == 'PASS', 'A PASS seal is required')
    bind(directory / 'COMPLETE', evidence)
    for name, digest in marker.get('files_sha256', {}).items():
        bind(directory / name, evidence, digest)
    for path, digest in marker.get('evidence_sha256', {}).items():
        bind(path, evidence, digest)
    return marker


def paired_user_bootstrap(left, right, *, samples=2000, seed=42):
    """Resample (domain,user) clusters jointly; preserve all task-position classes."""
    require(type(samples) is int and samples >= 2, 'Bootstrap needs at least two draws')
    require(len(left) == len(right) and len(left) > 0, 'Paired bootstrap requires identical nonempty rows')
    immutable = ('sample_id', 'domain', 'user_id', 'n_options', 'correct_index', 'student_input_sha256',
                 'candidate_item_ids', 'target_source_id', 'gt_injected')
    for a, b in zip(left, right):
        require(all(a[key] == b[key] for key in immutable), 'Bootstrap samples are not exact input/GT pairs')
    require(len({row['sample_id'] for row in left}) == len(left), 'Duplicate paired sample')
    users = sorted({(row['domain'], str(row['user_id'])) for row in left})
    user_index = {key: i for i, key in enumerate(users)}
    ids = np.asarray([user_index[(row['domain'], str(row['user_id']))] for row in left], dtype=np.int64)
    counts = np.bincount(ids, minlength=len(users)).astype(np.float64)
    contracts = sorted({(row['domain'], row['n_options']) for row in left})
    classes = {(domain, k, c): offset for offset, (domain, k, c) in enumerate(
        (domain, k, c) for domain, k in contracts for c in range(k))}
    gold = np.asarray([classes[row['domain'], row['n_options'], row['correct_index']] for row in left])
    predictions = [np.asarray([classes[row['domain'], row['n_options'], row['prediction']] for row in records])
                   for records in (left, right)]

    def values(records):
        return np.asarray([[row['correct'], row['reciprocal_rank'], row['ndcg_at_k'], row['nll'],
            row['expected_reward'], row['correct'] and not row['gt_injected'],
            row['reciprocal_rank'] if not row['gt_injected'] else 0,
            row['ndcg_at_k'] if not row['gt_injected'] else 0] for row in records], dtype=np.float64)

    sums = []
    for records in (left, right):
        totals = np.zeros((len(users), len(BOOTSTRAP_KEYS)))
        np.add.at(totals, ids, values(records))
        sums.append(totals)
    difference = sums[1] - sums[0]
    rng = np.random.default_rng(seed)
    draws = np.zeros((samples, len(BOOTSTRAP_KEYS) + 1))
    for draw in range(samples):
        weights = np.bincount(rng.integers(0, len(users), size=len(users)), minlength=len(users))
        denominator = weights @ counts
        draws[draw, :-1] = weights @ difference / denominator
        row_weights = weights[ids]
        support = np.bincount(gold, weights=row_weights, minlength=len(classes))
        f1 = []
        for predicted in predictions:
            predicted_counts = np.bincount(predicted, weights=row_weights, minlength=len(classes))
            tp = np.bincount(gold, weights=row_weights * (predicted == gold), minlength=len(classes))
            total = support + predicted_counts
            f1.append(np.divide(2 * tp, total, out=np.zeros(len(classes)), where=total > 0).mean())
        draws[draw, -1] = f1[1] - f1[0]
    old, new = candidate.metric_group(left), candidate.metric_group(right)
    intervals = {}
    for i, key in enumerate((*BOOTSTRAP_KEYS, 'macro_f1')):
        intervals[key] = {'delta_rl_minus_sft': new[key] - old[key],
                          'ci95_low': float(np.quantile(draws[:, i], .025)),
                          'ci95_high': float(np.quantile(draws[:, i], .975))}
    return {'unit': '(domain,user_id) cluster; paired same input/GT; question-weighted metrics',
            'n_questions': len(left), 'n_users': len(users), 'samples': samples, 'seed': seed,
            'class_policy': 'fixed full domain/K/position class set, absent bootstrap classes F1=0',
            'metrics': intervals}


def candidate_comparison(baseline_rows, rl_rows, *, samples=2000, seed=42):
    old, new = candidate.summarize_predictions(baseline_rows), candidate.summarize_predictions(rl_rows)
    result = {}
    for axis in ('overall', 'by_domain', 'by_k', 'by_domain_k', 'by_gt_injected', 'by_domain_k_gt_injected'):
        if axis == 'overall':
            groups = {'overall': (old[axis], new[axis])}
        else:
            require(set(old[axis]) == set(new[axis]), 'Paired candidate metric groups differ')
            groups = {key: (old[axis][key], new[axis][key]) for key in old[axis]}
        result[axis] = {}
        for key, (a, b) in groups.items():
            require(a['n_questions'] == b['n_questions'], 'Paired group counts differ')
            result[axis][key] = {metric: b[metric] - a[metric]
                if a.get(metric) is not None and b.get(metric) is not None else None for metric in DELTA_KEYS}
        if axis == 'overall':
            result[axis] = result[axis]['overall']
    result['paired_user_bootstrap'] = paired_user_bootstrap(baseline_rows, rl_rows, samples=samples, seed=seed)
    return result


def verify_ood(directory, epoch, baseline_config, candidate_config, evidence):
    directory = Path(directory).resolve()
    require((directory / 'COMPLETE').exists(), 'OOD epoch must already be sealed; report never runs inference')
    seal = bind_seal(directory, evidence)
    config = read(directory / 'epoch_config.json')
    require(Path(config.get('out', '')).resolve() == directory and config.get('epoch') == epoch,
            'OOD configuration points outside its sealed epoch directory')
    # finalize's COMPLETE branch checks its complete artifact set and frozen evidence;
    # with the required marker already present it is strictly read-only.
    ood.finalize(config)
    payload = read(directory / 'comparison.json')
    require(payload.get('status') == 'PASS' and payload.get('epoch') == epoch
            and payload.get('checkpoint') == candidate_config['adapter']
            and payload.get('initialization') == baseline_config['adapter']
            and seal.get('checkpoint') == candidate_config['adapter']
            and seal.get('epoch') == epoch and config.get('adapter') == candidate_config['adapter']
            and config.get('base') == candidate_config['base'], 'OOD epoch/model does not match exact candidate test checkpoint')
    label = f'amazon_candidate_rl_epoch{epoch}'
    require(set(payload['rating']['models'][label]['domains']) == set(ood.rating.DOMAINS)
            and set(payload['usersim4']['metrics'][label]['domains']) == {'mind', 'kuairec', 'tenrec', 'kuairand'},
            'All seven OOD domains must be present')
    for models in (payload['rating']['models'], payload['usersim4']['metrics']):
        require(models['sft_epoch1_step4375']['adapter'] == baseline_config['adapter']
                and models[label]['adapter'] == candidate_config['adapter']
                and models[label]['base'] == candidate_config['base'], 'OOD result identity differs from epoch proof')
    return {'path': str(directory), 'report_path': str(directory / 'report.md'),
            'comparison_path': str(directory / 'comparison.json'), 'payload': payload}


def sasrec_audit(campaign, prepared, evidence):
    result = {}
    for domain in DOMAINS:
        prior_directory = prepared / 'sasrec_input' / domain
        prior = read(prior_directory / 'manifest.json')
        rank_path = campaign / 'ranked' / f'ranked.{domain}.manifest.json'
        rank = read(rank_path)
        bind(rank_path, evidence)
        bind(prior_directory / 'manifest.json', evidence)
        require(rank.get('status') == 'PASS' and rank.get('domain') == domain
                and rank.get('fit_max_timestamp') == prior['fit_max_timestamp'] < prior['cutoff']
                and rank.get('train_item_ids') == prior['fit_item_ids']
                and rank.get('no_future_decider_target') is True, 'Frozen SASRec fit pool/cutoff ranking proof differs')
        for path, digest in verify_rank_checkpoint(rank, prior_directory, prior).items():
            bind(path, evidence, digest)
        bind(campaign / 'ranked' / f'ranked.{domain}.jsonl', evidence, rank['ranked_sha256'])
        finished_path = campaign / 'sasrec' / domain / 'FINISHED.json'
        finished = read(finished_path)
        bind(finished_path, evidence)
        checkpoint = Path(rank['checkpoint_directory'])
        require(finished.get('status') == 'PASS' and finished.get('no_future_decider_target') is True
                and Path(finished['best_checkpoint']).resolve() == checkpoint
                and finished.get('best_checkpoint_complete_sha256') == rank['checkpoint_complete_sha256']
                and finished.get('prior') == rank['prior_identity'],
                'SASRec ranking is not the completed prior-validation best model')
        bind(campaign / 'sasrec' / domain / 'run_config.json', evidence, finished['config_sha256'])
        result[domain] = {'cutoff': prior['cutoff'], 'fit_max_timestamp': prior['fit_max_timestamp'],
            'prior_user_count': prior['user_count'], 'catalog_items': prior['item_count'],
            'fit_items': len(prior['fit_item_ids']), 'checkpoint': str(checkpoint),
            'checkpoint_sha256': rank['checkpoint_sha256'], 'prior_identity': rank['prior_identity'],
            'best_prior_validation': read(checkpoint / 'progress.json').get('last_validation'),
            'finished': finished, 'rank_manifest': rank}
    return result


def endpoint_proof(path, adapter, evidence):
    proof = read(path)
    checkpoint = Path(adapter['path']).resolve()
    require(proof.get('status') == 'PASS' and Path(proof.get('checkpoint', '')).resolve() == checkpoint
            and proof.get('progress') == adapter['progress']
            and proof.get('complete_sha256') == adapter['files_sha256']['COMPLETE'],
            'Campaign endpoint proof differs from measured checkpoint')
    bind(path, evidence)
    bind(checkpoint / 'trainer_state.pt', evidence, proof['trainer_state_sha256'])
    return proof


def fmt(value, percent=False):
    return 'NA' if value is None else f'{value:.2%}' if percent else f'{value:.4f}'


def report_markdown(payload):
    data = payload['dataset']
    metrics = payload['candidate_metrics']
    lines = ['# Amazon SASRec 候选推荐 + Decider RL', '',
        '目标是预测下一条真实观察到的 review item；这不是购买行为或点击日志，不能把结果解释为购买率。', '',
        '候选 Acc/Hit@1 衡量包含 GT 的固定选择题。人工插入 GT 后的准确率不能当作端到端推荐率。'
        '端到端 Top1/MRR/NDCG 对 SASRec 原 Top-K 缺少 GT 的目标记 0，其分母包含全部测试目标。'
        '这些值只估计本次固定 SASRec、均衡选项、长历史目标人群中的两阶段推荐表现。', '',
        '从联合 SFT 第一轮 step4375 开始，只训练 LoRA；RL 两轮，loss = −0.7·p(GT) + 0.3·CE + 0.001·KL(p||SFT)。'
        '每轮固定 checkpoint；域外结果不参与权重选择。', '',
        f'数据：50,000 train / 5,000 validation / 5,000 test；每域 K=5…10，GT 位置均衡；'
        f'可见历史至少 {data["manifest"]["min_history_count"]} 条，原生上下文不超过 10,000 token。', '',
        f'划分规则：{data["source_audit"]["split_user_policy"]}',
        f'元数据范围：{data["source_audit"].get("metadata_policy", "见源审计")}', '',
        '| 权重 | N | 候选 Acc/Hit@1 | Macro-F1 | MRR | NDCG@K | NLL | 原 Top-K recall | 端到端 Top1 | 端到端 MRR | 端到端 NDCG@K |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def line(label, group):
        m = group
        return f'| {label} | {m["n_questions"]} | ' + ' | '.join(fmt(m.get(key), key in ('accuracy', 'original_topk_recall', 'end_to_end_top1_accuracy'))
            for key in ('accuracy', 'macro_f1', 'mrr', 'ndcg_at_k', 'nll', 'original_topk_recall',
                        'end_to_end_top1_accuracy', 'end_to_end_mrr', 'end_to_end_ndcg_at_k')) + ' |'
    for label in LABELS:
        lines.append(line(label, metrics[label]['summary']['overall']))
    for axis, title in (('by_domain', '域'), ('by_k', '选项数量'), ('by_domain_k', '域 / K'),
                        ('by_gt_injected', '自然检索 / 人工 GT 插入'), ('by_domain_k_gt_injected', '域 / K / GT 来源')):
        lines += ['', f'## {title}', '',
                  '| 分组 / 权重 | N | 候选 Acc | F1 | MRR | NDCG@K | NLL | 原 recall | 端到端 Top1 | 端到端 MRR | 端到端 NDCG@K |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for key in metrics[LABELS[0]]['summary'][axis]:
            for label in LABELS:
                lines.append(line(f'{key} / {label}', metrics[label]['summary'][axis][key]))
    lines += ['', '## 每个选项位置的分类指标', '',
              '| 域 / K | 位置（零起） | GT 数 | SFT 预测数 | RL1 预测数 | RL2 预测数 | SFT F1 | RL1 F1 | RL2 F1 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    task_classes = [metrics[label]['summary']['overall']['task_position_classes'] for label in LABELS]
    for key, baseline in task_classes[0].items():
        for c in baseline['per_class']:
            position = c['position']
            e1, e2 = task_classes[1][key]['per_class'][position], task_classes[2][key]['per_class'][position]
            lines.append(f'| {key} | {position} | {c["support"]} | {c["predicted"]} | {e1["predicted"]} | {e2["predicted"]} | {fmt(c["f1"])} | {fmt(e1["f1"])} | {fmt(e2["f1"])} |')
    lines += ['', '## RL − SFT 的配对变化', '', '| 权重 | 指标 | Δ | 同用户配对 bootstrap 95% CI |',
              '|---|---|---:|---|']
    for label, comparison in payload['candidate_comparisons'].items():
        for key, value in comparison['paired_user_bootstrap']['metrics'].items():
            lines.append(f'| {label} | {key} | {value["delta_rl_minus_sft"]:+.4f} | [{value["ci95_low"]:+.4f}, {value["ci95_high"]:+.4f}] |')
    lines += ['', '## SASRec prior 审计', '',
              '| 域 | prior 用户 | catalog / fit items | fit 最大时间 | cutoff | best prior Hit@10 | best prior NDCG@10 |',
              '|---|---:|---|---:|---:|---:|---:|']
    for domain, item in payload['sasrec'].items():
        v = item['best_prior_validation'] or {}
        lines.append(f'| {domain} | {item["prior_user_count"]} | {item["catalog_items"]} / {item["fit_items"]} | {item["fit_max_timestamp"]} | {item["cutoff"]} | {fmt(v.get("hit_at_10"))} | {fmt(v.get("ndcg_at_10"))} |')
    lines += ['', 'SASRec 只拟合 cutoff 前 prefix；每用户最后 timestamp 整组仅作 prior 验证。'
              '排序只接收历史，不接收目标；完整 checkpoint、fit pool、来源 SHA 和 GT 插入审计见 comparison.json。', '',
              '## 每轮七域域外测评', '',
              '| epoch / 域 | N | v8 Acc | SFT4375 Acc | RL Acc | SFT F1 | RL F1 | SFT 期望 Pearson | RL 期望 Pearson |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for epoch, bundle in payload['ood'].items():
        p = bundle['payload']
        label = f'amazon_candidate_rl_epoch{epoch}'
        for models, f1key in ((p['rating']['models'], 'macro_f1'), (p['usersim4']['metrics'], 'task_macro_f1')):
            for domain, new in models[label]['domains'].items():
                old, zero = models['sft_epoch1_step4375']['domains'][domain], models['base_zero_shot']['domains'][domain]
                lines.append(f'| {epoch} / {domain} | {new["n_questions"]} | {fmt(zero["accuracy"], True)} | {fmt(old["accuracy"], True)} | {fmt(new["accuracy"], True)} | {fmt(old[f1key])} | {fmt(new[f1key])} | {fmt(old.get("expected_pearson"))} | {fmt(new.get("expected_pearson"))} |')
        lines += ['', f'[epoch {epoch} 七域详细报告]({bundle["report_path"]}) · [精细动作/档位与相关系数]({bundle["comparison_path"]})', '']
    lines += ['历史 v8、SFT4375 域外结果复用封存推理，不是新跑的 candidate benchmark。'
              '评分相关只在同一有序任务内计算；候选 item 的随机位置没有 Pearson/Spearman 含义。'
              '用户模拟四域的域 F1 为任务 Macro-F1 的等权平均，不能直接与候选位置 Macro-F1 混合。', '',
              '## 原始结果与复现证据', '']
    for label, item in payload['candidate_paths'].items():
        lines += [f'- {label}：[全部预测与概率]({item["predictions"]}) · [指标/每类 F1]({item["metrics"]}) · [封存证据]({item["complete"]})']
    lines += ['', '所有输入、GT、候选顺序、完整概率、2 rank 的 372 LoRA tensor 加载、封存 SHA 和指标重算均通过。'
              'comparison.json 保留全部细分指标、每位置 Precision/Recall/F1、两轮域外 payload 与证据 SHA；原始缓存与推理日志保持原位。', '']
    return '\n'.join(lines)


def build_report(campaign, data, *, samples=2000, seed=42):
    evidence = {}
    plan = read(campaign / 'campaign_plan.json')
    require(plan.get('schema') == 'decider_amazon_candidate_campaign_v1'
            and Path(plan['training_dataset']).resolve() == data and plan.get('epochs') == 2,
            'Campaign plan/cache does not match report')
    bind(campaign / 'campaign_plan.json', evidence)
    for field in ('source_sha256', 'evidence_sha256'):
        for path, digest in plan[field].items():
            bind(path, evidence, digest)
    audit = verify_amazon_candidate_dataset(data, full_hashes=True)
    dataset = AmazonCandidateDataset(data, 'test')
    for path in (data / 'manifest.json', data / 'COMPLETE', data / 'data_audit.json'):
        bind(path, evidence)
    for path, digest in dataset.manifest['source_evidence_sha256'].items():
        bind(path, evidence, digest)
    configs, metrics, records, paths = {}, {}, {}, {}
    for label in LABELS:
        directory = campaign / 'candidate_test' / label
        configs[label], metrics[label], rows = candidate.verify_saved_evaluation(directory, dataset)
        records[label] = [rows[i] for i in range(len(dataset))]
        bind_seal(directory, evidence)
        paths[label] = {key: str(directory / name) for key, name in
                        (('predictions', 'predictions.jsonl'), ('metrics', 'metrics.json'), ('complete', 'COMPLETE'))}
    baseline = configs[LABELS[0]]
    require(baseline['adapter'] == plan['init_adapter'] and baseline['base'] == plan['base'],
            'Candidate test baseline differs from campaign plan')
    comparisons, domains = {}, {}
    for epoch in (1, 2):
        label = f'rl_epoch{epoch}'
        require(configs[label]['base'] == baseline['base'] and configs[label]['packages'] == baseline['packages']
                and configs[label]['source_sha256'] == baseline['source_sha256'], 'Candidate comparison inference protocol differs')
        comparisons[label] = candidate_comparison(records[LABELS[0]], records[label], samples=samples, seed=seed)
        domains[str(epoch)] = verify_ood(campaign / 'ood' / f'epoch{epoch}', epoch, baseline, configs[label], evidence)
        endpoint_proof(campaign / f'rl_epoch{epoch}_proof.json', configs[label]['adapter'], evidence)
    finished = read(campaign / 'rl/FINISHED.json')
    require(finished.get('status') == 'finished'
            and finished.get('progress') == configs['rl_epoch2']['adapter']['progress']
            and Path(finished['checkpoint']).resolve() == Path(configs['rl_epoch2']['adapter']['path']).resolve(),
            'Final RL FINISHED does not match measured epoch2')
    bind(campaign / 'rl/FINISHED.json', evidence)
    for name in ('smoke_audit.json', 'native_preflight.json'):
        require(read(campaign / name).get('status') == 'PASS', 'Missing passing campaign smoke/native audit')
        bind(campaign / name, evidence)
    sasrec = sasrec_audit(campaign, Path(plan['prepared']).resolve(), evidence)
    for name in dict.fromkeys(SOURCES):
        bind(ROOT / name, evidence)
    config = {'schema': 'amazon_candidate_campaign_report_v1', 'campaign': str(campaign), 'data': str(data),
              'bootstrap_samples': samples, 'bootstrap_seed': seed, 'evidence_sha256': evidence}
    return {'status': 'PASS', 'report_config': config, 'dataset': {'audit': audit, 'manifest': dataset.manifest,
            'source_audit': read(data / 'data_audit.json')}, 'sasrec': sasrec,
            'candidate_metrics': metrics, 'candidate_paths': paths, 'candidate_comparisons': comparisons,
            'ood': domains, 'evidence_sha256': evidence}


def write_report(out, payload):
    out = Path(out).resolve()
    require(payload.get('status') == 'PASS', 'Only an audited PASS payload can be sealed')
    fingerprint = common.json_hash(payload['report_config'])
    if (out / 'COMPLETE').exists():
        seal = verify_seal(out)
        require(seal.get('report_config_sha256') == fingerprint
                and read(out / 'comparison.json') == payload,
                'Immutable report input/config/payload changed')
        return seal
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'comparison.json').exists():
        require(read(out / 'comparison.json').get('report_config') == payload['report_config'], 'Partial report belongs to another run')
    common.atomic_json(out / 'comparison.json', payload)
    temp = out / f'report.md.{os.getpid()}.tmp'
    with temp.open('w') as stream:
        stream.write(report_markdown(payload))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, out / 'report.md')
    marker = {'status': 'PASS', 'schema': payload['report_config']['schema'], 'report_config_sha256': fingerprint,
              'files_sha256': {name: common.digest(out / name) for name in ('comparison.json', 'report.md')},
              'evidence_sha256': payload['evidence_sha256']}
    common.atomic_json(out / 'COMPLETE', marker)
    verify_seal(out)
    return marker


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=CAMPAIGN)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--bootstrap-samples', type=int, default=2000)
    parser.add_argument('--bootstrap-seed', type=int, default=42)
    args = parser.parse_args(argv)
    campaign, data = args.campaign.resolve(), args.data.resolve()
    out = (args.out or campaign / 'final_report').resolve()
    require(out != campaign and not campaign.is_relative_to(out) and not out.is_relative_to(data)
            and not data.is_relative_to(out), 'Report output overlaps protected campaign/cache')
    require(out == campaign / 'final_report', 'Final report must use the separate campaign/final_report directory')
    payload = build_report(campaign, data, samples=args.bootstrap_samples, seed=args.bootstrap_seed)
    seal = write_report(out, payload)
    print(json.dumps({'status': seal['status'], 'out': str(out), 'evidence_files': len(seal['evidence_sha256'])}))


if __name__ == '__main__':
    main()
