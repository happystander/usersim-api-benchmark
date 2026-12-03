#!/usr/bin/env python3
"""Independently audit paired rating predictions and write the Markdown results."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {'amazon_books': 'Amz. Books', 'amazon_movies': 'Amz. Movies',
         'google_local_2021_new_york': 'Google Local · New York',
         'google_local_new_york': 'Google Local · New York',
         'google_local': 'Google Local · New York'}


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path, text):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def rows(path):
    with Path(path).open() as handle:
        for line in handle:
            yield json.loads(line)


def close(actual, expected, label, tolerance=2e-6):
    if not isinstance(actual, (int, float)) or not math.isfinite(actual) or abs(actual - expected) > tolerance:
        raise ValueError(f'{label}: {actual!r} != {expected!r}')


def audit_model(directory, cache, cache_sha):
    complete, result = read(directory / 'COMPLETE'), read(directory / 'metrics.json')
    run_config = read(directory / 'run_config.json')
    config_sha = hashlib.sha256(json.dumps(run_config, sort_keys=True, ensure_ascii=False,
                                         separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    if (result['config_sha256'] != config_sha or run_config['cache_manifest_sha256'] != cache_sha
            or result['protocol'] != run_config['protocol'] or result['protocol'] != cache['protocol']
            or result['base'] != run_config['base'] or result['adapter'] != run_config['adapter']):
        raise ValueError('Model configuration/protocol/cache provenance differs')
    if result['cache_manifest_sha256'] != cache_sha:
        raise ValueError('Evaluations did not use the same immutable input cache')
    if complete['config_sha256'] != result['config_sha256']:
        raise ValueError('Result and complete marker configurations differ')
    for name, expected in complete['files_sha256'].items():
        if digest(directory / name) != expected:
            raise ValueError(f'Changed completed result: {directory / name}')
    accum, domain_predictions = {}, {}
    for domain, spec in cache['domains'].items():
        k = len(spec['rating_values'])
        accum[domain] = {'matrix': [[0] * k for _ in range(k)], 'n': 0, 'nll': [], 'mae': []}
        dm = read(directory / 'domains' / (domain + '.COMPLETE'))
        if dm['config_sha256'] != config_sha or dm['n_questions'] != spec['n_questions']:
            raise ValueError('Domain complete marker configuration or count differs')
        for suffix, key in (('.metrics.json', 'metrics_sha256'), ('.predictions.jsonl', 'predictions_sha256')):
            if digest(directory / 'domains' / (domain + suffix)) != dm[key]:
                raise ValueError('Completed per-domain artifact changed')
        domain_predictions[domain] = rows(directory / 'domains' / (domain + '.predictions.jsonl'))
    for expected, prediction in itertools.zip_longest(rows(Path(cache['_path']) / 'records.jsonl'),
                                                     rows(directory / 'predictions.jsonl')):
        if expected is None or prediction is None:
            raise ValueError('Prediction and input coverage differ')
        for field in ('index', 'id', 'domain', 'user_id', 'answer_index', 'gold_rating', 'rating_values', 'metadata'):
            if expected[field] != prediction[field]:
                raise ValueError(f'Paired question identity/label/input mismatch at {field}')
        domain = expected['domain']; values = expected['rating_values']; k = len(values)
        if next(domain_predictions[domain], None) != prediction:
            raise ValueError('Suite and per-domain predictions differ')
        gold, pred = prediction['answer_index'], prediction['prediction']
        if type(pred) is not int or not 0 <= pred < k or type(gold) is not int or not 0 <= gold < k:
            raise ValueError('Invalid prediction/gold index')
        if (prediction['predicted_rating'] != values[pred] or prediction['gold_rating'] != values[gold]
                or prediction['input_ids_sha256'] != expected['metadata']['input_ids_sha256']
                or prediction['n_tokens'] != expected['metadata']['n_tokens']
                or prediction['correct'] != (gold == pred)):
            raise ValueError('Rating, exact native input hash, token count or correctness mismatch')
        logits, probabilities = prediction['logits'], prediction['probabilities']
        if len(logits) != k or len(probabilities) != k or not all(math.isfinite(x) for x in logits):
            raise ValueError('Invalid option logits/probabilities')
        maximum = max(logits)
        log_z = maximum + math.log(math.fsum(math.exp(x - maximum) for x in logits))
        for x, p in zip(logits, probabilities):
            close(p, math.exp(x - log_z), 'softmax probability')
        if pred != max(range(k), key=lambda c: logits[c]):
            raise ValueError('Argmax rating does not agree with native logits')
        close(prediction['nll'], log_z - logits[gold], 'NLL')
        close(prediction['expected_rating'], math.fsum(v * p for v, p in zip(values, probabilities)), 'expected rating')
        a = accum[domain]; a['matrix'][gold][pred] += 1; a['n'] += 1
        a['nll'].append(prediction['nll']); a['mae'].append(abs(values[pred] - values[gold]))
    verified = {}
    for domain, a in accum.items():
        if next(domain_predictions[domain], None) is not None:
            raise ValueError('Extra per-domain predictions')
        m = result['domains'][domain]; spec = cache['domains'][domain]
        matrix, n, values = a['matrix'], a['n'], spec['rating_values']; k = len(values)
        if (n != spec['n_questions'] or n != m['n_questions'] or m['confusion_matrix'] != matrix
                or m['rating_values'] != values):
            raise ValueError('Counts/confusion matrix disagree with actual predictions')
        supports = [sum(row) for row in matrix]
        if supports != spec['class_counts'] or len(set(supports)) != 1:
            raise ValueError('Rating target classes are not balanced as requested')
        correct = sum(matrix[c][c] for c in range(k)); f1s = []
        if m['correct'] != correct:
            raise ValueError('Number correct differs')
        if len(m['per_class']) != k:
            raise ValueError('Not every rating class has per-class metrics')
        for c, entry in enumerate(m['per_class']):
            predicted = sum(row[c] for row in matrix); support = supports[c]; tp = matrix[c][c]
            if entry['rating'] != values[c] or entry['support'] != support or entry['predicted_count'] != predicted or entry['tp'] != tp:
                raise ValueError('Per-rating count or identity mismatch')
            f1 = 2 * tp / (support + predicted) if support + predicted else 0
            close(entry['precision'], tp / predicted if predicted else 0, 'class precision', 1e-12)
            close(entry['recall'], tp / support if support else 0, 'class recall', 1e-12)
            close(entry['f1'], f1, 'class F1', 1e-12); f1s.append(f1)
        computed = {'accuracy': correct / n, 'macro_f1': math.fsum(f1s) / k,
                    'mae': math.fsum(a['mae']) / n, 'nll': math.fsum(a['nll']) / n}
        for name, value in computed.items():
            close(m[name], value, domain + '/' + name, 1e-12)
        if read(directory / 'domains' / (domain + '.metrics.json')) != m:
            raise ValueError('Suite and per-domain metrics differ')
        verified[domain] = {'n_questions': n, **computed}
    n = sum(a['n'] for a in accum.values())
    if n != cache['n_questions'] or n != result['n_questions']:
        raise ValueError('Overall coverage mismatch')
    close(result['overall_accuracy'], sum(sum(a['matrix'][c][c] for c in range(len(a['matrix']))) for a in accum.values()) / n, 'overall accuracy', 1e-12)
    close(result['overall_nll'], math.fsum(x for a in accum.values() for x in a['nll']) / n, 'overall NLL', 1e-12)
    return result, {'status': 'PASS', 'model_directory': str(directory), 'n_questions': n,
                    'cache_manifest_sha256': cache_sha, 'domains': verified,
                    'metrics_sha256': digest(directory / 'metrics.json'),
                    'predictions_sha256': digest(directory / 'predictions.jsonl')}


def table(lines, headers, values):
    lines += ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for row in values:
        lines.append('| ' + ' | '.join(str(v).replace('|', '\\|') for v in row) + ' |')
    lines.append('')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--allow-partial', action='store_true', help='Report completed model suites while queue continues')
    args = parser.parse_args(); campaign = args.campaign.resolve()
    config = read(campaign / 'campaign.json'); cache_dir = Path(config['cache'])
    cache_sha = digest(cache_dir / 'manifest.json'); cache = read(cache_dir / 'manifest.json')
    if read(cache_dir / 'COMPLETE')['manifest_sha256'] != cache_sha:
        raise ValueError('Cache manifest marker mismatch')
    for name, info in cache['files'].items():
        if digest(cache_dir / name) != info['sha256']:
            raise ValueError('Cache artifact changed: ' + name)
    cache['_path'] = str(cache_dir)
    results, audits = {}, []
    for spec in config['queue']:
        directory = campaign / spec['label']
        if not (directory / 'COMPLETE').exists():
            if args.allow_partial:
                continue
            raise ValueError('Requested checkpoint suite has not completed: ' + spec['label'])
        result, audit = audit_model(directory, cache, cache_sha)
        adapter = result['adapter']
        if spec['step'] == 0:
            if adapter is not None:
                raise ValueError('Base-model baseline unexpectedly has an adapter')
        elif (adapter is None or adapter['progress']['update'] != spec['step']
              or Path(adapter['path']).resolve() != Path(spec['adapter']).resolve()
              or adapter['files_sha256']['adapter_model.safetensors'] != digest(Path(spec['adapter']) / 'adapter_model.safetensors')):
            raise ValueError('Reported model does not match the requested checkpoint')
        results[spec['label']] = result; audits.append(audit)
        print(json.dumps({'event': 'independent_audit_pass', 'checkpoint': spec['label'], 'n': result['n_questions']}), flush=True)
    if not results:
        raise ValueError('No completed actual model evaluation to report')
    audit = {'status': 'PASS', 'created_at': datetime.now().astimezone().isoformat(),
             'paired_identity': 'All checkpoint predictions matched every cache index, user, target, gold, metadata and native token SHA',
             'metrics': 'Independent confusion, per-class P/R/F1, Acc, macro-F1, MAE and native-logit softmax/NLL reconstruction',
             'models': audits, 'all_available_models_complete': len(results) == len(config['queue'])}
    atomic(campaign / 'paired_audit.json', json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
    lines = ['固定测试协议：一个用户序列对应一个样本，只预测最后一次交互的评分；更早交互构成上下文。用户最终确定**每域最多 10,000 条、评分选项等量**，这一新上限覆盖先前 20% 的规模请求。三个域实际均为五档，因此每域 10,000 条、每档 2,000 条，总计 30,000 条；从已审计的均衡母集无放回选取，保留档内历史长度构成，不重复用户、不重写历史分布。', '',
             f"结果更新时间：{audit['created_at']}。已完成 {len(results)}/{len(config['queue'])} 个模型，最新 step {config['paused']['progress']['update']} 先评；最终全套通过逐题独立核验后自动恢复原训练。", '',
             '所有模型使用同一个固定 token cache，原生 Decider 答案槽、T=1、argmax，无校准，无 CoT。Accuracy 为精确评分命中率；macro-F1 为该域所有实际评分选项的 F1 等权平均。', '',
             '### 样本与实际评分范围', '']
    data_rows = []
    for domain, spec in cache['domains'].items():
        manifest = spec['source']['manifest']
        # Source manifests remain linked below even when their denominator key differs.
        eligible = manifest.get('eligible_users', manifest.get('eligible_user_count',
                   manifest.get('population_audit', {}).get('eligible_users',
                   manifest.get('candidates', {}).get('eligible_users'))))
        count = spec['n_questions']
        data_rows.append([NAMES.get(domain, domain), ', '.join(map(str, spec['rating_values'])),
                          f'{count:,}', ', '.join(map(str, spec['class_counts'])),
                          f'{eligible:,}' if isinstance(eligible, int) else '见原始 manifest',
                          f'{count/eligible:.4%}' if isinstance(eligible, int) else '见原始 manifest'])
    table(lines, ['数据域', '实际评分选项', '测试用户数', '各档人数', '合格用户分母', '实际抽样比例'], data_rows)
    lines += ['Amazon 为 2023 官方 5-core Books、Movies & TV 发布子集；Google 为 2021 New York 全量发布评分，合格用户需有严格更早历史。各域范围不同，比例分母均明确在来源 manifest，不表示全平台用户。', '',
              '### 各 checkpoint 的 Accuracy 与 macro-F1', '']
    columns = ['模型']
    for domain in cache['domains']:
        columns += [NAMES.get(domain, domain) + ' Acc', NAMES.get(domain, domain) + ' F1']
    values = []
    for spec in sorted(config['queue'], key=lambda s: s['step']):
        result = results.get(spec['label']); line = ['原始 v8' if spec['step'] == 0 else f"step {spec['step']}"]
        for domain in cache['domains']:
            line += [f"{result['domains'][domain][key]:.2%}" if result else '待测' for key in ('accuracy', 'macro_f1')]
        values.append(line)
    for missing in config['missing_checkpoints']:
        values.append([f"step {missing['step']}（权重已删除）"] + ['无法补测'] * (len(columns) - 1))
    table(lines, columns, values)
    lines += ['step 1000、2000、3000 被原训练 checkpoint 保留策略删除，合理备份路径未发现权重副本，不能由已有 KuaiSAR 预测还原域外结果。本轮可用正式 step 17、3438、3506、3554 已归档，smoke 权重不纳入；原始 v8 不挂 LoRA。', '',
              '### 历史保留情况', '']
    table(lines, ['数据域', '完整历史交互保留率', '完整且静态内容未截断', '历史条数中位数（原始→保留）', '保留条数 P95'], [
        [NAMES.get(d, d), f"{s['packing']['all_history_interactions_kept_fraction']:.2%}",
         f"{s['packing']['complete_unmodified_history_fraction']:.2%}",
         f"{s['packing']['original_history_count_quantiles']['0.5']:g} → {s['packing']['kept_history_count_quantiles']['0.5']:g}",
         f"{s['packing']['kept_history_count_quantiles']['0.95']:g}"] for d, s in cache['domains'].items()])
    lines += [f"上下文上限 {cache['max_length']:,} token；超长序列从最旧端舍弃完整交互，保留最近历史。历史标题最多 {cache['history_title_max_tokens']} token，历史静态属性 JSON 最多 128 token，类别最多 8 项且每项最多 32 token；目标标题、白名单属性和全部评分选项完整保留。目标评分、目标评论、商家/商品总体平均评分和评论数均不进输入。时间相同的最终交互按源行号确定一个目标，其余同时间交互不作为历史。", '',
              '### 物品内容字段覆盖', '',
              'Amazon Movies 官方流媒体条目有大量空标题。输入补充同一官方记录中真实的导演、演员、片厂，Books 可用作者名；不根据 ASIN 猜测或虚构标题。下表“有识别内容”指有标题或这些具体静态属性，只有 Prime Video 等宽泛类别不计入。少量完全缺失内容的目标仍保留在既定均衡样本中，并明确报告。', '']
    table(lines, ['数据域', '目标标题缺失率', '目标有识别内容比例', '保留历史有识别内容比例'], [
        [NAMES.get(d, d), f"{s['static_content_coverage']['target_title_missing_fraction']:.2%}",
         f"{s['static_content_coverage']['target_identifying_content_available_fraction']:.2%}",
         f"{s['static_content_coverage']['retained_history_identifying_content_available_fraction']:.2%}"]
        for d, s in cache['domains'].items()])
    lines += [
              '### 每档表现与误差', '']
    for domain, ds in cache['domains'].items():
        lines += ['#### ' + NAMES.get(domain, domain), '']
        table(lines, ['模型', 'Accuracy', 'macro-F1', 'MAE ↓', 'NLL ↓'], [
            ['原始 v8' if spec['step'] == 0 else f"step {spec['step']}",
             *[f"{results[spec['label']]['domains'][domain][key]:.2%}" for key in ('accuracy', 'macro_f1')],
             *[f"{results[spec['label']]['domains'][domain][key]:.5f}" for key in ('mae', 'nll')]]
            for spec in sorted(config['queue'], key=lambda s: s['step']) if spec['label'] in results])
        for spec in sorted(config['queue'], key=lambda s: s['step']):
            if spec['label'] not in results:
                continue
            m = results[spec['label']]['domains'][domain]
            lines += [('**原始 v8**' if spec['step'] == 0 else f"**Step {spec['step']}**"), '']
            table(lines, ['真实评分', '样本数', '预测该档数', 'Precision', 'Recall', 'F1'], [
                [e['rating'], e['support'], e['predicted_count'], *[f"{e[key]:.2%}" for key in ('precision', 'recall', 'f1')]] for e in m['per_class']])
            lines += ['混淆矩阵：行是真实评分，列是预测评分。', '']
            table(lines, ['真实 \\ 预测'] + list(map(str, m['rating_values'])),
                  [[rating] + row for rating, row in zip(m['rating_values'], m['confusion_matrix'])])
    lines += ['### 范围与审计', '',
              '人工均衡结果用于比较各评分档的识别能力，不能直接视为自然线上分布的 Accuracy。对 K 档均衡集，均匀随机和只猜单一评分的期望 Accuracy 都是 1/K，但 macro-F1 不相同。', '',
              '用户身份在每个域内不重复；目标时间严格晚于输入历史。静态商品标题、类别来自发布时元数据快照，其历史版本不可得；不能保证底座预训练从未见过这些公开数据。三个域没有加入本次 KuaiSAR+MMLU LoRA 训练。', '',
              f"所有已完成模型均对照同一 cache 逐题核验，并独立重算 Accuracy、每档 Precision/Recall/F1、macro-F1、混淆矩阵、MAE 和 NLL。结果：**PASS**。固定 cache manifest SHA256：`{cache_sha}`。", '',
              f'[配对核验记录]({campaign / "paired_audit.json"})；[运行配置]({campaign / "campaign.json"})；[固定输入 manifest]({cache_dir / "manifest.json"})。', '']
    for domain, spec in cache['domains'].items():
        lines += [f"- [{NAMES.get(domain, domain)} 数据抽样及评分统计]({spec['source']['manifest_path']})"]
    text = '\n'.join(lines) + '\n'; output = ROOT / 'results/decider_rating_ood.md'
    atomic(output, text)
    unified = ROOT / 'results/decider_experiment_report.md'
    if unified.exists():
        start, end = '<!-- DECIDER_RATING_OOD_START -->', '<!-- DECIDER_RATING_OOD_END -->'
        content = unified.read_text(); prefix = content.split(start, 1)[0].rstrip()
        atomic(unified, prefix + '\n\n' + start + '\n\n## 8. 域外用户末次评分测试\n\n' + text + '\n' + end + '\n')
    print(json.dumps({'report': str(output), 'audit': str(campaign / 'paired_audit.json'), 'model_suites': len(results)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
