#!/usr/bin/env python3
"""Compute per-task Pearson from the latest completed KuaiSAR validation."""
from collections import defaultdict
from datetime import datetime
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/decider2b_v8_lora_kuaisar_balanced100k_mmlu10k_8k_gpu0_5_6_7_v4_balancedval'
STEP = 3438
NAMES = {'click': '点击／正向隐式反馈', 'like': '点赞', 'follow': '关注', 'share': '转发',
         'complete_view': '完整观看', 'short_view': '短观看', 'over_duration': '超过视频时长观看',
         'long_view': '长观看', 'watch_time': '观看时长六档', 'watch_ratio': '观看比例六档'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def corr(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def main():
    pp = RUN / f'evaluations/validation_step{STEP:08d}_predictions.jsonl'
    mp = RUN / f'evaluations/validation_step{STEP:08d}.json'
    audit = json.loads((ROOT / 'results/decider_epoch1_paired_audit.json').read_text())
    assert audit['status'] == 'PASS'
    source = audit['sources'][str(STEP)]
    assert sha(pp) == source['predictions_sha256'] and sha(mp) == source['metrics_sha256']
    m = json.loads(mp.read_text())
    assert m['update'] == STEP and m['split'] == 'validation' and m['temperature'] == 1
    rows = [json.loads(line) for line in pp.open()]
    assert len(rows) == m['n_questions'] == m['evaluated_records'] == 19996
    assert len(set(r['index'] for r in rows)) == 19996
    groups = defaultdict(list)
    for r in rows:
        assert r['domain'] == 'kuaisar' and r['label'] == r['metadata']['label']
        groups[r['action']].append(r)
    assert set(groups) == set(NAMES)
    result = []
    total_correct = 0
    for action, title in NAMES.items():
        records = groups[action]
        y = np.asarray([r['label'] for r in records], dtype=int)
        p = np.asarray([r['probabilities'] for r in records], dtype=float)
        assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
        assert np.allclose(p.sum(axis=1), 1, atol=1e-6)
        ordinal = action in ('watch_time', 'watch_ratio')
        k = 6 if ordinal else 2
        assert p.shape == (1998 if ordinal else 2000, k)
        assert np.array_equal(np.bincount(y, minlength=k), [333]*6 if ordinal else [1000]*2)
        score = p @ np.arange(6) if ordinal else p[:, 1]
        hard = np.argmax(p, axis=1) if ordinal else (p[:, 1] >= .5).astype(int)
        cm = np.zeros((k, k), dtype=int)
        np.add.at(cm, (y, hard), 1)
        action_m = m['actions'][action]
        if ordinal:
            assert cm.tolist() == action_m['confusion_matrix']
        else:
            actual = {'tn': int(cm[0, 0]), 'fp': int(cm[0, 1]), 'fn': int(cm[1, 0]), 'tp': int(cm[1, 1])}
            assert actual == action_m['confusion_at_05']
        total_correct += int(np.trace(cm))
        result.append({'action': action, 'title': title, 'n': len(y),
                       'kind': 'ordinal_bin' if ordinal else 'binary',
                       'hard_prediction_vs_gt_pearson': corr(hard, y),
                       'probability_score_vs_gt_pearson': corr(score, y),
                       'score_definition': 'sum(bin_index * probability), bin_index=0..5' if ordinal else 'P(yes)',
                       'hard_definition': 'argmax bin_index=0..5' if ordinal else 'P(yes)>=0.5; GT is 0/1',
                       'accuracy': float(np.mean(hard == y)), 'gt_counts': cm.sum(axis=1).tolist()})
    assert total_correct == m['classification_summary']['correct_questions']
    out = ROOT / 'results' / f'decider_kuaisar_step{STEP}_pearson'
    report = {'created_at': datetime.now().astimezone().isoformat(), 'checkpoint_step': STEP,
              'dataset': 'KuaiSAR fixed balanced validation, 19996 questions',
              'prediction_source': str(pp), 'predictions_sha256': sha(pp),
              'metrics_source': str(mp), 'metrics_sha256': sha(mp),
              'validation_manifest_sha256': m['validation_manifest_sha256'],
              'source_audit_status': 'PASS', 'recomputed_correct': total_correct,
              'protocol': 'Report each task separately. No pooled coefficient across binary and ordinal tasks. Undefined zero-variance correlation is null. Six-class scores are ordinal bin indices, not actual seconds or playback ratios.',
              'results': result}
    out.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    with out.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0])); writer.writeheader(); writer.writerows(result)
    lines = [f'# Step {STEP}：KuaiSAR 验证集 Pearson', '',
             '使用最新已完成的 19,996 题验证预测直接计算；不是 step 3554，也不是 Movies/Books/Google Local 域外评分集。', '',
             '| 动作／任务 | N | 最终预测与 GT | 概率分数与 GT |', '|---|---:|---:|---:|']
    for x in result:
        hard, score = x['hard_prediction_vs_gt_pearson'], x['probability_score_vs_gt_pearson']
        lines.append(f"| {x['title']} | {x['n']:,} | {hard:.6f} | {score:.6f} |")
    lines += ['', '二分类：最终预测沿用 P(是)≥0.5；概率分数为 P(是)，GT 为 0/1。最终预测 Pearson 等价于 phi/MCC。', '',
              '六档：最终预测为 argmax 档位；概率分数为 Σ 档位编号×概率。GT 也是档位编号。各档区间不等宽且末档无上界，因此这不是实际观看秒数或观看比例的 Pearson。', '',
              '各任务含义与尺度不同，不将二分类和六档题直接合并为一个 Pearson。概率相关较高也不自动意味着概率校准更好。', '',
              '训练已迁移到四卡；本报告复用的是迁移前同一验证集上的既有预测，不运行新的模型推理。', '']
    out.with_suffix('.md').write_text('\n'.join(lines))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
