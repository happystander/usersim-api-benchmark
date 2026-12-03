"""Summarize measured outputs only; require paired IDs for context comparisons."""
import _bootstrap
import json
from pathlib import Path
import numpy as np
from evaluate import summarize

ROOT=Path('results')


def rows(name):
    return [json.loads(x) for x in (ROOT/name/'predictions.jsonl').read_text().splitlines()]


def fmt(value):return 'NA' if value is None else f'{value:.4f}'


def main():
    native=json.loads((ROOT/'zeroshot_native_1024/metrics.json').read_text())
    challenge=json.loads((ROOT/'zeroshot_challenge_1024/metrics.json').read_text())
    full=rows('zeroshot_native_1024');long=rows('zeroshot_long_8192_paired');nohist=rows('zeroshot_nohistory_paired')
    ids=[x['event_id'] for x in long]
    assert ids==[x['event_id'] for x in nohist]
    lookup={x['event_id']:x for x in full}
    short=[lookup[i] for i in ids]
    paired={key:summarize(rr) for key,rr in [('native1024',short),('long8192',long),('no_history',nohist)]}
    (ROOT/'paired_metrics.json').write_text(json.dumps(paired,indent=2)+'\n')
    # User-cluster bootstrap for click discrimination, including repeat users.
    from laya_usersim.metrics import binary_metrics
    uids=np.array([r['user_id'] for r in full]);unique=np.unique(uids)
    rng=np.random.default_rng(42);boot={key:[] for key in ['laya','user','user_item']}
    indices={u:np.flatnonzero(uids==u) for u in unique}
    y=np.array([r['labels']['click_or_valid_play'] for r in full])
    probabilities={key:np.array([r['predictions']['click_or_valid_play'] if key=='laya' else r['baselines'][key]['click_or_valid_play'] for r in full]) for key in boot}
    from sklearn.metrics import roc_auc_score
    for _ in range(500):
        ix=np.concatenate([indices[u] for u in rng.choice(unique,len(unique),replace=True)])
        if len(np.unique(y[ix]))<2:continue
        for method in boot:boot[method].append(float(roc_auc_score(y[ix],probabilities[method][ix])))
    ci={method:np.quantile(values,[.025,.975]).tolist() for method,values in boot.items()}
    ci['paired_user_minus_laya']=np.quantile(np.array(boot['user'])-np.array(boot['laya']),[.025,.975]).tolist()
    (ROOT/'click_auc_bootstrap.json').write_text(json.dumps({'seed':42,'resamples':500,'unit':'user cluster','intervals_95pct':ci},indent=2)+'\n')
    lines=['# Laya 零样本用户反馈预测：实测报告','',
        '结论：本轮发布权重在 KuaiRand-Pure 上未显示可直接作为可信用户模拟器的能力。存在严重的正反馈概率高估；长度扩展不能等同于任务适配。所有结果均为推荐领域未微调、未校准。',
        '',f'自然测试 {len(full)} 条；标签选择的挑战集 {challenge["n_examples"]} 条；配对上下文测试 {len(long)} 条（自然测试按时间排序后的前 128 条，预先固定，并非随机跨日期子集）。',
        '', '模型：convaiinnovations/laya-multilingual，英文问题、原始中文视频文案；GPU 5 / L40S。模型训练默认长度 1024，本轮另测编码器上限 8192。',
        '', '## 自然比例测试：11 个二元反馈', '',
        '| 行为 | 正例/N | Laya AUC | 历史用户率 AUC | Laya均值概率 | 实际发生率 | Laya Brier↓ | 历史用户率 Brier↓ |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,m in native['binary'].items():
        a,b=m['laya'],m['user']
        lines.append(f'| {key} | {a["positives"]}/{a["n"]} | {fmt(a["roc_auc"])} | {fmt(b["roc_auc"])} | {fmt(a["mean_probability"])} | {fmt(a["prevalence"])} | {fmt(a["brier"])} | {fmt(b["brier"])} |')
    lines+=['','NA 表示测试只有一个类别，不能计算有效的 AUC/AP。点赞等极少正例结果不稳定。历史率基线使用全部过去随机日志，而模型仅接收截断历史，属于实用对照而非等信息量模型消融。',
            '',f'点击 AUC 用户聚类 bootstrap 95% 区间（500次）：Laya {ci["laya"]}；历史用户率 {ci["user"]}；用户率减 Laya 的配对差 {ci["paired_user_minus_laya"]}。',
            '', '## 4 个连续反馈/观看比例分布', '', '| 输出 | Laya RPS↓ | 全局历史分布 RPS↓ | Laya NLL↓ | 全局历史分布 NLL↓ |','|---|---:|---:|---:|---:|']
    for key,m in native['ordinal'].items():
        a,b=m['laya'],m['global'];lines.append(f'| {key} | {fmt(a["rps"])} | {fmt(b["rps"])} | {fmt(a["log_loss"])} | {fmt(b["log_loss"])} |')
    lines+=['','profile/comment dwell 使用原始数据单位，非已核验的毫秒。区间期望是等级，不是精确秒数。','', '## 同样本上下文/历史消融', '', '| 条件 | 点击 AUC | 点击 Brier↓ | 长观看 AUC | 长观看 Brier↓ | 转发均值概率 | forward p50秒 | 被截断样本 |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,m in paired.items():
        click=m['binary']['click_or_valid_play']['laya'];lv=m['binary']['long_view']['laya'];share=m['binary']['share']['laya'];rt=m['runtime']
        lines.append(f'| {name} | {fmt(click["roc_auc"])} | {fmt(click["brier"])} | {fmt(lv["roc_auc"])} | {fmt(lv["brier"])} | {fmt(share["mean_probability"])} | {fmt(rt["forward_seconds_p50"])} | {rt["examples_with_truncation"]}/{len(long)} |')
    lines+=['','计时覆盖所有 15 个问题的 forward，不包含加载、分词和 IO；使用不同 question batch（短上下文8、长上下文2），部分任务在同一 GPU 重叠运行，不能当作隔离条件下的性能 benchmark。', '', '## 稀有行为挑战集（仅区分能力诊断）', '', '| 行为 | 正例/N | Laya AUC | 用户频率 AUC | Laya AP |', '|---|---:|---:|---:|---:|']
    for key,m in challenge['binary'].items():
        a,b=m['laya'],m['user'];lines.append(f'| {key} | {a["positives"]}/{a["n"]} | {fmt(a["roc_auc"])} | {fmt(b["roc_auc"])} | {fmt(a["average_precision"])} |')
    lines+=['','挑战集按多项标签选择，改变真实分布；这些 AP、概率均值和校准数值不能外推线上。正例较少，不能解释为稳定的排序优势。','', '## 复核与下一步', '',
        '- 适配器与官方 SDK 真实输入对齐，最大误差在四位小数舍入范围内；详见 runtime_verification.json。',
        '- 9 个单元/协议测试通过，覆盖目标泄漏、训练/验证时间顺序、缺失与区间标签、单类别指标及训练目标梯度。',
        '- 训练集已导出 2000 个时间合法的样本；CE/RLCD 脚本已实现但没有训练权重，训练代码只经过 loss 单元测试与语法检查，尚非端到端训练验证。',
        '- 优先尝试推荐域监督 CE，再与 RLCD 比较，并单独做域内校准。先要求超过历史用户/物品基线，再投入 KuaiSim 等强基线复现。',
        '- 当前是多行为边缘概率打分器，不是已经校准的联合轨迹模拟器。Pure 历史缺失池外曝光且被冻结，不能代表完整长时用户动态。',
        '', '详细模型/数据/训练笔记：[research_notes.md](../docs/research_notes.md)。全部逐条预测与配置位于各实验目录，完整指标另有 JSON。']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:15]))


if __name__=='__main__':main()
