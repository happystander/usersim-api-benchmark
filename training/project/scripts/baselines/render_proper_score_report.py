#!/usr/bin/env python3
"""Render sealed probability-fidelity contrasts without selecting test winners."""
import argparse
import csv
import io
import json
from pathlib import Path

from metrics import atomic_json, digest, require


def fmt(s):
    lo, hi = s['ci95_percentile']
    return f"{s['delta_model_minus_reference']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def render(out):
    out = Path(out).resolve()
    proof = json.loads((out/'COMPLETE').read_text())
    require(proof['status'] == 'PASS' and proof['comparison_sha256'] == digest(out/'comparison.json'),
            'Probability comparison is not sealed')
    data = json.loads((out/'comparison.json').read_text())
    lines = ['# 固定预测的概率质量对照（补充）', '',
        '本表比较已封存的原始 Decider v8、SFT 第1轮和联合 RL 第4轮预测。新公开模型的评测仍在进行，本表不是完整 baseline 总表。', '',
        '差值为“模型减参考”。NLL、Brier、RPS、MAE 越低越好；区间为按完整用户成组抽样的1000次配对 bootstrap 95%区间。没有拟合温度、阈值或选模。', '',
        '域外测试经过类别均衡，概率校准指标只反映该抽样分布。观看时长、观看比例任务的数值是档位索引，相关误差不表示秒数或真实观看比率。', '',
        '| 对照 | 域 | 样本数 | ΔNLL [95%CI] | ΔBrier [95%CI] |',
        '|---|---|---:|---:|---:|']
    csvout = io.StringIO()
    writer = csv.writer(csvout)
    writer.writerow(['comparison','group','metric','questions','users','model_mean','reference_mean','delta','ci95_low','ci95_high'])
    for comparison, groups in data['contrasts'].items():
        for name, metrics in groups.items():
            for metric, s in metrics.items():
                writer.writerow([comparison,name,metric,s['n_questions'],s['n_users'],s['model_mean'],s['reference_mean'],
                    s['delta_model_minus_reference'],*s['ci95_percentile']])
            if name.startswith('domain:'):
                nll, brier = metrics['nll'], metrics['brier']
                lines.append(f"| {comparison} | {name.removeprefix('domain:')} | {nll['n_questions']} | {fmt(nll)} | {fmt(brier)} |")
    lines += ['', '| 对照 | 动作/评分任务 | ΔNLL [95%CI] | ΔBrier [95%CI] | ΔRPS [95%CI] | Δ期望值MAE [95%CI] |',
              '|---|---|---:|---:|---:|---:|']
    for comparison, groups in data['contrasts'].items():
        for name, metrics in groups.items():
            if not name.startswith('task:'): continue
            values = [fmt(metrics[k]) if k in metrics else 'NA' for k in ('nll','brier','rps','expected_mae')]
            lines.append('| '+ ' | '.join([comparison,name.removeprefix('task:'),*values])+' |')
    lines += ['', '[完整统计与证据](comparison.json) · [CSV](contrasts.csv)', '']
    payloads = {'report.md':'\n'.join(lines), 'contrasts.csv':csvout.getvalue()}
    for name, text in payloads.items():
        path = out/name
        if path.exists(): require(path.read_text() == text, 'Refusing to alter a rendered report')
        else: path.write_text(text)
    proof = {'status':'PASS','comparison_sha256':digest(out/'comparison.json'),
             'source_sha256':digest(__file__),'files_sha256':{n:digest(out/n) for n in payloads}}
    marker = out/'REPORT_COMPLETE.json'
    if marker.exists(): require(json.loads(marker.read_text()) == proof, 'Changed report recipe')
    else: atomic_json(marker, proof)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,required=True)
    a = p.parse_args(); render(a.out)
