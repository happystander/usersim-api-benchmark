#!/usr/bin/env python3
"""Publish joint-SFT and subsequent RL metrics without altering either run."""
from datetime import datetime
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'runs/decider_joint_sft210k_then_rl50k_20261007'


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def rows(path):
    result = []
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return result


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text); tmp.replace(path)


def num(v):
    return '—' if v is None else f'{v:.5f}'


def update(out=DEFAULT):
    out = Path(out)
    dest = out / 'monitor.md'
    snap = {'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
            'campaign': read(out / 'campaign_status.json'), 'phases': {}, 'ood': {}}
    text = ['# Decider：原始 v8 联合监督训练 → 精确期望奖励 RL', '',
            f"更新时间：{snap['generated_at']}；当前任务：{snap['campaign'].get('stage', '准备中')}，状态：{snap['campaign'].get('state', '准备中')}。", '',
            '联合监督：原 Stage1 KuaiSAR100k + MMLU10k，与原 Stage2 MovieLens100k 合并，共210k，每epoch全局shuffle，普通CE训练2epoch。',
            '从原始未RL v8建立新LoRA；不载入旧Stage1/Stage2适配器或优化器。',
            '后续RL：固定新增50k（Kuai22500、Movie22500、MMLU5000），2epoch；L=−0.7E[R]+0.3CE+0.001KL(p||联合SFT第2轮固定参考)。',
            'SFT保留原native上下文（Kuai8k、Movie10k）；RL推荐样本可见完整历史≥51、最大10k。两阶段均使用固定原4000验证集。',
            '每阶段每1epoch均在同三域长历史均衡测试集测评；测试结果不用于挑选下一阶段起点，RL固定继承SFT第2轮。', '']
    for phase, label in (('sft', '联合监督'), ('rl', 'Stage3 RL')):
        run = out / phase
        events = rows(run / 'training.jsonl')
        trains = [r for r in events if r.get('event') == 'train']
        vals = rows(run / 'eval_metrics.jsonl')
        config = read(run / 'run_config.json')
        progress = max([r.get('update', r.get('progress', {}).get('update', 0)) for r in events] + [0])
        item = {'config': config, 'status': read(run / 'status.json'), 'update': progress,
                'training': trains, 'validation': vals}
        if phase == 'rl':
            item['reference_rows'] = {split: sum(len(rows(p)) for p in (run/'reference'/split).glob('rank_*/*.jsonl')
                                                if p.with_suffix('.seal.json').exists()) for split in ('train','validation')}
        snap['phases'][phase] = item
        text += [f'## {label}', '', f"进度：{progress}/{config.get('total_updates', 8750 if phase == 'sft' else 2084)} updates。", '',
                 '| 最新训练step | Loss | CE | 期望奖励 | KL | Accuracy |', '|---:|---:|---:|---:|---:|---:|']
        for r in trains[-5:]:
            text.append('| ' + str(r['update']) + ' | ' + ' | '.join(num(r.get(k)) for k in ('loss','ce','expected_reward','kl','accuracy')) + ' |')
        text += ['', '| 验证step | 范围 | N | Accuracy | Macro-F1 | NLL | 期望奖励 | KL |', '|---:|---|---:|---:|---:|---:|---:|---:|']
        for v in vals:
            for name,m in [('overall',v.get('overall',{}))] + list(v.get('by_domain',{}).items()):
                text.append(f"| {v.get('update')} | {name} | {m.get('n',m.get('n_questions','—'))} | " + ' | '.join(num(m.get(k)) for k in ('accuracy','macro_f1','nll','expected_reward','kl')) + ' |')
        if vals:
            last = vals[-1]
            text += ['', '| 最近验证任务 | Accuracy | Macro-F1 |', '|---|---:|---:|']
            for name,m in last.get('by_action',{}).items():
                text.append(f"| {name} | {num(m.get('accuracy'))} | {num(m.get('macro_f1'))} |")
            text += ['', '| 最近验证各档 | GT数 | Precision | Recall | F1 |', '|---|---:|---:|---:|---:|']
            for m in last.get('overall',{}).get('per_class',[]):
                text.append(f"| {m['domain']}/{m['action']}/{m.get('class_value',m['class_index'])} | {m['support']} | " + ' | '.join(num(m.get(k)) for k in ('precision','recall','f1')) + ' |')
        text.append('')
    text += ['## 每轮域外评测', '']
    for label in ('sft_epoch1','sft_epoch2','rl_epoch1','rl_epoch2'):
        path = out / 'ood' / label
        complete = read(path / 'COMPLETE')
        snap['ood'][label] = {'complete': complete, 'comparison': read(path / 'comparison.json')}
        text.append(f'- {label}：' + (f'[完整报告](ood/{label}/report.md)' if complete else '尚未完成。'))
    text += ['', '![训练和验证变化](monitor.png)', '', '[完整机器可读指标](monitor.json)', '']
    write(dest, '\n'.join(text))
    write(out/'monitor.json', json.dumps(snap,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for i,(phase,label) in enumerate((('sft','Joint SFT'),('rl','RL'))):
        for j,key in enumerate(('ce','accuracy','expected_reward' if phase=='rl' else 'loss')):
            ax=axes[i,j];data=snap['phases'][phase]
            points=[(r['update'],r.get(key)) for r in data['training'] if r.get(key) is not None]
            if points:ax.plot(*zip(*points),alpha=.6,label='Train batch')
            points=[(r['update'],r['overall'].get('nll' if key=='ce' else key)) for r in data['validation'] if r.get('overall',{}).get('nll' if key=='ce' else key) is not None]
            if points:ax.plot(*zip(*points),'o-',label='Validation')
            ax.set_title(label+' / '+key);ax.grid(alpha=.2);ax.set_xlabel('Update')
            if ax.lines:ax.legend()
    fig.tight_layout();tmp=out/'monitor.tmp.png';fig.savefig(tmp,dpi=140);plt.close(fig);tmp.replace(out/'monitor.png')
    return snap


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=DEFAULT)
    print(json.dumps({'status':'PASS','generated_at':update(parser.parse_args().out)['generated_at']}))
