"""Evaluate released Laya weights on exactly an existing run's validation questions.

Workers are independent and resumable; --merge uses CPU only. No training files
are changed. Binary decisions use p(positive) >= 0.5, without fitted calibration.
"""
import _bootstrap
import argparse
from functools import partial
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

# Set these before importing transformers or the local model loader.
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from laya.common import collate_items
from laya_usersim.context import CONTEXT_LENGTH, DEFAULT_MODEL, load_model
from laya_usersim.packed_data import PackedQuestions
from laya_usersim.schema import BINARY
from laya_usersim.validation import summarize_records


DEFAULT_RUN = 'runs/kuairand_rlcd_8k_10k_matched_gpu0_7_v1'
IDENTITY = ('example_index', 'event_id', 'question_id', 'label', 'qtype')
NAMES = dict(zip(
    ['click_or_valid_play', 'like', 'follow', 'comment', 'share', 'dislike',
     'long_view', 'enter_profile', 'complete_view', 'short_view', 'over_duration',
     'watch_time', 'profile_dwell', 'comment_dwell', 'watch_ratio'],
    ['点击/有效播放', '点赞', '关注', '评论', '分享', '不喜欢', '长观看',
     '进入主页', '完整观看', '短观看', '超时长观看', '观看时长区间',
     '主页停留区间', '评论区停留区间', '观看比例区间']))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def emit(event, **fields):
    print(json.dumps({'event': event, **fields}, ensure_ascii=False, allow_nan=False), flush=True)


def identity(record):
    return tuple(int(record[k]) for k in IDENTITY)


def question_key(record):
    return int(record['example_index']), int(record['question_id'])


def validate_record(record, expected):
    if identity(record) != identity(expected):
        raise ValueError(f'Question/label mismatch: {identity(record)} != {identity(expected)}')
    p = np.asarray(record['probabilities'], dtype=float)
    z = np.asarray(record['logits'], dtype=float)
    if p.shape != (len(expected['probabilities']),) or z.shape != p.shape:
        raise ValueError(f'Invalid prediction width: {identity(record)}')
    if not np.isfinite(p).all() or not np.isfinite(z).all():
        raise ValueError(f'Nonfinite prediction: {identity(record)}')
    if (p < 0).any() or (p > 1).any() or not np.isclose(p.sum(), 1, atol=1e-5):
        raise ValueError(f'Invalid probabilities: {identity(record)}')
    q = np.exp(z - z.max()); q /= q.sum()
    if not np.allclose(q, p, atol=2e-6, rtol=2e-5):
        raise ValueError(f'Probabilities do not match temperature-1 logits: {identity(record)}')


def load_reference(args):
    run = Path(args.reference_run).resolve()
    cfg_path = run / 'run_config.json'
    cfg = json.loads(cfg_path.read_text())
    prefix = run / f'validation_step_{args.reference_step:07d}'
    pred_path = Path(str(prefix) + '_predictions.jsonl')
    metric_path = prefix.with_suffix('.json')
    metrics = json.loads(metric_path.read_text())
    if cfg['max_len'] != CONTEXT_LENGTH or cfg['validation_examples'] != 2048 or cfg['seed'] != 42:
        raise ValueError('Expected reference protocol: 8192 tokens, 2048 validation exposures, seed 42')
    if metrics['split'] != 'validation' or metrics['update'] != args.reference_step:
        raise ValueError('Reference metrics have a different split/update')
    if metrics.get('prediction_stage') != 'uncalibrated':
        raise ValueError('Reference must be uncalibrated (temperature 1)')
    if Path(cfg['model']).resolve() != Path(DEFAULT_MODEL).resolve():
        raise ValueError('Reference tokenizer/model must be the released local 8k model')
    if digest(Path(cfg['data']) / 'manifest.json') != cfg['data_manifest_sha256']:
        raise ValueError('Data manifest has changed since reference training')
    ds = PackedQuestions(cfg['data'], 'validation', DEFAULT_MODEL, CONTEXT_LENGTH,
                         example_limit=2048, seed=42)
    records = [json.loads(line) for line in pred_path.read_text().splitlines()]
    by_key = {question_key(r): r for r in records}
    if len(records) != len(by_key) or len(records) != len(ds) or len(records) != metrics['n_questions']:
        raise ValueError('Reference question count/uniqueness mismatch')
    ordered = []
    for example_index, qid in ds.pairs:
        example_index, qid = int(example_index), int(qid)
        event = int(ds.targets[example_index, 0])
        r = by_key.get((example_index, qid))
        expected_id = (example_index, event, qid, int(ds.arrays['labels'][event, qid]), ds.headers[qid][2])
        if r is None or identity(r) != expected_id:
            raise ValueError(f'Reference differs from PackedQuestions: {expected_id}')
        if len(r['probabilities']) != len(ds.headers[qid][1]):
            raise ValueError(f'Reference option count differs: {expected_id}')
        validate_record(r, r)
        ordered.append(r)
    if not np.all(ds.lengths[ds.selected_examples] > 0):
        raise ValueError('Reference validation state-token cache is incomplete')
    signature = {
        'reference_run': str(run), 'reference_step': args.reference_step,
        'reference_run_config_sha256': digest(cfg_path),
        'reference_predictions_sha256': digest(pred_path),
        'reference_metrics_sha256': digest(metric_path),
        'data_manifest_sha256': cfg['data_manifest_sha256'],
        'run_data_manifest_sha256': digest(run / 'data_manifest.json'),
        'model': str(Path(DEFAULT_MODEL).resolve()),
        'model_weights_sha256': digest(Path(DEFAULT_MODEL) / 'model.safetensors'),
        'question_pairs_sha256': hashlib.sha256(np.asarray(ds.pairs, dtype='<i8').tobytes()).hexdigest(),
        'max_len': CONTEXT_LENGTH, 'validation_examples': 2048, 'seed': 42,
        'temperature': 1.0, 'precision': 'float32 parameters, CUDA autocast float16',
        'autocast_cache_enabled': False,
        'token_embedding_placement': 'CPU exact lookup, float32 outputs transferred to input device; all subsequent computation remains on CUDA',
        'n_questions': len(ds), 'num_shards': args.num_shards,
    }
    return ds, ordered, metrics, cfg, signature


def collate(items, pad_id):
    return collate_items([items], pad_id)


class CPUEmbedding(torch.nn.Module):
    """Move only exact token-table lookup off GPU, without changing its dtype."""

    def __init__(self, embedding):
        super().__init__()
        self.embedding = embedding.to('cpu')

    def forward(self, ids):
        return self.embedding(ids.to('cpu')).to(ids.device)


def paths(out, shard):
    stem = f'shard_{shard:02d}'
    return out / f'predictions_{stem}.jsonl', out / f'{stem}.meta.json', out / f'{stem}.done.json'


def resume_records(path, expected, repair_tail=False):
    records = []
    if not path.exists():
        return records
    with path.open('r+b' if repair_tail else 'rb') as f:
        while True:
            start = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                if not repair_tail:
                    raise ValueError(f'Incomplete final prediction line in {path}')
                f.seek(start); f.truncate()
                emit('repaired_incomplete_tail', path=str(path), byte=start)
                break
            row = json.loads(line)
            if len(records) >= len(expected):
                raise ValueError(f'Too many predictions in {path}')
            validate_record(row, expected[len(records)])
            records.append(row)
    return records


def worker(args, ds, reference, cfg, signature):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pred_path, meta_path, done_path = paths(out, args.shard_index)
    # Hold this file lock for the complete worker lifetime, including resume checks.
    with (out / f'shard_{args.shard_index:02d}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        expected = reference[args.shard_index::args.num_shards]
        sig = {**signature, 'shard_index': args.shard_index}
        if meta_path.exists():
            if json.loads(meta_path.read_text())['signature'] != sig:
                raise ValueError('Shard provenance differs; use a new output directory')
        elif pred_path.exists() or done_path.exists():
            raise ValueError('Predictions/DONE exist without provenance; refusing to overwrite')
        else:
            atomic_json(meta_path, {'signature': sig, 'reference_run_config': cfg,
                                  'worker_config': {'device': args.device, 'batch_size': args.batch_size,
                                                    'memory_cap_gib': args.memory_cap_gib},
                                  'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')})
        if done_path.exists():
            done = json.loads(done_path.read_text())
            rows = resume_records(pred_path, expected)
            if done.get('signature') != sig or len(rows) != len(expected) or done['predictions_sha256'] != digest(pred_path):
                raise ValueError('Completed shard is inconsistent')
            emit('already_complete', shard=args.shard_index, questions=len(rows))
            return
        rows = resume_records(pred_path, expected, repair_tail=True)
        completed = initial = len(rows)
        del rows
        if completed < len(expected):
            device = torch.device(args.device)
            if device.type != 'cuda' or device.index is None:
                raise ValueError('--device must be an explicit CUDA device, e.g. cuda:0')
            torch.cuda.set_device(device)
            cap = int(args.memory_cap_gib * 1024 ** 3)
            total = torch.cuda.get_device_properties(device).total_memory
            if not 0 < cap <= total:
                raise ValueError('--memory-cap-gib must be positive and no larger than GPU memory')
            torch.cuda.set_per_process_memory_fraction(cap / total, device)
            torch.set_num_threads(2); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
            agent = load_model(DEFAULT_MODEL, device=str(device))
            model = agent.model
            if agent.device != device or any(p.device != device for p in model.parameters()):
                raise RuntimeError('Model load fell back from CUDA; refusing CPU inference')
            if any(p.is_floating_point() and p.dtype != torch.float32 for p in model.parameters()):
                raise RuntimeError('Expected float32 parameters to match reference evaluation')
            # Embedding is pure indexing. Its unchanged float32 output returns to
            # CUDA before normalization/attention; no model weights are quantized.
            model.encoder.embeddings.tok_embeddings = CPUEmbedding(model.encoder.embeddings.tok_embeddings)
            torch.cuda.empty_cache()
            model.encoder.config.reference_compile = False
            if model.encoder.config._attn_implementation != cfg['attention_implementation']:
                raise ValueError('Attention implementation differs from reference')
            model.eval()
            indices = list(range(args.shard_index, len(ds), args.num_shards))[completed:]
            loader = DataLoader(Subset(ds, indices), batch_size=args.batch_size, num_workers=0,
                                collate_fn=partial(collate, pad_id=ds.pad_id))
            started = time.monotonic(); next_log = (completed // 100 + 1) * 100
            emit('start', shard=args.shard_index, completed=completed, total=len(expected),
                 batch_size=args.batch_size, memory_cap_gib=args.memory_cap_gib,
                 device=str(device), reference_questions=len(reference))
            with pred_path.open('a', buffering=1) as f, torch.inference_mode():
                for batch in loader:
                    b = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
                    with torch.autocast('cuda', dtype=torch.float16, cache_enabled=False):
                        z, _ = model(**{k: b[k] for k in ['input_ids', 'attention_mask', 'marker_pos', 'marker_mask', 'qtype']})
                    z = z.float()
                    logp = torch.log_softmax(z.masked_fill(~b['marker_mask'], -1e4), -1)
                    probabilities = logp.exp().cpu().numpy(); logits = z.cpu().numpy()
                    for i, meta in enumerate(batch['meta']):
                        k = int(batch['marker_mask'][i].sum())
                        r = {key: int(meta[key]) for key in IDENTITY}
                        r.update(logits=logits[i, :k].tolist(), probabilities=probabilities[i, :k].tolist())
                        validate_record(r, expected[completed])
                        f.write(json.dumps(r, allow_nan=False) + '\n')
                        completed += 1
                    if completed >= next_log or completed == len(expected):
                        f.flush(); os.fsync(f.fileno())
                        elapsed = time.monotonic() - started
                        rate = (completed - initial) / elapsed
                        emit('progress', shard=args.shard_index, completed=completed, total=len(expected),
                             questions_per_second=rate, eta_seconds=(len(expected) - completed) / rate,
                             allocated_gib=torch.cuda.memory_allocated(device) / 1024 ** 3,
                             reserved_gib=torch.cuda.memory_reserved(device) / 1024 ** 3)
                        next_log = (completed // 100 + 1) * 100
        if completed != len(expected):
            raise RuntimeError('Worker completed without producing every expected question')
        atomic_json(done_path, {'signature': sig, 'questions': completed,
                              'predictions_sha256': digest(pred_path),
                              'completed_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')})
        emit('complete', shard=args.shard_index, questions=completed, predictions=str(pred_path))


def classification_summary(records, ds):
    correct = total = tp = fp = fn = 0
    for r in records:
        binary = ds.keys[r['question_id']] in BINARY
        prediction = int(r['probabilities'][1] >= .5) if binary else int(np.argmax(r['probabilities']))
        correct += prediction == r['label']; total += 1
        if binary:
            tp += prediction == 1 and r['label'] == 1
            fp += prediction == 1 and r['label'] == 0
            fn += prediction == 0 and r['label'] == 1
    den = 2 * tp + fp + fn
    return {'weighted_accuracy': correct / total,
            'binary_positive_micro_f1': 2 * tp / den if den else None,
            'binary_confusion': {'tp': tp, 'fp': fp, 'fn': fn}}


def raw_nll(records):
    losses = []
    for r in records:
        z = np.asarray(r['logits'], dtype=float)
        losses.append(float(z.max() + np.log(np.exp(z - z.max()).sum()) - z[r['label']]))
    return float(np.mean(losses))


def action_f1(m, binary):
    if binary:
        return m['f1_at_05']
    cm = np.asarray(m['confusion_matrix'], dtype=float)
    den = cm.sum(axis=0) + cm.sum(axis=1)
    active = den > 0
    return float((2 * np.diag(cm)[active] / den[active]).mean()) if active.any() else None


def pct(x):
    return '未定义' if x is None else f'{x * 100:.2f}%'


def number(x):
    return '—' if x is None else f'{x:.4f}'


def comparison_markdown(zero, fine, ds, signature):
    zs, fs = zero['classification_summary'], fine['classification_summary']
    lines = [
        '# 原始发布模型 zero-shot 与微调模型验证对比', '',
        f"微调检查点：step {signature['reference_step']}。双方使用完全一致的 2,048 条验证曝光、{signature['n_questions']:,} 个有效行为问题；8192 token、seed 42、相同提示词和缓存输入。",
        'Zero-shot 指 models/laya-multilingual-8k 的原始发布权重，未使用本项目训练数据进行更新。双方温度均为 1，未校准。', '',
        '| 汇总指标 | Zero-shot | 微调 |', '|---|---:|---:|',
        f"| 总体 Accuracy（按问题加权） | {pct(zs['weighted_accuracy'])} | {pct(fs['weighted_accuracy'])} |",
        f"| 二分类正类 Micro-F1 | {pct(zs['binary_positive_micro_f1'])} | {pct(fs['binary_positive_micro_f1'])} |",
        f"| 总体 NLL（未截断，越低越好） | {number(zero['nll'])} | {number(fine['nll'])} |", '',
        '| 行为 | 样本数/正例数 | Zero Accuracy | 微调 Accuracy | Zero F1 | 微调 F1 | Zero AUC | 微调 AUC | Zero NLL | 微调 NLL |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for key in ds.keys:
        z, f = zero['actions'][key], fine['actions'][key]
        binary = key in BINARY
        accuracy = 'accuracy_at_05' if binary else 'accuracy'
        support = str(z['n']) + (f"/{z['positives']}" if binary else '/—')
        lines.append(f"| {NAMES.get(key, key)} | {support} | {pct(z[accuracy])} | {pct(f[accuracy])} | {pct(action_f1(z, binary))} | {pct(action_f1(f, binary))} | {number(z.get('roc_auc'))} | {number(f.get('roc_auc'))} | {number(z['log_loss'])} | {number(f['log_loss'])} |")
    lines += ['', '二分类按 p(正类) ≥ 0.5 判定，F1 指正类 F1；AUC 与 NLL 不依赖这个阈值。',
              '区间分类取最大概率类别，F1 为验证真实标签或预测中出现类别的 Macro-F1，与之前报告口径一致；未出现且未预测的类别不参与平均。',
              '每行为 NLL 使用现有评测函数的 1e-7 概率截断；总体 NLL 从原始 logits 计算，不截断。不同口径不能直接当作同一指标。',
              '正例极少或某一类缺失时，F1/AUC 的比较不稳定；未定义值不记为优秀表现。该对比未使用最终测试集。', '',
              '## 稀有行为支持', '']
    for key in ds.keys:
        m = zero['actions'][key]
        if key in BINARY and min(m['positives'], m['negatives']) < 20:
            lines.append(f"- {NAMES.get(key, key)}：{m['positives']} 个正例、{m['negatives']} 个负例。")
    lines += ['', '## 复现记录', '',
              f"- 参考预测 SHA256：`{signature['reference_predictions_sha256']}`",
              f"- 原始权重 SHA256：`{signature['model_weights_sha256']}`",
              f"- 数据清单 SHA256：`{signature['data_manifest_sha256']}`",
              '- 逐条对齐校验 example_index、event_id、question_id、label、qtype，合并拒绝缺失或重复。',
              '- 原始模型使用 float32 参数与 CUDA fp16 autocast；显存约束可能使批大小与微调验证不同，低精度计算允许存在小幅数值差异。', '']
    lines.insert(-1, '- 为控制显存，原始模型仅把 token embedding 的精确索引查表放在 CPU，输出保持 float32 并传回 GPU；其余归一化、注意力和决策计算仍在 GPU。autocast 权重缓存关闭。')
    return '\n'.join(lines)


def merge(args, ds, reference, fine, cfg, signature):
    out = Path(args.out)
    rows = []
    for shard in range(args.num_shards):
        pred_path, meta_path, done_path = paths(out, shard)
        if not done_path.exists():
            raise FileNotFoundError(f'Shard {shard} is not complete: {done_path}')
        done = json.loads(done_path.read_text()); meta = json.loads(meta_path.read_text())
        expected_sig = {**signature, 'shard_index': shard}
        if done['signature'] != expected_sig or meta['signature'] != expected_sig:
            raise ValueError(f'Shard {shard} provenance mismatch')
        expected = reference[shard::args.num_shards]
        part = resume_records(pred_path, expected)
        if len(part) != len(expected) or done['questions'] != len(part) or done['predictions_sha256'] != digest(pred_path):
            raise ValueError(f'Shard {shard} count/checksum mismatch')
        rows.extend(part)
    lookup = {question_key(r): r for r in rows}
    if len(rows) != len(reference) or len(lookup) != len(reference):
        raise ValueError('Missing or duplicate merged predictions')
    rows = [lookup[question_key(r)] for r in reference]
    manifest = json.loads((Path(args.reference_run) / 'data_manifest.json').read_text())
    emit('summarizing', questions=len(rows), bootstrap_repeats=100)
    zero = {'split': 'validation', 'update': 0, 'n_questions': len(rows), 'nll': raw_nll(rows),
            'prediction_stage': 'uncalibrated', 'comparison_provenance': signature}
    zero.update(summarize_records(rows, ds, manifest, bootstrap_repeats=100, seed=42))
    zero['classification_summary'] = classification_summary(rows, ds)
    fine = dict(fine)
    fine['classification_summary'] = classification_summary(reference, ds)
    atomic_json(out / 'validation_zeroshot.json', zero)
    atomic_json(out / 'comparison_summary.json', {
        'provenance': signature,
        'zeroshot': {'nll': zero['nll'], **zero['classification_summary']},
        'finetuned': {'nll': fine['nll'], **fine['classification_summary']},
    })
    report = out / 'comparison.md'
    tmp = report.with_name(report.name + f'.tmp.{os.getpid()}')
    tmp.write_text(comparison_markdown(zero, fine, ds, signature)); tmp.replace(report)
    emit('merged', report=str(report), zeroshot_nll=zero['nll'], finetuned_nll=fine['nll'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-run', default=DEFAULT_RUN)
    p.add_argument('--reference-step', type=int, default=1856)
    p.add_argument('--out', default='results/zeroshot_validation_8192_step1856')
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=2)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--memory-cap-gib', type=float, default=1.7)
    p.add_argument('--merge', action='store_true', help='CPU-only aggregation; all shards must be complete')
    p.add_argument('--check-only', action='store_true', help='CPU-only verification of the complete reference question set')
    args = p.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards or args.batch_size < 1:
        p.error('Require positive shard count/batch size and a valid shard index')
    ds, reference, metrics, cfg, signature = load_reference(args)
    if args.check_only:
        emit('reference_verified', **signature)
    elif args.merge:
        merge(args, ds, reference, metrics, cfg, signature)
    else:
        worker(args, ds, reference, cfg, signature)


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        emit('error', exception=type(exc).__name__, message=str(exc),
             recovery='Completed prediction lines are retained; rerun identical provenance to resume. Training was not modified.')
        raise
