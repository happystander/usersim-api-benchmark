#!/usr/bin/env python3
"""All-C fourth-epoch evaluation on the unchanged seven user-simulation domains.

No TIGER prior or ranks are available at inference in these tasks.  All epoch
endpoints are reported; none is selected using the historical OOD test outcomes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
from decider_usersim.runtime import atomic_json, sha256_file, microbatches
from usersim_ood4_common import UserSimCache, common, require, task_metrics
from evaluate_decider_rating_ood import RatingCache
import train_sidreasoner_tiger_prior_c_extension as extension

CACHE_PINS = {
    'rating': '80817a949031ed7c416e365190d8810fe5667fd6045fbd2b3a4a6e88ff0563e8',
    'usersim': '1f92b3186a391e36edc56918a12a606e761136fb0140b0404037e9fe07e9a88a',
}
CACHE_PATHS = {
    'rating': ROOT / 'data/processed/decider_rating_ood_hist50_capped10k_8k_v1',
    'usersim': ROOT / 'data/processed/decider_usersim_ood4_20261009/native/combined',
}
SOURCES = ('scripts/evaluate_sidreasoner_tiger_prior_ood.py',
           'scripts/train_sidreasoner_tiger_prior.py',
           'scripts/evaluate_decider_benchmarks.py', 'scripts/usersim_ood4_common.py',
           'scripts/evaluate_decider_rating_ood.py', 'src/decider_usersim/runtime.py',
           'vendor/decider/decider/model.py', 'vendor/decider/decider/prompt.py')

SOURCES = tuple(sorted(set((*SOURCES, *extension.SOURCES,
    'scripts/evaluate_sidreasoner_tiger_prior_c_extension_ood.py',
    'scripts/train_sidreasoner_tiger_prior_c_extension.py'))))
SCHEMA = 'sidreasoner_tiger_prior_c_extension_ood_v1'


def read(path):
    return json.loads(Path(path).read_text())


def normalized_row(cache, index, kind):
    row = dict(cache.row(index))
    if kind == 'rating':
        row.update(task=row['domain'], option_values=row['rating_values'], ordered=True)
    return row


def calibration(records, bins=15):
    """Top-label ECE; report bins so the definition is independently checkable."""
    require(bool(records) and type(bins) is int and bins > 0, 'Calibration requires nonempty records and positive bins')
    groups = [[] for _ in range(bins)]
    for row in records:
        confidence = max(row['probabilities'])
        groups[min(bins - 1, int(confidence * bins))].append((confidence, row['correct']))
    entries = [{'bin': i, 'n': len(g), 'confidence': sum(x for x, _ in g) / len(g),
                'accuracy': sum(y for _, y in g) / len(g)} for i, g in enumerate(groups) if g]
    return {'top_label_ece_15bins': sum(e['n'] * abs(e['confidence'] - e['accuracy']) for e in entries) / len(records),
            'top_label_reliability': entries,
            'mean_entropy': sum(-sum(p * math.log(p) for p in r['probabilities'] if p > 0) for r in records) / len(records)}


def validate(row, expected):
    # Journal recovery uses this same shared native-softmax validator. Keep
    # fresh inference equally strict about metadata, benchmark and subject.
    common.validate_prediction(row, expected)
    for key in ('index', 'id', 'domain', 'task', 'answer_index', 'options', 'option_values', 'ordered', 'user_id'):
        require(row.get(key) == expected[key], 'OOD identity changed: ' + key)
    require(row.get('input_ids_sha256') == expected['metadata']['input_ids_sha256'], 'OOD input changed')
    p, logits = row['probabilities'], row['logits']
    require(len(p) == len(logits) == len(expected['options']) and all(math.isfinite(v) for v in logits)
            and all(math.isfinite(v) and 0 <= v <= 1 for v in p) and abs(sum(p) - 1) < 2e-5,
            'Invalid full option distribution')
    z = max(logits); partition = z + math.log(sum(math.exp(v-z) for v in logits))
    require(max(abs(math.exp(v-partition)-q) for v, q in zip(logits, p)) < 2e-5,
            'Probabilities are not the native T=1 option softmax')
    pred = max(range(len(p)), key=p.__getitem__)
    require(row['prediction'] == pred and row['correct'] == (pred == expected['answer_index'])
            and abs(row['nll'] - (partition-logits[expected['answer_index']])) < 2e-5,
            'OOD prediction/NLL differs')


def prepare(args):
    from train_sidreasoner_tiger_prior import (
        verify_base,
    )
    require(args.epoch == 4 and args.arm == 'tiltsoft' and args.micro_max_rows > 0
            and args.micro_max_tokens > 0, 'Invalid epoch or inference microbatch budget')
    kind = args.kind
    cache_path = CACHE_PATHS[kind]
    require(sha256_file(cache_path / 'manifest.json') == CACHE_PINS[kind], 'Changed historical OOD cohort')
    cache = RatingCache(cache_path) if kind == 'rating' else UserSimCache(cache_path)
    require(len(cache) == (16495 if kind == 'rating' else 15200), 'Incomplete seven-domain cache')
    base = verify_base(args.model, args.model_lock)
    adapter = Path(args.adapter).resolve()
    cfg = read(adapter / 'run_config.json')
    require(cfg.get('base_files_sha256') == base, 'OOD adapter was trained over another base model')
    require(cfg.get('schema') == extension.RUN_SCHEMA and cfg.get('stage') == extension.STAGE
            and cfg.get('domain') == args.domain
            and cfg.get('arm') == 'tiltsoft' and cfg.get('epochs') == 1
            and cfg.get('production_result_eligible') is True
            and cfg.get('max_updates', 0) == 0 and cfg.get('smoke_max_updates', 0) == 0,
            'Wrong extension stage/domain or nonproduction OOD checkpoint')
    require(cfg.get('model_identity') == {'repo_id': 'Mapika/decider-2b', 'tag': 'v8', 'content_sha256': base},
            'OOD extension model identity differs')
    identity = extension.verify_extension_adapter(adapter, args.domain, cumulative_epoch=4)
    progress = read(adapter / 'progress.json')
    require(progress.get('epoch') == 1 and progress.get('cumulative_epoch') == 4
            and progress.get('next_batch') == 0
            and progress.get('epoch_endpoint') is True,
            'Not an exact local epoch1 / cumulative epoch4 endpoint')
    for name, expected in cache.manifest['tokenizer_files_sha256'].items():
        require(sha256_file(Path(args.model) / name) == expected, 'OOD tokenizer differs')
    out = Path(args.out).resolve()
    protected = [Path(args.model).resolve(), cache_path.resolve(), adapter]
    require(not any(out == p or out.is_relative_to(p) for p in protected), 'OOD output overlaps model/data')
    config = {'schema': SCHEMA, 'kind': kind,
              'domain_trained': args.domain, 'arm': args.arm, 'epoch': args.epoch,
              'cumulative_epoch': 4, 'extension_local_epoch': 1, 'training_rank_mode': 'C',
              'model': str(Path(args.model).resolve()), 'base_files_sha256': base,
              'adapter': str(adapter), 'adapter_sha256': sha256_file(adapter / 'adapter_model.safetensors'),
              'adapter_identity': identity, 'cache': str(cache_path), 'cache_manifest_sha256': CACHE_PINS[kind],
              'n_questions': len(cache), 'temperature': 1., 'selection': 'all fixed epoch endpoints; OOD never used for selection',
              'micro_max_rows': args.micro_max_rows, 'micro_max_tokens': args.micro_max_tokens,
              'source_sha256': {name: sha256_file(ROOT / name) for name in SOURCES}}
    return cache, config, out


def seal_report(out, config, records):
    require(len(records) == config['n_questions']
            and sorted(row['index'] for row in records) == list(range(config['n_questions']))
            and len({row['id'] for row in records}) == len(records),
            'Cannot seal an incomplete or duplicate OOD cohort')
    groups = defaultdict(list)
    for row in records: groups[(row['domain'], row['task'])].append(row)
    # Equal task names across platforms are distinct measurements. In
    # particular, never pool numeric click/rating labels for correlations.
    tasks = {}
    for (domain, task), group in sorted(groups.items()):
        key = domain if domain == task else domain + '__' + task
        require(key not in tasks, 'Ambiguous domain/task metric identity')
        tasks[key] = {'domain': domain, 'task': task, **task_metrics(group), **calibration(group)}
    domains = defaultdict(list)
    for result in tasks.values(): domains[result['domain']].append(result)
    summaries = {domain: {'n_questions': sum(r['n_questions'] for r in results),
        'accuracy': sum(r['accuracy']*r['n_questions'] for r in results)/sum(r['n_questions'] for r in results),
        'task_mean_macro_f1': sum(r['macro_f1'] for r in results)/len(results)} for domain, results in domains.items()}
    result = {'status': 'PASS', 'config': config, 'tasks': tasks, 'domains': summaries,
              'calibration_caveat': 'Balanced historical test cohort; ECE is not natural-population calibration.',
              'metric_caveat': 'Correlations only within a numeric task, never candidate positions or mixed domains.'}
    atomic_json(out / 'metrics.json', result)
    lines = ['# 方案 B 全 C 第四轮：七域用户模拟测评', '',
             f"训练域 {config['domain_trained']} · {config['arm']} · epoch {config['epoch']}", '',
             '| 测试域/动作 | N | Acc | Macro-F1 | 期望 Pearson | 期望 Spearman | NLL | ECE |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(value): return '—' if value is None else f'{value:.4f}'
    for name, r in tasks.items():
        lines.append(f"| {name} | {r['n_questions']} | {r['accuracy']:.2%} | {r['macro_f1']:.4f} | {fmt(r.get('expected_pearson'))} | {fmt(r.get('expected_spearman'))} | {r['nll']:.4f} | {r['top_label_ece_15bins']:.4f} |")
    lines += ['', result['calibration_caveat'], result['metric_caveat'], '']
    (out / 'report.md').write_text('\n'.join(lines))
    atomic_json(out / 'COMPLETE', {'status': 'PASS', 'n_questions': len(records),
        'time': datetime.now().astimezone().isoformat(),
        'files_sha256': {name: sha256_file(out / name) for name in ('run_config.json', 'predictions.jsonl', 'metrics.json', 'report.md')}})
    return result


def validate_completion(out, config):
    """Only a complete, unchanged fixed-cohort report can skip resumed inference."""
    marker = read(out / 'COMPLETE')
    names = {'run_config.json', 'predictions.jsonl', 'metrics.json', 'report.md'}
    require(marker.get('status') == 'PASS' and marker.get('n_questions') == config['n_questions']
            and set(marker.get('files_sha256', {})) == names, 'Invalid completed OOD seal')
    for name, expected in marker['files_sha256'].items():
        require(sha256_file(out / name) == expected, 'Completed OOD result changed')
    metrics = read(out / 'metrics.json')
    require(metrics.get('status') == 'PASS' and metrics.get('config') == config
            and sum(row['n_questions'] for row in metrics['tasks'].values()) == config['n_questions']
            and sum(row['n_questions'] for row in metrics['domains'].values()) == config['n_questions'],
            'Completed OOD metric identity/coverage changed')
    return marker


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'model-lock', 'adapter', 'out', 'domain', 'arm'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--kind', choices=tuple(CACHE_PINS), required=True)
    p.add_argument('--epoch', type=int, choices=(4,), required=True)
    p.add_argument('--micro-max-rows', type=int, default=8)
    p.add_argument('--micro-max-tokens', type=int, default=32768)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args(argv)
    cache, config, out = prepare(args)
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.prepare_only:
            atomic_json(out / 'PREPARED.json', {'status':'PASS', 'config': config, 'cuda_loaded': False})
            return
        config_path = out / 'run_config.json'
        if config_path.exists(): require(args.resume and read(config_path) == config, 'Resume identity differs')
        else:
            require(not args.resume, 'Cannot resume an uninitialized evaluation')
            atomic_json(config_path, config)
        if (out / 'COMPLETE').exists():
            validate_completion(out, config)
            return
        expected = {i: normalized_row(cache, i, args.kind) for i in range(len(cache))}
        journal = out / 'predictions.jsonl'
        restored = common.recover_journal(journal, expected, args.resume)
        for i, row in restored.items(): validate(row, expected[i])
        import torch
        from decider.model import collate
        require(torch.cuda.device_count() == 1, 'Exactly one independently reserved visible GPU required')
        device = torch.device('cuda', 0); torch.cuda.set_device(device)
        model, loading = common.load_model(args.model, args.adapter)
        model.to(device); model.eval(); model.requires_grad_(False)
        atomic_json(out / 'loading_info.json', loading)
        stop = [False]
        signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
        signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
        todo = [i for i in expected if i not in restored]
        def score(indices):
            items = [dict(cache.item(i), golds=[-1]) for i in indices]
            batch = {k:v.to(device) if torch.is_tensor(v) else v for k,v in collate(items, model.tok.pad_token_id).items()}
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(batch).float()
            counts = torch.tensor([len(expected[i]['options']) for i in indices], device=device)
            logits = logits.masked_fill(torch.arange(logits.shape[-1], device=device)[None,:] >= counts[:,None], -torch.inf)
            logp = logits.log_softmax(-1)
            results = []
            for offset, i in enumerate(indices):
                row = dict(expected[i]); k = len(row['options']); pred = int(logp[offset,:k].argmax())
                row.update(logits=logits[offset,:k].cpu().tolist(), probabilities=logp[offset,:k].exp().cpu().tolist(),
                           prediction=pred, correct=pred == row['answer_index'], nll=-float(logp[offset,row['answer_index']]),
                           input_ids_sha256=row['metadata']['input_ids_sha256'])
                validate(row, expected[i]); results.append(row)
            return results
        with journal.open('a') as stream:
            for indices in microbatches(todo, cache.lengths, args.micro_max_rows, args.micro_max_tokens):
                if stop[0]: raise KeyboardInterrupt('OOD stopped after a complete inference microbatch')
                for row in common.split_on_oom(indices, score, lambda _: torch.cuda.empty_cache()):
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n'); restored[row['index']] = row
                stream.flush(); os.fsync(stream.fileno())
                if len(restored) % 100 < len(indices) or len(restored) == len(cache):
                    print(json.dumps({'completed':len(restored), 'total':len(cache), 'kind':args.kind}), flush=True)
        require(len(restored) == len(cache), 'Incomplete OOD cohort')
        seal_report(out, config, [restored[i] for i in range(len(cache))])


if __name__ == '__main__': main()
