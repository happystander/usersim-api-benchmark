#!/usr/bin/env python3
"""Amazon campaign two-GPU inference on the frozen four-dataset native cache.

The original four-rank evaluator remains immutable; scoring and native rows are
identical while this entry point records its actual two-rank device assignment.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import fcntl
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

from usersim_ood4_common import (ROOT, PROTOCOL, UserSimCache, common, require,
                                task_metrics, validate_prediction)

from amazon_candidate_resources import PHYSICAL_DEVICES, WORLD_SIZE, CUDA_DEVICE_MASK, validate_runtime_devices

FAILURE_DIRECTORY = None


def main(argv=None):
    global FAILURE_DIRECTORY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--model', default=str(ROOT / 'data/models/decider_2b_v8'))
    parser.add_argument('--model-lock', default=str(ROOT / 'configs/decider_model_lock.json'))
    parser.add_argument('--adapter')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--micro-max-rows', type=int, default=12)
    parser.add_argument('--micro-max-tokens', type=int, default=100000)
    args = parser.parse_args(argv)
    rank, world, local_rank = (int(os.environ.get(key, default)) for key, default in
                               (('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')))
    validate_runtime_devices(world, os.environ.get('CUDA_VISIBLE_DEVICES'), rank, local_rank)
    out = Path(args.out).resolve()
    protected = [Path(args.model).resolve(), Path(args.cache).resolve()]
    if args.adapter:
        protected.append(Path(args.adapter).resolve().parents[1])
    require(not any(out == p or p in out.parents for p in protected), 'Evaluation output overlaps protected data/model/training')
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / f'.rank{rank}.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    FAILURE_DIRECTORY = out
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    log_file = (out / f'events.rank{rank}.jsonl').open('a', buffering=1)

    def log(event, **values):
        line = json.dumps({'time': datetime.now().astimezone().isoformat(), 'rank': rank,
                           'pid': os.getpid(), 'event': event, **values}, allow_nan=False)
        print(line, flush=True)
        log_file.write(line + '\n')

    cache = UserSimCache(args.cache)
    base, adapter = common.model_identity(args.model, args.adapter, args.model_lock)
    if adapter:
        from evaluate_decider_joint_epoch_ood import checkpoint_proof
        checkpoint_proof(adapter, args.model)
    for name, expected in cache.manifest['tokenizer_files_sha256'].items():
        require(common.digest(Path(args.model) / name) == expected, 'Tokenizer does not match frozen inputs')
    sources = [Path(__file__), ROOT / 'scripts/usersim_ood4_common.py', ROOT / 'scripts/evaluate_decider_benchmarks.py',
               ROOT / 'src/decider_usersim/runtime.py', ROOT / 'vendor/decider/decider/model.py',
               ROOT / 'vendor/decider/decider/prompt.py', ROOT / 'scripts/evaluate_decider_joint_epoch_ood.py',
               ROOT / 'scripts/amazon_candidate_resources.py']
    config = {'schema_version': 1, 'base': base, 'adapter': adapter, 'protocol': PROTOCOL,
              'cache': str(cache.path), 'cache_manifest_sha256': cache.manifest_sha256,
              'n_questions': len(cache), 'world_size': world, 'physical_devices': list(PHYSICAL_DEVICES),
              'micro_max_rows': args.micro_max_rows, 'micro_max_tokens': args.micro_max_tokens,
              'source_sha256': {str(p.relative_to(ROOT)): common.digest(p) for p in sources},
              'packages': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'peft')}}
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == CUDA_DEVICE_MASK, 'Unexpected physical GPU assignment')
    fingerprint = common.json_hash(config)
    config_path = out / 'run_config.json'
    if rank == 0:
        if config_path.exists():
            require(args.resume and json.loads(config_path.read_text()) == config, 'Resume requires identical inputs/model/code')
        else:
            require(not args.resume, 'No run configuration to resume')
            common.atomic_json(config_path, config)
    common.wait_for(config_path, lambda: stop[0])
    require(json.loads(config_path.read_text()) == config, 'Rank configuration mismatch')
    if (out / 'COMPLETE').exists():
        done = json.loads((out / 'COMPLETE').read_text())
        require(args.resume and done['config_sha256'] == fingerprint, 'Unexpected completed output')
        for name, expected in done['files_sha256'].items():
            require(common.digest(out / name) == expected, 'Completed result changed')
        return
    if args.resume:
        for name in (f'FAILED_rank{rank}.json', f'STOPPED_rank{rank}.json'):
            path = out / name
            if path.exists():
                path.rename(path.with_name(path.name + f'.previous.{time.time_ns()}'))
    import torch
    from decider.model import collate
    from decider_usersim.runtime import microbatches
    require(torch.cuda.is_available(), 'Inference requires CUDA')
    torch.cuda.set_device(local_rank)
    require(torch.cuda.is_bf16_supported(), 'BF16 is required')
    device = torch.device('cuda', local_rank)
    log('model_loading', adapter=bool(adapter))
    model, loading = common.load_model(args.model, args.adapter)
    model.to(device)
    model.eval()
    require(all(not p.requires_grad for p in model.parameters()), 'Evaluation weights must be frozen')
    common.atomic_json(out / f'loading_info.rank{rank}.json', loading)
    log('model_ready', parameters=sum(p.numel() for p in model.parameters()))
    for name in ('shards', 'tasks'):
        (out / name).mkdir(exist_ok=True)
    all_results, results, started = [], {}, time.monotonic()
    for task, spec in cache.manifest['tasks'].items():
        indices = list(range(spec['first_index'], spec['first_index'] + spec['n_questions']))
        local = {i: cache.row(i) for i in indices if i % world == rank}
        journal = out / 'shards' / f'{task}.rank{rank}.jsonl'
        restored = common.recover_journal(journal, local, args.resume)
        for i, record in restored.items():
            validate_prediction(record, local[i])
        todo = [i for i in local if i not in restored]
        log('task_start', task=task, local_n=len(local), restored=len(restored))

        def score(group):
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in
                     collate([cache.item(i) for i in group], model.tok.pad_token_id).items()}
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(batch).float()
            logp = torch.log_softmax(logits, dim=-1)
            scored = []
            for offset, i in enumerate(group):
                row = local[i]
                k = len(row['options'])
                p = logp[offset, :k].exp().cpu().tolist()
                pred = max(range(k), key=p.__getitem__)
                record = dict(row)
                record.update(logits=logits[offset, :k].cpu().tolist(), probabilities=p,
                              prediction=pred, correct=pred == row['answer_index'],
                              nll=-logp[offset, row['answer_index']].item(),
                              n_tokens=row['metadata']['n_tokens'],
                              input_ids_sha256=row['metadata']['input_ids_sha256'])
                validate_prediction(record, row)
                scored.append(record)
            return scored

        def oom(n):
            torch.cuda.empty_cache()
            log('oom_split', task=task, batch_size=n)

        next_log = len(restored) + 100
        with journal.open('a') as stream:
            for group in microbatches(todo, cache.lengths, args.micro_max_rows, args.micro_max_tokens):
                if stop[0]:
                    raise KeyboardInterrupt('Stop at completed inference microbatch')
                for record in common.split_on_oom(group, score, oom):
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                    restored[record['index']] = record
                stream.flush()
                os.fsync(stream.fileno())
                if len(restored) >= next_log or len(restored) == len(local):
                    log('progress', task=task, completed=len(restored), total=len(local),
                        elapsed_s=time.monotonic() - started)
                    next_log = len(restored) + 100
        require(len(restored) == len(local), 'Incomplete rank coverage')
        common.atomic_json(journal.with_suffix('.COMPLETE.json'), {'config_sha256': fingerprint,
                           'n_questions': len(restored), 'sha256': common.digest(journal)})
        if rank == 0:
            merged = []
            for peer in range(world):
                path = out / 'shards' / f'{task}.rank{peer}.jsonl'
                marker = path.with_suffix('.COMPLETE.json')
                common.wait_for(marker, lambda: stop[0])
                done = json.loads(marker.read_text())
                require(done['config_sha256'] == fingerprint and done['sha256'] == common.digest(path), 'Changed peer shard')
                expected = {i: cache.row(i) for i in indices if i % world == peer}
                peer_rows = common.recover_journal(path, expected, True)
                require(len(peer_rows) == len(expected) == done['n_questions'], 'Incomplete peer coverage')
                for i, record in peer_rows.items():
                    validate_prediction(record, expected[i])
                merged.extend(peer_rows.values())
            merged.sort(key=lambda r: r['index'])
            require([r['index'] for r in merged] == indices, 'Missing or duplicated task predictions')
            result = {'domain': spec['domain'], 'task': spec['task'], **task_metrics(merged)}
            common.write_predictions(out / 'tasks' / f'{task}.predictions.jsonl', merged)
            common.atomic_json(out / 'tasks' / f'{task}.metrics.json', result)
            results[task] = result
            all_results.extend(merged)
            log('task_complete', task=task, accuracy=result['accuracy'], macro_f1=result['macro_f1'], nll=result['nll'])
        del restored, local
        gc.collect()
        torch.cuda.empty_cache()
    if rank == 0:
        all_results.sort(key=lambda r: r['index'])
        require([r['index'] for r in all_results] == list(range(len(cache))), 'Incomplete suite')
        domains = {}
        for domain in cache.manifest['domains']:
            domain_rows = [r for r in all_results if r['domain'] == domain]
            domain_tasks = [v for v in results.values() if v['domain'] == domain]
            domains[domain] = {'n_questions': len(domain_rows),
                'accuracy': sum(r['correct'] for r in domain_rows) / len(domain_rows),
                'task_macro_f1': sum(v['macro_f1'] for v in domain_tasks) / len(domain_tasks),
                'nll': sum(r['nll'] for r in domain_rows) / len(domain_rows)}
        result = {'base': base, 'adapter': adapter, 'config_sha256': fingerprint,
                  'cache_manifest_sha256': cache.manifest_sha256, 'n_questions': len(cache),
                  'tasks': results, 'domains': domains, 'protocol': PROTOCOL,
                  'elapsed_s': time.monotonic() - started, 'completed_at': datetime.now().astimezone().isoformat(),
                  'correlation_scope': 'per task only; heterogeneous numeric scales are never pooled'}
        common.write_predictions(out / 'predictions.jsonl', all_results)
        common.atomic_json(out / 'metrics.json', result)
        common.atomic_json(out / 'COMPLETE', {'config_sha256': fingerprint, 'n_questions': len(cache),
            'files_sha256': {name: common.digest(out / name) for name in ('predictions.jsonl', 'metrics.json')}})
        log('evaluation_complete', n_questions=len(cache))


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except BaseException as error:
        traceback.print_exc()
        if FAILURE_DIRECTORY is not None:
            name = 'STOPPED' if isinstance(error, KeyboardInterrupt) else 'FAILED'
            common.atomic_json(FAILURE_DIRECTORY / f'{name}_rank{os.environ.get("RANK", "0")}.json',
                               {'error': repr(error), 'traceback': traceback.format_exc()})
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(130 if isinstance(error, KeyboardInterrupt) else 1)
