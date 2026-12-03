#!/usr/bin/env python3
"""After stage two finishes, test final and validation-best LoRA checkpoints."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timedelta
import fcntl
import gc
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'vendor/decider'))

import torch
import torch.distributed as dist

from decider.model import collate
from decider_usersim.data import TokenizedQuestions
from decider_usersim.runtime import atomic_json, load_decision_model, microbatches, sha256_file, validate_item
from decider_usersim.movielens_stage2 import (
    RATING_VALUES, final_test_checkpoints, summarize_rating_predictions, verify_cache, verify_loaded_adapter,
    verify_base_files,
)


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--micro-max-rows', type=int, default=16)
    parser.add_argument('--micro-max-tokens', type=int, default=160768)
    parser.add_argument('--resume', action='store_true', help='Verify and reuse completed models; restart any interrupted model')
    args = parser.parse_args()
    rank, world, local_rank = (int(os.environ.get(key, default)) for key, default in
                               (('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')))
    if world != 4 or os.environ.get('CUDA_VISIBLE_DEVICES') != '0,5,6,7':
        raise ValueError('Final test evaluation requires physical GPUs 0,5,6,7 and four ranks')
    if args.micro_max_rows < 1 or args.micro_max_tokens < 10048:
        raise ValueError('Microbatch limits must fit at least one full 10000-token question padded to 10048')
    run, out = args.training_run.resolve(), args.out.resolve()
    if out == run or run in out.parents:
        raise ValueError('Test output must be outside the training run')
    queue = final_test_checkpoints(run)
    training_config = read(run / 'run_config.json')
    model_path = Path(training_config['model_identity']['path'])
    cache = Path(training_config['data'])
    if not cache.is_absolute():
        cache = ROOT / cache
    for protected in (model_path, cache.resolve()):
        if out == protected or protected in out.parents:
            raise ValueError('Test output must be outside the input cache and base model')
    manifest = read(cache / 'manifest.json')
    if (sha256_file(cache / 'manifest.json') != training_config['data_sha256']
            or training_config['validation_sha256'] != training_config['data_sha256']):
        raise ValueError('Held-out cache differs from the cache frozen at stage-two training start')
    out.mkdir(parents=True, exist_ok=True)
    config = {'training_run': str(run), 'training_run_config_sha256': sha256_file(run / 'run_config.json'),
              'finished_sha256': sha256_file(run / 'FINISHED.json'), 'cache': str(cache.resolve()),
              'cache_manifest_sha256': sha256_file(cache / 'manifest.json'), 'queue': queue,
              'split': 'test', 'n_questions_per_checkpoint': 10000, 'physical_gpus': [0, 5, 6, 7],
              'micro_max_rows': args.micro_max_rows, 'micro_max_tokens': args.micro_max_tokens,
              'selection_metric': 'validation_nll_only', 'test_feedback_into_training': False,
              'code_sha256': {str(path): sha256_file(path) for path in
                              (Path(__file__).resolve(), ROOT / 'src/decider_usersim/movielens_stage2.py',
                               ROOT / 'src/decider_usersim/runtime.py', ROOT / 'src/decider_usersim/data.py')}}
    with ExitStack() as locks:
        lock = locks.enter_context((out / f'rank{rank}.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if rank == 0:
            for name in ('kev_gpu0_7.lock', 'decider_gpu5_6.lock'):
                lock = locks.enter_context((ROOT / 'logs/runs' / name).open('a'))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (out / 'config.json').exists():
                if not args.resume or read(out / 'config.json') != config:
                    raise ValueError('Existing test campaign requires --resume and identical configuration')
            else:
                atomic_json(out / 'config.json', config)
            verify_cache(cache, manifest)
            actual_base = verify_base_files(model_path, training_config['model_identity'], manifest, ROOT)
            if actual_base != training_config['base_files_sha256']:
                raise ValueError('Test base weights/tokenizer differ from stage-two training')
        torch.cuda.set_device(local_rank)
        dist.init_process_group('nccl', timeout=timedelta(hours=12))
        dist.barrier()
        test = TokenizedQuestions(cache, 'test')
        if len(test) != 10000:
            raise ValueError('Final test must contain all 10000 held-out questions')
        summaries = []
        for spec in queue:
            checkpoint = Path(spec['checkpoint']); destination = out / f"step_{spec['step']:08d}"
            destination.mkdir(exist_ok=True)
            if (destination / 'COMPLETE').exists():
                marker = read(destination / 'COMPLETE')
                if not args.resume or marker['adapter_sha256'] != spec['adapter_sha256']:
                    raise ValueError('Unexpected existing complete test result')
                for name, digest in marker['files_sha256'].items():
                    if sha256_file(destination / name) != digest:
                        raise ValueError('Completed test artifact changed')
                if rank == 0:
                    summaries.append(read(destination / 'metrics.json'))
                continue
            if sha256_file(checkpoint / 'adapter_model.safetensors') != spec['adapter_sha256']:
                raise ValueError('Selected test adapter changed')
            model, loading = load_decision_model(str(model_path), str(checkpoint))
            loading.update(verify_loaded_adapter(model, checkpoint))
            model.requires_grad_(False); model.lm.gradient_checkpointing_disable()
            model.to(torch.device('cuda', local_rank)); model.eval()
            started = time.monotonic(); records = []
            indices = list(range(rank, len(test), world))
            with torch.inference_mode():
                for group in microbatches(indices, test.lengths, args.micro_max_rows, args.micro_max_tokens):
                    items = [test[index] for index in group]
                    for item in items:
                        validate_item(item)
                        if item['nopts'] != [10] or len(item['ids']) > 10000:
                            raise ValueError('Invalid held-out ten-rating input')
                    batch = collate(items, model.tok.pad_token_id)
                    batch = {key: value.to(local_rank) if torch.is_tensor(value) else value for key, value in batch.items()}
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        logits = model(batch).float()[:, :10]
                    logp = torch.log_softmax(logits, dim=-1)
                    for index, item in enumerate(items):
                        gold = item['golds'][0]
                        probabilities = logp[index].exp().cpu().tolist()
                        prediction = int(logits[index].argmax())
                        records.append({'index': group[index], 'ex_id': item['ex_id'], 'label': gold,
                                        'logits': logits[index].cpu().tolist(), 'probabilities': probabilities,
                                        'nll': float(-logp[index, gold]), 'prediction': prediction,
                                        'gold_rating': RATING_VALUES[gold], 'predicted_rating': RATING_VALUES[prediction],
                                        'expected_rating': sum(p * rating for p, rating in zip(probabilities, RATING_VALUES)),
                                        'metadata': item.get('metadata', {})})
                    if rank == 0 and (len(records) % 200 < len(group) or len(records) == len(indices)):
                        print(json.dumps({'event': 'test_progress', 'step': spec['step'], 'local_completed': len(records),
                                          'local_expected': len(indices), 'elapsed_s': time.monotonic() - started}), flush=True)
            gathered = [None] * world if rank == 0 else None
            dist.gather_object(records, gathered, dst=0)
            if rank == 0:
                merged = sorted([item for shard in gathered for item in shard], key=lambda item: item['index'])
                if [item['index'] for item in merged] != list(range(10000)):
                    raise ValueError('Final test predictions are duplicated or missing')
                metrics = {**summarize_rating_predictions(merged), 'step': spec['step'], 'roles': spec['roles'],
                           'split': 'test', 'adapter_sha256': spec['adapter_sha256'],
                           'cache_manifest_sha256': config['cache_manifest_sha256'],
                           'elapsed_s': time.monotonic() - started, 'loading': loading}
                path = destination / 'predictions.jsonl'; temporary = path.with_suffix('.jsonl.tmp')
                with temporary.open('w') as handle:
                    for item in merged:
                        handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')
                temporary.replace(path)
                atomic_json(destination / 'metrics.json', metrics)
                atomic_json(destination / 'COMPLETE', {'n_questions': 10000, 'adapter_sha256': spec['adapter_sha256'],
                    'files_sha256': {name: sha256_file(destination / name) for name in ('metrics.json', 'predictions.jsonl')}})
                summaries.append(metrics)
                print(json.dumps({'event': 'test_complete', 'step': spec['step'], 'accuracy': metrics['accuracy'],
                                  'macro_f1': metrics['macro_f1'], 'pearson_argmax': metrics['pearson_argmax'],
                                  'pearson_expected': metrics['pearson_expected']}), flush=True)
            del model
            gc.collect(); torch.cuda.empty_cache(); dist.barrier()
        if rank == 0:
            if final_test_checkpoints(run) != queue:
                raise ValueError('Final/best checkpoint selection changed during test evaluation')
            atomic_json(out / 'metrics.json', {'models': summaries, 'test_feedback_into_training': False,
                                              'selection_metric': 'validation_nll_only'})
            atomic_json(out / 'COMPLETE', {'finished_at': datetime.now().astimezone().isoformat(),
                                         'unique_models': len(summaries), 'requested_roles': ['final', 'best'],
                                         'metrics_sha256': sha256_file(out / 'metrics.json')})
        dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
