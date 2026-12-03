"""KuaiSAR runner for upstream Kev CE + LoRA/pointer, with DDP and resumable checkpoints."""
import argparse
import contextlib
import copy
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'vendor' / 'kev'))

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from kev.checkpoint import Checkpoint, Meta, write_meta
from kev.model import DecisionModel, load_tokenizer
from kev_usersim.runtime import (EncodedRequests, RequestFile, TrainingModel, atomic_json,
                                block_weight, capture_rng, epoch_order, exposure_groups,
                                question_blocks, restore_rng, sha256, validate_resume_config)
from laya_usersim.validation import summarize_records


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, help='Directory of exported Kev request JSONL files')
    parser.add_argument('--source-data', default='data/processed/kuaisar_temporal_v1')
    parser.add_argument('--run', required=True)
    parser.add_argument('--init-from', default='jaredpalmer/kev-0.8b')
    parser.add_argument('--base-local', default='', help='Optional exact local snapshot of the pinned base; metadata keeps upstream model id')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--question-microbatch', type=int, default=12)
    parser.add_argument('--accum-exposures', type=int, default=4)
    parser.add_argument('--max-len', type=int, default=8192)
    parser.add_argument('--dtype', choices=['bf16', 'fp32'], default='bf16')
    parser.add_argument('--weights-dtype', choices=['fp32', 'bf16'], default='fp32')
    parser.add_argument('--save-every', type=int, default=200)
    parser.add_argument('--eval-every', type=int, default=200)
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--eval-before-training', action='store_true')
    parser.add_argument('--eval-on-resume', action='store_true')
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--resume', default='')
    parser.add_argument('--bootstrap-repeats', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--max-updates', type=int, default=0)
    parser.add_argument('--train-example-limit', type=int, default=0)
    parser.add_argument('--eval-example-limit', type=int, default=0)
    args = parser.parse_args()
    if min(args.epochs, args.question_microbatch, args.accum_exposures, args.max_len, args.log_every) < 1:
        parser.error('Epochs, batch sizes, context and log interval must be positive')
    if min(args.save_every, args.eval_every, args.max_updates, args.train_example_limit, args.eval_example_limit, args.bootstrap_repeats) < 0:
        parser.error('Intervals and limits must be nonnegative')
    if args.lr <= 0 or args.weight_decay < 0:
        parser.error('Invalid optimizer parameters')
    if (args.max_updates or args.train_example_limit or args.eval_example_limit) and not args.smoke:
        parser.error('Limits are for explicitly marked --smoke runs only')
    return args


def reference_dataset(source, split, selected_train_events):
    source = Path(source)
    manifest = json.loads((source / 'manifest.json').read_text())
    schema = json.loads((source / 'schema.json').read_text())
    dataset = SimpleNamespace(keys=manifest['action_keys'], binary=schema['binary'],
                              targets=np.load(source / f'{split}_targets.npy', mmap_mode='r'),
                              arrays={name: np.load(source / f'{name}.npy', mmap_mode='r')
                                      for name in ('user_id', 'labels')})
    for question_id, key in enumerate(dataset.keys):
        labels = dataset.arrays['labels'][selected_train_events, question_id]
        classes = len(manifest['splits']['train']['labels'][key]['class_counts'])
        manifest['splits']['train']['labels'][key]['class_counts'] = np.bincount(
            labels[(labels >= 0) & (labels < classes)].astype(int), minlength=classes).tolist()
    return dataset, manifest


def main():
    args = parse_args()
    rank, world, local = (int(os.environ.get(key, fallback))
                          for key, fallback in [('RANK', 0), ('WORLD_SIZE', 1), ('LOCAL_RANK', 0)])
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    if world > 1:
        dist.init_process_group('nccl', timeout=timedelta(minutes=90), device_id=device)
    def barrier():
        if world > 1:
            dist.barrier()
    def broadcast(value):
        payload = [value]
        if world > 1:
            dist.broadcast_object_list(payload, src=0)
        return payload[0]
    out = Path(args.run).resolve()
    if rank == 0:
        if out.exists() and not args.resume:
            raise FileExistsError(f'Use a fresh run directory: {out}')
        out.mkdir(parents=True, exist_ok=True)
        (out / 'checkpoints').mkdir(exist_ok=True)
        (out / 'evaluations').mkdir(exist_ok=True)
    barrier()
    def event(name, **values):
        if rank == 0:
            record = {'event': name, 'time': time.time(), 'pid': os.getpid(), **values}
            print(json.dumps(record, allow_nan=False), flush=True)
            with (out / 'events.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(record, allow_nan=False) + '\n')
    torch.set_num_threads(2)
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data = Path(args.data).resolve()
    event('model_loading', init_from=args.init_from, rank_count=world)
    initial = Checkpoint(args.init_from)
    meta = copy.deepcopy(initial.meta)
    if meta.base != 'Qwen/Qwen3.5-0.8B-Base':
        raise ValueError(f'This run requires the user-selected Kev-0.8B, got {meta.base}')
    base = args.base_local or meta.base
    revision = None if args.base_local else meta.base_revision
    tokenizer = load_tokenizer(base, revision=revision)
    decision = DecisionModel(base, tokenizer, device, lora=meta.lora, revision=revision,
                             head_dim=meta.head_dim, option_isolation=meta.option_isolation,
                             special_embeddings=meta.special_embeddings,
                             dtype=torch.bfloat16 if args.weights_dtype == 'bf16' else torch.float32)
    initial.warm_start(decision, meta)
    decision.head.temperature = 1.0
    decision.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    decision.lm.config.use_cache = False
    meta.temperature = 1.0
    meta.weights_dtype = args.weights_dtype
    training_model = TrainingModel(decision)
    model = DistributedDataParallel(training_model, device_ids=[local], broadcast_buffers=False) if world > 1 else training_model
    training = EncodedRequests(RequestFile(data / 'train.jsonl', args.train_example_limit), tokenizer, args.max_len)
    validation = EncodedRequests(RequestFile(data / 'validation.jsonl', args.eval_example_limit), tokenizer, args.max_len)
    updates_per_epoch = math.ceil(len(training) / (world * args.accum_exposures))
    total_updates = args.epochs * updates_per_epoch
    config = {**vars(args), 'world_size': world, 'base': meta.base, 'base_revision': meta.base_revision,
              'dataset': 'KuaiSAR', 'method': 'Kev: frozen Qwen3.5 + released LoRA/pointer, upstream hard-label cross entropy',
              'train_exposures': len(training), 'validation_exposures': len(validation),
              'data_sha256': sha256(data / 'train.jsonl'), 'validation_sha256': sha256(data / 'validation.jsonl'),
              'source_manifest_sha256': sha256(Path(args.source_data) / 'manifest.json'),
              'init_adapter_sha256': sha256(initial.file('adapter_model.safetensors')),
              'init_head_sha256': sha256(initial.file('head.pt')), 'total_updates': total_updates,
              'effective_exposures_per_update': world * args.accum_exposures,
              'objective_weighting': 'Mean question CE within each exposure, then mean over global exposures; no padded duplicate exposure',
              'inference_temperature': 1.0, 'question_isolation': True, 'joint_behavior_model': False,
              'gradient_checkpointing': True, 'checkpoint_reentrant': False, 'attention_backend': 'sdpa',
              'evaluation_precision': f'{args.dtype} autocast; {args.weights_dtype} backbone; raw float32 logits',
              'baseline_train_prior': 'Fixed 10000 selected training exposures; Jeffreys pseudocount 0.5 per class',
              'replay_records': 0, 'synthetic_records': 0,
              'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'code_sha256': {'runner': sha256(__file__), 'runtime': sha256(ROOT / 'src/kev_usersim/runtime.py'),
                              'data': sha256(ROOT / 'src/kev_usersim/data.py')},
              'upstream_code_sha256': {name: sha256(ROOT / 'vendor/kev/kev' / name)
                                       for name in ['model.py', 'train.py', 'checkpoint.py']}}
    head_parameters = list(decision.head.parameters())
    head_ids = {id(parameter) for parameter in head_parameters}
    groups = [{'params': [parameter for parameter in decision.trainable_parameters() if id(parameter) not in head_ids], 'lr': args.lr},
              {'params': head_parameters, 'lr': args.lr}]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[args.lr, args.lr],
                                                   total_steps=total_updates, pct_start=0.1)
    progress = {'update': 0, 'epoch': 0, 'cursor': 0, 'exposures_seen': 0, 'questions_seen': 0,
                'best_nll': None, 'best_checkpoint': None}
    if args.resume:
        checkpoint = Path(args.resume).resolve()
        if not (checkpoint / 'COMPLETE').exists():
            raise ValueError('Refusing to resume an incomplete checkpoint')
        saved = torch.load(checkpoint / 'trainer_state.pt', map_location='cpu', weights_only=False)
        validate_resume_config(saved['config'], config)
        Checkpoint(checkpoint).warm_start(decision, meta)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        progress = saved['progress']
        restore_rng(saved['rng'][rank])
        best = None
        if rank == 0 and (out / 'best_checkpoint.json').exists():
            best = json.loads((out / 'best_checkpoint.json').read_text())
        best = broadcast(best)
        if best is not None:
            if best['update'] <= progress['update']:
                progress.update(best_nll=best['nll'], best_checkpoint=best['path'])
            elif rank == 0 and not args.eval_only:
                (out / 'best_checkpoint.json').rename(out / f'best_checkpoint.json.future_{time.time_ns()}')
        if rank == 0 and not args.eval_only:
            for marker in ['STOPPED.json', 'FINISHED.json']:
                if (out / marker).exists():
                    (out / marker).rename(out / f'{marker}.resumed_{time.time_ns()}')
        event('resumed', checkpoint=str(checkpoint), **progress)
    if rank == 0:
        if not (out / 'run_config.json').exists():
            atomic_json(out / 'run_config.json', config)
        atomic_json(out / 'active_config.json', config)
    event('start', **progress, total_updates=total_updates, train_exposures=len(training), validation_exposures=len(validation),
          trainable_parameters=sum(parameter.numel() for parameter in decision.trainable_parameters()))
    def autocast():
        return torch.autocast('cuda', dtype=torch.bfloat16) if args.dtype == 'bf16' else contextlib.nullcontext()

    def save_checkpoint():
        destination = out / 'checkpoints' / f"step_{progress['update']:07d}"
        rngs = [None] * world if rank == 0 else None
        local_rng = capture_rng()
        if world > 1:
            dist.gather_object(local_rng, rngs, dst=0)
        else:
            rngs = [local_rng]
        if rank == 0 and not (destination / 'COMPLETE').exists():
            staging = destination.with_name(destination.name + '.incomplete')
            staging.mkdir(exist_ok=True)
            decision.lm.save_pretrained(staging)
            checkpoint_meta = copy.deepcopy(meta)
            checkpoint_meta.head = {key: tensor.detach().cpu() for key, tensor in decision.head.state_dict().items()}
            checkpoint_meta.extra = {'args': vars(args), 'init_source': args.init_from, 'training_step': progress['update'],
                                     'dataset': 'KuaiSAR', 'max_len': args.max_len, 'probabilities': 'raw temperature 1'}
            write_meta(staging, checkpoint_meta)
            tokenizer.save_pretrained(staging)
            torch.save({'config': config, 'progress': dict(progress), 'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(), 'rng': rngs}, staging / 'trainer_state.pt')
            atomic_json(staging / 'progress.json', progress)
            (staging / 'COMPLETE').write_text('complete\n', encoding='utf-8')
            staging.rename(destination)
            atomic_json(out / 'latest_checkpoint.json', {'path': str(destination), **progress})
            event('checkpoint_saved', checkpoint=str(destination), **progress)
        barrier()
        return str(destination)

    def evaluate(stage='validation'):
        before_rng = capture_rng()
        decision.eval()
        decision.head.temperature = 1.0
        started = time.monotonic()
        rows = []
        event('evaluation_start', split='validation', stage=stage, update=progress['update'], exposures=len(validation))
        with torch.inference_mode():
            for done, index in enumerate(range(rank, len(validation), world), 1):
                encoded = validation[index]
                info = encoded['metadata']
                for block in question_blocks(encoded, args.question_microbatch):
                    with autocast():
                        logits = decision(block)
                    for question_id, question, vector in zip(block['question_ids'], block['questions'], logits):
                        vector = vector.float()
                        probability = vector.softmax(-1)
                        if not torch.isfinite(vector).all() or not torch.isfinite(probability).all():
                            raise ValueError('Non-finite evaluation logits/probabilities')
                        rows.append({'example_index': int(info['example_index']), 'event_id': int(info['event_id']),
                                     'user_id': int(info['user_id']), 'question_id': int(question_id),
                                     'question_key': question['qid'], 'label': int(question['label']),
                                     'qtype': {'choice': 0, 'score': 1, 'noul': 2}[question['qtype']],
                                     'logits': vector.cpu().tolist(), 'probabilities': probability.cpu().tolist()})
                if done == 1 or done % 50 == 0:
                    event('evaluation_progress', update=progress['update'], rank0_exposures=done,
                          rank0_total=math.ceil(len(validation) / world), elapsed_s=time.monotonic() - started)
        gathered = [None] * world if rank == 0 else None
        if world > 1:
            dist.gather_object(rows, gathered, dst=0)
        else:
            gathered = [rows]
        metrics = None
        if rank == 0:
            rows = sorted([row for part in gathered for row in part], key=lambda row: (row['example_index'], row['question_id']))
            identities = {(row['event_id'], row['question_id']) for row in rows}
            if len(identities) != len(rows):
                raise ValueError('Duplicate evaluation exposure/question')
            selected_train_events = np.load(data / 'train_event_ids.npy')
            dataset, manifest = reference_dataset(args.source_data, 'validation', selected_train_events)
            for row in rows:
                event_id = int(dataset.targets[row['example_index'], 0])
                if event_id != row['event_id'] or int(dataset.arrays['labels'][event_id, row['question_id']]) != row['label']:
                    raise ValueError('Evaluation source labels/identity mismatch')
            metrics = summarize_records(rows, dataset, manifest, args.bootstrap_repeats, args.seed)
            nll = float(np.mean([-torch.log_softmax(torch.tensor(row['logits'], dtype=torch.float64), -1)[row['label']].item()
                                 for row in rows]))
            metrics.update({'split': 'validation', 'stage': stage, 'update': progress['update'], 'nll': nll,
                            'temperature': 1.0, 'precision': args.dtype, 'n_questions': len(rows),
                            'nll_definition': 'Mean negative log softmax of raw logits, all questions equally weighted; no probability clipping',
                            'baseline_prior_exposures': int(len(selected_train_events)),
                            'elapsed_s': time.monotonic() - started, 'model': 'Kev-0.8B', 'smoke': args.smoke})
            prefix = out / 'evaluations' / f"validation_step{progress['update']:07d}_{stage}"
            temporary = prefix.with_name(prefix.name + '_predictions.jsonl.tmp')
            with temporary.open('w', encoding='utf-8') as handle:
                for row in rows:
                    handle.write(json.dumps(row, allow_nan=False) + '\n')
            temporary.replace(prefix.with_name(prefix.name + '_predictions.jsonl'))
            atomic_json(prefix.with_suffix('.json'), metrics)
            with (out / 'eval_metrics.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(metrics, allow_nan=False) + '\n')
            event('evaluation_complete', update=progress['update'], nll=nll, **metrics['classification_summary'])
        metrics = broadcast(metrics)
        decision.train()
        restore_rng(before_rng)
        return metrics

    stop_signal = [False]
    def signal_stop(signum, frame):
        stop_signal[0] = True
    signal.signal(signal.SIGTERM, signal_stop)
    signal.signal(signal.SIGINT, signal_stop)
    def control():
        action = None
        if rank == 0:
            path = out / 'control.json'
            if path.exists():
                instruction = json.loads(path.read_text())
                action = instruction.get('action')
                if action not in ('stop', 'evaluate_stop', 'evaluate'):
                    raise ValueError('control.json action must be stop, evaluate_stop, or evaluate')
                path.rename(out / f'control_handled_{time.time_ns()}.json')
            if stop_signal[0]:
                action = 'stop'
        return broadcast(action)

    if args.eval_only or (args.eval_before_training and not args.resume) or (args.eval_on_resume and args.resume):
        evaluate('zero_shot' if progress['update'] == 0 else 'requested')
    if args.eval_only:
        if rank == 0:
            atomic_json(out / 'EVALUATION_FINISHED.json', progress)
        barrier()
        if world > 1:
            dist.destroy_process_group()
        return
    decision.train()
    started = time.monotonic()
    interval_loss = interval_exposures = interval_questions = 0
    last_evaluated = None
    finished = False
    for epoch in range(progress['epoch'], args.epochs):
        order = epoch_order(len(training), args.seed, epoch)
        cursor = progress['cursor'] if epoch == progress['epoch'] else 0
        for next_cursor, rank_indices, group_count in exposure_groups(order, world, args.accum_exposures, cursor):
            optimizer.zero_grad(set_to_none=True)
            local_indices = rank_indices[rank]
            dummy = not local_indices
            if dummy:
                local_indices = [order[0]]
            local_ce, local_questions = 0.0, 0
            for record_index, index in enumerate(local_indices):
                encoded = training[index]
                blocks = list(question_blocks(encoded, args.question_microbatch))
                count = len(encoded['questions'])
                weight = 0.0 if dummy else block_weight(count, group_count, world)
                record_ce = 0.0
                for block_index, block in enumerate(blocks):
                    sync = record_index == len(local_indices) - 1 and block_index == len(blocks) - 1
                    synchronization = contextlib.nullcontext() if world == 1 or sync else model.no_sync()
                    with synchronization:
                        with autocast():
                            loss = model(block)
                        if not torch.isfinite(loss):
                            raise ValueError('Non-finite upstream Kev cross entropy')
                        (loss * weight).backward()
                    record_ce += float(loss.detach()) / count
                if not dummy:
                    local_ce += record_ce
                    local_questions += count
            gradient_norm = torch.nn.utils.clip_grad_norm_(decision.trainable_parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            statistics = torch.tensor([local_ce, 0 if dummy else len(local_indices), local_questions], device=device, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(statistics)
            exposure_ce, exposures, questions = statistics.cpu().tolist()
            interval_loss += exposure_ce
            interval_exposures += int(exposures)
            interval_questions += int(questions)
            progress.update(update=progress['update'] + 1, epoch=epoch, cursor=next_cursor,
                            exposures_seen=progress['exposures_seen'] + int(exposures),
                            questions_seen=progress['questions_seen'] + int(questions))
            if next_cursor == len(training):
                progress.update(epoch=epoch + 1, cursor=0)
            if progress['update'] == 1 or progress['update'] % args.log_every == 0:
                event('train', **progress, ce=interval_loss / interval_exposures, logged_exposures=interval_exposures,
                      logged_questions=interval_questions, lr=scheduler.get_last_lr(), grad_norm=float(gradient_norm),
                      peak_memory_gib=torch.cuda.max_memory_allocated() / 1024 ** 3,
                      elapsed_s=time.monotonic() - started)
                if rank == 0:
                    with (out / 'train_metrics.jsonl').open('a', encoding='utf-8') as handle:
                        handle.write(json.dumps({**progress, 'ce': interval_loss / interval_exposures,
                                                 'lr': scheduler.get_last_lr(), 'elapsed_s': time.monotonic() - started}) + '\n')
                interval_loss = interval_exposures = interval_questions = 0
            action = control()
            epoch_end = next_cursor == len(training)
            smoke_end = bool(args.max_updates and progress['update'] >= args.max_updates)
            should_evaluate = action in ('evaluate', 'evaluate_stop') or epoch_end or smoke_end or bool(args.eval_every and progress['update'] % args.eval_every == 0)
            if should_evaluate:
                # Preserve every completed update even if a long evaluation is interrupted.
                save_checkpoint()
                result = evaluate('smoke' if args.smoke else 'validation')
                last_evaluated = progress['update']
                if progress['best_nll'] is None or result['nll'] < progress['best_nll']:
                    progress['best_nll'] = result['nll']
                    progress['best_checkpoint'] = str(out / 'checkpoints' / f"step_{progress['update']:07d}")
                    if rank == 0:
                        atomic_json(out / 'best_checkpoint.json', {'path': progress['best_checkpoint'],
                                                                 'nll': progress['best_nll'], 'update': progress['update']})
            if action or epoch_end or smoke_end or should_evaluate or bool(args.save_every and progress['update'] % args.save_every == 0):
                checkpoint = save_checkpoint()
            if action in ('stop', 'evaluate_stop'):
                if rank == 0:
                    atomic_json(out / 'STOPPED.json', {'action': action, 'checkpoint': checkpoint, **progress})
                event('stopped', action=action, checkpoint=checkpoint, **progress)
                finished = True
                break
            if smoke_end:
                finished = True
                break
        if finished:
            break
    if not (out / 'STOPPED.json').exists():
        checkpoint = save_checkpoint()
        if rank == 0:
            atomic_json(out / 'FINISHED.json', {'smoke': args.smoke, 'checkpoint': checkpoint, **progress})
        event('finished', smoke=args.smoke, checkpoint=checkpoint, **progress)
    barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
