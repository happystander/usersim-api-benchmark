#!/usr/bin/env python3
"""Measure real longest-context LoRA backward memory without changing weights."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import gc
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/decider'), str(ROOT / 'scripts')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--rows', type=int, nargs='+', default=[4, 8, 12, 16])
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise RuntimeError('This isolated memory probe uses physical GPU0 only')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for name in ['kev_gpu0_7.lock', 'decider_gpu5_6.lock']:
            lock = stack.enter_context((ROOT / 'logs/runs' / name).open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from run_decider_latest_rating_ood import require_free_gpus
        gpu_snapshot = require_free_gpus((0, 3, 6, 7))
        import numpy as np
        import torch
        from decider.model import collate
        from decider_usersim.data import TokenizedQuestions
        from decider_usersim.runtime import load_decision_model, configure_gradient_checkpointing, atomic_json, sha256_file
        from decider_usersim.movielens_stage2 import verify_loaded_adapter
        adapter = ROOT / 'runs/decider2b_v8_lora_movielens32m_enriched_stage2_10k_gpu0_5_6_7_v1/checkpoints/step_00006250'
        if sha256_file(adapter / 'adapter_model.safetensors') != '4b78f64c67ccf18e80bef736a79c519e272c4272091fc39e36d1bf3894cf1377':
            raise RuntimeError('Stage2 final adapter changed')
        model, _ = load_decision_model(str(ROOT / 'data/models/decider_2b_v8'), str(adapter))
        verify_loaded_adapter(model, adapter)
        model.to('cuda'); configure_gradient_checkpointing(model, 'on'); model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.eval()
        dataset = TokenizedQuestions(ROOT / 'data/processed/decider_movielens32m_enriched_balanced100k_10k_v1', 'train')
        indices = np.argsort(dataset.lengths)[-max(args.rows):].tolist()
        items = [dataset[int(i)] for i in indices]
        total = torch.cuda.get_device_properties(0).total_memory
        results = []
        def measure(nrows):
            batch = collate(items[:nrows], model.tok.pad_token_id)
            batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(batch)[:, :10].float()
                logp = logits.log_softmax(-1); p = logp.exp()
                reward = 1 - (torch.arange(10, device='cuda')[None, :] - batch['golds'][:, None]).abs() / 9
                ce = -logp.gather(1, batch['golds'][:, None]).mean()
                loss = -.6 * (p * reward).sum(-1).mean() + .4 * ce
            loss.backward(); torch.cuda.synchronize()
            gradients = [p.grad for p in model.parameters() if p.requires_grad]
            if not all(g is not None and torch.isfinite(g).all() for g in gradients):
                raise RuntimeError('Invalid adapter gradients during memory probe')
            return {'rows': nrows, 'padded_tokens': batch['input_ids'].numel(),
                    'actual_min_length': min(len(x['ids']) for x in items[:nrows]),
                    'actual_max_length': max(len(x['ids']) for x in items[:nrows]),
                    'loss': float(loss.detach()), 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
        for nrows in args.rows:
            model.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(); start = time.monotonic()
            try:
                row = measure(nrows); row.update(status='PASS', elapsed_s=time.monotonic() - start)
            except torch.OutOfMemoryError:
                row = {'rows': nrows, 'status': 'OOM', 'elapsed_s': time.monotonic() - start}
            results.append(row)
            atomic_json(args.out, {'status': 'RUNNING', 'total_memory_bytes': total, 'gpu_snapshot': gpu_snapshot,
                                  'trials': results, 'source_sha256': sha256_file(__file__), 'weights_updated': False})
            print(json.dumps(row), flush=True)
            if row['status'] == 'OOM':
                break
        safe = [r for r in results if r['status'] == 'PASS' and r['peak_allocated_bytes'] < .9 * total]
        if not safe:
            raise RuntimeError('No candidate fits the 90% training-memory budget')
        chosen = safe[-1]
        atomic_json(args.out, {'status': 'PASS', 'total_memory_bytes': total, 'gpu_snapshot': gpu_snapshot,
                              'trials': results, 'recommended_micro_rows': chosen['rows'],
                              'recommended_global_batch': 4 * chosen['rows'],
                              'source_sha256': sha256_file(__file__), 'weights_updated': False,
                              'safety_note': 'Reserve remaining VRAM for optimizer state, DDP buffers and temporary allocations'})


if __name__ == '__main__':
    main()
