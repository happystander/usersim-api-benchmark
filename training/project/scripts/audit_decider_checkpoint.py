#!/usr/bin/env python3
"""CPU-only audit that every released v8 tensor is loaded, including tied output weights."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('data/models/decider_2b_v8'))
    parser.add_argument('--out', type=Path, default=Path('configs/decider_checkpoint_load_audit.json'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = json.loads((args.model / 'decider_config.json').read_text())
    if config.get('version') != 'v8' or config.get('base') != 'Qwen/Qwen3.5-2B-Base':
        raise ValueError('Expected the requested supervised Decider 2B v8 release')
    model, info = AutoModelForCausalLM.from_pretrained(
        str(args.model), dtype=torch.bfloat16, device_map='cpu',
        local_files_only=True, output_loading_info=True, attn_implementation='sdpa')
    bad = {k: sorted(map(str, v)) for k, v in info.items() if v}
    if bad:
        raise ValueError(f'Incomplete or mismatched weight loading: {bad}')
    state = model.state_dict()
    verified = []
    with safe_open(args.model / 'model.safetensors', framework='pt', device='cpu') as weights:
        for original in weights.keys():
            target = original.replace('model.language_model.', 'model.', 1)
            if target not in state or not torch.equal(state[target], weights.get_tensor(original)):
                raise ValueError(f'Released tensor did not load exactly: {original} -> {target}')
            verified.append(target)
    if state['lm_head.weight'].data_ptr() != state['model.embed_tokens.weight'].data_ptr():
        raise ValueError('The released model requires tied input/output embeddings')
    if set(state) - set(verified) != {'lm_head.weight'}:
        raise ValueError('Unexpected unverified parameters')
    if torch.cuda.is_initialized():
        raise ValueError('CPU audit unexpectedly initialized CUDA')
    path = args.model / 'model.safetensors'
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(block)
    result = {'passed': True, 'model': str(args.model.resolve()), 'release_version': 'v8',
              'model_sha256': digest.hexdigest(), 'verified_tensor_count': len(verified),
              'parameters': sum(p.numel() for p in model.parameters()),
              'dtype': str(next(model.parameters()).dtype),
              'all_released_tensors_exact': True, 'tied_output_embedding': True,
              'missing_keys': [], 'unexpected_keys': [], 'mismatched_keys': [], 'device': 'cpu'}
    args.out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
