"""Variable-K provenance and exact KL objective for independent domain RL v4."""
from __future__ import annotations

from collections import Counter
import random
import numpy as np
import torch

from .sidreasoner_domain_rl import capture_cpu_rng, restore_cpu_rng, state_digest, validate_cursor
from .sidreasoner_domain_rl_kl import STAT_NAMES, audit_frozen_reference, exact_reward_kl_loss

K_MIN, K_MAX = 8, 14
K_POLICY = 'per_example_K_seeded_uniform'
DATA_SCHEMA = 'sidreasoner_domain_rl_var_k_native_v4'


def verify_variable_k_metadata(manifest, nopts, golds, labels=None):
    """Check the real option/gold arrays, instead of trusting a manifest claim."""
    nopts, golds = np.asarray(nopts), np.asarray(golds)
    n = manifest.get('n_questions')
    if (manifest.get('schema') != DATA_SCHEMA or manifest.get('candidate_k_range') != [K_MIN, K_MAX]
            or type(n) is not int or n < 7 or nopts.shape != (n,) or golds.shape != (n,)
            or not np.issubdtype(nopts.dtype, np.integer) or not np.issubdtype(golds.dtype, np.integer)
            or not np.all((nopts >= K_MIN) & (nopts <= K_MAX))
            or not np.all((golds >= 0) & (golds < nopts))):
        raise ValueError('Expected the complete variable-K cache with K in [8,14] and valid per-row golds')
    counts = {str(k): int(np.count_nonzero(nopts == k)) for k in range(K_MIN, K_MAX + 1)}
    if any(count == 0 for count in counts.values()) or manifest.get('k_counts') != counts:
        raise ValueError('K-count provenance differs from the actual cached option counts')
    if labels is not None:
        if len(labels) != n or any(row.get('n_options') != int(nopts[index])
                or row.get('correct_index') != int(golds[index]) for index, row in enumerate(labels)):
            raise ValueError('Per-example option/gold metadata differs from the variable-K native arrays')
    return counts


def cpu_resume_smoke():
    """Actual optimizer replay on a single mixed batch containing every K=8..14."""
    import io
    random.seed(917); np.random.seed(917); torch.manual_seed(917)
    counts = torch.arange(K_MIN, K_MAX + 1)
    parameter = torch.nn.Parameter(torch.randn(7, 255))
    reference = parameter.detach().clone(); reference_hash = state_digest(reference)
    optimizer = torch.optim.AdamW([parameter], lr=.003, betas=(.9, .95), weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(.1, 1. - step / 10))
    gold = torch.arange(7)
    def update(p, opt, sched):
        noise = torch.randn_like(p) * .01 + float(np.random.random() + random.random()) * .01
        opt.zero_grad(set_to_none=True)
        loss, _ = exact_reward_kl_loss(p + noise, gold, counts, reference)
        loss.backward(); opt.step(); sched.step()
        return float(loss.detach())
    update(parameter, optimizer, scheduler)
    saved = {'parameter': parameter.detach().clone(), 'optimizer': optimizer.state_dict(),
             'scheduler': scheduler.state_dict(), 'rng': capture_cpu_rng()}
    stream = io.BytesIO(); torch.save(saved, stream); stream.seek(0)
    expected_loss = update(parameter, optimizer, scheduler)
    expected = state_digest({'parameter': parameter.detach(), 'optimizer': optimizer.state_dict(),
                             'scheduler': scheduler.state_dict(), 'rng': capture_cpu_rng()})
    state = torch.load(stream, map_location='cpu', weights_only=False)
    resumed = torch.nn.Parameter(state['parameter'].clone())
    opt = torch.optim.AdamW([resumed], lr=.003, betas=(.9, .95), weight_decay=0.)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: max(.1, 1. - step / 10))
    opt.load_state_dict(state['optimizer']); sched.load_state_dict(state['scheduler']); restore_cpu_rng(state['rng'])
    actual_loss = update(resumed, opt, sched)
    actual = state_digest({'parameter': resumed.detach(), 'optimizer': opt.state_dict(),
                           'scheduler': sched.state_dict(), 'rng': capture_cpu_rng()})
    if expected_loss != actual_loss or expected != actual or state_digest(reference) != reference_hash:
        raise ValueError('Variable-K KL optimizer/scheduler/RNG replay or fixed-reference identity failed')
    return {'status': 'PASS', 'candidate_k_range': [K_MIN, K_MAX], 'all_k_in_one_joint_batch': True,
            'native_head_width': 255, 'objective': '.8*(1-pGT)+.2*CE+.001*KL(policy||SFT4375)',
            'optimizer': 'actual torch AdamW', 'gradient': 'actual backward',
            'serialized_state': True, 'reference_unchanged': True,
            'rng_streams': ['python', 'numpy', 'torch'], 'next_update_bitwise_equal': True,
            'state_sha256': actual, 'next_loss': actual_loss}
