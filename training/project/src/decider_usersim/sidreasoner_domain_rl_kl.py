"""Exact expected reward, CE and fixed-SFT forward KL for author-split RL v3."""
from __future__ import annotations

import random
import numpy as np
import torch

from .sidreasoner_domain_rl import (
    STAT_NAMES as BASE_STAT_NAMES, capture_cpu_rng, exact_reward_loss,
    restore_cpu_rng, state_digest, validate_cursor,
)

STAT_NAMES = BASE_STAT_NAMES + ('kl', 'weighted_kl_loss', 'reference_p_gt',
    'reference_agreement', 'reference_entropy', 'reward_gain_vs_reference')


def exact_reward_kl_loss(logits, golds, nopts, reference_logits):
    """Mean .8*(1-pGT)+.2*CE+.001*KL(p||fixed SFT), at temperature one.

    Each question has one normalized categorical distribution over its valid
    options. Reference tensors are detached even if a caller passed a tensor
    requiring gradients. Invalid head positions never participate in the KL.
    """
    base_loss, stats = exact_reward_loss(logits, golds, nopts)
    if reference_logits.shape != logits.shape or reference_logits.device != logits.device:
        raise ValueError('Reference logits must match the native policy option-head shape/device')
    valid = torch.arange(logits.shape[-1], device=logits.device)[None, :] < nopts[:, None]
    policy = logits.float().masked_fill(~valid, float('-inf'))
    reference = reference_logits.detach().float().masked_fill(~valid, float('-inf'))
    if not bool(torch.isfinite(reference[valid]).all()):
        raise FloatingPointError('Nonfinite fixed reference logits')
    log_p = torch.log_softmax(policy, dim=-1)
    log_q = torch.log_softmax(reference, dim=-1)
    p, q = log_p.exp(), log_q.exp()
    # Mask before subtraction/multiplication, so -inf - -inf and 0 * -inf
    # cannot produce NaNs in either the forward pass or the policy gradient.
    safe_log_p, safe_log_q = log_p.masked_fill(~valid, 0.), log_q.masked_fill(~valid, 0.)
    kl = (p * (safe_log_p - safe_log_q)).sum(-1)
    if not bool(torch.isfinite(kl).all()) or bool((kl < -2e-5).any()):
        raise FloatingPointError('Invalid fixed-reference forward KL')
    # FP32 cancellation can put a mathematically zero KL a few ulps below zero.
    kl = kl.clamp_min(0.)
    reference_p_gt = q.gather(1, golds[:, None]).squeeze(1)
    reference_entropy = -(q * safe_log_q).sum(-1)
    stats['kl'] = kl.detach()
    stats['weighted_kl_loss'] = (.001 * kl).detach()
    stats['reference_p_gt'] = reference_p_gt.detach()
    stats['reference_agreement'] = (policy.argmax(-1) == reference.argmax(-1)).float().detach()
    stats['reference_entropy'] = reference_entropy.detach()
    stats['reward_gain_vs_reference'] = (stats['p_gt'] - reference_p_gt).detach()
    stats['loss'] = stats['loss'] + stats['weighted_kl_loss']
    return base_loss + .001 * kl.mean(), stats


def audit_frozen_reference(model):
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    gradients = [name for name, parameter in model.named_parameters() if parameter.grad is not None]
    if trainable or gradients or any(module.training for module in model.modules()):
        raise ValueError('Reference must stay eval, fully frozen and without gradient tensors')
    return {'reference_frozen': True, 'reference_training': False,
            'reference_trainable_tensors': 0, 'reference_gradient_tensors': 0}


def cpu_resume_smoke():
    """Real KL optimizer replay and immutable reference proof, without CUDA."""
    import io
    random.seed(917); np.random.seed(917); torch.manual_seed(917)
    parameter = torch.nn.Parameter(torch.randn(5, 10))
    reference = parameter.detach().clone()
    reference_hash = state_digest(reference)
    optimizer = torch.optim.AdamW([parameter], lr=.003, betas=(.9, .95), weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(.1, 1. - step / 10))
    gold = torch.arange(5); counts = torch.full((5,), 10)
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
        raise ValueError('KL CPU optimizer/scheduler/RNG replay or fixed-reference identity failed')
    return {'status': 'PASS', 'objective': '.8*(1-pGT)+.2*CE+.001*KL(policy||SFT4375)',
            'optimizer': 'actual torch AdamW', 'gradient': 'actual backward',
            'serialized_state': True, 'reference_unchanged': True,
            'rng_streams': ['python', 'numpy', 'torch'], 'next_update_bitwise_equal': True,
            'state_sha256': actual, 'next_loss': actual_loss}
