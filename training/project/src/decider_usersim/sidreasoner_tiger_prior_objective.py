"""Exact KL-tilted targets and structured soft-target objectives for TIGER reranking.

This standalone module does not change any existing training objective. Targets,
rewards and reference predictions are frozen. The strict tilt solves the stated
KL-regularized reward problem. The decoupled construction instead projects a
chosen negative shape onto a prescribed GT mass; it is not, in general, the
same fixed ``r_j = +/- lambda * q_j`` reward family.
"""
from __future__ import annotations

import math

import torch


def _scalar(value, name, *, lower=None, upper=None, strict_lower=False,
            strict_upper=False):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a finite scalar') from exc
    if (not math.isfinite(value)
            or (lower is not None and (value <= lower if strict_lower else value < lower))
            or (upper is not None and (value >= upper if strict_upper else value > upper))):
        raise ValueError(f'{name} is outside its finite allowed range')
    return value


def _layout(values, golds, nopts):
    if not isinstance(values, torch.Tensor) or values.ndim != 2 or not values.shape[0]:
        raise ValueError('Expected a nonempty [questions, head_width] tensor')
    if not values.is_floating_point():
        raise ValueError('Logits and scores must be floating point')
    golds = torch.as_tensor(golds, device=values.device)
    nopts = torch.as_tensor(nopts, device=values.device)
    integer_types = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    if (golds.dtype not in integer_types or nopts.dtype not in integer_types
            or golds.shape != (values.shape[0],) or nopts.shape != golds.shape
            or bool((nopts < 2).any()) or bool((nopts > values.shape[1]).any())
            or bool((golds < 0).any()) or bool((golds >= nopts).any())):
        raise ValueError('Require integer GT indices and at least two valid options per row')
    golds, nopts = golds.long(), nopts.long()
    valid = torch.arange(values.shape[1], device=values.device)[None, :] < nopts[:, None]
    if not bool(torch.isfinite(values[valid]).all()):
        raise ValueError('All valid logits/scores must be finite; invalid head slots are ignored')
    return golds, valid


def _frozen_log_probs(values, valid, *, tau=1.):
    if (not isinstance(values, torch.Tensor) or values.shape != valid.shape
            or values.device != valid.device or not values.is_floating_point()
            or not bool(torch.isfinite(values[valid]).all())):
        raise ValueError('Frozen logits/scores must match the option mask and be finite on it')
    # Small option heads make float64 inexpensive and retain reliable adaptive
    # tilt bracketing when the reference puts vanishingly little mass on GT.
    safe = values.detach().double().masked_fill(~valid, 0.) / tau
    normalized = safe.masked_fill(~valid, -torch.inf).log_softmax(-1)
    if not bool(torch.isfinite(normalized[valid]).all()):
        raise ValueError('Finite logits/temperature overflowed normalization; rescale inputs')
    return normalized


def _output_dtype(values):
    return torch.float64 if values.dtype == torch.float64 else torch.float32


def _entropy(probability):
    return -(probability * probability.clamp_min(torch.finfo(probability.dtype).tiny).log()).sum(-1)


def _target_diagnostics(target, log_ref, golds, rho_i):
    log_target = target.clamp_min(torch.finfo(target.dtype).tiny).log()
    safe_ref = log_ref.masked_fill(~torch.isfinite(log_ref), 0.)
    return {
        'target_gt': target.gather(1, golds[:, None]).squeeze(1).detach(),
        'reference_gt': log_ref.gather(1, golds[:, None]).squeeze(1).exp().detach(),
        'rho_i': rho_i.detach(),
        'target_entropy': _entropy(target).detach(),
        'target_kl_reference': (target * (log_target - safe_ref)).sum(-1).clamp_min(0.).detach(),
    }


def tiger_rewards(tiger_scores, golds, nopts, *, direction='soft',
                  reward_scale=.5, tau=1.):
    """Build frozen GT=1, negative=+/-lambda*q rewards for strict tilting.

    ``direction`` is ``soft``, ``hard`` or ``zero_one``. Soft lambda is below
    one to guarantee a unique GT maximum, even if q rounds to one. Hard
    lambda may be any finite nonnegative value. Invalid slots become zero.
    """
    if direction not in ('soft', 'hard', 'zero_one'):
        raise ValueError('direction must be soft, hard or zero_one')
    reward_scale = _scalar(reward_scale, 'reward_scale', lower=0.,
                           upper=1. if direction == 'soft' else None,
                           strict_upper=direction == 'soft')
    tau = _scalar(tau, 'tau', lower=0., strict_lower=True)
    golds, valid = _layout(tiger_scores, golds, nopts)
    log_q = _frozen_log_probs(tiger_scores, valid, tau=tau)
    if direction == 'zero_one':
        rewards = torch.zeros_like(log_q)
    else:
        sign = 1. if direction == 'soft' else -1.
        rewards = sign * reward_scale * log_q.exp()
    rewards.scatter_(1, golds[:, None], 1.)
    return rewards.to(_output_dtype(tiger_scores)).detach()


def tilted_target(ref_logits, golds, nopts, rewards, rho=.7, *, iters=64,
                  initial_eta=1., max_expansions=128):
    """Return ``(target, valid_mask, diagnostics)`` for the strict KL-RL solution.

    ``target = softmax(log_ref + eta_i * rewards)`` and
    ``target[GT] = max(rho, p_ref[GT])``. The GT reward must be the unique
    maximum. Per-row upper bounds expand geometrically until they bracket the
    desired mass; a fixed eta cap such as 60 would silently miss some targets.
    No gradient flows into reference logits or rewards. Input heads may have
    arbitrary invalid slots, including NaN/inf. Valid slots must be finite.
    """
    rho = _scalar(rho, 'rho', lower=0., upper=1., strict_upper=True)
    initial_eta = _scalar(initial_eta, 'initial_eta', lower=0., strict_lower=True)
    if type(iters) is not int or iters < 1 or type(max_expansions) is not int or max_expansions < 1:
        raise ValueError('Bisection iterations and expansion count must be positive integers')
    golds, valid = _layout(ref_logits, golds, nopts)
    log_ref = _frozen_log_probs(ref_logits, valid)
    if (not isinstance(rewards, torch.Tensor) or rewards.shape != ref_logits.shape
            or rewards.device != ref_logits.device or not rewards.is_floating_point()
            or not bool(torch.isfinite(rewards[valid]).all())):
        raise ValueError('Rewards must match reference logits and be finite on valid options')
    reward = rewards.detach().double().masked_fill(~valid, 0.)
    gold_reward = reward.gather(1, golds[:, None])
    negatives = valid.clone().scatter(1, golds[:, None], False)
    if bool(((gold_reward <= reward) & negatives).any()):
        raise ValueError('GT reward must be the unique maximum for monotone eta calibration')
    # Center on GT: the largest increment is exactly zero, avoiding overflow
    # when rewards have an arbitrary common positive offset.
    delta = (reward - gold_reward).masked_fill(~valid, 0.)
    reference_gt = log_ref.gather(1, golds[:, None]).squeeze(1).exp()
    rho_i = reference_gt.clamp_min(rho)
    active = reference_gt < rho
    lo = torch.zeros_like(reference_gt)
    hi = torch.full_like(reference_gt, initial_eta)

    def mass(eta):
        return (log_ref + eta[:, None] * delta).log_softmax(-1).gather(
            1, golds[:, None]).squeeze(1).exp()

    for _ in range(max_expansions):
        need = active & (mass(hi) < rho_i)
        if not bool(need.any()):
            break
        hi = torch.where(need, hi * 2., hi)
        if not bool(torch.isfinite(hi).all()):
            raise ValueError('Adaptive eta overflow: reward gaps are too small to bracket safely')
    else:
        if bool((active & (mass(hi) < rho_i)).any()):
            raise ValueError('Could not bracket target GT mass; increase max_expansions or rescale rewards')
    for _ in range(iters):
        mid = lo + (hi - lo) * .5
        below = mass(mid) < rho_i
        lo = torch.where(active & below, mid, lo)
        hi = torch.where(active & ~below, mid, hi)
    eta = torch.where(active, hi, torch.zeros_like(hi))
    target64 = (log_ref + eta[:, None] * delta).softmax(-1)
    diagnostics = _target_diagnostics(target64, log_ref, golds, rho_i)
    diagnostics['eta'] = eta.detach()
    return target64.to(_output_dtype(ref_logits)).detach(), valid, diagnostics


def decoupled_target(ref_logits, tiger_scores, golds, nopts, rho=.7, *,
                     a=.3, gamma=0., tau=1.):
    """GT-mass-constrained soft/hard negative-shape projection, not strict tilt.

    On negatives, shape logits are
    ``(1-a)*log(p_ref) + a*log(q_T) - gamma*q_T``, where
    ``q_T=softmax(tiger_scores/tau)`` over all valid candidates. GT receives
    ``max(rho,p_ref_GT)``. ``a=gamma=0`` is the strict 0/1-reward tilt control.
    Explicit a=0/1 branches avoid endpoint ``0 * -inf`` arithmetic.
    """
    rho = _scalar(rho, 'rho', lower=0., upper=1., strict_upper=True)
    a = _scalar(a, 'a', lower=0., upper=1.)
    gamma = _scalar(gamma, 'gamma', lower=0.)
    tau = _scalar(tau, 'tau', lower=0., strict_lower=True)
    golds, valid = _layout(ref_logits, golds, nopts)
    log_ref = _frozen_log_probs(ref_logits, valid)
    log_q = _frozen_log_probs(tiger_scores, valid, tau=tau)
    rho_i = log_ref.gather(1, golds[:, None]).squeeze(1).exp().clamp_min(rho)
    if a == 0.:
        shape = log_ref.clone()
    elif a == 1.:
        shape = log_q.clone()
    else:
        shape = (1. - a) * log_ref + a * log_q
    if gamma:
        shape = shape - gamma * log_q.exp()
    shape = shape.masked_fill(~valid, -torch.inf).scatter(1, golds[:, None], -torch.inf)
    target64 = shape.softmax(-1) * (1. - rho_i[:, None])
    target64.scatter_(1, golds[:, None], rho_i[:, None])
    diagnostics = _target_diagnostics(target64, log_ref, golds, rho_i)
    diagnostics['tiger_entropy'] = _entropy(log_q.exp()).detach()
    return target64.to(_output_dtype(ref_logits)).detach(), valid, diagnostics


def uniform_target(ref_logits, golds, nopts, rho=.7, *, adaptive=True):
    """Uniform-negative smoothing control with EXACT GT mass rho or rho_i.

    ``adaptive=True`` matches the other constructors' per-row
    ``rho_i=max(rho,p_ref_GT)``. ``adaptive=False`` uses fixed rho. This is not
    torch's uniform-over-all-K smoothing convention, whose GT mass differs.
    """
    rho = _scalar(rho, 'rho', lower=0., upper=1.)
    if type(adaptive) is not bool:
        raise ValueError('adaptive must be a boolean')
    golds, valid = _layout(ref_logits, golds, nopts)
    log_ref = _frozen_log_probs(ref_logits, valid)
    reference_gt = log_ref.gather(1, golds[:, None]).squeeze(1).exp()
    rho_i = reference_gt.clamp_min(rho) if adaptive else torch.full_like(reference_gt, rho)
    target64 = valid.double() * ((1. - rho_i) / (valid.sum(-1) - 1))[:, None]
    target64.scatter_(1, golds[:, None], rho_i[:, None])
    return (target64.to(_output_dtype(ref_logits)).detach(), valid,
            _target_diagnostics(target64, log_ref, golds, rho_i))


def weighted_soft_target_loss(logits, target, golds, nopts, sample_weights, *,
                              reference_logits=None, global_weight_sum=None,
                              kl_weight=0.):
    """Return weighted soft CE (+ optional policy||reference KL) and row stats.

    Every microbatch in an optimizer update must use the SAME full-update
    ``global_weight_sum``; sum the returned losses, without dividing again by
    microbatch count. Omitting it treats this input as the complete update.
    Targets, reference predictions, weights and denominator are detached.
    Only valid option logits receive gradients. Stats are detached raw rows,
    allowing both raw and weight-normalized logging in the caller.
    """
    kl_weight = _scalar(kl_weight, 'kl_weight', lower=0.)
    golds, valid = _layout(logits, golds, nopts)
    dtype = _output_dtype(logits)
    if (not isinstance(target, torch.Tensor) or target.shape != logits.shape
            or target.device != logits.device or not target.is_floating_point()
            or not bool(torch.isfinite(target).all()) or bool((target < 0.).any())
            or bool((target[~valid] != 0.).any())
            or not torch.allclose(target.sum(-1), torch.ones_like(target.sum(-1)), atol=1e-6, rtol=1e-6)):
        raise ValueError('Targets must be nonnegative normalized distributions on valid options only')
    target = target.detach().to(dtype)
    weights = torch.as_tensor(sample_weights, device=logits.device, dtype=dtype).detach()
    if (weights.shape != golds.shape or not bool(torch.isfinite(weights).all())
            or bool((weights <= 0.).any())):
        raise ValueError('Require one positive finite fixed sample weight per question')
    denominator = (weights.sum() if global_weight_sum is None else
                   torch.as_tensor(global_weight_sum, device=logits.device, dtype=dtype).detach())
    if (denominator.ndim != 0 or not bool(torch.isfinite(denominator))
            or float(denominator) <= 0.
            or float(denominator) + max(1e-6, float(weights.sum()) * 1e-6) < float(weights.sum())):
        raise ValueError('global_weight_sum must include this complete microbatch')
    if kl_weight and reference_logits is None:
        raise ValueError('A positive kl_weight requires frozen reference logits')
    log_p = logits.to(dtype).masked_fill(~valid, -torch.inf).log_softmax(-1)
    safe_log_p = log_p.masked_fill(~valid, 0.)
    policy = log_p.exp()
    soft_ce = -(target * safe_log_p).sum(-1)
    target_entropy = _entropy(target)
    row_loss = soft_ce
    stats = {
        'soft_ce': soft_ce,
        'hard_ce': -log_p.gather(1, golds[:, None]).squeeze(1),
        'policy_gt': policy.gather(1, golds[:, None]).squeeze(1),
        'target_gt': target.gather(1, golds[:, None]).squeeze(1),
        'entropy': _entropy(policy),
        'target_entropy': target_entropy,
        'kl_target_policy': (soft_ce - target_entropy).clamp_min(0.),
        'accuracy': (policy.argmax(-1) == golds).to(dtype),
        'sample_weight': weights,
    }
    if reference_logits is not None:
        log_ref = _frozen_log_probs(reference_logits, valid).to(dtype).masked_fill(~valid, 0.)
        kl = (policy * (safe_log_p - log_ref)).sum(-1).clamp_min(0.)
        row_loss = row_loss + kl_weight * kl
        stats['kl_policy_reference'] = kl
        stats['kl_target_reference'] = (target * (
            target.clamp_min(torch.finfo(dtype).tiny).log() - log_ref)).sum(-1).clamp_min(0.)
    stats['loss'] = row_loss
    return (weights * row_loss).sum() / denominator, {key: value.detach() for key, value in stats.items()}
