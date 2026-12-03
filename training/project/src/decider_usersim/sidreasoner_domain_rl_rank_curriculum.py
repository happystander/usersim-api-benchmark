"""Three-epoch A/B/C rank curriculum with exact frozen-reference KL.

The categorical objective and natural/injected weighting stay fixed. Immutable
epoch caches progressively remove rank hints while preserving every query.
"""
from __future__ import annotations

import math
import random
import numpy as np
import torch

from .sidreasoner_domain_rl import (
    capture_cpu_rng, restore_cpu_rng, validate_cursor as _validate_cursor,
)
from .sidreasoner_domain_rl_kl import STAT_NAMES, audit_frozen_reference, exact_reward_kl_loss
from .sidreasoner_domain_rl_var_k import (
    K_MIN, K_MAX, K_POLICY, state_digest,
    verify_variable_k_metadata as _verify_variable_k_metadata,
)

DATA_SCHEMA = 'sidreasoner_domain_rl_rank_curriculum_train_v1'
CURRICULUM_SCHEDULE = {
    '1': {'A': .8, 'B': .1, 'C': .1},
    '2': {'A': .4, 'B': .3, 'C': .3},
    '3': {'A': 0., 'B': .3, 'C': .7},
}
MODES = ('A', 'B', 'C')
RANK_PROVENANCE = {
    'rendered_retrieval_ranks': True,
    'rendered_retrieval_scores': False,
    'rank_hint_template': ' | TIGER retrieval rank: {rank} of {k}',
    'rank_signal_source': 'selected_tiger_full_vocab_sid_plus_eos_teacher_forcing_within_current_candidate_pool',
    'rank_signal_gt_blind': True,
    'candidate_pool_shuffle_unchanged': True,
    'rank_hint_gt_blind': True,
}
OBJECTIVE_REVISION = 'rank_full_train_natural1_injected0p1_v1'
CURRICULUM_REVISION = 'rank_hint_abc_curriculum_v1'
SAMPLE_WEIGHTING = {
    'natural': 1.0, 'injected': 0.1,
    'normalization': 'sum_weights_per_global_optimizer_batch',
    'applies_to': ['expected_reward_loss', 'ce', 'kl'],
    'assignment': 'sealed_training_label_gt_injected',
}


def sample_weights_from_labels(labels, natural_weight=1.0, injected_weight=0.1):
    """Use only the sealed bool flag; scores, ranks and positions never assign weights."""
    if (not labels or any(type(row.get('gt_injected')) is not bool for row in labels)
            or not math.isfinite(natural_weight) or not math.isfinite(injected_weight)
            or min(natural_weight, injected_weight) <= 0):
        raise ValueError('Positive finite sample weights require a sealed boolean gt_injected for every row')
    return np.asarray([injected_weight if row['gt_injected'] else natural_weight
                       for row in labels], dtype=np.float64)


def sample_weight_summary(labels, natural_weight=1.0, injected_weight=0.1):
    weights = sample_weights_from_labels(labels, natural_weight, injected_weight)
    injected = sum(row['gt_injected'] for row in labels)
    counts = {'natural': len(labels) - injected, 'injected': injected}
    mass = {'natural': counts['natural'] * natural_weight, 'injected': injected * injected_weight}
    total = float(weights.sum())
    return {'n_questions': len(labels), 'counts': counts, 'weight_sum': total,
            'weight_mass': mass, 'weight_fractions': {key: value / total for key, value in mass.items()},
            'effective_sample_size': total ** 2 / float(np.square(weights).sum())}


def weighted_exact_reward_kl_loss(logits, golds, nopts, reference_logits,
                                  sample_weights, global_weight_sum=None):
    """Return this microbatch's objective numerator / the GLOBAL update weight sum.

    Summing these differentiable losses over every microbatch gives exactly
    sum_i w_i[.8(1-pGT_i)+.2CE_i+.001KL_i] / sum_i w_i. When a caller omits
    global_weight_sum, the supplied tensors are treated as one complete update.
    Returned per-example metrics stay raw so logging can report both reductions.
    """
    # The shared verifier supplies the same option validity checks and raw stats.
    plain_loss, stats = exact_reward_kl_loss(logits, golds, nopts, reference_logits)
    weights = torch.as_tensor(sample_weights, dtype=torch.float32, device=logits.device).detach()
    if weights.shape != golds.shape or not bool(torch.isfinite(weights).all()) or bool((weights <= 0).any()):
        raise ValueError('Expected one positive finite fixed sample weight per question')
    denominator = weights.sum() if global_weight_sum is None else torch.as_tensor(
        global_weight_sum, dtype=torch.float32, device=logits.device).detach()
    if (denominator.ndim or not bool(torch.isfinite(denominator)) or float(denominator) <= 0
            or float(denominator) + 1e-5 < float(weights.sum())):
        raise ValueError('Global optimizer weight sum must include this complete microbatch')
    # Preserve the original objective's exact reduction when every row is unit
    # weighted, while allowing its numerator to accumulate over microbatches.
    if bool((weights == 1).all()):
        return plain_loss * (len(golds) / denominator), stats
    valid = torch.arange(logits.shape[-1], device=logits.device)[None, :] < nopts[:, None]
    log_p = logits.float().masked_fill(~valid, float('-inf')).log_softmax(-1)
    log_q = reference_logits.detach().float().masked_fill(~valid, float('-inf')).log_softmax(-1)
    log_gt = log_p.gather(1, golds[:, None]).squeeze(1)
    safe_p, safe_q = log_p.masked_fill(~valid, 0.), log_q.masked_fill(~valid, 0.)
    kl = (log_p.exp() * (safe_p - safe_q)).sum(-1).clamp_min(0.)
    objective = .8 * (1 - log_gt.exp()) + .2 * (-log_gt) + .001 * kl
    return (weights * objective).sum() / denominator, stats


def validate_cursor(progress, size, batch_size):
    """Exact complete-three-epoch cursor; rejects a fourth or partial endpoint."""
    return _validate_cursor(progress, size, batch_size, epochs=3)


def verify_variable_k_metadata(manifest, nopts, golds, labels=None):
    if manifest.get('schema') != DATA_SCHEMA or any(
            manifest.get(key) != value for key, value in RANK_PROVENANCE.items()):
        raise ValueError('Expected curriculum cache with true GT-blind TIGER ranks')
    epoch = manifest.get('curriculum_epoch')
    if type(epoch) is not int or str(epoch) not in CURRICULUM_SCHEDULE or (
            manifest.get('curriculum_ratios') != CURRICULUM_SCHEDULE[str(epoch)]):
        raise ValueError('Curriculum epoch or A/B/C schedule differs from the user recipe')
    counts = manifest.get('mode_counts')
    if (not isinstance(counts, dict) or set(counts) != set(MODES)
            or any(type(value) is not int or value < 0 for value in counts.values())
            or sum(counts.values()) != manifest.get('n_questions')
            or any(abs(counts[key] - manifest['n_questions'] * ratio) > 1.01
                   for key, ratio in CURRICULUM_SCHEDULE[str(epoch)].items())):
        raise ValueError('Curriculum mode counts do not match the complete epoch schedule')
    if labels is not None:
        from collections import Counter
        observed = Counter()
        for index, row in enumerate(labels):
            mode, mask = row.get('rank_hint_mode'), row.get('rank_hint_mask')
            if (mode not in MODES or row.get('curriculum_epoch') != epoch
                    or not isinstance(mask, list) or len(mask) != int(nopts[index])
                    or any(type(value) is not bool for value in mask)
                    or (mode == 'A' and not all(mask)) or (mode == 'C' and any(mask))):
                raise ValueError('Curriculum mode, fixed epoch or candidate-level rank mask changed')
            observed[mode] += 1
        if any(observed[mode] != counts[mode] for mode in MODES):
            raise ValueError('Curriculum mode counts differ from the sealed labels')
    # Reuse the array cardinality verifier, without weakening this revision's
    # independent schema/rank checks or mutating the caller's sealed manifest.
    legacy = {**manifest, 'schema': 'sidreasoner_domain_rl_var_k_native_v4'}
    return _verify_variable_k_metadata(legacy, nopts, golds, labels)


def group_metric_summaries(raw_sums, weighted_sums, counts, weight_sums, denominator):
    """Keep prompt-mode effects separate from natural/injected sample weighting.

    Arrays have axes A/B/C, natural/injected, statistic. Empty groups use None
    means rather than misleading zeros. Contributions always use the same
    global optimizer-batch denominator as the differentiable objective.
    """
    raw_sums, weighted_sums = np.asarray(raw_sums), np.asarray(weighted_sums)
    counts, weight_sums = np.asarray(counts), np.asarray(weight_sums)
    if (raw_sums.shape != (3, 2, len(STAT_NAMES)) or weighted_sums.shape != raw_sums.shape
            or counts.shape != (3, 2) or weight_sums.shape != counts.shape
            or denominator <= 0 or not np.isclose(weight_sums.sum(), denominator, atol=1e-5)):
        raise ValueError('Group statistics must describe the same complete optimizer batch')
    def summary(raw, weighted, count, mass):
        count, mass = int(count), float(mass)
        return {'questions': count, 'weight_sum': mass, 'effective_contribution': mass / denominator,
                'unweighted_mean': {name: float(raw[j] / count) if count else None
                                    for j, name in enumerate(STAT_NAMES)},
                'weighted_mean': {name: float(weighted[j] / mass) if mass else None
                                  for j, name in enumerate(STAT_NAMES)},
                'weighted_contribution': {name: float(weighted[j] / denominator) if count else None
                                          for j, name in enumerate(STAT_NAMES)}}
    cross = {mode: {source: summary(raw_sums[i, j], weighted_sums[i, j], counts[i, j], weight_sums[i, j])
                    for j, source in enumerate(('natural', 'injected'))} for i, mode in enumerate(MODES)}
    modes = {mode: summary(raw_sums[i].sum(0), weighted_sums[i].sum(0), counts[i].sum(), weight_sums[i].sum())
             for i, mode in enumerate(MODES)}
    sources = {source: summary(raw_sums[:, j].sum(0), weighted_sums[:, j].sum(0),
                              counts[:, j].sum(), weight_sums[:, j].sum())
               for j, source in enumerate(('natural', 'injected'))}
    for j, source in enumerate(('natural', 'injected')):
        sources[source]['sample_weight'] = (1., .1)[j]
        for mode in MODES:
            cross[mode][source]['sample_weight'] = (1., .1)[j]
    return {'mode_groups': modes, 'source_groups': sources, 'mode_source_groups': cross}


def paired_policy_reference_logits(policy, reference, batch, *, device_type='cuda'):
    """The frozen reference sees the exact same already-masked prompt tensors."""
    from contextlib import nullcontext
    def precision():
        return torch.autocast('cuda', dtype=torch.bfloat16) if device_type == 'cuda' else nullcontext()
    with torch.no_grad(), precision():
        reference_logits = reference(batch)
    if reference_logits.requires_grad:
        raise ValueError('Fixed-reference forward unexpectedly built an autograd graph')
    with precision():
        logits = policy(batch)
    return logits, reference_logits


def cpu_resume_smoke():
    """Actually replay weighted KL/AdamW with every K and all three CPU RNGs."""
    import io
    random.seed(917); np.random.seed(917); torch.manual_seed(917)
    counts = torch.arange(K_MIN, K_MAX + 1); gold = counts - 1
    weights = torch.tensor([1., .1, 1., .1, 1., .1, 1.])
    parameter = torch.nn.Parameter(torch.randn(7, 255))
    reference = parameter.detach().clone(); reference_hash = state_digest(reference)
    optimizer = torch.optim.AdamW([parameter], lr=.003, betas=(.9, .95), weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(.1, 1. - step / 10))
    def update(p, opt, sched):
        noise = torch.randn_like(p) * .01 + float(np.random.random() + random.random()) * .01
        opt.zero_grad(set_to_none=True)
        loss, _ = weighted_exact_reward_kl_loss(p + noise, gold, counts, reference, weights)
        loss.backward(); opt.step(); sched.step()
        return float(loss.detach())
    update(parameter, optimizer, scheduler)
    stream = io.BytesIO()
    torch.save({'parameter': parameter.detach().clone(), 'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(), 'rng': capture_cpu_rng()}, stream); stream.seek(0)
    expected_loss = update(parameter, optimizer, scheduler)
    expected = state_digest({'parameter': parameter.detach(), 'optimizer': optimizer.state_dict(),
                             'scheduler': scheduler.state_dict(), 'rng': capture_cpu_rng()})
    saved = torch.load(stream, map_location='cpu', weights_only=False)
    resumed = torch.nn.Parameter(saved['parameter'].clone())
    opt = torch.optim.AdamW([resumed], lr=.003, betas=(.9, .95), weight_decay=0.)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: max(.1, 1. - step / 10))
    opt.load_state_dict(saved['optimizer']); sched.load_state_dict(saved['scheduler']); restore_cpu_rng(saved['rng'])
    actual_loss = update(resumed, opt, sched)
    actual = state_digest({'parameter': resumed.detach(), 'optimizer': opt.state_dict(),
                           'scheduler': sched.state_dict(), 'rng': capture_cpu_rng()})
    if expected_loss != actual_loss or expected != actual or state_digest(reference) != reference_hash:
        raise ValueError('Weighted KL optimizer/scheduler/RNG replay or fixed-reference identity failed')
    return {'status': 'PASS', 'epochs': 3, 'rank_provenance': RANK_PROVENANCE,
            'curriculum_revision': CURRICULUM_REVISION, 'curriculum_schedule': CURRICULUM_SCHEDULE,
            'objective_revision': OBJECTIVE_REVISION, 'sample_weighting': SAMPLE_WEIGHTING,
            'candidate_k_range': [K_MIN, K_MAX], 'all_k_in_one_joint_batch': True,
            'native_head_width': 255, 'optimizer': 'actual torch AdamW', 'gradient': 'actual backward',
            'serialized_state': True, 'reference_unchanged': True,
            'rng_streams': ['python', 'numpy', 'torch'], 'next_update_bitwise_equal': True,
            'state_sha256': actual, 'next_loss': actual_loss}
