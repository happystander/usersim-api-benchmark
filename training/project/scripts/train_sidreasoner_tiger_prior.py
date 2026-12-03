#!/usr/bin/env python3
"""Independent TIGER-prior KL-tilt experiment with sealed ABC curriculum.

Run one process on one visible GPU. Each domain starts from the same exact SFT
epoch-1 adapter and receives three shuffled, complete author training epochs.
Their A/B/C proportions are 80/10/10, 40/30/30 and 0/30/70 percent; B keeps each
candidate rank independently with probability 0.5. The frozen SFT reference sees
the same sealed prompt mask as the trainable policy on every update.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
import numpy as np
import torch
from decider_usersim.runtime import (
    LORA_TARGETS, StopRequest, atomic_json, audit_adapter_gradients, capture_rng,
    configure_gradient_checkpointing, epoch_order, global_batches, load_decision_model,
    lr_factor, microbatches, restore_rng, sha256_file, validate_item, write_training_state,
)
from decider_usersim.sidreasoner_domain_rl_rank_curriculum import (
    audit_frozen_reference, state_digest, validate_cursor,
    K_MIN, K_MAX, K_POLICY, RANK_PROVENANCE, verify_variable_k_metadata,
    SAMPLE_WEIGHTING, sample_weights_from_labels, sample_weight_summary,
    CURRICULUM_SCHEDULE, CURRICULUM_REVISION, MODES, paired_policy_reference_logits,
)

from decider_usersim.sidreasoner_tiger_prior_objective import (
    tilted_target, uniform_target, weighted_soft_target_loss, tiger_rewards,
)
from decider_usersim.sidreasoner_domain_rl_rank_curriculum import weighted_exact_reward_kl_loss as current_objective

STAT_NAMES = ('loss', 'reward_loss', 'expected_reward', 'p_gt', 'ce', 'accuracy',
    'entropy', 'normalized_entropy', 'mean_confidence', 'kl', 'weighted_kl_loss',
    'reference_p_gt', 'reference_entropy', 'reward_gain_vs_reference', 'soft_ce',
    'target_entropy', 'target_p_gt', 'target_kl_policy', 'target_kl_reference',
    'target_eta', 'tiger_entropy')

STAGE = 'sidreasoner_tiger_prior_abc_v1'
OBJECTIVE_REVISION = 'tiger_prior_adaptive_exact_kl_tilt_v1'
COUNTS = {'amazon_industrial': 36259, 'amazon_games': 49133, 'amazon_office': 38924}
ALIASES = {name.removeprefix('amazon_'): name for name in COUNTS}
INIT_PINS = {
    'COMPLETE': 'e4b94d5cdf17817fa96cbbc72f306d1ce3e2ba7710490daba93a2361fd9163eb',
    'adapter_model.safetensors': '74e66777775fc1b3c811a7564dc46b6481170b6c3075392576d78d5e473051be',
    'adapter_config.json': 'fa4ef396ebdc03806418d12b43237170db62de96cc0132ae7203a3d155fcf5ae',
    'run_config.json': '589d034f3f9ee6d1eac010f3f67aa51ce1642f69476a069433b227def28feac0',
    'progress.json': 'ee3569e423dbe602035377a8f4cacb9fed25433384cf364e5b33c932629b9c48',
}
LOCK_SHA256 = '33b453196eed17986681c5112e20d3cf42e7494307505fcc8e21067c5ff79678'
SOURCES = ('scripts/train_sidreasoner_tiger_prior.py',
           'src/decider_usersim/sidreasoner_tiger_prior_objective.py',
           'src/decider_usersim/sidreasoner_domain_rl_rank_curriculum.py',
           'src/decider_usersim/sidreasoner_domain_rl_var_k.py',
           'src/decider_usersim/sidreasoner_domain_rl_kl.py',
           'src/decider_usersim/sidreasoner_domain_rl.py',
           'scripts/evaluate_decider_benchmarks.py',
           'src/decider_usersim/sidreasoner_domain_rl_rank_data.py',
           'src/decider_usersim/sidreasoner_rank_curriculum_data.py',
           'src/decider_usersim/sidreasoner_domain_rl_var_k_data.py',
           'src/decider_usersim/sidreasoner_rank_training_rerank.py',
           'src/decider_usersim/sidreasoner_tiger_candidate_score.py',
           'src/decider_usersim/sidreasoner_tiger.py',
           'src/decider_usersim/sidreasoner_var_k_rerank.py',
           'src/decider_usersim/sidreasoner_rerank.py', 'src/decider_usersim/amazon_natural_rerank.py',
           'src/decider_usersim/runtime.py',
           'vendor/decider/decider/model.py', 'vendor/decider/decider/prompt.py')
RUNTIME_CONTROLS = {'resume', 'prepare_only', 'stop_after_epoch'}
CHECKPOINT_FILES = ('adapter_model.safetensors', 'adapter_config.json', 'decider_config.json',
                    'run_config.json', 'trainer_state.pt', 'progress.json')




def objective_loss(logits, golds, nopts, reference_logits, tiger_scores,
                   sample_weights, global_weight_sum, args):
    """One objective contract shared by production, CPU replay, and tests."""
    valid = torch.arange(logits.shape[-1], device=logits.device)[None,:] < nopts[:,None]
    log_ref = reference_logits.detach().float().masked_fill(~valid, -torch.inf).log_softmax(-1)
    log_p = logits.float().masked_fill(~valid, -torch.inf).log_softmax(-1)
    log_q = (tiger_scores.detach().float()/args.tiger_temperature).masked_fill(~valid,-torch.inf).log_softmax(-1)
    q = log_q.exp()
    if args.arm == 'current':
        loss, _ = current_objective(logits, golds, nopts, reference_logits, sample_weights, global_weight_sum)
        target = torch.zeros_like(logits, dtype=torch.float32).scatter(1, golds[:,None], 1.)
        eta = torch.zeros_like(golds, dtype=torch.float32)
    else:
        if args.arm == 'uniform':
            target, _, diag = uniform_target(reference_logits, golds, nopts, rho=args.rho, adaptive=True)
        else:
            rewards = tiger_rewards(tiger_scores, golds, nopts,
                direction={'tilt01':'zero_one','tiltsoft':'soft','tilthard':'hard'}[args.arm],
                reward_scale=args.reward_scale, tau=args.tiger_temperature)
            target, _, diag = tilted_target(reference_logits, golds, nopts, rewards, rho=args.rho)
        loss, _ = weighted_soft_target_loss(logits, target, golds, nopts, sample_weights,
            reference_logits=reference_logits, global_weight_sum=global_weight_sum, kl_weight=args.extra_kl)
        eta = diag.get('eta', torch.zeros_like(golds, dtype=torch.float32)).float()
    with torch.no_grad():
        p = log_p.exp(); ref = log_ref.exp(); log_t = target.clamp_min(torch.finfo(target.dtype).tiny).log()
        safe_p = log_p.masked_fill(~valid, 0.); safe_ref = log_ref.masked_fill(~valid,0.)
        pgt = p.gather(1,golds[:,None]).squeeze(1); refgt = ref.gather(1,golds[:,None]).squeeze(1)
        targetgt = target.gather(1,golds[:,None]).squeeze(1)
        kl = (p*(safe_p-safe_ref)).sum(-1).clamp_min(0.)
        ce = -log_p.gather(1,golds[:,None]).squeeze(1)
        soft_ce = -(target*safe_p).sum(-1)
        entropy = -(p*safe_p).sum(-1)
        target_entropy = -(target*log_t).sum(-1)
        row_loss = .8*(1-pgt)+.2*ce+args.extra_kl*kl if args.arm=='current' else soft_ce+args.extra_kl*kl
        stats = {'loss':row_loss, 'reward_loss':1-pgt, 'expected_reward':pgt, 'p_gt':pgt,
            'ce':ce, 'accuracy':(log_p.argmax(-1)==golds).float(), 'entropy':entropy,
            'normalized_entropy':entropy/nopts.float().log(), 'mean_confidence':p.max(-1).values,
            'kl':kl, 'weighted_kl_loss':args.extra_kl*kl, 'reference_p_gt':refgt,
            'reference_entropy':-(ref*safe_ref).sum(-1), 'reward_gain_vs_reference':pgt-refgt,
            'soft_ce':soft_ce, 'target_entropy':target_entropy, 'target_p_gt':targetgt,
            'target_kl_policy':(soft_ce-target_entropy).clamp_min(0.),
            'target_kl_reference':(target*(log_t-safe_ref)).sum(-1).clamp_min(0.),
            'target_eta':eta, 'tiger_entropy':-(q*log_q.masked_fill(~valid,0.)).sum(-1)}
    if any(not bool(torch.isfinite(stats[name]).all()) for name in STAT_NAMES):
        raise FloatingPointError('Nonfinite TIGER-prior objective diagnostics')
    return loss, {name:stats[name].detach() for name in STAT_NAMES}


def cpu_objective_resume_smoke(args):
    """Replay real objective AdamW and RNG without initializing CUDA."""
    import io
    from decider_usersim.sidreasoner_domain_rl import capture_cpu_rng, restore_cpu_rng
    random.seed(20261018); np.random.seed(20261018); torch.manual_seed(20261018)
    parameter = torch.nn.Parameter(torch.randn(3, 20)); reference = parameter.detach().clone()
    reference_hash = state_digest(reference); scores = -torch.rand_like(reference)*5
    gold = torch.tensor([1,5,12]); counts = torch.tensor([8,10,14]); weights = torch.tensor([1.,.1,1.])
    def new_optimizer(p):
        opt = torch.optim.AdamW([p],lr=.003,betas=(.9,.95),weight_decay=0.)
        sched = torch.optim.lr_scheduler.LambdaLR(opt,lambda step:max(.1,1.-step/10))
        return opt,sched
    opt,sched = new_optimizer(parameter)
    def update(p,o,sc):
        noise = torch.randn_like(p)*.01 + (random.random()+float(np.random.random()))*.01
        o.zero_grad(set_to_none=True)
        loss,_=objective_loss(p+noise,gold,counts,reference,scores,weights,float(weights.double().sum()),args)
        loss.backward();o.step();sc.step()
        return float(loss.detach())
    update(parameter,opt,sched)
    saved={'parameter':parameter.detach().clone(),'optimizer':opt.state_dict(),
           'scheduler':sched.state_dict(),'rng':capture_cpu_rng()}
    stream=io.BytesIO();torch.save(saved,stream);stream.seek(0)
    expected_loss=update(parameter,opt,sched)
    expected=state_digest({'parameter':parameter.detach(),'optimizer':opt.state_dict(),
        'scheduler':sched.state_dict(),'rng':capture_cpu_rng()})
    state=torch.load(stream,map_location='cpu',weights_only=False)
    resumed=torch.nn.Parameter(state['parameter'].clone()); ro,rs=new_optimizer(resumed)
    ro.load_state_dict(state['optimizer']);rs.load_state_dict(state['scheduler']);restore_cpu_rng(state['rng'])
    actual_loss=update(resumed,ro,rs)
    actual=state_digest({'parameter':resumed.detach(),'optimizer':ro.state_dict(),
        'scheduler':rs.state_dict(),'rng':capture_cpu_rng()})
    if actual!=expected or actual_loss!=expected_loss or state_digest(reference)!=reference_hash:
        raise ValueError('Objective optimizer/scheduler/RNG replay failed')
    return {'status':'PASS','arm':args.arm,'objective_revision':OBJECTIVE_REVISION,
        'optimizer_scheduler_rng_exact_replay':True,'reference_unchanged':True,
        'cuda_initialized':torch.cuda.is_initialized()}


def objective_description(arm):
    if arm == 'current': return '0.8*(1-p_GT)+0.2*hard_CE+0.001*KL(policy||SFT4375)'
    return f'{arm}: CE(detached_target,policy)+0.001*KL(policy||SFT4375)'


def cache_aligned_tiger_scores(data):
    """Validate real SID+EOS likelihoods, then align them to the native option order.

    `candidate_scores` are legacy slot diagnostics and must never substitute for
    recomputed `candidate_tiger_scores`, especially for injected GT rows.
    """
    result = np.zeros((len(data), K_MAX), dtype=np.float32)
    if len(data.records) != len(data): raise ValueError('TIGER score record coverage mismatch')
    for index, record in enumerate(data.records):
        pool = record.get('candidate_item_ids', [])
        prompt = record.get('prompt_candidate_item_ids', [])
        scores = record.get('candidate_tiger_scores', [])
        k = int(data.nopts[index])
        if (len(pool) != k or len(prompt) != k or len(scores) != k or len(set(pool)) != k
                or set(pool) != set(prompt) or not all(type(v) in (int,float) and math.isfinite(v) for v in scores)):
            raise ValueError('Missing, nonfinite or mismatched real TIGER likelihoods')
        by_sid = dict(zip(pool, scores))
        result[index,:k] = [by_sid[sid] for sid in prompt]
    if not np.isfinite(result).all(): raise ValueError('TIGER scores overflow float32')
    data.tiger_scores_aligned = result
    return result


def aligned_tiger_scores(data, indices, width, device):
    if not hasattr(data, 'tiger_scores_aligned'): cache_aligned_tiger_scores(data)
    if width < int(np.asarray(data.nopts)[indices].max()): raise ValueError('Logit head cannot hold candidate scores')
    scores = torch.zeros((len(indices), width), device=device, dtype=torch.float32)
    take = min(width, K_MAX)
    scores[:, :take] = torch.as_tensor(data.tiger_scores_aligned[indices,:take], device=device)
    return scores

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



def read(path):
    return json.loads(Path(path).read_text())


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'model-lock', 'data', 'init-adapter', 'out', 'domain'):
        p.add_argument('--' + key)
    p.add_argument('--arm', choices=('current', 'uniform', 'tilt01', 'tiltsoft', 'tilthard'), default='tiltsoft')
    p.add_argument('--rho', type=float, default=.7)
    p.add_argument('--reward-scale', type=float, default=.5)
    p.add_argument('--tiger-temperature', type=float, default=1.)
    p.add_argument('--extra-kl', type=float, default=.001)
    p.add_argument('--max-updates', type=int, default=0, help='Nonproduction smoke-only limit, immutable in resume config')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--global-batch', type=int, default=48)
    p.add_argument('--micro-max-rows', type=int, default=12)
    p.add_argument('--micro-max-tokens', type=int, default=24576)
    p.add_argument('--max-length', type=int, default=10000)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--warmup', type=int, default=50)
    p.add_argument('--natural-sample-weight', type=float, default=1.0)
    p.add_argument('--injected-sample-weight', type=float, default=0.1)
    p.add_argument('--gradient-checkpointing', choices=('on', 'off'), default='on')
    p.add_argument('--seed', type=int, default=20261018)
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--resume', help='latest, or a checkpoint within this exact run')
    p.add_argument('--stop-after-epoch', type=int, choices=(0, 1, 2, 3), default=0)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--cpu', action='store_true')
    a = p.parse_args(argv)
    if not 0 < a.rho < 1 or not math.isfinite(a.rho): p.error('--rho must be in (0,1)')
    if not 0 <= a.reward_scale < 1 or not math.isfinite(a.reward_scale): p.error('--reward-scale must be in [0,1)')
    if not math.isfinite(a.tiger_temperature) or a.tiger_temperature <= 0: p.error('--tiger-temperature must be positive')
    if not math.isfinite(a.extra_kl) or a.extra_kl < 0: p.error('--extra-kl must be nonnegative')
    if a.extra_kl != .001: p.error('All matched experiment arms retain the authorized extra KL .001')
    if a.max_updates < 0: p.error('--max-updates must be nonnegative')
    if a.cpu and a.smoke:
        if not a.out:
            p.error('--cpu --smoke requires --out for its receipt')
        return a
    missing = [key for key in ('model', 'model_lock', 'data', 'init_adapter', 'out', 'domain') if not getattr(a, key)]
    if missing:
        p.error('Missing required arguments: ' + ', '.join(missing))
    a.domain = ALIASES.get(a.domain, a.domain)
    if a.domain not in COUNTS:
        p.error('Unknown domain')
    if a.cpu or a.smoke:
        p.error('Production data/model training requires CUDA; CPU smoke is --cpu --smoke --out PATH')
    if a.epochs != 3 or a.global_batch != 48 or a.lr != 1e-6 or a.warmup != 50 or a.max_length != 10000:
        p.error('Production recipe is exactly 3 epochs, batch48, LR1e-6, warmup50, max10000')
    if a.natural_sample_weight != 1.0 or a.injected_sample_weight != 0.1:
        p.error('Production sample weights are exactly natural=1.0 and injected=0.1')
    if min(a.micro_max_rows, a.micro_max_tokens, a.log_every) < 1 or a.save_every < 0:
        p.error('Invalid microbatch or logging/checkpoint interval')
    if a.micro_max_tokens < 10048:
        p.error('Token budget must fit one maximum-length native row padded to 64 tokens')
    return a


def verify_initial_adapter(directory):
    directory = Path(directory)
    for name, expected in INIT_PINS.items():
        if sha256_file(directory / name) != expected:
            raise ValueError('Initialization is not the exact clean SFT4375 adapter: ' + name)
    config = read(directory / 'adapter_config.json')
    if (config.get('peft_type') != 'LORA' or config.get('r') != 16 or config.get('lora_alpha') != 32
            or config.get('bias') != 'none' or config.get('modules_to_save') is not None
            or set(config.get('target_modules', [])) != set(LORA_TARGETS)):
        raise ValueError('Unexpected initialization LoRA structure')
    from safetensors import safe_open
    with safe_open(directory / 'adapter_model.safetensors', framework='pt', device='cpu') as handle:
        keys = list(handle.keys())
        if len(keys) != 372 or any('.lora_A.' not in key and '.lora_B.' not in key for key in keys):
            raise ValueError('Expected exactly 372 LoRA A/B adapter tensors')
        for key in keys:
            shape = handle.get_slice(key).get_shape()
            if len(shape) != 2 or shape[0 if '.lora_A.' in key else 1] != 16:
                raise ValueError('Unexpected adapter tensor rank: ' + key)
    return {'files_sha256': INIT_PINS, 'step': 4375, 'source_epoch': 1,
            'n_tensors': 372, 'r': 16, 'alpha': 32, 'transfer': 'weights_only',
            'source_optimizer_loaded': False, 'source_progress_loaded': False}


def verify_base(model, lock_path):
    model, lock_path = Path(model), Path(lock_path)
    if sha256_file(lock_path) != LOCK_SHA256:
        raise ValueError('Original Decider v8 model lock content changed')
    lock = read(lock_path)
    if (lock.get('repo_id'), lock.get('tag'), lock.get('rl_stage_applied')) != ('Mapika/decider-2b', 'v8', False):
        raise ValueError('Expected original un-RL v8 base')
    # Bind contents rather than the old host's absolute path, permitting verified migration.
    names = [name for name in lock['files'] if name.endswith('.safetensors')]
    names += ['config.json', 'decider_config.json', 'tokenizer.json', 'tokenizer_config.json']
    result = {}
    for name in sorted(names):
        path, expected = model / name, lock['files'][name]
        if path.stat().st_size != expected['bytes'] or sha256_file(path) != expected['sha256']:
            raise ValueError('Decider base content changed: ' + name)
        result[name] = expected['sha256']
    return result


def load_epoch_datasets(directory, domain, *, full_hashes=True):
    """Bind all three immutable prompt realizations before touching GPU state."""
    from decider_usersim.sidreasoner_rank_curriculum_data import TrainingDataset
    datasets, identities = {}, {}
    baseline = None
    source_baseline = None
    invariant_exclusions = {'student_input_sha256', 'rank_hint_mode', 'rank_hint_mask',
                            'curriculum_epoch', 'rank_hint_seed'}
    for epoch in (1, 2, 3):
        path = Path(directory) / f'epoch{epoch}'
        data = TrainingDataset(path, full_hashes=full_hashes)
        k_counts = verify_variable_k_metadata(data.manifest, data.nopts, data.golds, data.rows)
        m = data.manifest
        if (len(data) != COUNTS[domain] or m.get('domain') != domain
                or m.get('source_split') != 'train' or m.get('split') != 'train'
                or m.get('author_rows_unchanged') is not True
                or m.get('official_train_count') != COUNTS[domain]
                or m.get('n_questions') != COUNTS[domain]
                or m.get('source_natural_pool_size') != 14
                or m.get('curriculum_epoch') != epoch or not m.get('original_rows_sha256')
                or m.get('all_official_train_rows_preserved') is not True
                or m.get('validation_test_rows_used') is not False):
            raise ValueError('Each curriculum epoch must contain the complete unchanged author train split')
        if any(row.get('domain') != domain for row in data.rows):
            raise ValueError('Cross-domain training row')
        shared_sources = {key: m.get(key) for key in (
            'source_rank_native_manifest_sha256', 'source_rank_native_complete_sha256',
            'source_nohint_native_manifest_sha256', 'source_nohint_native_complete_sha256',
            'unchanged_rank_record_fields_sha256', 'unchanged_labels_sha256', 'original_rows_sha256')}
        if any(not isinstance(value, str) or len(value) != 64 for value in shared_sources.values()):
            raise ValueError('Curriculum requires sealed common history/candidate/source identities')
        if source_baseline is None:
            source_baseline = shared_sources
        elif shared_sources != source_baseline:
            raise ValueError('Curriculum epochs changed common history/candidate/source identities')
        invariant = [{key: value for key, value in row.items() if key not in invariant_exclusions}
                     for row in data.rows]
        if baseline is None:
            baseline = invariant
        elif invariant != baseline:
            raise ValueError('Curriculum epochs changed row IDs, pools, histories, golds or injection labels')
        if datasets and (not np.array_equal(data.nopts, datasets[1].nopts)
                         or not np.array_equal(data.golds, datasets[1].golds)):
            raise ValueError('Curriculum epochs changed their option count or gold arrays')
        cache_aligned_tiger_scores(data)
        datasets[epoch] = data
        identities[str(epoch)] = {'path': str(path.resolve()),
            'manifest_sha256': sha256_file(path / 'manifest.json'),
            'complete_sha256': sha256_file(path / 'COMPLETE'), 'mode_counts': m['mode_counts'],
            'curriculum_ratios': m['curriculum_ratios'], 'k_counts': k_counts}
    return datasets, identities


def prepare(args):
    from decider_usersim.amazon_natural_rerank import canonical
    import hashlib
    datasets, data_identities = load_epoch_datasets(args.data, args.domain)
    data = datasets[1]
    k_counts = verify_variable_k_metadata(data.manifest, data.nopts, data.golds, data.rows)
    weight_summary = sample_weight_summary(data.rows, args.natural_sample_weight, args.injected_sample_weight)
    init = verify_initial_adapter(args.init_adapter)
    base = verify_base(args.model, args.model_lock)
    source_config = read(Path(args.init_adapter) / 'run_config.json')
    if base != source_config.get('base_files_sha256'):
        raise ValueError('Initialization adapter was trained over a different base model')
    for cached in datasets.values():
        for name, expected in cached.manifest['tokenizer_files_sha256'].items():
            path = (Path(args.model) / name).resolve()
            if not path.is_relative_to(Path(args.model).resolve()) or sha256_file(path) != expected:
                raise ValueError('Cached tokenization differs from the pinned base tokenizer')
    source = {name: sha256_file(ROOT / name) for name in SOURCES}
    config = {key: value for key, value in vars(args).items() if key not in RUNTIME_CONTROLS}
    for name in ('model', 'model_lock', 'data', 'init_adapter', 'out'):
        config[name] = str(Path(config[name]).resolve())
    steps = math.ceil(len(data) / args.global_batch)
    config.update(stage=STAGE, schema='sidreasoner_tiger_prior_run_v1', n_train=len(data),
                  updates_per_epoch=steps, total_updates=3 * steps, world_size=1,
                  data_sha256=hashlib.sha256(canonical({key: row['manifest_sha256'] for key, row in data_identities.items()})).hexdigest(),
                  data_complete_sha256=hashlib.sha256(canonical({key: row['complete_sha256'] for key, row in data_identities.items()})).hexdigest(),
                  data_by_epoch=data_identities, curriculum_revision=CURRICULUM_REVISION,
                  curriculum_schedule=CURRICULUM_SCHEDULE, partial_rank_keep_probability=.5,
                  primary_evaluation_variant='C', reference_prompt='exact_same_sealed_rank_mask_as_policy',
                  init_adapter_identity=init, base_files_sha256=base,
                  model_lock_sha256=LOCK_SHA256,
                  model_identity={'repo_id': 'Mapika/decider-2b', 'tag': 'v8', 'content_sha256': base},
                  source_sha256=source,
                  packages={name: importlib.metadata.version(name) for name in
                            ('torch', 'transformers', 'peft', 'numpy', 'safetensors')},
                  objective=objective_description(args.arm), kl_weight=args.extra_kl,
                  reward_range=[-args.reward_scale, 1.] if args.arm == 'tilthard' else [0., 1.],
                  reward='GT=1; negatives=0 (tilt01), +lambda*q (tiltsoft), -lambda*q (tilthard)',
                  objective_hyperparameters={'arm':args.arm, 'rho':args.rho, 'reward_scale':args.reward_scale,
                    'tiger_temperature':args.tiger_temperature, 'extra_kl':args.extra_kl},
                  tiger_score_source='candidate_tiger_scores: recomputed full-vocabulary SID+EOS teacher-forced likelihood including injected GT',
                  tiger_score_alignment='candidate_item_ids SID map to prompt_candidate_item_ids, never candidate_scores',
                  target_reference='exact clean frozen SFT4375 on identical sealed prompt',
                  target_solver='adaptive exact KL tilt with GT target max(rho,p_ref_GT)',
                  target_gradients=False,
                  extra_kl_changes_unconstrained_soft_ce_optimum=True,
                  target_vs_final_policy='pi_star is detached target; extra KL .001 moves actual optimum toward reference',
                  production_result_eligible=args.max_updates == 0, smoke_max_updates=args.max_updates,
                  reference_policy='sft4375',
                  reference_identity={'files_sha256': INIT_PINS, 'frozen': True, 'temperature': 1.,
                                      'mode': 'separate_frozen_gpu_model'},
                  advantage_whitening=False, temperature=1., ordered=False,
                  precision='bf16', reduction='sample_weighted_question_mean', adaptation='lora_only',
                  objective_revision=OBJECTIVE_REVISION, sample_weighting=SAMPLE_WEIGHTING,
                  training_sample_weight_summary=weight_summary,
                  lora_r=16, lora_alpha=32, training_dropout='disabled',
                  weight_decay=0., betas=[.9, .95], gradient_clip=1.,
                  runtime_topology='single_process_single_gpu_per_independent_domain',
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', ''),
                  candidate_unit='author_semantic_id_group',
                  candidate_k_range=[K_MIN, K_MAX], candidate_k_policy=K_POLICY,
                  k_counts=k_counts, source_natural_pool_size=14, **RANK_PROVENANCE,
                  candidate_injection='train_only: if GT absent, uniformly random slot is replaced by GT SID group',
                  batch_shuffle='independent deterministic torch randperm(seed+epoch), no replacement',
                  gradient_accumulation='sum microbatch weighted objective numerators / optimizer-global batch weight sum',
                  validation_and_test='external natural TIGER candidates, never inject GT, no training feedback')
    return datasets, config


def frozen_config(saved, current):
    if saved != current:
        keys = sorted(key for key in saved.keys() | current.keys() if saved.get(key) != current.get(key))
        raise ValueError('Resume configuration or provenance changed: ' + ', '.join(keys))


def verify_loaded_adapter(model, directory):
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    source = load_file(str(Path(directory) / 'adapter_model.safetensors'), device='cpu')
    loaded = get_peft_model_state_dict(model.lm)
    if source.keys() != loaded.keys() or len(source) != 372:
        raise ValueError('Loaded adapter tensor names differ')
    for name, expected in source.items():
        actual = loaded[name].detach().cpu()
        if actual.dtype != expected.dtype or actual.shape != expected.shape or not torch.equal(actual, expected):
            raise ValueError('Loaded adapter tensor differs: ' + name)
    return {'adapter_tensors_exactly_verified': len(source), 'adapter_sha256': sha256_file(Path(directory) / 'adapter_model.safetensors')}


def load_fixed_reference(model_path, initialization, device):
    """Always load original SFT weights, including on a student checkpoint resume."""
    from evaluate_decider_benchmarks import load_model
    reference, loading = load_model(model_path, initialization)
    verified = verify_loaded_adapter(reference, initialization)
    if (verified['adapter_tensors_exactly_verified'] != 372
            or verified['adapter_sha256'] != INIT_PINS['adapter_model.safetensors']):
        raise ValueError('The fixed reference is not the exact clean SFT4375 adapter')
    reference.requires_grad_(False); reference.eval(); reference.to(device)
    audit_frozen_reference(reference)
    return reference, loading, verified


def validate_checkpoint(path, output, config):
    path, output = Path(path).resolve(), Path(output).resolve()
    if path.parent != output / 'checkpoints':
        raise ValueError('Resume checkpoint belongs to another run')
    seal = read(path / 'COMPLETE')
    if (seal.get('schema') != 'sidreasoner_tiger_prior_checkpoint_v1' or seal.get('stage') != STAGE
            or seal.get('domain') != config['domain'] or seal.get('data_sha256') != config['data_sha256']
            or seal.get('arm') != config['arm'] or seal.get('objective_revision') != OBJECTIVE_REVISION
            or seal.get('production_result_eligible') != config['production_result_eligible']
            or set(seal.get('files_sha256', {})) != set(CHECKPOINT_FILES)):
        raise ValueError('Checkpoint is not the exact TIGER-prior arm/domain/schema/data identity')
    for name in CHECKPOINT_FILES:
        if seal.get('files_sha256', {}).get(name) != sha256_file(path / name):
            raise ValueError('Checkpoint seal mismatch: ' + name)
    frozen_config(read(path / 'run_config.json'), config)
    progress = read(path / 'progress.json')
    validate_cursor(progress, config['n_train'], config['global_batch'])
    if seal.get('epoch') != progress['epoch'] or seal.get('update') != progress['update']:
        raise ValueError('Checkpoint seal epoch/update disagrees with its resumable cursor')
    return seal


def save_checkpoint(model, optimizer, scheduler, progress, config, output):
    """Write adapter and complete resumable state before atomically publishing it."""
    output = Path(output); parent = output / 'checkpoints'; parent.mkdir(exist_ok=True)
    target = parent / f"step_{progress['update']:08d}"
    if target.exists():
        validate_checkpoint(target, output, config)
        if read(target / 'progress.json') != progress:
            raise ValueError('Refusing to change an already sealed checkpoint')
        return target
    temp = parent / f'.{target.name}.tmp.{os.getpid()}'
    temp.mkdir()
    model.lm.save_pretrained(temp, safe_serialization=True, save_embedding_layers=False)
    model.tok.save_pretrained(temp)
    decider = read(Path(config['model']) / 'decider_config.json')
    decider.update(temperature=1., temperature_schema_first=1., isolated_levels=False,
                   adapted=True, adaptation=STAGE, training_stage=STAGE,
                   base_model_local=config['model'], base_model_identity=config['model_identity'],
                   max_training_length=config['max_length'])
    atomic_json(temp / 'decider_config.json', decider)
    atomic_json(temp / 'run_config.json', config)
    write_training_state(temp, optimizer, scheduler, progress, config, [capture_rng()])
    atomic_json(temp / 'COMPLETE', {'schema': 'sidreasoner_tiger_prior_checkpoint_v1',
        'files_sha256': {name: sha256_file(temp / name) for name in CHECKPOINT_FILES},
        'stage': STAGE, 'domain': config['domain'], 'arm':config['arm'],
        'objective_revision':OBJECTIVE_REVISION, 'production_result_eligible':config['production_result_eligible'],
        'epoch': progress['epoch'],
        'update': progress['update'], 'data_sha256': config['data_sha256']})
    os.replace(temp, target)
    # Retain all three epoch checkpoints, initialization, and two newest recovery points.
    complete = sorted(path for path in parent.glob('step_*') if (path / 'COMPLETE').is_file())
    keep = set(complete[-2:])
    for path in complete:
        saved = read(path / 'progress.json')
        if saved['epoch_endpoint'] or saved['update'] == 0:
            keep.add(path)
    for path in complete:
        if path not in keep:
            shutil.rmtree(path)
    return target


def write_pointer(path, target):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(str(target) + '\n'); os.replace(temp, path)


def main(argv=None):
    args = parse_args(argv)
    output = Path(args.out).resolve(); output.mkdir(parents=True, exist_ok=True)
    if args.cpu and args.smoke:
        receipt = cpu_objective_resume_smoke(args); atomic_json(output / 'CPU_SMOKE.json', receipt)
        print(json.dumps(receipt), flush=True); return
    datasets, config = prepare(args)
    data = datasets[1]
    if args.prepare_only:
        atomic_json(output / 'PREPARED.json', {'status': 'PASS', 'config': config,
                    'time': datetime.now().astimezone().isoformat(), 'cuda_loaded': False})
        print(json.dumps({'status': 'prepared', 'domain': args.domain, 'n_train': len(data)}), flush=True)
        return
    if int(os.environ.get('WORLD_SIZE', '1')) != 1 or torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU for this independent domain run')
    existing = (output / 'run_config.json').exists()
    if existing:
        frozen_config(read(output / 'run_config.json'), config)
        if not args.resume:
            raise ValueError('Existing training run requires explicit --resume')
    elif args.resume:
        raise ValueError('Cannot resume an uninitialized run')
    else:
        atomic_json(output / 'run_config.json', config)
        for name in SOURCES:
            target = output / 'provenance' / name; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
    for name, expected in config['source_sha256'].items():
        if sha256_file(output / 'provenance' / name) != expected:
            raise ValueError('Saved source snapshot differs: ' + name)
    device = torch.device('cuda', 0); torch.cuda.set_device(device)
    all_sample_weights = sample_weights_from_labels(data.rows, args.natural_sample_weight, args.injected_sample_weight)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    request = StopRequest(output / 'STOP_REQUEST.json')
    signal.signal(signal.SIGTERM, request.signal); signal.signal(signal.SIGINT, request.signal)
    log_handle = (output / 'metrics.jsonl').open('a', buffering=1)
    def log(event, **fields):
        value = {'event': event, 'time': datetime.now().astimezone().isoformat(timespec='seconds'),
                 'domain': args.domain, 'pid': os.getpid(), **fields}
        text = json.dumps(value, allow_nan=False)
        log_handle.write(text + '\n'); print(text, flush=True)
    resume = None
    if args.resume:
        resume = Path((output / 'latest_checkpoint.txt').read_text().strip() if args.resume == 'latest' else args.resume).resolve()
        validate_checkpoint(resume, output, config)
    model, loading = load_decision_model(args.model, str(resume or args.init_adapter))
    loaded = verify_loaded_adapter(model, resume or args.init_adapter)
    configure_gradient_checkpointing(model, args.gradient_checkpointing)
    model.to(device); model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            module.eval()
    trainable = [parameter for name, parameter in model.named_parameters() if parameter.requires_grad]
    if len(trainable) != 372 or any(parameter.requires_grad and '.lora_A.' not in name and '.lora_B.' not in name
                                  for name, parameter in model.named_parameters()):
        raise ValueError('Only the 372 initialization LoRA A/B tensors may be trainable')
    reference, reference_loading, reference_loaded = load_fixed_reference(args.model, args.init_adapter, device)
    atomic_json(output / 'reference_loading_info.json', {'loading_info': reference_loading,
        'reference_adapter': config['init_adapter'], 'identity': config['reference_identity'],
        **reference_loaded, **audit_frozen_reference(reference)})
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(.9, .95), weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, args.warmup, config['total_updates']))
    progress = {'update': 0, 'epoch': 0, 'next_batch': 0, 'questions_seen': 0,
                'tokens_seen': 0, 'epoch_endpoint': False}
    if resume:
        state = torch.load(resume / 'trainer_state.pt', map_location='cpu', weights_only=False)
        frozen_config(state['config'], config)
        progress = state['progress']; validate_cursor(progress, len(data), args.global_batch)
        if progress != read(resume / 'progress.json') or len(state['rng_by_rank']) != 1:
            raise ValueError('Trainer state cursor/RNG rank count differs from checkpoint')
        expected = {key: state_digest(state[key]) for key in ('optimizer', 'scheduler')}
        optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        restore_rng(state['rng_by_rank'][0])
        actual = {'optimizer': state_digest(optimizer.state_dict()), 'scheduler': state_digest(scheduler.state_dict())}
        if actual != expected or state_digest(capture_rng()) != state_digest(state['rng_by_rank'][0]):
            raise ValueError('Optimizer/scheduler/RNG exact restoration failed')
        atomic_json(output / f"resume_proof_step_{progress['update']:08d}.json", {
            'status': 'PASS', 'checkpoint': str(resume), 'progress': progress,
            'optimizer_sha256': actual['optimizer'], 'scheduler_sha256': actual['scheduler'],
            'rng_sha256': state_digest(capture_rng()), **loaded,
            'reference_identity': config['reference_identity'], **audit_frozen_reference(reference)})
    else:
        if optimizer.state or scheduler.last_epoch != 0:
            raise ValueError('Independent domain RL requires fresh optimizer and scheduler')
        atomic_json(output / 'initialization_proof.json', {'status': 'PASS', **loaded,
            'parent_sft_sha256': INIT_PINS['adapter_model.safetensors'], 'optimizer_state_empty': True,
            'scheduler_last_epoch': 0, 'source_progress_loaded': False, 'reference_model_loaded': True,
            'reference_identity': config['reference_identity'], **audit_frozen_reference(reference)})
    for stale in ('FAILED.json', 'STOPPED.json', 'EPOCH_READY.json', 'SMOKE_FINISHED.json'):
        (output / stale).unlink(missing_ok=True)
    log('loaded', progress=progress, loading_info=loading, **loaded,
        trainable_parameters=sum(parameter.numel() for parameter in trainable),
        reference_identity=config['reference_identity'], **audit_frozen_reference(reference),
        physical_device=os.environ.get('CUDA_VISIBLE_DEVICES'), gpu_name=torch.cuda.get_device_name(device))
    def checkpoint(reason):
        audit_frozen_reference(reference)
        validate_cursor(progress, len(data), args.global_batch)
        path = save_checkpoint(model, optimizer, scheduler, progress, config, output)
        write_pointer(output / 'latest_checkpoint.txt', path)
        log('checkpoint', reason=reason, progress=progress.copy(), path=str(path))
        return path
    def mark(name, reason, path):
        atomic_json(output / (name + '.json'), {'status': name.lower(), 'reason': reason,
            'domain': args.domain, 'arm':args.arm, 'production_result_eligible':config['production_result_eligible'],
            'progress': progress, 'checkpoint': str(path),
            'run_config_sha256': sha256_file(output / 'run_config.json'),
            'time': datetime.now().astimezone().isoformat(timespec='seconds')})
    if not resume:
        checkpoint('initialization')
    if args.max_updates and progress['update'] >= args.max_updates:
        path = checkpoint('already_at_smoke_limit'); mark('SMOKE_FINISHED', 'nonproduction_max_updates_limit', path); return
    if args.stop_after_epoch and progress['epoch'] >= args.stop_after_epoch:
        if progress['epoch'] > args.stop_after_epoch or progress['next_batch']:
            raise ValueError('Requested epoch boundary already passed')
        path = checkpoint('already_at_requested_epoch_boundary'); mark('EPOCH_READY', 'requested_epoch_boundary', path)
        return
    from decider.model import collate
    first_backward = True
    for epoch in range(progress['epoch'], args.epochs):
        data = datasets[epoch + 1]
        if config['data_by_epoch'][str(epoch + 1)]['manifest_sha256'] != sha256_file(data.directory / 'manifest.json'):
            raise ValueError('Next curriculum epoch cache changed after preparation')
        order = epoch_order(len(data), args.seed, epoch)
        cursor = progress['next_batch'] if epoch == progress['epoch'] else 0
        for batch_number, indices in global_batches(order, args.global_batch, cursor):
            if request.requested():
                path = checkpoint('stop_requested_before_update'); mark('STOPPED', 'stop_requested', path); return
            begin = time.monotonic(); optimizer.zero_grad(set_to_none=True)
            sums = torch.zeros(len(STAT_NAMES), dtype=torch.float64, device=device)
            weighted_sums = torch.zeros_like(sums)
            group_sums = torch.zeros((3, 2, len(STAT_NAMES)), dtype=torch.float64, device=device)
            group_weighted_sums = torch.zeros_like(group_sums)
            group_counts = np.zeros((3, 2), dtype=np.int64)
            group_weight_sums = np.zeros((3, 2), dtype=np.float64)
            global_weight_sum = float(all_sample_weights[indices].sum())
            actual_tokens, padded_tokens = 0, 0
            for group in microbatches(indices, data.lengths, args.micro_max_rows, args.micro_max_tokens):
                items = [data[index] for index in group]
                for index, item in zip(group, items):
                    validate_item(item)
                    if (len(item['ids']) > args.max_length or item['golds'] != [data.rows[index]['correct_index']]
                            or item['nopts'] != [int(data.nopts[index])]
                            or not K_MIN <= item['nopts'][0] <= K_MAX):
                        raise ValueError('Native input/gold differs from its sealed training row')
                batch = collate(items, model.tok.pad_token_id)
                batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
                logits, reference_logits = paired_policy_reference_logits(model, reference, batch)
                sample_weights = torch.as_tensor(all_sample_weights[group], dtype=torch.float32, device=device)
                injected_mask = torch.tensor([data.rows[index]['gt_injected'] for index in group],
                                             dtype=torch.bool, device=device)
                tiger_scores = aligned_tiger_scores(data, group, logits.shape[-1], device)
                loss, stats = objective_loss(logits, batch['golds'], batch['nopts'], reference_logits,
                    tiger_scores, sample_weights, global_weight_sum, args)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError('Nonfinite loss; optimizer update refused')
                loss.backward()
                audit_frozen_reference(reference)
                values = torch.stack([stats[name].double() for name in STAT_NAMES], dim=1)
                sums += values.sum(dim=0)
                weighted_sums += (values * sample_weights.double()[:, None]).sum(dim=0)
                for mode_index, mode in enumerate(MODES):
                    mode_mask = torch.tensor([data.rows[index]['rank_hint_mode'] == mode for index in group],
                                             dtype=torch.bool, device=device)
                    for position, source_mask in enumerate((~injected_mask, injected_mask)):
                        mask = mode_mask & source_mask
                        group_sums[mode_index, position] += values[mask].sum(dim=0)
                        group_weighted_sums[mode_index, position] += (values[mask] * sample_weights[mask].double()[:, None]).sum(dim=0)
                        group_counts[mode_index, position] += int(mask.sum())
                        # Derive in fp64 from sealed labels rather than rounding the fp32 tensor.
                        group_weight_sums[mode_index, position] += sum(
                            float(all_sample_weights[index]) for index in group
                            if data.rows[index]['rank_hint_mode'] == mode
                            and data.rows[index]['gt_injected'] == bool(position))
                actual_tokens += sum(len(item['ids']) for item in items)
                padded_tokens += batch['input_ids'].numel()
            if first_backward:
                log('first_backward_validation', **audit_adapter_gradients(model),
                    **audit_frozen_reference(reference)); first_backward = False
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
            used_lr = optimizer.param_groups[0]['lr']; optimizer.step(); scheduler.step()
            progress['update'] += 1; progress['questions_seen'] += len(indices); progress['tokens_seen'] += actual_tokens
            endpoint = batch_number + 1 == config['updates_per_epoch']
            progress.update(epoch=epoch + 1 if endpoint else epoch,
                            next_batch=0 if endpoint else batch_number + 1, epoch_endpoint=endpoint)
            if progress['update'] <= 2 or progress['update'] % args.log_every == 0 or endpoint:
                grouped = group_metric_summaries(group_sums.cpu().numpy(), group_weighted_sums.cpu().numpy(),
                    group_counts, group_weight_sums, global_weight_sum)
                log('train', update=progress['update'], total_updates=config['total_updates'],
                    epoch=epoch, fraction_epochs=progress['questions_seen'] / len(data),
                    statistics_scope='single_update_sample_weighted_question_mean',
                    objective_revision=OBJECTIVE_REVISION, arm=args.arm, sample_weighting=SAMPLE_WEIGHTING,
                    weight_sum=global_weight_sum,
                    effective_sample_size=global_weight_sum ** 2 / float(np.square(all_sample_weights[indices]).sum()),
                    unweighted_mean={key: float(sums[j] / len(indices)) for j, key in enumerate(STAT_NAMES)},
                    weighted_mean={key: float(weighted_sums[j] / global_weight_sum) for j, key in enumerate(STAT_NAMES)},
                    groups=grouped['source_groups'], **grouped,
                    rank_hint_mode_counts={mode: int(group_counts[position].sum()) for position, mode in enumerate(MODES)},
                    curriculum_epoch=epoch + 1, curriculum_ratios=CURRICULUM_SCHEDULE[str(epoch + 1)],
                    epoch_manifest_sha256=config['data_by_epoch'][str(epoch + 1)]['manifest_sha256'],
                    candidate_k_counts=dict(sorted(Counter(int(data.nopts[index]) for index in indices).items())),
                    **{name: float(weighted_sums[position] / global_weight_sum) for position, name in enumerate(STAT_NAMES)},
                    grad_norm=float(norm), lr=used_lr, questions=len(indices),
                    actual_tokens=actual_tokens, padded_tokens=padded_tokens,
                    elapsed_s=time.monotonic() - begin,
                    questions_per_s=len(indices) / (time.monotonic() - begin),
                    peak_gpu_memory_gb=torch.cuda.max_memory_allocated(device) / 1e9,
                    peak_gpu_reserved_gb=torch.cuda.max_memory_reserved(device) / 1e9)
            smoke_done = bool(args.max_updates and progress['update'] >= args.max_updates)
            if endpoint or smoke_done or request.requested() or (args.save_every and progress['update'] % args.save_every == 0):
                path = checkpoint('epoch_end' if endpoint else 'stop_requested' if request.requested() else 'recovery_interval')
            if request.requested():
                mark('STOPPED', 'stop_requested_after_complete_update', path); return
            if smoke_done:
                mark('SMOKE_FINISHED', 'nonproduction_max_updates_limit', path)
                log('smoke_completed', progress=progress, production_result_eligible=False)
                return
            if endpoint:
                mark('EPOCH_READY', 'completed_curriculum_epoch_checkpointed_for_external_evaluation', path)
                if args.stop_after_epoch == progress['epoch'] and progress['epoch'] < args.epochs:
                    return
    if progress['questions_seen'] != 3 * len(data) or progress['update'] != config['total_updates']:
        raise ValueError('Exact three-epoch coverage failed')
    path = checkpoint('finished'); mark('FINISHED', 'exactly_three_complete_domain_epochs', path)
    log('completed', progress=progress)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        detail = traceback.format_exc(); print(detail, file=sys.stderr, flush=True)
        try:
            parser = argparse.ArgumentParser(add_help=False); parser.add_argument('--out')
            parsed, _ = parser.parse_known_args()
            if parsed.out:
                atomic_json(Path(parsed.out) / 'FAILED.json', {'status': 'failed', 'pid': os.getpid(),
                    'exception_type': type(error).__name__, 'exception': str(error), 'traceback': detail,
                    'time': datetime.now().astimezone().isoformat(timespec='seconds')})
        except Exception:
            traceback.print_exc()
        sys.exit(1)
