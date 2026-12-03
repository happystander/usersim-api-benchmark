"""Hard-GT CE plus the identical frozen-reference KL for the matched RL control.

No gradient flows into labels, sample weights, reference or TIGER scores. TIGER
scores are inspected only for the same diagnostic entropy as the RL run; they
never determine the one-hot target or any part of the objective gradient.
"""
from __future__ import annotations
import torch
from .sidreasoner_tiger_prior_objective import weighted_soft_target_loss

OBJECTIVE_REVISION='hard_ce_same_reference_kl_matched_v1'
OBJECTIVE='hard_CE(one_hot_GT,policy)+0.001*KL(policy||SFT4375)'
STAT_NAMES=('loss','reward_loss','expected_reward','p_gt','ce','accuracy','entropy',
 'normalized_entropy','mean_confidence','kl','weighted_kl_loss','reference_p_gt',
 'reference_entropy','reward_gain_vs_reference','soft_ce','target_entropy',
 'target_p_gt','target_kl_policy','target_kl_reference','target_eta','tiger_entropy')


def objective_loss(logits,golds,nopts,reference_logits,tiger_scores,
                   sample_weights,global_weight_sum,args):
    if args.arm!='ce_same_kl' or args.extra_kl!=.001:
        raise ValueError('Matched control is hardCE + fixed sameKL.001 only')
    golds=torch.as_tensor(golds,device=logits.device)
    nopts=torch.as_tensor(nopts,device=logits.device)
    if golds.dtype not in (torch.int64,torch.int32) or golds.ndim!=1 or logits.ndim!=2 or golds.shape[0]!=logits.shape[0]:
        raise ValueError('Require one integer GT per native question')
    # A GT distribution independent of policy/reference/TIGER. The shared
    # objective validates bounds, the valid-K mask and the global denominator.
    if bool((golds<0).any()) or bool((golds>=logits.shape[1]).any()):
        raise ValueError('GT outside native option head')
    target=torch.zeros_like(logits).scatter(1,golds.long()[:,None],1.).detach()
    loss,core=weighted_soft_target_loss(logits,target,golds,nopts,sample_weights,
        reference_logits=reference_logits,global_weight_sum=global_weight_sum,kl_weight=.001)
    with torch.no_grad():
        valid=torch.arange(logits.shape[-1],device=logits.device)[None,:]<nopts[:,None]
        dtype=torch.float64 if logits.dtype==torch.float64 else torch.float32
        lp=logits.to(dtype).masked_fill(~valid,-torch.inf).log_softmax(-1)
        lr=reference_logits.detach().to(dtype).masked_fill(~valid,-torch.inf).log_softmax(-1)
        if tiger_scores.shape!=logits.shape or not bool(torch.isfinite(tiger_scores[valid]).all()):
            raise ValueError('TIGER diagnostic scores must match finite valid options')
        lq=(tiger_scores.detach().to(dtype)/args.tiger_temperature).masked_fill(~valid,-torch.inf).log_softmax(-1)
        p,r,q=lp.exp(),lr.exp(),lq.exp();sp=lp.masked_fill(~valid,0.);sr=lr.masked_fill(~valid,0.)
        pgt=core['policy_gt'];refgt=r.gather(1,golds.long()[:,None]).squeeze(1)
        ce=core['hard_ce'];kl=core['kl_policy_reference'];zero=torch.zeros_like(ce)
        stats={'loss':core['loss'],'reward_loss':1-pgt,'expected_reward':pgt,'p_gt':pgt,
          'ce':ce,'accuracy':core['accuracy'],'entropy':core['entropy'],
          'normalized_entropy':core['entropy']/nopts.to(dtype).log(),'mean_confidence':p.max(-1).values,
          'kl':kl,'weighted_kl_loss':.001*kl,'reference_p_gt':refgt,
          'reference_entropy':-(r*sr).sum(-1),'reward_gain_vs_reference':pgt-refgt,
          'soft_ce':core['soft_ce'],'target_entropy':core['target_entropy'],'target_p_gt':core['target_gt'],
          'target_kl_policy':core['kl_target_policy'],'target_kl_reference':core['kl_target_reference'],
          'target_eta':zero,'tiger_entropy':-(q*lq.masked_fill(~valid,0.)).sum(-1)}
    if any(not bool(torch.isfinite(stats[name]).all()) for name in STAT_NAMES):
        raise FloatingPointError('Nonfinite matchedCE diagnostics')
    return loss,{name:stats[name].detach() for name in STAT_NAMES}
