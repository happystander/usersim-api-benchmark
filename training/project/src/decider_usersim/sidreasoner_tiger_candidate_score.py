"""GT-blind likelihood scoring of complete SID candidates, including EOS."""
from __future__ import annotations

import math

import torch
from transformers.modeling_outputs import BaseModelOutput

from . import sidreasoner_tiger as t

RANK_SIGNAL_SOURCE = 'selected_tiger_full_vocab_sid_plus_eos_teacher_forcing_within_current_candidate_pool'
SCORE_SCHEMA = 'sidreasoner_tiger_candidate_likelihood_v5'


def candidate_ranks(sids, scores):
    """One rank per supplied candidate; ties depend on SID, never a label or slot."""
    t.require(len(sids) == len(scores) > 0 and len(set(sids)) == len(sids)
              and all(isinstance(sid, str) for sid in sids)
              and all(math.isfinite(float(score)) for score in scores), 'Invalid scored pool')
    order = sorted(range(len(sids)), key=lambda i: (-float(scores[i]), sids[i]))
    ranks = [None] * len(sids)
    for position, index in enumerate(order, 1): ranks[index] = position
    return ranks


@torch.inference_mode()
def score_candidates(model, queries, candidate_pools, cat, *, candidate_micro_batch=256):
    """Return sum log p(SID tokens, EOS|history) using an unrestricted softmax.

    The query contract explicitly rejects target fields. Encoder work is shared
    within each query batch; decoder inputs include BOS then the candidate prefix.
    There is no beam constraint, length normalization, score inherited from a
    replacement slot, target argument or label-dependent branch.
    """
    t.require(not model.training and len(queries) == len(candidate_pools) > 0
              and candidate_micro_batch > 0, 'Invalid deterministic scoring batch')
    for query, pool in zip(queries, candidate_pools):
        t.validate_row(query, cat, labeled=False)
        t.require(len(pool) == len(set(pool)) > 0 and all(sid in cat['sid_ids'] for sid in pool),
                  'Candidate outside the unchanged author SID catalog')
    device = next(model.parameters()).device
    inputs, _ = t.collate(queries, cat, labeled=False)
    inputs = inputs.to(device); attention = inputs.ne(t.PAD)
    encoded = model.transformer.encoder(input_ids=inputs, attention_mask=attention,
                                         return_dict=True).last_hidden_state
    pairs = [(index, sid) for index, pool in enumerate(candidate_pools) for sid in pool]
    results = [[] for _ in queries]
    for start in range(0, len(pairs), candidate_micro_batch):
        batch = pairs[start:start + candidate_micro_batch]
        owner = torch.tensor([index for index, _ in batch], dtype=torch.long, device=device)
        sequences = [[*cat['sid_ids'][sid], t.EOS] for _, sid in batch]
        targets = torch.full((len(batch), max(map(len, sequences))), -100,
                             dtype=torch.long, device=device)
        for index, sequence in enumerate(sequences):
            targets[index, :len(sequence)] = torch.tensor(sequence, device=device)
        decoder = targets.new_full(targets.shape, t.PAD); decoder[:, 0] = t.BOS
        decoder[:, 1:] = targets[:, :-1].clamp_min(t.PAD)
        logits = model.transformer(encoder_outputs=BaseModelOutput(
            last_hidden_state=encoded.index_select(0, owner)),
            attention_mask=attention.index_select(0, owner),
            decoder_input_ids=decoder, use_cache=False, return_dict=True).logits
        valid = targets.ne(-100)
        logp = logits.float().log_softmax(-1).gather(-1, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        scores = logp.masked_fill(~valid, 0).sum(-1).tolist()
        for (index, _), score in zip(batch, scores):
            t.require(math.isfinite(score), 'Nonfinite full-vocabulary SID likelihood')
            results[index].append(float(score))
    t.require(all(len(result) == len(pool) for result, pool in zip(results, candidate_pools)),
              'Scoring changed pool cardinality')
    return results
