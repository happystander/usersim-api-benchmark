"""GT-blind canonical Decider rendering of one complete 8--14 SID choice pool."""
from __future__ import annotations
import hashlib
import json
import random
from types import SimpleNamespace

import numpy as np
from .amazon_natural_rerank import input_hash, require, require_gt_free
from .sidreasoner_rerank import QUESTION, groups_from_catalog, project_query


class FixedOptions:
    def shuffle(self, values): pass
    def sample(self, *_): raise ValueError('A complete variable-K choice pool cannot be subsampled')


def pack_sid_query(query, ranking, groups, tokenizer, *, seed=42):
    """One native answer slot over all K options, including canonical wide labels."""
    from decider.prompt import build, MAX_OPTIONS, label_table
    require_gt_free(query)
    require(query == project_query(query), 'Unexpected variable-K query fields')
    require((query['sample_id'], query['domain'], query['user_id']) ==
            tuple(ranking[key] for key in ('sample_id', 'domain', 'user_id')), 'Ranking/query mismatch')
    sids, scores = ranking['candidate_sids'], ranking['candidate_scores']; k = len(sids)
    require(8 <= k <= 14 and len(scores) == k == len(set(sids)),
            'Expected one distinct complete 8--14 SID candidate pool')
    require(all(sid in groups for sid in sids) and all(np.isfinite(score) for score in scores)
            and all(scores[i] >= scores[i + 1] for i in range(k - 1)), 'Invalid ordered variable-K SID pool')
    item_groups = [[item['item_id'] for item in groups[sid]] for sid in sids]
    require(ranking['candidate_item_groups'] == item_groups, 'A colliding SID lost catalog aliases')
    order = list(range(k))
    salt = hashlib.sha256(f'{seed}\0domain-rl-var-k-shuffle-v4\0{query["sample_id"]}'.encode()).digest()
    random.Random(int.from_bytes(salt, 'big')).shuffle(order)
    prompt_sids = [sids[index] for index in order]
    options = [f'SID {sid} | Catalog items: ' + json.dumps(
        [{'item_id': item['item_id'], 'title': item['title']} for item in groups[sid]], ensure_ascii=False)
        for sid in prompt_sids]
    lines = [f'{i + 1}. Item {item} | SID {sid} | Title: {json.dumps(title, ensure_ascii=False)}'
        for i, (item, sid, title) in enumerate(zip(query['history_item_ids'], query['history_sids'], query['history_item_titles']))]
    context = 'Amazon user interaction history, oldest to newest.\n' + '\n'.join(lines)
    packed = build(SimpleNamespace(context=context, qs=[SimpleNamespace(text=QUESTION, options=options, gold=None)]),
        tokenizer, rng=FixedOptions(), max_options=MAX_OPTIONS, max_ctx_tokens=2**31 - 1,
        layout='state_first', chat=None)
    require(packed['golds'] == [-1] and packed['perms'] == [list(range(k))]
            and packed['slots'] == [len(packed['ids']) - 1] and packed['nopts'] == [k],
            'Canonical complete-pool native Decider layout changed')
    require(len(packed['ids']) <= 10000, 'Complete author history/options exceed 10000 tokens; refusing truncation')
    native = {key: packed[key] for key in ('ids', 'slots', 'nopts')}
    record = {key: query[key] for key in ('sample_id', 'domain', 'user_id', 'split')}
    record.update(candidate_item_ids=list(sids), candidate_scores=list(scores),
        prompt_candidate_item_ids=prompt_sids, prompt_original_ranks=[i + 1 for i in order],
        candidate_sid_item_groups=item_groups, candidate_unit='author_semantic_id_group',
        n_options=k, requested_k=k, permutation_seed=seed,
        option_rendering='canonical_wide_single_token_letters' if k > 10 else 'canonical_narrow_letters',
        history_available_count=len(lines), history_kept_count=len(lines), history_start_index=0,
        sequence_length=len(native['ids']), input_ids_sha256=input_hash(native['ids']))
    if k > 10:
        names, labels, _ = label_table(tokenizer)
        require(len(labels) == MAX_OPTIONS and len(set(labels[:k])) == k, 'Native wide option labels changed')
        record.update(option_label_names=names[:k], option_label_token_ids=labels[:k])
    require_gt_free(native); require_gt_free(record)
    return native, record
