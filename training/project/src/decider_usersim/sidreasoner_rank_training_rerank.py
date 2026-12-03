"""Append real, GT-blind within-pool TIGER rank to unchanged training options."""
from copy import deepcopy
import json
from types import SimpleNamespace

from .amazon_natural_rerank import input_hash, require, require_gt_free
from .sidreasoner_var_k_rerank import FixedOptions, QUESTION, pack_sid_query, project_query
from .sidreasoner_tiger_candidate_score import candidate_ranks

RANK_SUFFIX = ' | TIGER retrieval rank: {rank} of {k}'
PROMPT_VARIANT = 'train_true_tiger_rank_v5'


def unchanged_record(record):
    changed = {'sequence_length', 'input_ids_sha256', 'prompt_variant',
               'candidate_tiger_scores', 'candidate_tiger_ranks', 'prompt_tiger_ranks'}
    return {key: value for key, value in record.items() if key not in changed}


def pack_rank_training_query(query, original_record, scored, groups, tokenizer):
    from decider.prompt import build, MAX_OPTIONS
    require_gt_free(query); require_gt_free(original_record); require_gt_free(scored)
    require(query == project_query(query), 'Only GT-free unchanged author queries are allowed')
    sids = original_record['candidate_item_ids']; k = len(sids)
    require(8 <= k <= 14 and query['sample_id'] == original_record['sample_id'] == scored['sample_id']
            and scored['candidate_sids'] == sids
            and scored['candidate_tiger_ranks'] == candidate_ranks(sids, scored['candidate_tiger_scores']),
            'Real candidate likelihoods/ranks do not match the unchanged training pool')
    ranking = {key: original_record[key] for key in ('sample_id', 'domain', 'user_id')}
    ranking.update(candidate_sids=sids, candidate_scores=original_record['candidate_scores'],
                   candidate_item_groups=original_record['candidate_sid_item_groups'])
    original_native, reconstructed = pack_sid_query(query, ranking, groups, tokenizer,
                                                    seed=original_record['permutation_seed'])
    reconstructed['index'] = original_record['index']
    require(reconstructed == original_record, 'Original author history/pool/shuffle/rendering changed')
    rank_map = dict(zip(sids, scored['candidate_tiger_ranks']))
    prompt_ranks = [rank_map[sid] for sid in original_record['prompt_candidate_item_ids']]
    options = [f'SID {sid} | Catalog items: ' + json.dumps(
        [{'item_id': item['item_id'], 'title': item['title']} for item in groups[sid]], ensure_ascii=False)
        + RANK_SUFFIX.format(rank=rank, k=k)
        for sid, rank in zip(original_record['prompt_candidate_item_ids'], prompt_ranks)]
    lines = [f'{i+1}. Item {item} | SID {sid} | Title: {json.dumps(title, ensure_ascii=False)}'
        for i, (item, sid, title) in enumerate(zip(query['history_item_ids'], query['history_sids'],
                                                query['history_item_titles']))]
    context = 'Amazon user interaction history, oldest to newest.\n' + '\n'.join(lines)
    packed = build(SimpleNamespace(context=context, qs=[SimpleNamespace(text=QUESTION, options=options, gold=None)]),
        tokenizer, rng=FixedOptions(), max_options=MAX_OPTIONS, max_ctx_tokens=2**31-1,
        layout='state_first', chat=None)
    require(packed['golds'] == [-1] and packed['perms'] == [list(range(k))]
            and packed['slots'] == [len(packed['ids'])-1] and packed['nopts'] == [k],
            'Rank suffix changed complete-pool native Decider encoding')
    require(len(packed['ids']) <= 10000, 'Full history plus rank text exceeds 10000; refusing truncation')
    native = {key: packed[key] for key in ('ids', 'slots', 'nopts')}
    record = deepcopy(original_record)
    record.update(sequence_length=len(native['ids']), input_ids_sha256=input_hash(native['ids']),
                  prompt_variant=PROMPT_VARIANT, candidate_tiger_scores=scored['candidate_tiger_scores'],
                  candidate_tiger_ranks=scored['candidate_tiger_ranks'], prompt_tiger_ranks=prompt_ranks)
    require(unchanged_record(record) == unchanged_record(original_record), 'Rank text changed original fields')
    require_gt_free(native); require_gt_free(record)
    return original_native, native, record
