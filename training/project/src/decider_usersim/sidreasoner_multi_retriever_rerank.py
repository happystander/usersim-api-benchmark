"""Exact-item multi-retriever pools rendered for the TIGER-trained native Decider.

One option is one real retrieved item, even when two items share a semantic ID.
The author history is preserved; supervision is a separate post-scoring join.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np

from .amazon_natural_rerank import (
    FILES, SCHEMA, NaturalRerankDataset, canonical, digest, input_hash,
    ranking_metrics, require, require_gt_free,
)
from .sidreasoner_rerank import FixedOptions, QUESTION, project_query

TRANSFER_SCHEMA = 'sidreasoner_multi_retriever_exact_item_transfer_native_v1'
LABEL_SCHEMA = 'sidreasoner_multi_retriever_exact_item_transfer_labels_v1'
RETRIEVERS = {'caser': 'Caser', 'gru4rec': 'GRU4Rec', 'hstu': 'HSTU', 'letter': 'LETTER'}
RANK_SUFFIX = ' | {model} retrieval rank: {rank} of {k}'
COUNTS = {'amazon_industrial': {'validation': 4532, 'test': 4533},
          'amazon_games': {'validation': 6142, 'test': 6142},
          'amazon_office': {'validation': 4866, 'test': 4866}}


def atomic(path, value):
    path = Path(path); temp = path.with_name(path.name + '.tmp')
    temp.write_bytes(canonical(value) + b'\n'); temp.replace(path)


def catalog_index(catalog):
    result = {}
    for item in catalog:
        require(isinstance(item, dict) and all(isinstance(item.get(k), str) and item[k]
                for k in ('item_id', 'sid', 'title')) and item['item_id'] not in result,
                'Catalog must contain unique actual items with static title and SID')
        result[item['item_id']] = {k: item[k] for k in ('item_id', 'sid', 'title')}
    require(bool(result), 'Empty catalog')
    return result


def pack_query(query, ranking, catalog, tokenizer, *, variant, seed=20261020):
    """Keep exact item candidates and full author history; never inspect a label."""
    from decider.prompt import build, MAX_OPTIONS
    require_gt_free(query); require_gt_free(ranking)
    require(query == project_query(query) and variant in ('A', 'C'),
            'Only projected author history and A/C prompts are supported')
    require(all(query[k] == ranking.get(k) for k in ('sample_id', 'domain', 'user_id', 'split')),
            'Query and natural retrieval identities differ')
    model = ranking.get('retriever_model')
    require(model in RETRIEVERS, 'Natural ranking must name an approved retriever')
    ids, scores = ranking['candidate_item_ids'], ranking['candidate_scores']
    require(len(ids) == len(set(ids)) == len(scores) == 10 and all(item in catalog for item in ids),
            'Need exactly ten distinct real catalog items; no regrouping or injection')
    require(all(type(score) in (int, float) and np.isfinite(score) for score in scores)
            and all(scores[i] >= scores[i+1] for i in range(9)),
            'Retriever scores must be finite and descending')
    for item, sid, title in zip(query['history_item_ids'], query['history_sids'], query['history_item_titles']):
        require(item in catalog and catalog[item]['sid'] == sid and catalog[item]['title'] == title,
                'Author history metadata differs from the sealed catalog')
    order = list(range(10))
    salt = hashlib.sha256(f'{seed}\0multi-retriever-exact-item-transfer\0{query["sample_id"]}'.encode()).digest()
    random.Random(int.from_bytes(salt, 'big')).shuffle(order)
    prompt_ids = [ids[i] for i in order]
    options = []
    for item, i in zip(prompt_ids, order):
        payload = catalog[item]
        # Keep familiar SID-group syntax but show exactly the real candidate.
        text = f'SID {payload["sid"]} | Catalog items: ' + json.dumps(
            [{'item_id': item, 'title': payload['title']}], ensure_ascii=False)
        if variant == 'A': text += RANK_SUFFIX.format(model=RETRIEVERS[model], rank=i+1, k=10)
        options.append(text)
    lines = [f'{i+1}. Item {item} | SID {sid} | Title: {json.dumps(title, ensure_ascii=False)}'
        for i, (item, sid, title) in enumerate(zip(query['history_item_ids'],
            query['history_sids'], query['history_item_titles']))]
    packed = build(SimpleNamespace(context='Amazon user interaction history, oldest to newest.\n'
        + '\n'.join(lines), qs=[SimpleNamespace(text=QUESTION, options=options, gold=None)]),
        tokenizer, rng=FixedOptions(), max_options=MAX_OPTIONS, max_ctx_tokens=2**31-1,
        layout='state_first', chat=None)
    require(packed['golds'] == [-1] and packed['perms'] == [list(range(10))]
            and packed['slots'] == [len(packed['ids'])-1] and packed['nopts'] == [10],
            'GT-free complete-pool native layout changed')
    require(len(packed['ids']) <= 10000, 'Full author history plus ten options exceeds 10000; refusing truncation')
    native = {key: packed[key] for key in ('ids', 'slots', 'nopts')}
    sids = [catalog[item]['sid'] for item in ids]
    row = {key: query[key] for key in ('sample_id', 'domain', 'user_id', 'split')}
    row.update(candidate_item_ids=list(ids), candidate_scores=list(scores),
        candidate_sids=sids, prompt_candidate_item_ids=prompt_ids,
        prompt_candidate_sids=[catalog[item]['sid'] for item in prompt_ids],
        prompt_original_ranks=[i+1 for i in order], candidate_unit='exact_catalog_item',
        retrieval_model=model, rank_hint_mode=variant,
        rank_hint_mask=[variant == 'A'] * 10, n_options=10, requested_k=10,
        permutation_seed=seed, history_available_count=len(lines), history_kept_count=len(lines),
        history_start_index=0, sequence_length=len(native['ids']), input_ids_sha256=input_hash(native['ids']),
        sid_collision_count=10-len(set(sids)))
    require_gt_free(native); require_gt_free(row)
    return native, row


class TransferDataset(NaturalRerankDataset):
    def __init__(self, directory, *, verify_hashes=True):
        super().__init__(directory, verify_hashes=verify_hashes)
        manifest = self.manifest
        require(manifest.get('transfer_schema') == TRANSFER_SCHEMA
                and manifest.get('candidate_unit') == 'exact_catalog_item'
                and manifest.get('retrieval_model') in RETRIEVERS
                and manifest.get('rank_hint_variant') in ('A', 'C')
                and manifest.get('requested_k') == 10 and manifest.get('temperature') == 1.,
                'Wrong exact-item multi-retriever cache')
        require(manifest.get('domain') in COUNTS and manifest.get('split') in ('validation', 'test')
                and len(self) == manifest['n_questions'] and len(self) > 0,
                'Invalid official transfer cohort')
        for i, row in enumerate(self.rows):
            require(row['domain'] == manifest['domain'] and row['split'] == manifest['split']
                    and row['sample_id'] == f'{row["domain"]}:{row["split"]}:{i:08d}'
                    and row['candidate_unit'] == 'exact_catalog_item'
                    and row['retrieval_model'] == manifest['retrieval_model'] and row['n_options'] == 10
                    and row['rank_hint_mode'] == manifest['rank_hint_variant']
                    and row['rank_hint_mask'] == [manifest['rank_hint_variant'] == 'A'] * 10
                    and len(row['candidate_sids']) == 10
                    and row['prompt_candidate_sids'] == [row['candidate_sids'][row['candidate_item_ids'].index(item)]
                        for item in row['prompt_candidate_item_ids']]
                    and row['sid_collision_count'] == 10-len(set(row['candidate_sids']))
                    and row['history_start_index'] == 0
                    and 0 <= row['history_available_count'] == row['history_kept_count'] <= 10,
                    'Exact-item, rank-mask, official row or complete history changed')


def write_cache(queries, rankings, catalog, tokenizer, out, *, variant, seed=20261020,
                evidence=None, tokenizer_pins=None, require_full_count=True):
    """Produce inference files without taking supervision as an argument."""
    out = Path(out).resolve(); require(not out.exists(), 'Refuse overwriting immutable native cache')
    queries, rankings = list(queries), list(rankings); items = catalog_index(catalog)
    rankmap = {row['sample_id']: row for row in rankings}
    require(len(queries) > 0 and len(rankmap) == len(rankings) == len(queries)
            and set(rankmap) == {row['sample_id'] for row in queries}, 'Natural ranking omitted or duplicated queries')
    domain, split = queries[0]['domain'], queries[0]['split']
    model = rankings[0].get('retriever_model')
    require(model in RETRIEVERS and all(row.get('retriever_model') == model for row in rankings),
            'Natural rankings mix or omit retriever identities')
    require(domain in COUNTS and split in COUNTS[domain], 'Wrong author split')
    if require_full_count: require(len(queries) == COUNTS[domain][split], 'Refuse a partial official split')
    out.mkdir(parents=True)
    names = {'tokens': 'tokens.bin', 'records': 'records.jsonl',
        **{key: key+'.npy' for key in ('token_offsets', 'lengths', 'slots', 'nopts')}}
    arrays = {'token_offsets': [0], 'lengths': [], 'slots': [], 'nopts': []}
    collisions = 0
    with (out/names['tokens']).open('wb') as tokens, (out/names['records']).open('wb') as records:
        for index, query in enumerate(queries):
            require(query['domain'] == domain and query['split'] == split
                    and query['sample_id'] == f'{domain}:{split}:{index:08d}', 'Author row order/coverage changed')
            native, row = pack_query(query, rankmap[query['sample_id']], items, tokenizer, variant=variant, seed=seed)
            row['index'] = index; collisions += row['sid_collision_count'] > 0
            tokens.write(np.asarray(native['ids'], dtype='<u4').tobytes()); records.write(canonical(row)+b'\n')
            arrays['token_offsets'].append(arrays['token_offsets'][-1]+len(native['ids']))
            arrays['lengths'].append(len(native['ids'])); arrays['slots'].append(native['slots'][0]); arrays['nopts'].append(10)
    for key, dtype in {'token_offsets': '<u8', 'lengths': '<u4', 'slots': '<i4', 'nopts': '<u2'}.items():
        np.save(out/names[key], np.asarray(arrays[key], dtype=dtype), allow_pickle=False)
    manifest = {'schema': SCHEMA, 'transfer_schema': TRANSFER_SCHEMA, 'status': 'PASS',
        'domain': domain, 'split': split, 'n_questions': len(queries), 'requested_k': 10,
        'max_length': 10000, 'layout': 'plain state_first', 'candidate_unit': 'exact_catalog_item',
        'retrieval_model': model, 'rank_hint_variant': variant, 'temperature': 1.,
        'candidate_policy': 'Unchanged natural retriever Top-10 actual catalog items; no insertion, regrouping or score fusion',
        'catalog_collision_policy': 'Separate real-item options; each displays only its actual candidate item metadata',
        'context_policy': 'Exact author-provided ordered history window, at most ten interactions; no truncation',
        'option_order_policy': 'Seeded sample-ID permutation independent of ranking order and supervision; identical across A/C',
        'questions_with_candidate_sid_collisions': collisions,
        'permutation_seed': seed, 'full_official_split': require_full_count,
        'source_evidence_sha256': evidence or {}, 'tokenizer_files_sha256': tokenizer_pins or {},
        'domains': {domain: {'n_questions': len(queries)}},
        'files': {key: {'file': name, 'bytes': (out/name).stat().st_size, 'sha256': digest(out/name)}
            for key, name in names.items()}}
    atomic(out/'manifest.json', manifest); atomic(out/'COMPLETE',
        {'status': 'PASS', 'manifest_sha256': digest(out/'manifest.json')})
    TransferDataset(out)
    return manifest


def write_labels(labels, catalog, native, out):
    """Separate CPU-only label binding, never used by the inference packer."""
    data = TransferDataset(native); out = Path(out).resolve()
    require(not out.exists() and not out.is_relative_to(data.directory)
            and not data.directory.is_relative_to(out), 'Labels must live outside immutable inference input')
    labels = list(labels); items = catalog_index(catalog)
    counts = Counter(item['sid'] for item in items.values())
    require(len(labels) == len(data), 'Supervision omitted official rows')
    out.mkdir(parents=True)
    with (out/'labels.jsonl').open('wb') as handle:
        for row, label in zip(data.rows, labels):
            require(all(row[key] == label[key] for key in ('sample_id', 'domain', 'user_id', 'split')),
                    'Separate label and inference identities differ')
            target = label['target_item_id']; require(target in items, 'GT is outside the sealed author catalog')
            require(label['target_sid'] == items[target]['sid'], 'GT SID differs from sealed catalog')
            saved = {key: label[key] for key in ('sample_id', 'domain', 'user_id', 'split', 'target_item_id', 'target_sid')}
            saved['target_group_size'] = counts[label['target_sid']]
            handle.write(canonical(saved)+b'\n')
    atomic(out/'manifest.json', {'schema': LABEL_SCHEMA, 'n_questions': len(labels),
        'native_manifest_sha256': digest(data.directory/'manifest.json'), 'labels_file': 'labels.jsonl',
        'labels_sha256': digest(out/'labels.jsonl')})
    atomic(out/'COMPLETE', {'status': 'PASS', 'manifest_sha256': digest(out/'manifest.json')})


def exact_item_metrics(predictions, labels):
    result = ranking_metrics(predictions, labels)
    # The older shared metric kernel names its first ranking sasrec. Expose a
    # truthful, algorithm-neutral name without changing that frozen kernel.
    for summary in [result['overall'], *result['by_domain'].values()]:
        summary['models']['retriever'] = summary['models'].pop('sasrec')
        summary['delta_decider_minus_retriever'] = summary.pop('delta_decider_minus_sasrec')
    for row in result['per_query']:
        row['retriever'] = row.pop('sasrec')
    truth = {row['sample_id']: row for row in labels}; details = {}
    for prediction in predictions:
        label = truth[prediction['sample_id']]
        require(prediction['split'] == label['split'], 'Exact-item split differs')
        present = label['target_item_id'] in prediction['candidate_item_ids']
        sid_present = label['target_sid'] in prediction['candidate_sids']
        details[prediction['sample_id']] = {
            'target_item_id': label['target_item_id'], 'target_sid': label['target_sid'],
            'target_group_size': label['target_group_size'], 'gt_exact_item_in_pool': present,
            'gt_sid_in_pool': sid_present, 'gt_sid_only_in_pool': sid_present and not present,
            'candidate_sid_collision_count': prediction['sid_collision_count']}
    for row in result['per_query']: row['collision_diagnostics'] = details[row['sample_id']]
    result['metric_unit'] = 'exact_catalog_item_id'
    result['collision_diagnostics'] = {
        'n_questions': len(predictions),
        'questions_with_candidate_sid_collisions': sum(row['sid_collision_count'] > 0 for row in predictions),
        'exact_gt_in_pool_count': sum(row['gt_exact_item_in_pool'] for row in details.values()),
        'sid_gt_in_pool_count_diagnostic_only': sum(row['gt_sid_in_pool'] for row in details.values()),
        'sid_only_matches_not_credited': sum(row['gt_sid_only_in_pool'] for row in details.values()),
        'policy': 'Only the actual target item ID earns credit; another item with the same SID never does'}
    return result


def paired_retriever_bootstrap(rows, *, resamples=2000, seed=20261020):
    """Reuse paired arithmetic with an explicit, neutral baseline metric name."""
    from .amazon_natural_rerank import paired_user_bootstrap
    adapted = [dict(row, sasrec=row['retriever']) for row in rows]
    return paired_user_bootstrap(adapted, resamples=resamples, seed=seed)
