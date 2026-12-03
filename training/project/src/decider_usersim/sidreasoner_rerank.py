"""GT-blind reranking of the author's semantic-ID recommendation classes.

SID collisions are deliberately retained. One option denotes one SID and shows
all catalog titles associated with it, never a GT-dependent representative.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
from .amazon_natural_rerank import (
    FILES, SCHEMA, NaturalRerankDataset, canonical, digest, input_hash, require,
    require_gt_free,
)

QUESTION = 'Which candidate semantic-ID group best predicts the next user interaction? Choose one using only the ordered interaction history.'


class FixedOptions:
    def shuffle(self, values):
        pass


def groups_from_catalog(catalog):
    groups = defaultdict(list)
    known = set()
    for item in catalog:
        require(set(item) >= {'item_id', 'sid', 'title'} and item['item_id'] not in known,
                'Duplicate or incomplete author catalog item')
        require(all(isinstance(item[k], str) and item[k] for k in ('item_id', 'sid', 'title')),
                'Catalog item/SID/title must be nonempty strings')
        known.add(item['item_id']); groups[item['sid']].append(dict(item))
    return {sid: sorted(items, key=lambda item: item['item_id']) for sid, items in groups.items()}


def project_query(raw):
    keys = ('sample_id', 'domain', 'user_id', 'split', 'history_item_ids', 'history_item_titles', 'history_sids')
    query = {key: raw[key] for key in keys}
    n = len(query['history_item_ids'])
    require(n == len(query['history_item_titles']) == len(query['history_sids']) and n <= 10,
            'Author history window changed')
    require_gt_free(query)
    return query


def pack_sid_query(query, ranking, groups, tokenizer, *, seed=42):
    """Permit seen SIDs, keep the exact author's ten-item history, no GT read."""
    from decider.prompt import build, MAX_OPTIONS
    require_gt_free(query)
    require(query == project_query(query), 'Unexpected query fields')
    require((query['sample_id'], query['domain'], query['user_id']) ==
            tuple(ranking[key] for key in ('sample_id', 'domain', 'user_id')), 'Ranking/query mismatch')
    sids, scores = ranking['candidate_sids'], ranking['candidate_scores']
    require(len(sids) == len(scores) == min(10, len(groups)) and len(sids) == len(set(sids)),
            'Every query needs its unchanged distinct natural Top-10 SID pool')
    require(all(sid in groups for sid in sids) and all(np.isfinite(score) for score in scores)
            and all(scores[i] >= scores[i+1] for i in range(len(scores)-1)), 'Invalid ordered SID ranking')
    item_groups = [[item['item_id'] for item in groups[sid]] for sid in sids]
    require(ranking['candidate_item_groups'] == item_groups, 'A colliding SID lost catalog members')
    order = list(range(len(sids)))
    salt = hashlib.sha256(f'{seed}\0author-sid-pool\0{query["sample_id"]}'.encode()).digest()
    random.Random(int.from_bytes(salt, 'big')).shuffle(order)
    prompt_sids = [sids[i] for i in order]
    options = [f'SID {sid} | Catalog items: ' + json.dumps(
        [{'item_id': item['item_id'], 'title': item['title']} for item in groups[sid]], ensure_ascii=False)
        for sid in prompt_sids]
    lines = [f'{i+1}. Item {item} | SID {sid} | Title: {json.dumps(title, ensure_ascii=False)}'
        for i, (item, sid, title) in enumerate(zip(query['history_item_ids'], query['history_sids'], query['history_item_titles']))]
    context = 'Amazon user interaction history, oldest to newest.\n' + '\n'.join(lines)
    question = SimpleNamespace(text=QUESTION, options=options, gold=None)
    packed = build(SimpleNamespace(context=context, qs=[question]), tokenizer,
        rng=FixedOptions(), max_options=MAX_OPTIONS, max_ctx_tokens=2**31-1,
        layout='state_first', chat=None)
    require(packed['golds'] == [-1] and packed['perms'] == [list(range(len(sids)))]
            and packed['slots'] == [len(packed['ids'])-1], 'Canonical GT-free Decider layout changed')
    require(len(packed['ids']) <= 10000, 'The complete author history/options exceed 10000 tokens; do not silently truncate')
    native = {key: packed[key] for key in ('ids', 'slots', 'nopts')}
    record = {key: query[key] for key in ('sample_id', 'domain', 'user_id', 'split')}
    record.update(candidate_item_ids=list(sids), candidate_scores=list(scores),
        prompt_candidate_item_ids=prompt_sids, prompt_original_ranks=[i+1 for i in order],
        candidate_sid_item_groups=item_groups, candidate_unit='author_semantic_id_group',
        n_options=len(sids), requested_k=10, permutation_seed=seed,
        history_available_count=len(lines), history_kept_count=len(lines), history_start_index=0,
        sequence_length=len(native['ids']), input_ids_sha256=input_hash(native['ids']))
    require_gt_free(native); require_gt_free(record)
    return native, record


def write_sid_cache(raw_rows, rankings, catalog, tokenizer, out, labels_out, *, seed=42, evidence=None, tokenizer_pins=None):
    """Same inference-only six-file format; supervision is written separately."""
    out, labels_out = Path(out).resolve(), Path(labels_out).resolve()
    require(out != labels_out and not out.is_relative_to(labels_out) and not labels_out.is_relative_to(out),
            'Labels must live outside inference input')
    require(not out.exists() and not labels_out.exists(), 'Refuse overwriting native cache')
    raw, ranked = list(raw_rows), list(rankings)
    rankmap = {row['sample_id']: row for row in ranked}
    require(len(rankmap) == len(ranked) == len(raw) and set(rankmap) == {row['sample_id'] for row in raw},
            'Native input must cover every official split row exactly once')
    groups = groups_from_catalog(catalog)
    out.mkdir(parents=True); labels_out.mkdir(parents=True)
    names = {'tokens': 'tokens.bin', 'records': 'records.jsonl', **{key: key+'.npy' for key in ('token_offsets','lengths','slots','nopts')}}
    arrays = {'token_offsets': [0], 'lengths': [], 'slots': [], 'nopts': []}; domains = defaultdict(lambda: {'n_questions':0})
    with (out/names['tokens']).open('wb') as tokens, (out/names['records']).open('wb') as records, (labels_out/'labels.jsonl').open('wb') as labels:
        for index, row in enumerate(raw):
            query = project_query(row)
            native, record = pack_sid_query(query, rankmap[row['sample_id']], groups, tokenizer, seed=seed)
            record['index'] = index
            tokens.write(np.asarray(native['ids'], dtype='<u4').tobytes()); records.write(canonical(record)+b'\n')
            arrays['token_offsets'].append(arrays['token_offsets'][-1]+len(native['ids']))
            arrays['lengths'].append(len(native['ids'])); arrays['slots'].append(native['slots'][0]); arrays['nopts'].append(record['n_options'])
            label = {key: row[key] for key in ('sample_id','domain','user_id','split','target_item_id','target_sid')}
            label['target_group_size'] = len(groups[row['target_sid']])
            labels.write(canonical(label)+b'\n'); domains[row['domain']]['n_questions'] += 1
    for key, dtype in {'token_offsets':'<u8','lengths':'<u4','slots':'<i4','nopts':'<u2'}.items():
        np.save(out/names[key], np.asarray(arrays[key], dtype=dtype), allow_pickle=False)
    manifest = {'schema':SCHEMA, 'status':'PASS', 'n_questions':len(raw), 'max_length':10000,
        'requested_k':10, 'split':raw[0]['split'] if raw else 'test', 'layout':'plain state_first',
        'candidate_unit':'author_semantic_id_group', 'catalog_collision_policy':'Every SID option shows all mapped item titles in deterministic item-ID order',
        'candidate_policy':'Unchanged natural full-catalog beam-10 SID pools, including seen SIDs; no GT insertion',
        'context_policy':'Exact complete author-provided history window, at most ten interactions; no artificial ratings or timestamps',
        'source_evidence_sha256':evidence or {}, 'tokenizer_files_sha256':tokenizer_pins or {}, 'domains':dict(domains),
        'temperature':1.0, 'permutation_seed':seed, 'outside_training_option_counts':False,
        'files':{key:{'file':name,'bytes':(out/name).stat().st_size,'sha256':digest(out/name)} for key,name in names.items()}}
    def atomic(path, value):
        temp = path.with_name(path.name+'.tmp'); temp.write_bytes(canonical(value)+b'\n'); temp.replace(path)
    atomic(out/'manifest.json',manifest); atomic(out/'COMPLETE',{'status':'PASS','manifest_sha256':digest(out/'manifest.json')})
    label_manifest = {'schema':'sidreasoner_rerank_labels_v1','n_questions':len(raw),
        'native_manifest_sha256':digest(out/'manifest.json'),'labels_file':'labels.jsonl',
        'labels_sha256':digest(labels_out/'labels.jsonl')}
    atomic(labels_out/'manifest.json',label_manifest);atomic(labels_out/'COMPLETE',{'status':'PASS','manifest_sha256':digest(labels_out/'manifest.json')})
    NaturalRerankDataset(out)
    return manifest
