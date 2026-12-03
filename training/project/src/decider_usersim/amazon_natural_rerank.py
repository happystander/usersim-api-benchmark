"""GT-free joint-choice inputs and item ranking metrics for natural SASRec pools.

Candidate generation is frozen before this module runs. Labels are a separate
join used only by ranking_metrics; neither native packing nor scoring reads GT.
"""
from __future__ import annotations
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace
import numpy as np

SCHEMA = 'amazon_natural_candidate_rerank_native_v1'
QUESTION = 'Which candidate item will this user interact with next? Choose one item using only their prior interactions.'
PREFIX = 'Amazon user interaction history (oldest to newest). Rating records are past implicit item interactions.\n'
FILES = ('tokens', 'token_offsets', 'lengths', 'slots', 'nopts', 'records')
FORBIDDEN = frozenset(('gold', 'golds', 'target', 'target_item_id', 'target_rating', 'correct_index', 'label', 'labels', 'gt_injected', 'gt_present'))


def require(condition, message):
    if not condition: raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''): h.update(block)
    return h.hexdigest()


def canonical(value): return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
def input_hash(ids): return hashlib.sha256(np.asarray(ids, dtype='<u4').tobytes()).hexdigest()


def require_gt_free(value):
    if isinstance(value, dict):
        require(not FORBIDDEN.intersection(value) and not any(isinstance(key,str) and key.startswith(('target_','gold_','gt_')) for key in value), 'Supervision leaked into inference inputs')
        for entry in value.values(): require_gt_free(entry)
    elif isinstance(value, list):
        for entry in value: require_gt_free(entry)


def static_item_text(item, payload, *, history=False):
    """Safe static fields only; review aggregates/target flags/ranks are ignored."""
    def clean(value, limit):
        return ' '.join(value.split())[:limit] if isinstance(value, str) else ''
    pieces = [f'Item {item}', clean(payload.get('title'), 180)]
    category = clean(payload.get('categories'), 120)
    if category: pieces.append('Category: ' + category)
    attributes = payload.get('attributes') or {}
    allowed = ('Brand', 'Manufacturer', 'Material', 'Platform', 'Color', 'Size', 'Style')
    attrs = '; '.join(f'{key}: {clean(attributes[key], 70)}' for key in allowed if isinstance(attributes, dict) and clean(attributes.get(key), 70))
    if attrs: pieces.append(attrs[:150])
    if not history: pieces.extend(clean(payload.get(key), 180) for key in ('features', 'description'))
    return ' | '.join(piece for piece in pieces if piece)


def project_history(raw):
    """Discard every target field before rendering. Preserve complete past rows."""
    ids, times, ratings = raw['history_item_ids'], raw['history_timestamps'], raw['history_ratings']
    require(len(ids) == len(times) == len(ratings), 'History lengths disagree')
    require(all(type(t) is int and t > 0 for t in times) and times == sorted(times), 'Historical timestamps are invalid')
    require(all(isinstance(item, str) and item for item in ids), 'Historical item ID is invalid')
    require(all(type(r) in (int, float) and math.isfinite(r) for r in ratings), 'Historical ratings invalid')
    return {'sample_id': raw['sample_id'], 'domain': raw['domain'], 'user_id': raw['user_id'],
            'history_item_ids': list(ids), 'history_timestamps': list(times), 'history_ratings': list(ratings)}


def validate_ranking(query, ranking, requested_k):
    require(ranking['sample_id'] == query['sample_id'] and ranking['domain'] == query['domain'], 'Ranking/query identity differs')
    ids, scores = ranking['candidate_item_ids'], ranking['candidate_scores']
    require(type(requested_k) is int and 1 <= requested_k <= 255, 'Native joint option count must be in 1..255')
    require(isinstance(ids, list) and len(ids) <= requested_k and len(ids) == len(scores)
            and all(isinstance(item, str) and item for item in ids) and len(set(ids)) == len(ids), 'Invalid natural candidate pool')
    require(all(type(score) in (int, float) and math.isfinite(score) for score in scores)
            and all(scores[i] >= scores[i+1] for i in range(len(scores)-1)), 'SASRec original scores must be finite and ranked descending')
    require(not set(ids).intersection(query['history_item_ids']), 'SASRec candidates include an already observed item')


class CanonicalOptions:
    def shuffle(self, values): pass
    def sample(self, *_): raise ValueError('Natural candidate pool may never be subsampled or GT-injected')


def pack_query(query, ranking, metadata, tokenizer, *, requested_k=10, seed=20261013, max_length=10000):
    """One entire shuffled pool, one native slot; maximal complete history suffix."""
    from decider.prompt import build, MAX_OPTIONS
    require_gt_free(query)
    require(max_length == 10000, 'Primary reranker token budget is exactly 10000')
    validate_ranking(query, ranking, requested_k)
    original = list(ranking['candidate_item_ids']); order = list(range(len(original)))
    salted = hashlib.sha256(f'{seed}\0natural-pool\0{query["domain"]}\0{query["sample_id"]}'.encode()).digest()
    random.Random(int.from_bytes(salted, 'big')).shuffle(order)
    shuffled = [original[i] for i in order]
    options = [static_item_text(item, metadata.get(item, {})) for item in shuffled]
    lines = [f'{timestamp} | {static_item_text(item, metadata.get(item, {}), history=True)} | rating={rating:g}'
             for item, timestamp, rating in zip(query['history_item_ids'], query['history_timestamps'], query['history_ratings'])]
    if not options:
        # No artificial candidate is created. Empty pools remain in all denominators.
        native = {'ids': [], 'slots': [], 'nopts': [0]}; start = len(lines)
    else:
        q = SimpleNamespace(text=QUESTION, options=options, gold=None)
        def encode(start):
            result = build(SimpleNamespace(context=PREFIX + '\n'.join(lines[start:]), qs=[q]), tokenizer,
                           rng=CanonicalOptions(), max_options=MAX_OPTIONS, max_ctx_tokens=2**31-1,
                           layout='state_first', chat=None)
            require(result['perms'] == [list(range(len(options)))] and result['golds'] == [-1]
                    and result['slots'] == [len(result['ids'])-1], 'GT-free canonical native contract changed')
            return {key: result[key] for key in ('ids', 'slots', 'nopts')}
        start = len(lines); native = encode(start)
        require(len(native['ids']) < max_length, 'Complete candidate pool exhausts native token budget; grouping softmax is prohibited')
        size = len(native['ids'])
        while start and size + len(tokenizer.encode('\n' + lines[start-1], add_special_tokens=False)) <= max_length:
            start -= 1; size += len(tokenizer.encode('\n' + lines[start], add_special_tokens=False))
        native = encode(start)
        while len(native['ids']) > max_length and start < len(lines): start += 1; native = encode(start)
        while start:
            previous = encode(start-1)
            if len(previous['ids']) > max_length: break
            start -= 1; native = previous
        require(not lines or start < len(lines), 'No complete historical interaction fits; do not silently drop query')
    row = {'sample_id': query['sample_id'], 'domain': query['domain'], 'user_id': query['user_id'],
           'candidate_item_ids': original, 'candidate_scores': list(ranking['candidate_scores']),
           'prompt_candidate_item_ids': shuffled, 'prompt_original_ranks': [i+1 for i in order],
           'n_options': len(original), 'requested_k': requested_k, 'permutation_seed': seed, 'history_available_count': len(lines),
           'history_kept_count': len(lines)-start, 'history_start_index': start,
           'sequence_length': len(native['ids']), 'input_ids_sha256': input_hash(native['ids'])}
    require_gt_free(row); require_gt_free(native)
    return native, row


def inference_collate(items, pad_id):
    """Same right padding and slot layout as Decider, with no fake gold tensor."""
    import torch
    require(items and all(item['nopts'][0] > 0 for item in items), 'Empty pools are handled without a forward pass')
    require(all('golds' not in item for item in items), 'Inference collator must never consume gold')
    length = ((max(len(item['ids']) for item in items) + 63) // 64) * 64
    ids = torch.full((len(items), length), pad_id, dtype=torch.long); attention = torch.zeros_like(ids)
    for index, item in enumerate(items):
        ids[index, :len(item['ids'])] = torch.tensor(item['ids']); attention[index, :len(item['ids'])] = 1
    return {'input_ids': ids, 'attention_mask': attention,
            'slot_idx': torch.tensor([item['slots'][0] for item in items]),
            'slot_batch': torch.arange(len(items)), 'nopts': torch.tensor([item['nopts'][0] for item in items])}


class NaturalRerankDataset:
    """Inference-only six-file native cache: never opens supervision files."""
    def __init__(self, directory, *, verify_hashes=True):
        self.directory = Path(directory).resolve()
        self.manifest = json.loads((self.directory/'manifest.json').read_text())
        marker = json.loads((self.directory/'COMPLETE').read_text())
        require(marker.get('status') == 'PASS' and marker.get('manifest_sha256') == digest(self.directory/'manifest.json')
                and self.manifest.get('schema') == SCHEMA and self.manifest.get('max_length') == 10000
                and set(self.manifest.get('files', {})) == set(FILES), 'Invalid GT-free native cache seal')
        require_gt_free(self.manifest)
        paths = {}
        for name, spec in self.manifest['files'].items():
            path = (self.directory/spec['file']).resolve()
            require(path.is_relative_to(self.directory) and path.stat().st_size == spec['bytes'], 'Native file escaped or changed size')
            if verify_hashes: require(digest(path) == spec['sha256'], 'Native file hash changed: '+name)
            paths[name] = path
        self.rows = [json.loads(line) for line in paths['records'].read_text().splitlines()]
        require(len(self.rows) == self.manifest['n_questions'] and len({row['sample_id'] for row in self.rows}) == len(self.rows), 'Native query coverage changed')
        self.tokens = np.memmap(paths['tokens'], mode='r', dtype='<u4') if paths['tokens'].stat().st_size else np.array([], dtype='<u4')
        self.offsets = np.load(paths['token_offsets'], mmap_mode='r', allow_pickle=False)
        self.lengths = np.load(paths['lengths'], mmap_mode='r', allow_pickle=False)
        self.slots = np.load(paths['slots'], mmap_mode='r', allow_pickle=False)
        self.nopts = np.load(paths['nopts'], mmap_mode='r', allow_pickle=False)
        require(len(self.offsets) == len(self.rows)+1 and all(len(x) == len(self.rows) for x in (self.lengths,self.slots,self.nopts))
                and self.offsets[0] == 0 and self.offsets[-1] == len(self.tokens), 'Native ragged coverage differs')
        for i in range(len(self.rows)): self[i]
    def __len__(self): return len(self.rows)
    def __getitem__(self, index):
        row = self.rows[index]; require_gt_free(row)
        a,b = int(self.offsets[index]),int(self.offsets[index+1]); ids = self.tokens[a:b].astype(np.int64).tolist()
        k = int(self.nopts[index]); slot = int(self.slots[index])
        require(row['index'] == index and b-a == row['sequence_length'] == int(self.lengths[index]) and 0 <= len(ids) <= 10000
                and input_hash(ids) == row['input_ids_sha256'] and k == row['n_options'] == len(row['candidate_item_ids'])
                and len(set(row['candidate_item_ids'])) == k and sorted(row['prompt_candidate_item_ids']) == sorted(row['candidate_item_ids'])
                and (slot == len(ids)-1 if k else slot == -1 and not ids), 'Native row/item identity changed')
        require(len(row['candidate_scores'])==k and all(type(v) in (int,float) and math.isfinite(v) for v in row['candidate_scores'])
                and all(row['candidate_scores'][i]>=row['candidate_scores'][i+1] for i in range(k-1))
                and type(row['permutation_seed']) is int and 0<=row['history_kept_count']<=row['history_available_count']
                and row['history_start_index']+row['history_kept_count']==row['history_available_count'], 'Native candidate/history metadata changed')
        require(row['prompt_original_ranks'] == [row['candidate_item_ids'].index(item)+1 for item in row['prompt_candidate_item_ids']], 'Prompt mapping changed')
        return {'ids': ids, 'slots': [slot] if k else [], 'nopts': [k]}


def prediction_record(row, logits, probabilities):
    k = row['n_options']; require(len(logits) == len(probabilities) == k, 'One joint probability required for each pool item')
    if k:
        require(all(type(z) in (int,float) and math.isfinite(z) for z in logits)
                and all(type(p) in (int,float) and math.isfinite(p) and 0 <= p <= 1 for p in probabilities)
                and abs(math.fsum(probabilities)-1) <= 1e-5, 'Invalid joint probabilities')
        shift = [z-max(logits) for z in logits]; denom=math.fsum(math.exp(z) for z in shift)
        require(all(abs(p-math.exp(z)/denom) <= 2e-6 for p,z in zip(probabilities,shift)), 'Probabilities differ from joint T=1 logits')
    by_item = dict(zip(row['prompt_candidate_item_ids'], probabilities))
    ranked = sorted(row['candidate_item_ids'], key=lambda item: (-by_item[item], row['candidate_item_ids'].index(item)))
    result = {**row, 'logits': list(logits), 'probabilities': list(probabilities), 'reranked_item_ids': ranked,
              'candidate_rankings': [{'item_id': item,'probability':by_item[item],'original_score':row['candidate_scores'][i],'original_rank':i+1,'new_rank':ranked.index(item)+1}
                                     for i,item in enumerate(row['candidate_item_ids'])]}
    require_gt_free(result)
    return result


def validate_prediction(record, row):
    expected = prediction_record(row, record['logits'], record['probabilities'])
    require(record == expected, 'Prediction query/mapping/rank/probability fields changed')


def ranking_metrics(predictions, labels):
    """Missing/cold GT stays in denominators; inputs are joined only after scoring."""
    require(len({row['sample_id'] for row in labels}) == len(labels), 'Duplicate labels')
    truth = {row['sample_id']:row for row in labels}
    require(len({row['sample_id'] for row in predictions}) == len(predictions) and set(truth) == {row['sample_id'] for row in predictions}, 'Metric query/label coverage differs')
    rows=[]
    for prediction in predictions:
        label=truth[prediction['sample_id']]
        require(label['domain']==prediction['domain'] and label['user_id']==prediction['user_id'], 'GT/query identity differs')
        gt=label['target_item_id']; base=prediction['candidate_item_ids']; new=prediction['reranked_item_ids']
        require(len(base)==len(set(base)) and set(base)==set(new) and len(base)==len(new), 'Reranker altered candidate pool')
        values={'sample_id':prediction['sample_id'],'domain':prediction['domain'],'user_id':prediction['user_id'], 'pool_size':len(base)}
        for name,items in [('sasrec',base),('decider',new)]:
            rank=items.index(gt)+1 if gt in items else None
            values[name]={'gt_rank':rank,'pool_recall':int(rank is not None),'mrr_at_pool':1/rank if rank else 0.0}
            for k in (1,5,10): values[name][f'recall_at_{k}']=int(rank is not None and rank<=k)
            for k in (5,10): values[name][f'ndcg_at_{k}']=1/math.log2(rank+1) if rank is not None and rank<=k else 0.0
        require(values['sasrec']['pool_recall']==values['decider']['pool_recall'], 'Pool recall changed during reranking')
        if len(base)<=10: require(values['sasrec']['recall_at_10']==values['decider']['recall_at_10'], 'Top10 pool recall must be invariant')
        rows.append(values)
    def summary(group):
        n=len(group); keys=('recall_at_1','recall_at_5','recall_at_10','ndcg_at_5','ndcg_at_10','mrr_at_pool','pool_recall')
        models={name:{key:math.fsum(row[name][key] for row in group)/n if n else None for key in keys} for name in ('sasrec','decider')}
        return {'n_questions':n,'models':models,'delta_decider_minus_sasrec':{key:models['decider'][key]-models['sasrec'][key] if n else None for key in keys},
                'gt_absent_count':sum(not row['sasrec']['pool_recall'] for row in group)}
    domains=defaultdict(list)
    for row in rows:domains[row['domain']].append(row)
    return {'overall':summary(rows),'by_domain':{key:summary(value) for key,value in sorted(domains.items())},
            'per_query':rows,'pool_recall_invariant':True,'top10_recall_invariant':all(row['pool_size']<=10 for row in rows)}


def paired_user_bootstrap(rows, *, resamples=2000, seed=42):
    """Same users and query weights sampled on both rankings; cluster by global user ID."""
    require(resamples > 0, 'Bootstrap repetitions must be positive')
    groups=defaultdict(list)
    for row in rows:groups[str(row['user_id'])].append(row)
    if not groups:return {'n_users':0,'resamples':resamples,'intervals':{}}
    groups=list(groups.values()); keys=('recall_at_1','recall_at_5','recall_at_10','ndcg_at_5','ndcg_at_10','mrr_at_pool')
    sums=np.array([[math.fsum(row['decider'][key]-row['sasrec'][key] for row in group) for key in keys] for group in groups])
    counts=np.array([len(group) for group in groups]); rng=np.random.default_rng(seed); samples=[]
    for _ in range(resamples):
        selected=rng.integers(0,len(groups),len(groups)); samples.append(sums[selected].sum(axis=0)/counts[selected].sum())
    limits=np.quantile(np.asarray(samples),[.025,.975],axis=0)
    return {'n_users':len(groups),'resamples':resamples,'seed':seed,'unit':'global user_id clustered paired query-weighted bootstrap',
            'intervals':{key:{'low':float(limits[0,i]),'high':float(limits[1,i])} for i,key in enumerate(keys)}}
