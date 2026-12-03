"""Source-domain response baselines with explicit feature and label boundaries.

DIN's local activation unit follows the author demo (sigmoid MLP, scaled
softmax).  KuaiSimResponse retains KuaiSim's feedback/history Transformer and
behavior-specific dot-product response head. Both use categorical heads for
our supplied tasks, an explicit extension to the authors' binary objectives.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from functools import lru_cache
from typing import Any

import torch
from torch import nn

ARCHITECTURES = ('din', 'kuaisim_response')
METADATA_KEYS = frozenset(('title', 'name', 'genres', 'genre', 'category_path',
    'category_path_en', 'categories', 'item_type', 'duration_ms', 'author_id',
    'caption_word_ids', 'plot_summary', 'overview', 'director', 'stars', 'year'))
FORBIDDEN_TARGET = frozenset(('rating', 'score', 'label', 'label_index', 'response',
    'past_response', 'feedback', 'review', 'review_text', 'reviewText',
    'is_click', 'click', 'like', 'follow', 'share', 'watch_time', 'watch_ratio'))
FEEDBACK_KEYS = ('click', 'like', 'follow', 'share', 'complete_view', 'short_view',
                 'over_duration', 'long_view', 'watch_time_raw', 'watch_ratio_raw', 'rating')


def digest_object(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':')).encode()).hexdigest()


def _metadata(value: dict) -> dict:
    """Only known item attributes become features; no generic free-text field."""
    return {k: value[k] for k in sorted(METADATA_KEYS & value.keys())}


def _safe_target(value: dict) -> dict:
    if not isinstance(value, dict):
        raise ValueError('target_item must be a sanitized metadata object')
    forbidden = FORBIDDEN_TARGET & value.keys()
    if forbidden:
        raise ValueError('Target feedback/review must not become model input: ' + ','.join(sorted(forbidden)))
    return _metadata(value)


def _identity(value: dict, domain: str) -> str:
    # MovieLens visible histories contain titles, so use titles on both sides.
    keys = ('title', 'name', 'movie_id', 'item_id') if domain == 'movielens' else ('video_id', 'item_id', 'title', 'name')
    for key in keys:
        if key in value and value[key] is not None:
            return domain + ':' + str(value[key])
    return domain + ':__unknown__'


def _feedback(value: dict) -> list[float]:
    response = value.get('past_response', {})
    if not isinstance(response, dict):
        raise ValueError('Historical feedback must be an object')
    result = []
    for key in FEEDBACK_KEYS:
        raw = value.get(key, response.get(key, 0.)) if key == 'rating' else response.get(key, 0.)
        try: number = float(raw)
        except (TypeError, ValueError): number = 0.
        if not math.isfinite(number): raise ValueError('Nonfinite historical feedback')
        if key == 'watch_time_raw': number = math.log1p(max(number, 0.)) / 15.
        elif key == 'watch_ratio_raw': number = min(max(number, 0.), 5.) / 5.
        elif key == 'rating': number = min(max(number, 0.), 5.) / 5.
        else: number = float(bool(number))
        result.append(number)
    return result


def visible_features(row: dict) -> dict:
    """Read only user ID, supplied complete history lines and target metadata."""
    domain = row['domain']
    if domain not in ('kuaisar', 'movielens'):
        raise ValueError('This ID-based baseline is source-domain only')
    target = row.get('target_item')
    if isinstance(target, str):
        target = json.loads(target)
    target_meta = _safe_target(target)
    history = []
    partial = 0
    for value in row.get('history_lines', []):
        if isinstance(value, str):
            try: value = json.loads(value)
            except (ValueError, TypeError): partial += 1; continue
        if isinstance(value, list) and domain == 'movielens' and len(value) >= 4:
            value = {'title': value[1], 'genres': value[2], 'rating': value[3]}
        if not isinstance(value, dict): partial += 1; continue
        history.append({'key': _identity(value, domain), 'metadata': _metadata(value),
                        'feedback': _feedback(value)})
    order = row.get('metadata_sanitized', {}).get('history_order', 'newest-first')
    if order in ('newest-first', 'newest_first', 'most-recent-first'):
        history.reverse()
    elif order not in ('oldest-first', 'oldest_first', 'chronological'):
        raise ValueError('Unknown visible history order: ' + str(order))
    return {'user': domain + ':' + str(row.get('user_id', '__unknown__')),
        'target': {'key': _identity(target, domain), 'metadata': target_meta},
        'history': history, 'partial_lines_ignored': partial}


def tokens(value: dict, buckets: int, limit: int) -> list[int]:
    return list(_cached_tokens(json.dumps(value, sort_keys=True, ensure_ascii=False), buckets, limit))


@lru_cache(maxsize=100000)
def _cached_tokens(text: str, buckets: int, limit: int) -> tuple[int, ...]:
    words = re.findall(r'\w+', text.lower())[:limit]
    return tuple(1 + int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), 'little') % buckets for w in words)


def fit_preprocessor(rows: list[dict], labels: list[dict], max_history=128,
                     feature_buckets=8192, max_metadata_tokens=24) -> dict:
    """Only TRAIN inputs determine ID vocabularies and task cardinalities."""
    users, items, specs = {}, {}, {}
    for row, label in zip(rows, labels):
        feat = visible_features(row)
        users.setdefault(feat['user'], len(users) + 1)
        for item in [feat['target'], *feat['history']]:
            items.setdefault(item['key'], len(items) + 1)
        key = row['domain'] + '/' + row['task']
        spec = {'n_options': int(label['n_options']), 'option_values': row.get('option_values')}
        if key in specs and specs[key] != spec:
            raise ValueError('Task option semantics changed inside training data')
        specs[key] = spec
    if not specs: raise ValueError('No source training tasks')
    return {'schema': 'source_response_features_v1', 'users': users, 'items': items,
        'specs': dict(sorted(specs.items())), 'max_history': max_history,
        'feature_buckets': feature_buckets, 'max_metadata_tokens': max_metadata_tokens,
        'feedback_keys': list(FEEDBACK_KEYS), 'id_vocabulary_source': 'training_inputs_only',
        'target_metadata_allowlist': sorted(METADATA_KEYS),
        'transfer_scope': 'source-domain held-out only; unknown IDs use zero embedding'}


def collate_response(rows: list[dict], labels: list[dict] | None, prep: dict) -> dict:
    b, h, m = len(rows), prep['max_history'], prep['max_metadata_tokens']
    out = {'users': torch.zeros(b, dtype=torch.long), 'target_ids': torch.zeros(b, dtype=torch.long),
        'target_features': torch.zeros((b, m), dtype=torch.long),
        'history_ids': torch.zeros((b, h), dtype=torch.long),
        'history_features': torch.zeros((b, h, m), dtype=torch.long),
        'history_feedback': torch.zeros((b, h, len(FEEDBACK_KEYS))),
        'history_mask': torch.zeros((b, h), dtype=torch.bool),
        'task_ids': torch.zeros(b, dtype=torch.long), 'labels': torch.zeros(b, dtype=torch.long)}
    task_keys = list(prep['specs'])
    if labels is None:
        labels = [{'n_options': len(row['options']), 'label_index': -100} for row in rows]
    for i, (row, label) in enumerate(zip(rows, labels)):
        key = row['domain'] + '/' + row['task']
        if key not in prep['specs'] or int(label['n_options']) != prep['specs'][key]['n_options'] or row.get('option_values') != prep['specs'][key]['option_values']:
            raise ValueError('Evaluation task/domain/option semantics were not trained')
        feat = visible_features(row)
        out['users'][i] = prep['users'].get(feat['user'], 0)
        out['target_ids'][i] = prep['items'].get(feat['target']['key'], 0)
        ids = tokens(feat['target']['metadata'], prep['feature_buckets'], m)
        out['target_features'][i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        for j, item in enumerate(feat['history'][-h:]):
            out['history_mask'][i, j] = True
            out['history_ids'][i, j] = prep['items'].get(item['key'], 0)
            ids = tokens(item['metadata'], prep['feature_buckets'], m)
            out['history_features'][i, j, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            out['history_feedback'][i, j] = torch.tensor(item['feedback'])
        out['task_ids'][i] = task_keys.index(key)
        out['labels'][i] = int(label['label_index'])
    return out


class SourceResponseModel(nn.Module):
    def __init__(self, prep: dict, architecture='din', dim=32, dropout=.1):
        super().__init__()
        if architecture not in ARCHITECTURES: raise ValueError('Unknown response architecture')
        self.architecture, self.prep, self.dim = architecture, prep, dim
        self.item_embedding = nn.Embedding(len(prep['items']) + 1, dim, padding_idx=0)
        self.user_embedding = nn.Embedding(len(prep['users']) + 1, dim, padding_idx=0)
        self.metadata_embedding = nn.Embedding(prep['feature_buckets'] + 1, dim, padding_idx=0)
        self.feedback_encoder = nn.Linear(len(FEEDBACK_KEYS), dim)
        self.item_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.specs = list(prep['specs'].values())
        self.max_options = max(s['n_options'] for s in self.specs)
        if architecture == 'din':
            self.local_activation = nn.Sequential(nn.Linear(4*dim, 80), nn.Sigmoid(),
                nn.Linear(80, 40), nn.Sigmoid(), nn.Linear(40, 1))
            self.history_projection = nn.Linear(dim, dim)
            self.tower = nn.Sequential(nn.LayerNorm(4*dim), nn.Linear(4*dim, 80),
                nn.Sigmoid(), nn.Dropout(dropout), nn.Linear(80, 40), nn.Sigmoid())
            self.heads = nn.ModuleList(nn.Linear(40, s['n_options']) for s in self.specs)
        else:
            self.positions = nn.Embedding(prep['max_history'], dim)
            layer = nn.TransformerEncoderLayer(2*dim, 4, dim_feedforward=64,
                dropout=dropout, batch_first=True)
            self.transformer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.state_norm = nn.LayerNorm(dim)
            self.behavior_attention = nn.Sequential(nn.Linear(3*dim, 128), nn.ReLU(),
                nn.Dropout(dropout), nn.Linear(128, sum(s['n_options'] for s in self.specs)*dim))
        self.enforce_padding_zero_()

    def enforce_padding_zero_(self):
        with torch.no_grad():
            for emb in (self.item_embedding, self.user_embedding, self.metadata_embedding):
                emb.weight[0].zero_()

    def item_encoding(self, ids, metadata):
        values = self.metadata_embedding(metadata)
        mask = metadata.ne(0).unsqueeze(-1)
        pooled = (values * mask).sum(-2) / mask.sum(-2).clamp_min(1)
        return self.item_norm(self.item_embedding(ids) + pooled)

    def forward(self, batch):
        target = self.item_encoding(batch['target_ids'], batch['target_features'])
        history = self.item_encoding(batch['history_ids'], batch['history_features'])
        mask = batch['history_mask']
        feedback = self.feedback_encoder(batch['history_feedback'])
        user = self.user_embedding(batch['users'])
        if self.architecture == 'din':
            keys = history + feedback
            query = target[:, None, :].expand_as(keys)
            scores = self.local_activation(torch.cat((query, keys, query-keys, query*keys), -1)).squeeze(-1)
            scores = (scores / math.sqrt(self.dim)).masked_fill(~mask, -1e9)
            weights = scores.softmax(-1) * mask
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
            interest = self.history_projection((weights[..., None]*keys).sum(1))
            hidden = self.tower(torch.cat((interest, target, interest*target, user), -1))
        else:
            positions = torch.arange(mask.shape[1], device=mask.device)
            enc = self.dropout(history + self.positions(positions)[None])
            sequence = torch.cat((enc, feedback), -1)
            # Each nonempty sequence is left-aligned; padding never enters the
            # causal state. Empty histories get one zero, explicitly valid key.
            safe_mask = mask.clone(); empty = ~safe_mask.any(-1)
            safe_mask[empty, 0] = True
            sequence = sequence.masked_fill(~mask[..., None], 0.)
            causal = torch.triu(torch.ones((mask.shape[1], mask.shape[1]),
                device=mask.device, dtype=torch.bool), diagonal=1)
            encoded = self.transformer(sequence, mask=causal, src_key_padding_mask=~safe_mask)
            last = (mask.long().sum(-1)-1).clamp_min(0)
            state = encoded[torch.arange(len(last), device=last.device), last]
            state = state.masked_fill(empty[:, None], 0.)
            behavior = self.behavior_attention(torch.cat((state, user), -1))
            behavior = self.state_norm(behavior.reshape(len(last), -1, self.dim))
            all_scores = (behavior * target[:, None]).mean(-1)
        result = torch.full((len(target), self.max_options), -torch.inf,
                            device=target.device, dtype=target.dtype)
        offset = 0
        for task, spec in enumerate(self.specs):
            chosen = batch['task_ids'].eq(task)
            n = spec['n_options']
            if chosen.any():
                result[chosen, :n] = self.heads[task](hidden[chosen]) if self.architecture == 'din' else all_scores[chosen, offset:offset+n]
            offset += n
        return result
