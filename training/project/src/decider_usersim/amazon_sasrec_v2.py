"""SASRec v2: fixed right-end positions, complete training-query coverage.

This module never edits or imports the frozen first SASRec implementation.
Training inputs are pre-cutoff item-ID prefixes; retrieval has no target
argument. Positions retain the same right end at max_length. Batch-global left
padding may be cropped; the absolute position offset is retained.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def read(path):
    return json.loads(Path(path).read_text())


def json_rows(path):
    with Path(path).open() as stream:
        for line in stream:
            require(bool(line.strip()), 'Blank v2 data record')
            yield json.loads(line)


@dataclass(frozen=True)
class SASRecV2Config:
    num_items: int
    hidden_dim: int = 128
    num_layers: int = 2
    num_heads: int = 2
    max_length: int = 200
    dropout: float = .2
    layer_norm_eps: float = 1e-8

    def __post_init__(self):
        require(all(type(v) is int and v > 0 for v in (self.num_items, self.hidden_dim,
                self.num_layers, self.num_heads, self.max_length)), 'Invalid v2 model dimensions')
        require(self.hidden_dim % self.num_heads == 0 and 0 <= self.dropout < 1
                and self.layer_norm_eps > 0, 'Invalid v2 attention/dropout/normalization')


class SASRecV2Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        h = config.hidden_dim
        self.attention_norm = nn.LayerNorm(h, eps=config.layer_norm_eps)
        self.attention = nn.MultiheadAttention(h, config.num_heads,
                                             dropout=config.dropout, batch_first=True)
        self.feedforward_norm = nn.LayerNorm(h, eps=config.layer_norm_eps)
        self.feedforward = nn.Sequential(nn.Linear(h, h), nn.Dropout(config.dropout),
                nn.ReLU(), nn.Linear(h, h), nn.Dropout(config.dropout))

    def forward(self, value, attention_mask, valid):
        normalized = self.attention_norm(value)
        attended = self.attention(normalized, normalized, normalized,
                                 attn_mask=attention_mask, need_weights=False)[0]
        value = (value + attended).masked_fill(~valid.unsqueeze(-1), 0)
        value = value + self.feedforward(self.feedforward_norm(value))
        return value.masked_fill(~valid.unsqueeze(-1), 0)


class SASRecV2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.item_embedding = nn.Embedding(config.num_items + 1, config.hidden_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(config.max_length + 1, config.hidden_dim, padding_idx=0)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(SASRecV2Block(config) for _ in range(config.num_layers))
        self.final_norm = nn.LayerNorm(config.hidden_dim, eps=config.layer_norm_eps)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        nn.init.xavier_uniform_(self.position_embedding.weight)
        self.enforce_padding_zero_()

    @torch.no_grad()
    def enforce_padding_zero_(self):
        self.item_embedding.weight[0].zero_()
        self.position_embedding.weight[0].zero_()

    def encode(self, sequences):
        require(sequences.dtype == torch.long and sequences.ndim == 2
                and 0 < sequences.shape[1] <= self.config.max_length,
                'V2 sequences must use the fixed right-aligned position grid')
        require(bool(((sequences >= 0) & (sequences <= self.config.num_items)).all()),
                'V2 item outside fit vocabulary')
        valid = sequences.ne(0)
        # A short history always ends at position max_length, exactly as inference.
        positions = torch.arange(self.config.max_length - sequences.shape[1] + 1,
                                 self.config.max_length + 1, device=sequences.device)
        positions = positions.expand_as(sequences) * valid
        value = self.item_embedding(sequences) * math.sqrt(self.config.hidden_dim)
        value = self.embedding_dropout(value + self.position_embedding(positions))
        value = value.masked_fill(~valid.unsqueeze(-1), 0)
        batch, length = sequences.shape
        future = torch.ones(length, length, dtype=torch.bool, device=sequences.device).triu(1)
        forbidden = future.unsqueeze(0) | ~valid.unsqueeze(1) | ~valid.unsqueeze(-1)
        diagonal = torch.eye(length, dtype=torch.bool, device=sequences.device).unsqueeze(0)
        forbidden = forbidden & ~(diagonal & ~valid.unsqueeze(-1))
        mask = forbidden[:, None].expand(batch, self.config.num_heads, length, length)
        mask = mask.reshape(batch * self.config.num_heads, length, length)
        for block in self.blocks:
            value = block(value, mask, valid)
        return self.final_norm(value).masked_fill(~valid.unsqueeze(-1), 0)

    def forward(self, sequences, positives, negatives):
        require(positives.shape == sequences.shape and negatives.ndim == 3
                and negatives.shape[:2] == sequences.shape and positives.dtype == negatives.dtype == torch.long,
                'Misaligned v2 query labels')
        require(bool(((positives >= 0) & (positives <= self.config.num_items)).all())
                and bool(((negatives >= 0) & (negatives <= self.config.num_items)).all()),
                'V2 positive/negative outside fit vocabulary')
        value = self.encode(sequences)
        positive = (value * self.item_embedding(positives)).sum(-1)
        negative = (value.unsqueeze(-2) * self.item_embedding(negatives)).sum(-1)
        return positive, negative

    @torch.inference_mode()
    def batch_topk(self, histories, k, *, item_pool, item_counts, item_chunk_size=32768):
        """Rank the full fit catalog, excluding complete histories; never access GT."""
        require(not self.training and type(k) is int and k > 0 and item_chunk_size > 0,
                'V2 retrieval requires eval mode and valid limits')
        pool = sorted(set(item_pool))
        require(pool and all(type(i) is int and 0 < i <= self.config.num_items for i in pool),
                'Invalid v2 fit catalog')
        require(len(item_counts) == self.config.num_items + 1, 'Popularity fallback differs from fit vocabulary')
        require(all(all(type(i) is int and 0 < i <= self.config.num_items for i in history)
                    for history in histories), 'Unknown/PAD ID in v2 retrieval history')
        result = [None] * len(histories)
        pool_positions = {item: i for i, item in enumerate(pool)}
        active = []
        popular = None
        for index, history in enumerate(histories):
            seen = set(history)
            available = len(pool) - sum(i in pool_positions for i in seen)
            if not history:
                # Empty histories must remain in the denominator; fallback uses fit counts only.
                if popular is None:
                    popular = sorted(pool, key=lambda i: (-item_counts[i], i))
                ranked = []
                for item in popular:
                    if item not in seen:
                        ranked.append(item)
                        if len(ranked) == k:
                            break
                result[index] = {'item_ids': ranked, 'scores': [float(item_counts[i]) for i in ranked],
                        'ranking_source': 'fit_popularity_fallback',
                        'known_history_count': len(history), 'available_candidates': available}
            elif available == 0:
                result[index] = {'item_ids': [], 'scores': [], 'ranking_source': 'sasrec_v2',
                                'known_history_count': len(history), 'available_candidates': 0}
            else:
                active.append(index)
        if not active:
            return result
        device = self.item_embedding.weight.device
        length = max(min(len(histories[index]), self.config.max_length) for index in active)
        sequences = torch.zeros(len(active), length, dtype=torch.long, device=device)
        for local, index in enumerate(active):
            suffix = histories[index][-self.config.max_length:]
            sequences[local, -len(suffix):] = torch.tensor(suffix, device=device)
        features = self.encode(sequences)[:, -1]
        best_ids = torch.empty(len(active), 0, dtype=torch.long, device=device)
        best_scores = torch.empty(len(active), 0, dtype=features.dtype, device=device)
        for start in range(0, len(pool), item_chunk_size):
            chunk = pool[start:start + item_chunk_size]
            ids = torch.tensor(chunk, dtype=torch.long, device=device)
            scores = features @ self.item_embedding(ids).T
            for local, index in enumerate(active):
                excluded = [pool_positions[i] - start for i in set(histories[index])
                            if i in pool_positions and start <= pool_positions[i] < start + len(chunk)]
                if excluded:
                    scores[local, torch.tensor(excluded, device=device)] = -torch.inf
            # Prior chunks contain smaller IDs than this chunk. Sort only the k saved
            # IDs, then one stable score sort makes ties follow ascending item ID.
            order = best_ids.argsort(dim=1)
            combined_ids = torch.cat((best_ids.gather(1, order), ids.expand(len(active), -1)), 1)
            combined_scores = torch.cat((best_scores.gather(1, order), scores), 1)
            order = combined_scores.argsort(dim=1, descending=True, stable=True)[:, :k]
            best_ids, best_scores = combined_ids.gather(1, order), combined_scores.gather(1, order)
        for local, index in enumerate(active):
            finite = torch.isfinite(best_scores[local])
            available = len(pool) - sum(i in pool_positions for i in set(histories[index]))
            require(int(finite.sum()) == min(k, available), 'Incomplete finite v2 candidates')
            result[index] = {'item_ids': best_ids[local][finite].cpu().tolist(),
                    'scores': best_scores[local][finite].float().cpu().tolist(), 'ranking_source': 'sasrec_v2',
                    'known_history_count': len(histories[index]),
                    'available_candidates': available}
        return result


def query_loss(positive_logits, negative_logits, sequences, positives, negatives, objective):
    require(positive_logits.shape == positives.shape == sequences.shape
            and negative_logits.shape == negatives.shape
            and negatives.shape[:2] == sequences.shape, 'Invalid v2 loss tensor shapes')
    mask = sequences.ne(0) & positives.ne(0)
    require(bool((negatives[mask] > 0).all()), 'Valid v2 query lacks a fit negative')
    require(bool((negatives[mask] != positives[mask][:, None]).all()),
            'V2 query negative repeats its positive')
    positive, negative = positive_logits[mask], negative_logits[mask]
    if objective == 'bce':
        value = F.softplus(-positive) + F.softplus(negative).mean(-1)
    elif objective == 'sampled_softmax':
        logits = torch.cat((positive[:, None], negative), -1)
        value = torch.logsumexp(logits, -1) - positive
    else:
        raise ValueError('Unknown v2 objective')
    return value.sum(), mask.sum()


def trim_collate(items):
    """Crop batch-global PAD columns, retaining aligned masks and right end."""
    sequence, positives, negatives = (torch.stack([item[i] for item in items]) for i in range(3))
    columns = sequence.ne(0).any(0).nonzero(as_tuple=False)
    start = int(columns[0]) if len(columns) else sequence.shape[1] - 1
    return sequence[:, start:], positives[:, start:], negatives[:, start:]


def window_specs(n_items, max_length):
    """Each adjacent query is supervised once; later windows retain old context."""
    require(n_items >= 2 and max_length >= 2, 'V2 windows need at least two items/positions')
    total = n_items - 1
    end = min(total, max_length)
    specs = [(0, end, 0)]
    stride = max(1, max_length // 2)
    while end < total:
        previous = end
        end = min(total, end + stride)
        specs.append((max(0, end - max_length), end, previous))
    return specs


class TrainingWindows(Dataset):
    def __init__(self, records, item_pool, max_length=200, n_negatives=1, seed=20261013, rank=0, epoch_state=None):
        require(records and n_negatives > 0, 'No v2 training data or negatives')
        self.records = records
        self.pool = np.asarray(sorted(set(item_pool)), dtype=np.int64)
        self.max_length, self.n_negatives = max_length, n_negatives
        self.seed, self.rank, self.epoch = seed, rank, 0
        self.epoch_state = epoch_state
        self.specs, self.seen = [], []
        self.valid_queries = 0
        self.no_negative_users = 0
        pool_set = set(self.pool.tolist())
        for index, record in enumerate(records):
            items, times = record['items'], record['timestamps']
            seen = np.asarray(sorted(set(items)), dtype=np.int64)
            self.seen.append(seen)
            require(all(i in pool_set for i in seen.tolist()), 'Training item outside fit catalog')
            if len(self.pool) - len(seen) == 0:
                self.no_negative_users += 1
                continue
            for start, end, loss_start in window_specs(len(items), max_length):
                count = int(np.count_nonzero(np.asarray(times[loss_start:end]) < np.asarray(times[loss_start + 1:end + 1])))
                if count:
                    self.specs.append((index, start, end, loss_start))
                    self.valid_queries += count
        require(self.specs and self.valid_queries > 0, 'No eligible v2 training queries')

    def set_epoch(self, epoch):
        self.epoch = epoch
        if self.epoch_state is not None:
            self.epoch_state.value = epoch

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, index):
        seq = np.zeros(self.max_length, dtype=np.int64)
        pos = np.zeros(self.max_length, dtype=np.int64)
        neg = np.zeros((self.max_length, self.n_negatives), dtype=np.int64)
        if index == -1:
            return tuple(torch.from_numpy(x) for x in (seq, pos, neg))
        user, start, end, loss_start = self.specs[index]
        record = self.records[user]
        items, times = record['items'], record['timestamps']
        offset = self.max_length - (end - start)
        seq[offset:] = items[start:end]
        pos[offset:] = items[start + 1:end + 1]
        for q in range(start, end):
            if q < loss_start or times[q] >= times[q + 1]:
                pos[offset + q - start] = 0
        valid = np.flatnonzero(pos)
        epoch = self.epoch if self.epoch_state is None else self.epoch_state.value
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.rank, epoch, index]))
        drawn = self.pool[rng.integers(0, len(self.pool), size=(len(valid), self.n_negatives))]
        rejected = np.isin(drawn, self.seen[user])
        # Vectorized generation/rejection; the rare dense-user fallback is bounded.
        for attempt in range(16):
            if not rejected.any():
                break
            drawn[rejected] = self.pool[rng.integers(0, len(self.pool), size=int(rejected.sum()))]
            rejected = np.isin(drawn, self.seen[user])
        if rejected.any():
            allowed = np.setdiff1d(self.pool, self.seen[user], assume_unique=True)
            require(len(allowed) > 0, 'No negative after full-fit-history exclusion')
            drawn[rejected] = allowed[rng.integers(0, len(allowed), size=int(rejected.sum()))]
        neg[valid] = drawn
        return tuple(torch.from_numpy(x) for x in (seq, pos, neg))


class DistributedWindowSampler(Sampler):
    def __init__(self, length, rank, world, global_batch, seed):
        require(length > 0 and 0 <= rank < world and global_batch % world == 0,
                'Invalid v2 distributed sampler')
        self.length, self.rank, self.world = length, rank, world
        self.global_batch, self.seed, self.epoch = global_batch, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        order = np.random.default_rng(self.seed + self.epoch).permutation(self.length).tolist()
        order += [-1] * ((-len(order)) % self.global_batch)
        return iter(order[self.rank::self.world])

    def __len__(self):
        return math.ceil(self.length / self.global_batch) * self.global_batch // self.world


def popularity_topk(histories, item_pool, item_counts, k):
    require(type(k) is int and k > 0, 'Invalid popularity k')
    ranked = sorted(item_pool, key=lambda i: (-item_counts[i], i))
    pool_set = set(item_pool)
    result = []
    for history in histories:
        seen = set(history)
        top = []
        for item in ranked:
            if item not in seen:
                top.append(item)
                if len(top) == k:
                    break
        result.append({'item_ids': top, 'scores': [float(item_counts[i]) for i in top],
                'known_history_count': len(history), 'ranking_source': 'fit_popularity',
                'available_candidates': len(item_pool) - sum(i in pool_set for i in seen)})
    return result


def ranking_totals(records, rankings, item_pool):
    """Metrics access GT only after target-free retrieval has completed."""
    require(len(records) == len(rankings), 'Incomplete v2 validation predictions')
    pool = set(item_pool)
    totals = np.zeros(10, dtype=np.float64)  # all, warm-unseen, empty, cold, repeat, h5,n5,h10,n10,shortpool
    for row, ranked in zip(records, rankings):
        totals[0] += 1
        target = row['target']
        history = row['history']
        totals[2] += not bool(history)
        if target is None or target not in pool:
            totals[3] += 1
        elif target in set(history):
            totals[4] += 1
        else:
            totals[1] += 1
        totals[9] += ranked.get('available_candidates', len(ranked['item_ids'])) < 10
        if target in ranked['item_ids']:
            position = ranked['item_ids'].index(target) + 1
            if position <= 5:
                totals[5] += 1
                totals[6] += 1 / math.log2(position + 1)
            if position <= 10:
                totals[7] += 1
                totals[8] += 1 / math.log2(position + 1)
    return totals


def metrics_from_totals(totals):
    total, warm, empty, cold, repeat, h5, n5, h10, n10, short = map(float, totals)
    require(total > 0, 'No v2 validation examples')
    return {'n_questions': int(total), 'n_warm_unseen': int(warm), 'n_empty_known_history': int(empty),
            'n_cold_target': int(cold), 'n_repeat_target': int(repeat), 'n_short_candidate_pool': int(short),
            'recall_at_5': h5 / total, 'ndcg_at_5': n5 / total,
            'recall_at_10': h10 / total, 'ndcg_at_10': n10 / total,
            'warm_unseen_recall_at_5': h5 / warm if warm else None,
            'warm_unseen_ndcg_at_5': n5 / warm if warm else None,
            'warm_unseen_recall_at_10': h10 / warm if warm else None,
            'warm_unseen_ndcg_at_10': n10 / warm if warm else None,
            'scope': 'fixed validation cohort; full fit catalog; complete seen-history filter; cold targets zero; empty history fit-popularity fallback'}


def capture_rng(device=None):
    result = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()}
    if device is not None and device.type == 'cuda':
        result['cuda'] = torch.cuda.get_rng_state(device)
    return result


def restore_rng(state, device=None):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if device is not None and device.type == 'cuda':
        torch.cuda.set_rng_state(state['cuda'], device)


def checkpoint_identity(directory, expected_config=None):
    directory = Path(directory).resolve()
    marker = read(directory / 'COMPLETE')
    require(marker.get('status') == 'PASS' and marker.get('schema') == 'amazon_sasrec_v2_checkpoint_v1'
            and set(marker.get('files_sha256', {})) ==
            {'model.pt', 'config.json', 'progress.json', 'training_state.pt'}, 'Incomplete v2 checkpoint')
    for name, expected in marker['files_sha256'].items():
        require(digest(directory / name) == expected, 'Changed v2 checkpoint file: ' + name)
    config, progress = read(directory / 'config.json'), read(directory / 'progress.json')
    require(expected_config is None or config == expected_config, 'V2 resume configuration differs')
    return {'path': str(directory), 'complete_sha256': digest(directory / 'COMPLETE'),
            'files_sha256': marker['files_sha256'], 'config': config, 'progress': progress}


def write_checkpoint(directory, model, optimizer, config, progress, rng_states):
    """Publish a full model/optimizer/all-rank RNG checkpoint with an exact seal."""
    import os
    import shutil
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        identity = checkpoint_identity(directory, config)
        require(identity['progress'] == progress, 'Existing v2 checkpoint progress differs')
        return identity
    temp = directory.with_name(directory.name + f'.tmp.{os.getpid()}')
    require(not temp.exists(), 'Unowned partial v2 checkpoint')
    temp.mkdir()
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save(state, temp / 'model.pt')
    torch.save({'optimizer': optimizer.state_dict(), 'progress': progress, 'config': config,
                'rng_by_rank': rng_states}, temp / 'training_state.pt')
    for name, value in (('config.json', config), ('progress.json', progress)):
        (temp / name).write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
    for name in ('model.pt', 'training_state.pt', 'config.json', 'progress.json'):
        with (temp / name).open('rb') as stream:
            os.fsync(stream.fileno())
    marker = {'status': 'PASS', 'schema': 'amazon_sasrec_v2_checkpoint_v1',
              'files_sha256': {name: digest(temp / name) for name in
                      ('model.pt', 'config.json', 'progress.json', 'training_state.pt')}}
    (temp / 'COMPLETE').write_text(json.dumps(marker, sort_keys=True, indent=2) + '\n')
    os.rename(temp, directory)
    return checkpoint_identity(directory, config)


def load_training_checkpoint(directory, model, optimizer, config, rank, world, device):
    identity = checkpoint_identity(directory, config)
    payload = torch.load(Path(directory) / 'training_state.pt', map_location='cpu', weights_only=False)
    require(payload['config'] == config and payload['progress'] == identity['progress']
            and len(payload['rng_by_rank']) == world, 'Incomplete v2 resume state')
    model.load_state_dict(torch.load(Path(directory) / 'model.pt', map_location='cpu', weights_only=True), strict=True)
    optimizer.load_state_dict(payload['optimizer'])
    restore_rng(payload['rng_by_rank'][rank], device)
    return identity['progress']
