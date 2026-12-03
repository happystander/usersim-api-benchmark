"""Causal SASRec on an independently frozen, pre-cutoff Amazon item corpus.

This is an independent PyTorch implementation of Kang & McAuley's SASRec
(ICDM 2018), using the author's linked PyTorch implementation's pre-LN option.
Sources verified 2026-10-11:
  https://arxiv.org/abs/1808.09781
  https://github.com/kang205/SASRec
  https://github.com/pmixer/SASRec.pytorch/tree/main/python

Differences made explicit: padding keys are masked; padded query outputs and
both padding embeddings are zero; real-position indices ignore left padding;
negative pools contain only fit-prefix items; tied-time next-item labels are
masked. Retrieval receives history and a catalog, never a future target.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import Dataset, Sampler

SOURCES = {
    'paper': 'https://arxiv.org/abs/1808.09781',
    'author_implementation': 'https://github.com/kang205/SASRec',
    'author_linked_pytorch': 'https://github.com/pmixer/SASRec.pytorch/tree/main/python',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(part)
    return result.hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


@dataclass(frozen=True)
class SASRecConfig:
    num_items: int
    hidden_dim: int = 64
    num_layers: int = 2
    num_heads: int = 2
    max_length: int = 200
    dropout: float = .2
    layer_norm_eps: float = 1e-8

    def __post_init__(self):
        require(all(type(v) is int and v > 0 for v in
                    (self.num_items, self.hidden_dim, self.num_layers, self.num_heads, self.max_length)),
                'SASRec dimensions must be positive integers')
        require(self.hidden_dim % self.num_heads == 0, 'Attention heads must divide hidden dimension')
        require(0 <= self.dropout < 1 and self.layer_norm_eps > 0, 'Invalid dropout/normalization')


class SASRecBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        h = config.hidden_dim
        self.attention_norm = nn.LayerNorm(h, eps=config.layer_norm_eps)
        self.attention = nn.MultiheadAttention(h, config.num_heads, dropout=config.dropout, batch_first=True)
        self.feedforward_norm = nn.LayerNorm(h, eps=config.layer_norm_eps)
        self.feedforward = nn.Sequential(nn.Linear(h, h), nn.Dropout(config.dropout), nn.ReLU(),
                                         nn.Linear(h, h), nn.Dropout(config.dropout))

    def forward(self, value, attention_mask, valid):
        normalized = self.attention_norm(value)
        attended = self.attention(normalized, normalized, normalized,
                                  attn_mask=attention_mask, need_weights=False)[0]
        value = (value + attended).masked_fill(~valid.unsqueeze(-1), 0)
        value = value + self.feedforward(self.feedforward_norm(value))
        return value.masked_fill(~valid.unsqueeze(-1), 0)


class SASRec(nn.Module):
    def __init__(self, config: SASRecConfig):
        super().__init__()
        self.config = config
        self.item_embedding = nn.Embedding(config.num_items + 1, config.hidden_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(config.max_length + 1, config.hidden_dim, padding_idx=0)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(SASRecBlock(config) for _ in range(config.num_layers))
        self.final_norm = nn.LayerNorm(config.hidden_dim, eps=config.layer_norm_eps)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        nn.init.xavier_uniform_(self.position_embedding.weight)
        self.enforce_padding_zero_()

    @torch.no_grad()
    def enforce_padding_zero_(self):
        self.item_embedding.weight[0].zero_()
        self.position_embedding.weight[0].zero_()

    def _check_ids(self, ids):
        require(ids.dtype == torch.long and ids.ndim == 2 and ids.shape[1] > 0,
                'Item sequences must be nonempty [batch,length] int64 tensors')
        require(ids.shape[1] <= self.config.max_length, 'Sequence exceeds SASRec encoder limit')
        require(bool(((ids >= 0) & (ids <= self.config.num_items)).all()), 'Item index outside fitted vocabulary')

    def encode(self, sequences: Tensor):
        self._check_ids(sequences)
        valid = sequences.ne(0)
        batch, length = sequences.shape
        positions = (valid.long().cumsum(dim=1) * valid.long())
        value = self.item_embedding(sequences) * math.sqrt(self.config.hidden_dim)
        value = self.embedding_dropout(value + self.position_embedding(positions))
        value = value.masked_fill(~valid.unsqueeze(-1), 0)
        future = torch.ones(length, length, dtype=torch.bool, device=sequences.device).triu(1)
        forbidden = future.unsqueeze(0) | ~valid.unsqueeze(1)
        # A padding query may attend its own dummy zero, preventing an all-masked
        # softmax. Real queries can never attend padding keys or future keys.
        forbidden = forbidden | ~valid.unsqueeze(-1)
        diagonal = torch.eye(length, dtype=torch.bool, device=sequences.device).unsqueeze(0)
        forbidden = forbidden & ~(diagonal & ~valid.unsqueeze(-1))
        attention_mask = forbidden[:, None].expand(batch, self.config.num_heads, length, length)
        attention_mask = attention_mask.reshape(batch * self.config.num_heads, length, length)
        for block in self.blocks:
            value = block(value, attention_mask, valid)
        return self.final_norm(value).masked_fill(~valid.unsqueeze(-1), 0)

    def forward(self, sequences: Tensor, positives: Tensor, negatives: Tensor):
        require(positives.shape == sequences.shape and negatives.shape == sequences.shape,
                'Positive and negative labels must align with sequence positions')
        self._check_ids(positives)
        self._check_ids(negatives)
        value = self.encode(sequences)
        return ((value * self.item_embedding(positives)).sum(-1),
                (value * self.item_embedding(negatives)).sum(-1))

    def last_features(self, sequences):
        valid = sequences.ne(0)
        require(bool(valid.any(dim=1).all()), 'Cannot retrieve from an empty history')
        features = self.encode(sequences)
        last = torch.arange(sequences.shape[1], device=sequences.device).expand_as(sequences)
        last = last.masked_fill(~valid, -1).max(dim=1).values
        return features[torch.arange(len(sequences), device=sequences.device), last]

    @torch.inference_mode()
    def batch_topk(self, histories_as_ids: Sequence[Sequence[int]], k=10, *,
                   exclude_seen=True, item_pool=None, item_chunk_size=65536):
        """Retrieve model-ranked distinct items; no target ID is accepted.

        The encoder uses at most the last 200 items. Filtering uses the complete
        provided history. Ties are resolved by ascending item ID, reproducibly.
        """
        require(not self.training, 'Candidate generation requires model.eval()')
        require(type(k) is int and k > 0 and type(item_chunk_size) is int and item_chunk_size > 0,
                'Invalid retrieval limits')
        histories = [list(history) for history in histories_as_ids]
        require(bool(histories) and all(history for history in histories), 'Histories must be nonempty')
        require(all(type(item) is int and 1 <= item <= self.config.num_items
                    for history in histories for item in history), 'History contains unknown/PAD items')
        pool = sorted(set(range(1, self.config.num_items + 1) if item_pool is None else item_pool))
        require(bool(pool) and all(type(item) is int and 1 <= item <= self.config.num_items for item in pool),
                'Candidate pool contains unknown/PAD items')
        pool_positions = {item: i for i, item in enumerate(pool)}
        seen = [set(history) if exclude_seen else set() for history in histories]
        require(all(len(pool) - sum(item in pool_positions for item in history) >= k for history in seen),
                'Fewer than k unseen fit-prefix candidates')
        device = self.item_embedding.weight.device
        length = max(min(len(history), self.config.max_length) for history in histories)
        sequences = torch.zeros(len(histories), length, dtype=torch.long, device=device)
        for i, history in enumerate(histories):
            suffix = history[-length:]
            sequences[i, -len(suffix):] = torch.tensor(suffix, dtype=torch.long, device=device)
        features = self.last_features(sequences)
        best_ids = torch.empty(len(histories), 0, dtype=torch.long, device=device)
        best_scores = torch.empty(len(histories), 0, dtype=features.dtype, device=device)
        for start in range(0, len(pool), item_chunk_size):
            chunk = pool[start:start + item_chunk_size]
            ids = torch.tensor(chunk, dtype=torch.long, device=device)
            scores = features @ self.item_embedding(ids).T
            for i, history in enumerate(seen):
                if exclude_seen:
                    excluded = [pool_positions[item] - start for item in history if item in pool_positions
                                and start <= pool_positions[item] < start + len(chunk)]
                    if excluded:
                        scores[i, torch.tensor(excluded, dtype=torch.long, device=device)] = -torch.inf
            candidate_ids = torch.cat((best_ids, ids.expand(len(histories), -1)), dim=1)
            candidate_scores = torch.cat((best_scores, scores), dim=1)
            # Stable two-pass sorting gives score descending, then item-ID ascending.
            by_id = candidate_ids.argsort(dim=1, stable=True)
            candidate_ids = candidate_ids.gather(1, by_id)
            candidate_scores = candidate_scores.gather(1, by_id)
            by_score = candidate_scores.argsort(dim=1, descending=True, stable=True)[:, :k]
            best_ids = candidate_ids.gather(1, by_score)
            best_scores = candidate_scores.gather(1, by_score)
        require(bool(torch.isfinite(best_scores).all()), 'Insufficient finite candidate scores')
        return [{'item_ids': ids, 'scores': scores} for ids, scores in
                zip(best_ids.cpu().tolist(), best_scores.float().cpu().tolist())]

    def score_topk(self, sequence, k=10, *, exclude_seen=True, item_pool=None, item_chunk_size=65536):
        return self.batch_topk([sequence], k, exclude_seen=exclude_seen,
                               item_pool=item_pool, item_chunk_size=item_chunk_size)[0]


def sasrec_bce_loss(pos_logits, neg_logits, sequences, positives, negatives, *, reduction='mean'):
    """Original SASRec positive BCE + sampled-negative BCE per valid query.

    The mean denominator is valid queries, rather than twice that number. Empty
    local DDP batches produce differentiable zero; the caller checks global count.
    """
    require(all(t.shape == sequences.shape for t in (pos_logits, neg_logits, positives, negatives)),
            'BCE labels/logits do not align')
    mask = sequences.ne(0) & positives.ne(0)
    require(bool((negatives[mask] > 0).all()), 'Every valid positive query needs a sampled negative')
    require(bool((positives[mask] != negatives[mask]).all()), 'Negative labels equal positive items')
    require(reduction in ('mean', 'sum'), 'Unknown loss reduction')
    pos = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits), reduction='none')
    neg = F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits), reduction='none')
    loss = ((pos + neg) * mask).sum()
    count = mask.sum()
    return (loss / count.clamp_min(1) if reduction == 'mean' else loss), count


def split_prior_sequence(record, cutoff):
    """Last timestamp group is prior validation, never sequence-model fitting."""
    items, times = list(record['items']), list(record['timestamps'])
    require(len(items) == len(times) == len(record['source_ids']) and len(items) >= 3,
            'Prior item/time/source sequences are inconsistent')
    require(all(type(item) is int and item > 0 for item in items)
            and all(type(t) is int and t < cutoff for t in times), 'Prior corpus contains invalid/future events')
    require(times == sorted(times) and len(set(times)) >= 3, 'Prior requires >=3 ordered strict timestamps')
    split = len(times) - 1
    while split > 0 and times[split - 1] == times[-1]:
        split -= 1
    train = {'user_id': str(record['user_id']), 'items': items[:split], 'timestamps': times[:split],
             'source_ids': list(record['source_ids'])[:split]}
    validation = {'user_id': str(record['user_id']), 'history': items[:split],
                  'target': items[split], 'target_timestamp': times[split],
                  'target_source_id': record['source_ids'][split],
                  'excluded_last_timestamp_group_size': len(items) - split}
    require(train['timestamps'][-1] < validation['target_timestamp'] < cutoff, 'Prior validation chronology violated')
    return train, validation


def read_prior_corpus(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / 'manifest.json').read_text())
    require(manifest['schema'] == 'amazon_sasrec_prior_v1' and manifest.get('no_future_decider_target') is True,
            'Expected an audited pre-cutoff SASRec prior corpus')
    cutoff = manifest['cutoff']
    require(type(cutoff) is int and manifest['fit_max_timestamp'] < cutoff, 'Invalid prior cutoff')
    files = {}
    for key in ('vocab', 'sequences'):
        info = manifest['files'][key]
        path = directory / info['file']
        require(path.resolve().parent == directory, 'Prior file escapes its frozen directory')
        require(path.stat().st_size == info['bytes'] and digest(path) == info['sha256'], 'Prior file checksum changed')
        files[key] = path
    vocab = json.loads(files['vocab'].read_text())
    require(vocab['items'][0] is None and len(vocab['items']) == manifest['item_count'] + 1,
            'Vocabulary must reserve PAD0')
    require(len(set(vocab['items'][1:])) == manifest['item_count']
            and vocab['item_to_index'] == {item: i for i, item in enumerate(vocab['items']) if i},
            'Vocabulary item mapping is not bijective')
    train, validation, user_ids, count = [], [], set(), 0
    with files['sequences'].open() as stream:
        for line in stream:
            record = json.loads(line)
            user = str(record['user_id'])
            require(user not in user_ids, 'Duplicate SASRec prior user')
            user_ids.add(user)
            require(all(item <= manifest['item_count'] for item in record['items']), 'Prior item outside frozen vocabulary')
            fitted, heldout = split_prior_sequence(record, cutoff)
            train.append(fitted)
            validation.append(heldout)
            count += len(record['items'])
    require(len(train) == manifest['user_count'] and count == manifest['event_count'], 'Prior corpus counts differ')
    item_pool = sorted({item for record in train for item in record['items']})
    require(item_pool == sorted(manifest['fit_item_ids']), 'Fit item pool differs from declared past-only pool')
    fit_max = max(t for record in train for t in record['timestamps'])
    require(fit_max == manifest['fit_max_timestamp'] and fit_max < cutoff
            and item_pool and len(item_pool) >= 11, 'Insufficient, changed or future fit-prefix items')
    identity = {'path': str(directory), 'manifest_sha256': digest(directory / 'manifest.json'),
                'domain': manifest['domain'], 'cutoff': cutoff, 'vocab_sha256': manifest['files']['vocab']['sha256'],
                'sequences_sha256': manifest['files']['sequences']['sha256'],
                'train_item_ids_sha256': hashlib.sha256(canonical(item_pool)).hexdigest(),
                'generator_fit_event_max_timestamp': fit_max, 'no_future_decider_target': True,
                'holdout_policy': 'entire final timestamp group removed per user; first sorted item in that group is prior validation target',
                'n_train_users': len(train), 'n_prior_validation_users': len(validation)}
    return {'manifest': manifest, 'vocab': vocab, 'train': train, 'validation': validation,
            'train_item_ids': item_pool, 'identity': identity}


def build_training_example(record, item_pool, max_length, generator):
    """Only query past and its observed fit-prefix next item affect negatives."""
    items, times = record['items'], record['timestamps']
    require(len(items) == len(times) and len(items) >= 2, 'Training prefix needs two interactions')
    require(times == sorted(times), 'Training prefix is not chronological')
    start = max(0, len(items) - 1 - max_length)
    inputs, positives, negatives = [], [], []
    seen = set(items[:start])
    pool = item_pool
    require(bool(pool), 'Empty past-only negative pool')
    for index in range(start, len(items) - 1):
        item, nxt = items[index], items[index + 1]
        seen.add(item)
        inputs.append(item)
        if times[index + 1] <= times[index]:
            positives.append(0)
            negatives.append(0)
            continue
        forbidden = seen | {nxt}
        if len(forbidden) >= len(pool):
            require(any(candidate not in forbidden for candidate in pool),
                    'No permissible negative in past-only fit catalog')
        # Bounded rejection, followed by a deterministic available subset, avoids
        # hanging on users who have consumed nearly the whole catalog.
        neg = None
        for _ in range(32):
            candidate = pool[int(torch.randint(len(pool), (), generator=generator))]
            if candidate not in forbidden:
                neg = candidate
                break
        if neg is None:
            available = [candidate for candidate in pool if candidate not in forbidden]
            neg = available[int(torch.randint(len(available), (), generator=generator))]
        positives.append(nxt)
        negatives.append(neg)
    padding = [0] * (max_length - len(inputs))
    return tuple(torch.tensor(padding + values, dtype=torch.long) for values in (inputs, positives, negatives))


class PriorSequenceDataset(Dataset):
    """Rank/epoch/index-seeded negatives are invariant to DataLoader workers."""
    def __init__(self, records, item_pool, max_length=200, seed=42, rank=0):
        self.records, self.item_pool = records, tuple(sorted(set(item_pool)))
        self.max_length, self.seed, self.rank, self.epoch = max_length, seed, rank, 0

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch):
        require(type(epoch) is int and epoch >= 0, 'Invalid training epoch')
        self.epoch = epoch

    def __getitem__(self, index):
        if index == -1:
            return tuple(torch.zeros(self.max_length, dtype=torch.long) for _ in range(3))
        require(type(index) is int and 0 <= index < len(self.records), 'Prior dataset index out of range')
        seed_text = f'{self.seed}/{self.rank}/{self.epoch}/{index}'.encode()
        seed = int.from_bytes(hashlib.sha256(seed_text).digest()[:8], 'little') % (2**63 - 1)
        generator = torch.Generator().manual_seed(seed)
        return build_training_example(self.records[index], self.item_pool, self.max_length, generator)


class DistributedPriorSampler(Sampler):
    """Equal step counts, seeded shuffle; duplicated DDP tail is explicitly PAD.

    -1 entries should be handled as all-zero dummy samples by the training loop.
    Real example indices appear exactly once across ranks each epoch.
    """
    def __init__(self, size, rank, world_size=4, seed=42, shuffle=True):
        require(type(size) is int and size > 0 and 0 <= rank < world_size and world_size > 0,
                'Invalid prior distributed sampler')
        self.size, self.rank, self.world_size, self.seed, self.shuffle = size, rank, world_size, seed, shuffle
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return (self.size + self.world_size - 1) // self.world_size

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.size, generator=generator).tolist() if self.shuffle else list(range(self.size))
        order += [-1] * (len(self) * self.world_size - self.size)
        return iter(order[self.rank::self.world_size])


def seed_rank(seed, rank):
    actual = seed + 100003 * rank
    random.seed(actual)
    np.random.seed(actual % (2**32))
    torch.manual_seed(actual)
    return actual


def load_checkpoint(directory, *, device='cpu'):
    """Load only a sealed SASRec checkpoint; return model and retrieval identity."""
    directory = Path(directory).resolve()
    marker = json.loads((directory / 'COMPLETE').read_text())
    require(marker.get('status') == 'PASS', 'SASRec checkpoint is not complete')
    for name, expected in marker['files_sha256'].items():
        require(digest(directory / name) == expected, 'SASRec checkpoint file changed: ' + name)
    require(set(marker['files_sha256']) == {'model.pt', 'config.json', 'progress.json'}, 'Incomplete SASRec checkpoint seal')
    config = json.loads((directory / 'config.json').read_text())
    model = SASRec(SASRecConfig(**config['model']))
    payload = torch.load(directory / 'model.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(payload['model'], strict=True)
    require(bool((model.item_embedding.weight[0] == 0).all())
            and bool((model.position_embedding.weight[0] == 0).all()), 'SASRec PAD embedding is not zero')
    model.to(device).eval().requires_grad_(False)
    identity = {'checkpoint': str(directory), 'checkpoint_complete_sha256': digest(directory / 'COMPLETE'),
                'files_sha256': marker['files_sha256'], 'model_config': asdict(model.config),
                'prior': config['prior'], 'train_item_ids': payload['train_item_ids'],
                'source_sha256': config['source_sha256'], 'progress': json.loads((directory / 'progress.json').read_text())}
    require(identity['prior']['no_future_decider_target'] is True
            and identity['prior']['generator_fit_event_max_timestamp'] < identity['prior']['cutoff'],
            'Checkpoint fit overlaps the future Decider window')
    require(hashlib.sha256(canonical(identity['train_item_ids'])).hexdigest()
            == config['prior']['train_item_ids_sha256'], 'Checkpoint candidate catalog differs from fitted prefix')
    return model, identity
