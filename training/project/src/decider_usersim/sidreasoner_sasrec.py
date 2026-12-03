"""Item-exact SASRec on the unchanged SIDReasoner author split.

The static author catalog is public metadata. Only explicit author training
targets enter the objective; validation selects an epoch, and test labels are
read only after that selection has been sealed. Histories retain the paper's
ten-item window. Retrieval never accepts a target and never filters seen items.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .amazon_sasrec_v2 import SASRecV2, SASRecV2Config, capture_rng, restore_rng
from . import sidreasoner_tiger as t

SCHEMA = 'sidreasoner_sasrec_transfer_v1'


@dataclass(frozen=True)
class Recipe:
    hidden_dim: int = 128
    num_layers: int = 2
    num_heads: int = 2
    dropout: float = .2
    max_length: int = 10
    batch_size: int = 256
    learning_rate: float = .001
    weight_decay: float = .01
    max_epochs: int = 100
    min_epochs: int = 20
    patience: int = 15
    seed: int = 20261020
    clip_grad: float = 5.

    def __post_init__(self):
        t.require(self.max_length == 10 and 0 < self.min_epochs <= self.max_epochs
                  and self.patience > 0 and self.batch_size > 0
                  and self.learning_rate > 0 and self.weight_decay >= 0
                  and self.clip_grad > 0, 'Invalid SASRec author-split recipe')
        SASRecV2Config(1, self.hidden_dim, self.num_layers, self.num_heads,
                       self.max_length, self.dropout)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode()


def config_hash(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def source_identity(root):
    names = ('src/decider_usersim/sidreasoner_sasrec.py',
             'scripts/train_sidreasoner_sasrec_transfer.py',
             'src/decider_usersim/amazon_sasrec_v2.py',
             'src/decider_usersim/sidreasoner_tiger.py')
    return {name: t.digest(Path(root) / name) for name in names}


def row_arrays(rows, item_to_id, max_length=10):
    """Only the row's explicit next-item label is supervised, once per epoch."""
    history = np.zeros((len(rows), max_length), dtype=np.int64)
    targets = np.zeros(len(rows), dtype=np.int64)
    for index, row in enumerate(rows):
        values = [item_to_id[str(item)] for item in row['history_item_ids']]
        t.require(0 < len(values) <= max_length, 'Empty/long author history')
        history[index, -len(values):] = values
        if 'target_item_id' in row:
            targets[index] = item_to_id[str(row['target_item_id'])]
    return history, targets


def load_author_data(directory, *, labeled_splits=('train', 'validation')):
    """Never load test labels during model fitting or epoch selection."""
    directory = Path(directory).resolve()
    needed = {'train.jsonl', 'queries_validation.jsonl', 'queries_test.jsonl',
              *(split + '.jsonl' for split in labeled_splits)}
    manifest, cat, identity = t.load_data(directory, needed)
    items = sorted(cat['items'])
    item_to_id = {item: index + 1 for index, item in enumerate(items)}
    rows = {}
    for split in ('train', 'validation', 'test'):
        labeled = split in labeled_splits
        path = directory / ((split if labeled else 'queries_' + split) + '.jsonl')
        rows[split] = list(t.json_rows(path))
        t.require(len(rows[split]) == manifest['counts'][split], 'Author split row count changed')
        for row in rows[split]:
            t.validate_row(row, cat, labeled=labeled)
            t.require(row['split'] == split and row['domain'] == manifest['domain'],
                      'Wrong author split or domain')
        ids = [row['sample_id'] for row in rows[split]]
        t.require(len(ids) == len(set(ids)), 'Duplicate sample identity')
    return manifest, cat, identity, items, item_to_id, rows


def prepare(directory, out, recipe, root):
    """Seal CPU audit data; training remains bound to unchanged author sources."""
    manifest, cat, identity, items, item_to_id, rows = load_author_data(directory)
    fit_items = {str(item) for row in rows['train'] for item in
                 [*row['history_item_ids'], row['target_item_id']]}
    train_keys = Counter((row['user_id'], tuple(row['history_item_ids']),
                          row['target_item_id']) for row in rows['train'])
    report = {'schema': SCHEMA, 'status': 'PASS', 'domain': manifest['domain'],
              'data_identity': identity, 'source_sha256': source_identity(root),
              'recipe': asdict(recipe), 'item_ids': items,
              'counts': manifest['counts'], 'n_catalog_items': len(items),
              'n_train_seen_items': len(fit_items),
              'cold_target_counts': {split: (sum(str(row['target_item_id']) not in fit_items
                       for row in records) if split != 'test' else None)
                       for split, records in rows.items()},
              'author_duplicate_train_query_count': sum(n - 1 for n in train_keys.values()),
              'author_cross_split_exact_query_overlap': {
                  split: (sum((row['user_id'], tuple(row['history_item_ids']),
                              row['target_item_id']) in train_keys for row in rows[split])
                          if split != 'test' else None)
                  for split in ('validation', 'test')},
              'target_supervision': 'only explicit train row target; no added history labels',
              'catalog_policy': 'full unchanged public author catalog; no held-out interaction fitting',
              'selection': 'validation item-exact NDCG@10 only, earlier epoch on ties',
              'test_labels_consumed': False,
              'history_window': 10, 'seen_filter': False, 'gt_injection': False,
              'primary_unit': 'exact author item ID, no SID alias credit'}
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    path = out / 'prepared.json'
    if path.exists():
        t.require(t.read(path) == report, 'Existing SASRec preparation differs')
    else:
        t.atomic(path, report)
    return report


def build_model(n_items, recipe):
    return SASRecV2(SASRecV2Config(num_items=n_items, hidden_dim=recipe.hidden_dim,
        num_layers=recipe.num_layers, num_heads=recipe.num_heads,
        max_length=recipe.max_length, dropout=recipe.dropout))


def next_logits(model, histories):
    """Every public catalog item competes; PAD is never an answer."""
    return model.encode(histories)[:, -1] @ model.item_embedding.weight[1:].T


@torch.inference_mode()
def retrieve(model, query_rows, item_to_id, items, *, batch_size=512, k=10):
    """GT-free exact full-catalog ranking; stable ties by author item-ID order."""
    t.require(not model.training and 0 < k <= len(items) and batch_size > 0,
              'Invalid SASRec retrieval request')
    t.require(all(not any(name.startswith('target_') for name in row) for row in query_rows),
              'Retrieval rows must be explicitly blinded')
    sequences, labels = row_arrays(query_rows, item_to_id)
    t.require(not labels.any(), 'Retrieval cannot consume target labels')
    device = next(model.parameters()).device; result = []
    for start in range(0, len(query_rows), batch_size):
        tensor = torch.from_numpy(sequences[start:start + batch_size]).to(device)
        scores = next_logits(model, tensor)
        t.require(bool(torch.isfinite(scores).all()), 'Nonfinite full-catalog scores')
        order = torch.argsort(scores, descending=True, stable=True, dim=1)[:, :k]
        values = scores.gather(1, order).float().cpu().tolist()
        for row, ids, scores_row in zip(query_rows[start:start + batch_size], order.cpu().tolist(), values):
            result.append({name: row[name] for name in ('sample_id', 'domain', 'user_id', 'split')} |
                          {'candidate_item_ids': [items[index] for index in ids],
                           'candidate_scores': scores_row})
    return result


def blind(rows):
    return [{name: value for name, value in row.items() if not name.startswith('target_')}
            for row in rows]


def exact_metrics(rows, rankings):
    t.require(rows and len(rows) == len(rankings), 'Incomplete exact-item evaluation')
    totals = {key: 0. for key in ('recall_at_1', 'recall_at_5', 'recall_at_10',
                                  'ndcg_at_5', 'ndcg_at_10', 'mrr_at_10')}
    for row, ranking in zip(rows, rankings):
        t.require(row['sample_id'] == ranking['sample_id'], 'Query/label identity differs')
        candidates = ranking['candidate_item_ids']
        t.require(len(candidates) == len(set(candidates)), 'Duplicate candidate item')
        target = str(row['target_item_id'])
        if target not in candidates:
            continue
        rank = candidates.index(target) + 1
        for cutoff in (1, 5, 10):
            if rank <= cutoff:
                totals[f'recall_at_{cutoff}'] += 1.
                if cutoff != 1:
                    totals[f'ndcg_at_{cutoff}'] += 1. / math.log2(rank + 1)
        if rank <= 10:
            totals['mrr_at_10'] += 1. / rank
    return {'n_questions': len(rows), **{key: value / len(rows) for key, value in totals.items()},
            'unit': 'exact author item ID', 'full_catalog': True,
            'seen_filter': False, 'gt_injection': False}


def write_jsonl(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def write_checkpoint(path, model, optimizer, config, progress, device):
    path = Path(path)
    t.require(not path.exists(), 'Refuse checkpoint overwrite')
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}.{time.time_ns()}')
    temporary.mkdir(parents=True, exist_ok=False)
    torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, temporary / 'model.pt')
    torch.save({'optimizer': optimizer.state_dict(), 'rng': capture_rng(device)}, temporary / 'training_state.pt')
    t.atomic(temporary / 'config.json', config); t.atomic(temporary / 'progress.json', progress)
    for name in ('model.pt', 'training_state.pt'):
        with (temporary / name).open('rb') as stream:
            os.fsync(stream.fileno())
    t.atomic(temporary / 'COMPLETE', {'schema': SCHEMA + '_checkpoint', 'status': 'PASS',
        'files_sha256': {name: t.digest(temporary / name) for name in
                        ('model.pt', 'training_state.pt', 'config.json', 'progress.json')}})
    os.rename(temporary, path)
    return checkpoint_identity(path, config)


def checkpoint_identity(path, expected_config=None):
    path = Path(path).resolve(); marker = t.read(path / 'COMPLETE')
    t.require(marker['schema'] == SCHEMA + '_checkpoint' and marker['status'] == 'PASS',
              'Unsealed SASRec checkpoint')
    t.require(set(marker['files_sha256']) == {'model.pt', 'training_state.pt', 'config.json', 'progress.json'},
              'Incomplete SASRec checkpoint identity')
    for name, digest in marker['files_sha256'].items():
        t.require(t.digest(path / name) == digest, 'Changed SASRec checkpoint: ' + name)
    config = t.read(path / 'config.json')
    t.require(expected_config is None or config == expected_config, 'SASRec resume config differs')
    return {'path': str(path), 'complete_sha256': t.digest(path / 'COMPLETE'),
            'files_sha256': marker['files_sha256'], 'config': config,
            'progress': t.read(path / 'progress.json')}


def load_checkpoint(path, model, optimizer=None, config=None, device=None):
    identity = checkpoint_identity(path, config)
    model.load_state_dict(torch.load(Path(path) / 'model.pt', map_location='cpu', weights_only=True))
    if optimizer is not None:
        state = torch.load(Path(path) / 'training_state.pt', map_location='cpu', weights_only=False)
        optimizer.load_state_dict(state['optimizer']); restore_rng(state['rng'], device)
    return identity


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
