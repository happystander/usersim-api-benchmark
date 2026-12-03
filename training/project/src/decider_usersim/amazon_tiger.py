"""TIGER: content RQ-VAE IDs followed by autoregressive T5 retrieval.

This is an independent implementation of Rajput et al. (NeurIPS 2023), not a
SASRec scorer with a renamed output. Static content embeddings train a residual
quantizer; the recommender generates the resulting four-token item address.
All item tables use the existing strict T1 vocabulary, with PAD at index zero.
Beam search is approximate over the entire eligible fit catalog, constrained
to valid item addresses, and never accepts a ground-truth target argument.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler
from transformers import T5Config, T5ForConditionalGeneration

from .amazon_sasrec_v2 import require, digest, read, canonical, json_rows, capture_rng, restore_rng

PAD, BOS, EOS = 0, 1, 2


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_corpus(directory, *, training=False, full_hashes=True):
    """Verify sealed SASRec v2 corpus, without parsing test labels during fitting."""
    directory = Path(directory).resolve()
    manifest, marker = read(directory / 'manifest.json'), read(directory / 'COMPLETE')
    require(manifest.get('schema') == 'amazon_sasrec_v2_data_v1'
            and manifest.get('status') == marker.get('status') == 'PASS'
            and marker['manifest_sha256'] == digest(directory / 'manifest.json')
            and manifest['cutoff'] == 1608823676788, 'Unsealed or wrong T1 corpus')
    for name, spec in manifest['files'].items():
        path = (directory / name).resolve()
        require(path.is_relative_to(directory) and path.is_file() and path.stat().st_size == spec['bytes'],
                'Corpus file path/size changed: ' + name)
        if full_hashes:
            require(digest(path) == spec['sha256'] == marker['files_sha256'][name], 'Corpus file SHA changed: ' + name)
    if full_hashes:
        for group in ('source_evidence_sha256', 'source_builder_sha256'):
            for name, expected in manifest.get(group, {}).items():
                require(digest(name) == expected, 'Frozen corpus evidence changed: ' + name)
    vocab = read(directory / 'vocab.json'); items = vocab['items']
    require(items[0] is None and len(items) == manifest['item_count'] + 1
            and vocab['item_to_index'] == {item: index for index, item in enumerate(items) if index},
            'Fit vocabulary mismatch')
    pool = manifest['train_item_ids']; counts = read(directory / 'popularity.json')['item_counts']
    require(pool == list(range(1, len(items))) and len(counts) == len(items) and counts[0] == 0
            and all(type(n) is int and n > 0 for n in counts[1:])
            and sum(counts) == manifest['counts']['train_events'], 'Fit counts/catalog mismatch')
    result = {'directory': directory, 'manifest': manifest, 'vocab': vocab, 'pool': pool, 'counts': counts,
              'identity': {'path': str(directory), 'manifest_sha256': digest(directory / 'manifest.json'),
                'complete_sha256': digest(directory / 'COMPLETE'), 'vocab_sha256': manifest['files']['vocab.json']['sha256'],
                'popularity_sha256': manifest['files']['popularity.json']['sha256'],
                'files_sha256': {name: spec['sha256'] for name, spec in manifest['files'].items()}}}
    if training:
        records, users, events = [], set(), 0
        for row in json_rows(directory / 'train_sequences.jsonl'):
            user = str(row['user_id']); ids, times = row['items'], row['timestamps']
            require(user not in users and len(ids) == len(times) == len(row['source_ids']) and len(ids) >= 2
                    and all(type(i) is int and 0 < i < len(items) for i in ids)
                    and all(type(t) is int and t < manifest['cutoff'] for t in times)
                    and times == sorted(times) and len(set(times)) >= 2
                    and len(set(row['source_ids'])) == len(ids), 'Illegal strict T1 fit sequence')
            records.append({'user_id': user, 'items': np.asarray(ids, dtype=np.int32),
                            'timestamps': np.asarray(times, dtype=np.int64)})
            users.add(user); events += len(ids)
        require(len(records) == manifest['counts']['train_users'] and events == manifest['counts']['train_events'],
                'Training corpus coverage mismatch')
        validation = list(json_rows(directory / 'validation.jsonl'))
        require(len(validation) == manifest['counts']['validation']
                and len({row['sample_id'] for row in validation}) == len(validation), 'Validation coverage mismatch')
        for row in validation:
            require(row['domain'] == manifest['domain'] and row['target_timestamp'] >= manifest['cutoff']
                    and row['target'] == vocab['item_to_index'].get(row['raw_target_item_id'])
                    and all(type(i) is int and 0 < i < len(items) for i in row['history']), 'Invalid fixed validation row')
        result.update(train=records, validation=validation)
    return result


@dataclass(frozen=True)
class RQVAEConfig:
    input_dim: int = 768
    hidden_dims: tuple = (512, 256, 128)
    latent_dim: int = 32
    depth: int = 3
    codebook_size: int = 256
    beta: float = .25

    def __post_init__(self):
        require(all(type(n) is int and n > 0 for n in
                    (self.input_dim, self.latent_dim, self.depth, self.codebook_size, *self.hidden_dims))
                and self.beta > 0, 'Invalid RQ-VAE configuration')


def mlp(dimensions):
    layers = []
    for index, (left, right) in enumerate(zip(dimensions, dimensions[1:])):
        layers.append(nn.Linear(left, right))
        if index < len(dimensions) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class ResidualQuantizer(nn.Module):
    def __init__(self, config):
        super().__init__(); self.config = config
        self.codebooks = nn.Parameter(torch.randn(config.depth, config.codebook_size, config.latent_dim) * .02)

    def forward(self, latent):
        residual, quantized, codes = latent, torch.zeros_like(latent), []
        codebook_loss = latent.new_zeros(len(latent)); commitment_loss = latent.new_zeros(len(latent))
        for table in self.codebooks:
            distances = residual.square().sum(-1, keepdim=True) + table.square().sum(-1)[None] - 2 * residual @ table.T
            code = distances.argmin(-1); selected = F.embedding(code, table)
            codebook_loss += (residual.detach() - selected).square().sum(-1)
            commitment_loss += (residual - selected.detach()).square().sum(-1)
            quantized = quantized + selected
            residual = residual - selected.detach()
            codes.append(code)
        straight_through = latent + (quantized - latent).detach()
        return straight_through, torch.stack(codes, -1), codebook_loss, commitment_loss

    @torch.no_grad()
    def initialize_kmeans(self, latent, *, seed=20261014, iterations=20):
        """Residual k-means on a fit-only sample; deterministic seed, no GT access."""
        require(len(latent) >= self.config.codebook_size and iterations > 0, 'Insufficient k-means sample')
        generator = torch.Generator(device=latent.device).manual_seed(seed)
        residual = latent.clone()
        for level in range(self.config.depth):
            centers = residual[torch.randperm(len(residual), generator=generator, device=residual.device)[:self.config.codebook_size]].clone()
            for _ in range(iterations):
                distances = residual.square().sum(-1, keepdim=True) + centers.square().sum(-1)[None] - 2 * residual @ centers.T
                codes = distances.argmin(-1)
                sums = torch.zeros_like(centers); sums.index_add_(0, codes, residual)
                counts = torch.bincount(codes, minlength=len(centers))
                updated = sums / counts.clamp_min(1)[:, None]
                # Dead centroids receive fit-only vectors; no artificial random ID assignment.
                dead = counts.eq(0)
                if bool(dead.any()):
                    updated[dead] = residual[torch.randint(len(residual), (int(dead.sum()),), generator=generator, device=residual.device)]
                if torch.allclose(centers, updated, atol=1e-6, rtol=0):
                    centers = updated; break
                centers = updated
            self.codebooks[level].copy_(centers)
            distances = residual.square().sum(-1, keepdim=True) + centers.square().sum(-1)[None] - 2 * residual @ centers.T
            residual -= centers[distances.argmin(-1)]


class RQVAE(nn.Module):
    def __init__(self, config):
        super().__init__(); self.config = config
        self.encoder = mlp((config.input_dim, *config.hidden_dims, config.latent_dim))
        self.quantizer = ResidualQuantizer(config)
        self.decoder = mlp((config.latent_dim, *reversed(config.hidden_dims), config.input_dim))

    def forward(self, embeddings):
        latent = self.encoder(embeddings)
        quantized, codes, codebook_loss, commitment_loss = self.quantizer(latent)
        reconstruction = self.decoder(quantized)
        reconstruction_loss = (embeddings - reconstruction).square().sum(-1)
        loss = reconstruction_loss + codebook_loss + self.config.beta * commitment_loss
        return loss, reconstruction_loss, codebook_loss, commitment_loss, codes

    @torch.no_grad()
    def initialize(self, embeddings, seed=20261014):
        self.quantizer.initialize_kmeans(self.encoder(embeddings), seed=seed)


def semantic_ids(raw_codes, codebook_size, user_buckets=2000):
    """Append a stable collision ordinal, assigning disjoint token ranges by level."""
    raw_codes = np.asarray(raw_codes, dtype=np.int32)
    require(raw_codes.ndim == 2 and len(raw_codes) > 1 and (raw_codes[0] == -1).all()
            and bool(((raw_codes[1:] >= 0) & (raw_codes[1:] < codebook_size)).all()), 'Malformed residual codes')
    depth = raw_codes.shape[1]; ordinal_counts = Counter(); ordinals = np.full(len(raw_codes), -1, np.int32)
    for item in range(1, len(raw_codes)):
        key = tuple(raw_codes[item]); ordinals[item] = ordinal_counts[key]; ordinal_counts[key] += 1
    collision_size = max(ordinal_counts.values()); collision_start = 3 + depth * codebook_size
    values = np.zeros((len(raw_codes), depth + 1), np.int32)
    for level in range(depth):
        values[1:, level] = raw_codes[1:, level] + 3 + level * codebook_size
    values[1:, -1] = ordinals[1:] + collision_start
    config = {'schema': 'amazon_tiger_semantic_config_v1', 'depth': depth, 'codebook_size': codebook_size,
              'sid_length': depth + 1, 'collision_size': collision_size, 'collision_start': collision_start,
              'user_start': collision_start + collision_size, 'user_buckets': user_buckets,
              'vocab_size': collision_start + collision_size + user_buckets,
              'num_items': len(raw_codes) - 1, 'pad_token_id': PAD, 'bos_token_id': BOS, 'eos_token_id': EOS,
              'collision_policy': 'Stable ascending fitted item index ordinal within equal residual-code tuples; fit catalog only',
              'unique_item_ids': len(raw_codes) - 1, 'unique_residual_code_tuples': len(ordinal_counts),
              'collision_items': len(raw_codes) - 1 - len(ordinal_counts),
              'level_code_usage': [int(len(np.unique(raw_codes[1:, level]))) for level in range(depth)],
              'level_code_utilization': [len(np.unique(raw_codes[1:, level])) / codebook_size for level in range(depth)]}
    return values, np.column_stack((raw_codes, ordinals)), config


def write_semantic_artifacts(directory, raw_codes, model, config, identity):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    values, raw, semantic_config = semantic_ids(raw_codes, model.config.codebook_size)
    np.save(directory / 'semantic_ids.npy', values); np.save(directory / 'raw_codes.npy', raw)
    torch.save({name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}, directory / 'model.pt')
    atomic_json(directory / 'semantic_config.json', semantic_config)
    manifest = {'schema': 'amazon_tiger_semantic_v1', 'status': 'PASS', 'semantic_config': semantic_config,
                'rqvae_config': asdict(model.config), 'training_config': config, 'identity': identity,
                'files_sha256': {name: digest(directory / name) for name in
                    ('semantic_ids.npy', 'raw_codes.npy', 'model.pt', 'semantic_config.json')}}
    atomic_json(directory / 'semantic_manifest.json', manifest)
    atomic_json(directory / 'COMPLETE', {'schema': 'amazon_tiger_semantic_complete_v1', 'status': 'PASS',
                'semantic_manifest_sha256': digest(directory / 'semantic_manifest.json'),
                'files_sha256': {**manifest['files_sha256'], 'semantic_manifest.json': digest(directory / 'semantic_manifest.json')}})
    return manifest


def load_semantics(directory, corpus_identity=None):
    directory = Path(directory).resolve(); marker = read(directory / 'COMPLETE')
    require(marker.get('status') == 'PASS' and marker.get('schema') == 'amazon_tiger_semantic_complete_v1'
            and marker['semantic_manifest_sha256'] == digest(directory / 'semantic_manifest.json'), 'Incomplete semantic artifacts')
    for name, expected in marker['files_sha256'].items():
        require((directory / name).resolve().is_relative_to(directory) and digest(directory / name) == expected,
                'Semantic artifact changed: ' + name)
    manifest = read(directory / 'semantic_manifest.json'); config = read(directory / 'semantic_config.json')
    require(manifest['status'] == 'PASS' and config == manifest['semantic_config'], 'Semantic config mismatch')
    for name, expected in manifest.get('identity', {}).get('probe_evidence_sha256', {}).items():
        require((directory / name).resolve().is_relative_to(directory) and digest(directory / name) == expected,
                'Semantic fit-probe evidence changed: ' + name)
    if 'training_config_sha256' in manifest.get('identity', {}):
        require(digest(directory / 'run_config.json') == manifest['identity']['training_config_sha256']
                and read(directory / 'run_config.json') == manifest['training_config'], 'Semantic training configuration changed')
    if corpus_identity is not None:
        require(manifest['identity']['data_identity'] == corpus_identity, 'Semantics belong to another corpus')
    values = np.load(directory / 'semantic_ids.npy', allow_pickle=False)
    require(values.shape == (config['num_items'] + 1, config['sid_length']) and values.dtype == np.int32
            and bool((values[0] == 0).all()) and len(np.unique(values[1:], axis=0)) == config['num_items'],
            'Invalid/ambiguous item semantic IDs')
    require(bool(((values[1:] >= 3) & (values[1:] < config['user_start'])).all()), 'Semantic IDs outside item vocabulary')
    identity = {'path': str(directory), 'complete_sha256': digest(directory / 'COMPLETE'),
                'semantic_manifest_sha256': marker['semantic_manifest_sha256'], 'files_sha256': marker['files_sha256']}
    return {'ids': values, 'config': config, 'manifest': manifest, 'identity': identity}


def user_token(user, semantic_config):
    stable = int.from_bytes(hashlib.sha256(str(user).encode()).digest()[:8], 'big')
    return semantic_config['user_start'] + stable % semantic_config['user_buckets']


class TrainingQueries(Dataset):
    """All legal adjacent next-item fit queries once; tied timestamps are skipped."""
    def __init__(self, records, semantic, max_history=200):
        self.records, self.semantic, self.max_history = records, semantic, max_history
        require(records and max_history > 0, 'No TIGER training data')
        specs = []
        for user, row in enumerate(records):
            legal = np.flatnonzero(row['timestamps'][:-1] < row['timestamps'][1:]) + 1
            specs.extend((user, int(target)) for target in legal)
        require(specs, 'No strict TIGER next-item queries')
        self.specs = np.asarray(specs, dtype=np.int32)
        self.lengths = np.minimum(self.specs[:, 1], max_history)

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, index):
        config, table = self.semantic['config'], self.semantic['ids']
        if index == -1:
            return torch.tensor([user_token('__ddp_pad__', config)]), torch.full((config['sid_length'] + 1,), -100, dtype=torch.long)
        user, target = self.specs[index]; row = self.records[user]
        history = row['items'][max(0, target - self.max_history):target]
        encoded = np.concatenate(([user_token(row['user_id'], config)], table[history].reshape(-1)))
        labels = np.concatenate((table[row['items'][target]], [EOS]))
        return torch.from_numpy(encoded.astype(np.int64)), torch.from_numpy(labels.astype(np.int64))


def collate_queries(rows):
    length = max(len(row[0]) for row in rows)
    inputs = torch.zeros(len(rows), length, dtype=torch.long)
    labels = torch.stack([row[1] for row in rows])
    for index, (value, _) in enumerate(rows):
        inputs[index, :len(value)] = value
    return inputs, labels


class BucketedDistributedSampler(Sampler):
    """Shuffle global batches of similar lengths; no duplicated training query."""
    def __init__(self, lengths, rank, world, global_batch, seed):
        require(len(lengths) and 0 <= rank < world and global_batch > 0 and global_batch % world == 0,
                'Invalid TIGER distributed batches')
        self.lengths = np.asarray(lengths); self.rank, self.world, self.global_batch, self.seed = rank, world, global_batch, seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.n_batches * self.global_batch // self.world

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        # Length buckets constrain encoder padding while randomizing peers and batch order.
        keys = np.minimum((np.log2(np.maximum(self.lengths, 1))).astype(np.int32), 8)
        batches = []
        for bucket in np.unique(keys):
            indices = np.flatnonzero(keys == bucket); rng.shuffle(indices)
            for start in range(0, len(indices), self.global_batch):
                batch = indices[start:start + self.global_batch].tolist()
                if len(batch) < self.global_batch:
                    batch += [-1] * (self.global_batch - len(batch))
                batches.append(batch)
        rng.shuffle(batches)
        self._actual_length = len(batches) * self.global_batch // self.world
        return iter([index for batch in batches for index in batch[self.rank::self.world]])

    @property
    def n_batches(self):
        keys = np.minimum(np.log2(np.maximum(self.lengths, 1)).astype(np.int32), 8)
        return sum(math.ceil(int((keys == key).sum()) / self.global_batch) for key in np.unique(keys))


@dataclass(frozen=True)
class TIGERConfig:
    vocab_size: int
    hidden_dim: int = 128
    num_heads: int = 6
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    feedforward_dim: int = 1024
    dropout: float = .1
    max_history: int = 200
    head_dim: int = 64

    def __post_init__(self):
        require(all(type(n) is int and n > 0 for n in (self.vocab_size, self.hidden_dim, self.num_heads,
                self.num_encoder_layers, self.num_decoder_layers, self.feedforward_dim, self.max_history, self.head_dim))
                and 0 <= self.dropout < 1, 'Invalid TIGER transformer')


class TIGER(nn.Module):
    def __init__(self, config):
        super().__init__(); self.config = config
        t5_config = T5Config(vocab_size=config.vocab_size, d_model=config.hidden_dim,
                d_kv=config.head_dim, d_ff=config.feedforward_dim,
                num_layers=config.num_encoder_layers, num_decoder_layers=config.num_decoder_layers,
                num_heads=config.num_heads, dropout_rate=config.dropout, feed_forward_proj='relu',
                pad_token_id=PAD, decoder_start_token_id=BOS, eos_token_id=EOS,
                tie_word_embeddings=True, use_cache=False)
        self.transformer = T5ForConditionalGeneration(t5_config)

    def forward(self, inputs, labels):
        decoder_inputs = labels.new_full(labels.shape, PAD)
        decoder_inputs[:, 0] = BOS
        decoder_inputs[:, 1:] = labels[:, :-1].clamp_min(PAD)
        logits = self.transformer(input_ids=inputs, attention_mask=inputs.ne(PAD),
                decoder_input_ids=decoder_inputs, use_cache=False).logits
        loss = F.cross_entropy(logits.reshape(-1, self.config.vocab_size), labels.reshape(-1),
                               ignore_index=-100, reduction='sum')
        return loss, labels.ne(-100).sum()

    @torch.inference_mode()
    def encode_histories(self, histories, users, semantic):
        require(len(histories) == len(users) and not self.training, 'Invalid eval contexts')
        table, config = semantic['ids'], semantic['config']
        rows = []
        for history, user in zip(histories, users):
            require(all(type(item) in (int, np.int32, np.int64) and 0 < item < len(table) for item in history), 'Unknown item in TIGER context')
            suffix = history[-self.config.max_history:]
            rows.append(torch.tensor([user_token(user, config), *table[suffix].reshape(-1).tolist()], dtype=torch.long))
        inputs, _ = collate_queries([(value, torch.empty(0, dtype=torch.long)) for value in rows])
        device = next(self.parameters()).device; inputs = inputs.to(device)
        mask = inputs.ne(PAD)
        return self.transformer.encoder(input_ids=inputs, attention_mask=mask), mask

    @torch.inference_mode()
    def next_logits(self, prefixes, memory, mask, owner_indices):
        from transformers.modeling_outputs import BaseModelOutput
        device = next(self.parameters()).device
        decoder = torch.tensor([[BOS, *prefix] for prefix in prefixes], dtype=torch.long, device=device)
        owners = torch.tensor(owner_indices, dtype=torch.long, device=device)
        outputs = self.transformer(encoder_outputs=BaseModelOutput(last_hidden_state=memory.last_hidden_state[owners]),
                attention_mask=mask[owners], decoder_input_ids=decoder, use_cache=False)
        return F.log_softmax(outputs.logits[:, -1].float(), -1)


class SemanticTrie:
    def __init__(self, semantic):
        self.ids, self.config = semantic['ids'], semantic['config']
        children = defaultdict(set); counts = Counter(); self.leaf_items = {}
        for item in range(1, len(self.ids)):
            tokens = tuple(map(int, self.ids[item]))
            require(tokens not in self.leaf_items, 'Ambiguous semantic item address')
            self.leaf_items[tokens] = item
            for depth in range(len(tokens)):
                prefix = tokens[:depth]; children[prefix].add(tokens[depth]); counts[prefix] += 1
            counts[tokens] += 1
        self.children = {key: tuple(sorted(values)) for key, values in children.items()}
        self.counts = counts

    def seen_counts(self, seen):
        counts = Counter()
        for item in seen:
            require(type(item) in (int, np.int32, np.int64) and 0 < item < len(self.ids), 'Seen item outside fit vocabulary')
            tokens = tuple(map(int, self.ids[item]))
            for depth in range(len(tokens) + 1):
                counts[tokens[:depth]] += 1
        return counts

    def allowed(self, prefix, excluded_counts):
        return tuple(token for token in self.children.get(prefix, ())
                     if self.counts[prefix + (token,)] > excluded_counts[prefix + (token,)])


@torch.inference_mode()
def constrained_topk(model, histories, users, semantic, trie, k=10, beam_size=64, *, fit_seen=None, item_counts=None):
    """Generate valid unseen real-item addresses using exact AR sequence scores.

    Prefix exclusion keeps every beam alive through at least one unseen leaf.
    Consequently beam>=k returns k items if the eligible catalog contains k.
    EOS is scored too. No softmax renormalization over allowed trie children.
    """
    require(not model.training and k > 0 and beam_size >= k and len(histories) == len(users), 'Invalid TIGER retrieval')
    fit_seen = fit_seen if fit_seen is not None else [()] * len(histories)
    require(len(fit_seen) == len(histories), 'Incomplete train-prefix exclusions')
    all_seen = [set(history) | set(extra) for history, extra in zip(histories, fit_seen)]
    excluded = [trie.seen_counts(seen) for seen in all_seen]
    available = [len(semantic['ids']) - 1 - len(seen) for seen in all_seen]
    result, active = [None] * len(histories), []
    for index, history in enumerate(histories):
        if not history and item_counts is not None:
            ranking = sorted(range(1, len(semantic['ids'])), key=lambda item: (-item_counts[item], item))
            selected = [item for item in ranking if item not in all_seen[index]][:k]
            result[index] = {'item_ids': selected, 'scores': [float(item_counts[item]) for item in selected],
                'ranking_source': 'fit_popularity_fallback', 'available_candidates': available[index],
                'known_history_count': 0}
        elif available[index] == 0:
            result[index] = {'item_ids': [], 'scores': [], 'ranking_source': 'tiger_constrained_beam',
                'available_candidates': 0, 'known_history_count': len(history)}
        else:
            active.append(index)
    if not active:
        return result
    memory, mask = model.encode_histories([histories[i] for i in active], [users[i] for i in active], semantic)
    beams = {local: [((), 0.)] for local in range(len(active))}
    for depth in range(semantic['config']['sid_length']):
        prefixes, owners, previous = [], [], []
        for local in range(len(active)):
            for prefix, score in beams[local]:
                prefixes.append(prefix); owners.append(local); previous.append(score)
        log_probs = model.next_logits(prefixes, memory, mask, owners).cpu()
        expanded = defaultdict(list)
        for row, (prefix, local, score) in enumerate(zip(prefixes, owners, previous)):
            original = active[local]
            for token in trie.allowed(prefix, excluded[original]):
                expanded[local].append((prefix + (token,), score + float(log_probs[row, token])))
        for local in range(len(active)):
            expanded[local].sort(key=lambda value: (-value[1], value[0]))
            beams[local] = expanded[local][:beam_size]
            require(beams[local], 'Constrained beam unexpectedly exhausted an eligible fit catalog')
    prefixes, owners, previous = [], [], []
    for local in range(len(active)):
        for prefix, score in beams[local]:
            prefixes.append(prefix); owners.append(local); previous.append(score)
    final = model.next_logits(prefixes, memory, mask, owners).cpu(); finished = defaultdict(list)
    for row, (prefix, local, score) in enumerate(zip(prefixes, owners, previous)):
        finished[local].append((trie.leaf_items[prefix], score + float(final[row, EOS])))
    for local, original in enumerate(active):
        selected = sorted(finished[local], key=lambda value: (-value[1], value[0]))[:k]
        require(len(selected) == min(k, available[original]) and all(item not in all_seen[original] for item, _ in selected),
                'Invalid/short natural TIGER candidates')
        result[original] = {'item_ids': [item for item, _ in selected], 'scores': [score for _, score in selected],
            'ranking_source': 'tiger_constrained_beam', 'available_candidates': available[original],
            'known_history_count': len(histories[original])}
    return result


def checkpoint_identity(directory, expected_config=None):
    directory = Path(directory).resolve(); marker = read(directory / 'COMPLETE')
    require(marker.get('status') == 'PASS' and marker.get('schema') == 'amazon_tiger_checkpoint_v1'
            and set(marker.get('files_sha256', {})) == {'model.pt', 'config.json', 'progress.json', 'training_state.pt'},
            'Incomplete TIGER checkpoint')
    for name, expected in marker['files_sha256'].items():
        require(digest(directory / name) == expected, 'Changed TIGER checkpoint file: ' + name)
    config, progress = read(directory / 'config.json'), read(directory / 'progress.json')
    require(expected_config is None or config == expected_config, 'TIGER resume configuration differs')
    return {'path': str(directory), 'complete_sha256': digest(directory / 'COMPLETE'),
            'files_sha256': marker['files_sha256'], 'config': config, 'progress': progress}


def write_checkpoint(directory, model, optimizer, config, progress, rng_states):
    directory = Path(directory); directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        identity = checkpoint_identity(directory, config)
        require(identity['progress'] == progress, 'Existing TIGER checkpoint progress differs')
        return identity
    temp = directory.with_name(directory.name + f'.tmp.{os.getpid()}')
    require(not temp.exists(), 'Unowned partial TIGER checkpoint'); temp.mkdir()
    torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, temp / 'model.pt')
    torch.save({'optimizer': optimizer.state_dict(), 'progress': progress, 'config': config,
                'rng_by_rank': rng_states}, temp / 'training_state.pt')
    atomic_json(temp / 'config.json', config); atomic_json(temp / 'progress.json', progress)
    names = ('model.pt', 'config.json', 'progress.json', 'training_state.pt')
    for name in names:
        with (temp / name).open('rb') as stream:
            os.fsync(stream.fileno())
    atomic_json(temp / 'COMPLETE', {'status': 'PASS', 'schema': 'amazon_tiger_checkpoint_v1',
                'files_sha256': {name: digest(temp / name) for name in names}})
    os.rename(temp, directory)
    return checkpoint_identity(directory, config)


def load_training_checkpoint(directory, model, optimizer, config, rank, world, device):
    identity = checkpoint_identity(directory, config)
    payload = torch.load(Path(directory) / 'training_state.pt', map_location='cpu', weights_only=False)
    require(payload['config'] == config and payload['progress'] == identity['progress']
            and len(payload['rng_by_rank']) == world, 'Incomplete TIGER optimizer/RNG resume state')
    model.load_state_dict(torch.load(Path(directory) / 'model.pt', map_location='cpu', weights_only=True), strict=True)
    optimizer.load_state_dict(payload['optimizer']); restore_rng(payload['rng_by_rank'][rank], device)
    return identity['progress']


def state_digest(value):
    """Stable content hash for exact optimizer and RNG restoration evidence."""
    result = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            array = item.detach().cpu().contiguous()
            result.update(str((str(array.dtype), tuple(array.shape))).encode())
            result.update(array.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            result.update(str((str(item.dtype), item.shape)).encode()); result.update(item.tobytes())
        elif isinstance(item, dict):
            result.update(b'dict')
            for key in sorted(item, key=lambda key: (type(key).__name__, repr(key))):
                visit(key); visit(item[key])
        elif isinstance(item, (list, tuple)):
            result.update(type(item).__name__.encode()); result.update(str(len(item)).encode())
            for child in item:
                visit(child)
        elif isinstance(item, bytes):
            result.update(b'bytes'); result.update(item)
        else:
            result.update(type(item).__name__.encode()); result.update(repr(item).encode())
    visit(value)
    return result.hexdigest()


def resume_evidence(directory, optimizer, rank, device):
    payload = torch.load(Path(directory) / 'training_state.pt', map_location='cpu', weights_only=False)
    actual_optimizer, saved_optimizer = state_digest(optimizer.state_dict()), state_digest(payload['optimizer'])
    actual_rng, saved_rng = state_digest(capture_rng(device)), state_digest(payload['rng_by_rank'][rank])
    require(actual_optimizer == saved_optimizer and actual_rng == saved_rng, 'Optimizer/RNG bytes were not restored exactly')
    return {'optimizer_restored': True, 'rng_restored': True, 'optimizer_state_sha256': actual_optimizer,
            'checkpoint_optimizer_state_sha256': saved_optimizer, 'rng_state_sha256': actual_rng,
            'checkpoint_rng_state_sha256': saved_rng}
