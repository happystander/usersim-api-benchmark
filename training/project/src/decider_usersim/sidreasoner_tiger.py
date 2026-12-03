"""Independent TIGER baseline on unmodified author-provided SIDReasoner SIDs.

The authors do not publish their TIGER baseline implementation/hyperparameters.
This reproduction uses the original Rajput T5 architecture and the SIDReasoner
published data/metric protocol. Official SID collisions are retained as classes.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import T5Config, T5ForConditionalGeneration

PAD, BOS, EOS = 0, 1, 2
TOKEN = re.compile(r'<([a-z])_(\d+)>')


def require(condition, message):
    if not condition: raise ValueError(message)


def read(path): return json.loads(Path(path).read_text())
def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''): result.update(block)
    return result.hexdigest()


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temp.open('w') as handle:
        json.dump(value, handle, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    os.replace(temp, path)


def json_rows(path):
    with Path(path).open() as handle:
        for line in handle: yield json.loads(line)


def sid_tokens(sid):
    require(isinstance(sid, str), 'SID must be its original author string')
    parts = TOKEN.findall(sid)
    require(3 <= len(parts) <= 4 and ''.join(f'<{level}_{int(code)}>' for level, code in parts) == sid,
            'Expected an unchanged three/four-token author SID')
    return tuple(f'<{level}_{int(code)}>' for level, code in parts)


def catalog(path, user_buckets=2000):
    records = read(path); by_item, by_sid = {}, defaultdict(list); levels = {}
    for row in records:
        item = str(row['item_id']); sid = row['sid']; tokens = sid_tokens(sid)
        require(item not in by_item and isinstance(row['title'], str), 'Duplicate/invalid catalog item')
        by_item[item] = row; by_sid[sid].append(item)
        for token in tokens:
            level, code = TOKEN.fullmatch(token).groups()
            levels[level] = max(levels.get(level, 255), int(code))
    require(bool(by_item) and user_buckets > 0, 'Empty author catalog')
    symbols = [f'<{level}_{code}>' for level in sorted(levels) for code in range(levels[level] + 1)]
    token_to_id = {symbol: index + 3 for index, symbol in enumerate(symbols)}
    sequences = {sid: tuple(token_to_id[token] for token in sid_tokens(sid)) for sid in by_sid}
    children = defaultdict(set)
    for sequence in sequences.values():
        for depth, token in enumerate((*sequence, EOS)): children[sequence[:depth]].add(token)
    return {'items': by_item, 'sid_items': {sid: sorted(items) for sid, items in by_sid.items()}, 'sid_ids': sequences,
        'ids_sid': {value: key for key, value in sequences.items()},
        'children': {key: sorted(value) for key, value in children.items()},
        'user_start': 3 + len(symbols), 'user_buckets': user_buckets,
        'vocab_size': 3 + len(symbols) + user_buckets,
        'max_sid_length': max(map(len, sequences.values())),
        'n_items': len(by_item), 'n_sids': len(by_sid),
        'collision_items': sum(len(group) for group in by_sid.values() if len(group) > 1)}


def load_data(directory, needed):
    directory = Path(directory).resolve(); manifest = read(directory / 'manifest.json'); seal = read(directory / 'COMPLETE')
    require(manifest['schema'] == 'sidreasoner_tiger_data_v1' and manifest['status'] == seal['status'] == 'PASS'
        and seal['manifest_sha256'] == digest(directory / 'manifest.json')
        and manifest['max_history'] == 10 and manifest['author_sids_unchanged'] is True
        and manifest['split_rows_unchanged'] is True, 'Unsealed or non-author data protocol')
    for name in {'catalog.json', *needed}:
        path = (directory / name).resolve(); spec = manifest['files'][name]
        require(path.is_relative_to(directory) and path.stat().st_size == spec['bytes']
            and digest(path) == spec['sha256'] == seal['files_sha256'][name], 'Consumed data file changed: ' + name)
    identity = {'path': str(directory), 'manifest_sha256': digest(directory / 'manifest.json'),
                'complete_sha256': digest(directory / 'COMPLETE'), 'files_sha256': seal['files_sha256']}
    return manifest, catalog(directory / 'catalog.json'), identity


def validate_row(row, cat, *, labeled):
    fields = {'sample_id', 'domain', 'user_id', 'split', 'history_item_ids', 'history_sids', 'history_item_titles'}
    require(set(row) == fields | ({'target_item_id', 'target_sid', 'target_title'} if labeled else set()),
            'Training/query row contains unexpected target or future fields')
    ids, sids, titles = row['history_item_ids'], row['history_sids'], row['history_item_titles']
    require(isinstance(row['sample_id'], str) and isinstance(row['user_id'], str)
        and len(ids) == len(sids) == len(titles) <= 10
        and all(str(item) in cat['items'] and cat['items'][str(item)]['sid'] == sid for item, sid in zip(ids, sids)),
        'Author history/catalog SID mapping differs')
    if labeled:
        require(str(row['target_item_id']) in cat['items']
            and cat['items'][str(row['target_item_id'])]['sid'] == row['target_sid'], 'Author target SID mapping differs')


def input_ids(row, cat):
    bucket = int.from_bytes(hashlib.sha256(row['user_id'].encode()).digest()[:8], 'little') % cat['user_buckets']
    return [cat['user_start'] + bucket, *[token for sid in row['history_sids'] for token in cat['sid_ids'][sid]]]


def collate(rows, cat, *, labeled=True):
    values = [input_ids(row, cat) for row in rows]
    inputs = torch.full((len(rows), max(map(len, values))), PAD, dtype=torch.long)
    for index, value in enumerate(values): inputs[index, :len(value)] = torch.tensor(value)
    labels = None
    if labeled:
        targets = [[*cat['sid_ids'][row['target_sid']], EOS] for row in rows]
        labels = torch.full((len(rows), max(map(len, targets))), -100, dtype=torch.long)
        for index, value in enumerate(targets): labels[index, :len(value)] = torch.tensor(value)
    return inputs, labels


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_dim: int = 128
    head_dim: int = 64
    num_heads: int = 6
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    feedforward_dim: int = 1024
    dropout: float = .1


class TIGER(nn.Module):
    def __init__(self, config):
        super().__init__(); self.config = config
        self.transformer = T5ForConditionalGeneration(T5Config(vocab_size=config.vocab_size,
            d_model=config.hidden_dim, d_kv=config.head_dim, d_ff=config.feedforward_dim,
            num_layers=config.num_encoder_layers, num_decoder_layers=config.num_decoder_layers,
            num_heads=config.num_heads, dropout_rate=config.dropout, feed_forward_proj='relu',
            pad_token_id=PAD, decoder_start_token_id=BOS, eos_token_id=EOS,
            tie_word_embeddings=True, use_cache=False))

    def forward(self, inputs, labels):
        decoder = labels.new_full(labels.shape, PAD); decoder[:, 0] = BOS
        decoder[:, 1:] = labels[:, :-1].clamp_min(PAD)
        logits = self.transformer(input_ids=inputs, attention_mask=inputs.ne(PAD), decoder_input_ids=decoder, use_cache=False).logits
        return F.cross_entropy(logits.reshape(-1, self.config.vocab_size), labels.reshape(-1), ignore_index=-100, reduction='sum')


@torch.inference_mode()
def predict(model, rows, cat, *, beam_size=10, k=10):
    require(not model.training and 0 < k <= beam_size <= cat['n_sids'], 'Invalid full-catalog SID beam dimensions')
    device = next(model.parameters()).device; inputs, _ = collate(rows, cat, labeled=False); inputs = inputs.to(device)
    def allowed(batch_id, sequence):
        prefix = tuple(sequence.tolist()[1:])
        # EOS-finished hypotheses can be passed back while other beams continue.
        return cat['children'].get(prefix, [EOS])
    generated = model.transformer.generate(input_ids=inputs, attention_mask=inputs.ne(PAD),
        num_beams=beam_size, num_return_sequences=k, max_new_tokens=cat['max_sid_length'] + 1,
        prefix_allowed_tokens_fn=allowed, length_penalty=0., early_stopping=True,
        do_sample=False, renormalize_logits=False, use_cache=True,
        return_dict_in_generate=True, output_scores=True)
    result = []
    for offset in range(len(rows)):
        sids, scores = [], []
        for position in range(k):
            index = offset * k + position; ids = generated.sequences[index].tolist()[1:]
            require(EOS in ids, 'Generated SID lacks EOS'); ids = tuple(ids[:ids.index(EOS)])
            require(ids in cat['ids_sid'], 'Generated SID is outside the complete author catalog')
            sids.append(cat['ids_sid'][ids]); scores.append(float(generated.sequences_scores[index]))
        require(len(sids) == len(set(sids)) and all(math.isfinite(score) for score in scores), 'Duplicate/nonfinite SID beam')
        result.append({'candidate_sids': sids, 'candidate_scores': scores,
            'candidate_item_groups': [cat['sid_items'][sid] for sid in sids]})
    return result


def metrics(rows, predictions):
    require(len(rows) == len(predictions) and len(rows) > 0, 'Missing SID metric queries')
    total = {key: 0. for key in ('recall_at_5', 'recall_at_10', 'ndcg_at_5', 'ndcg_at_10')}
    for row, prediction in zip(rows, predictions):
        candidates = prediction['candidate_sids']; rank = candidates.index(row['target_sid']) if row['target_sid'] in candidates else None
        for cutoff in (5, 10):
            if rank is not None and rank < cutoff:
                total[f'recall_at_{cutoff}'] += 1.; total[f'ndcg_at_{cutoff}'] += 1. / math.log2(rank + 2)
    return {'n_questions': len(rows), **{key: value / len(rows) for key, value in total.items()},
        'unit': 'exact author SID string; collisions are the same SID class',
        'full_catalog': True, 'seen_filter': False, 'gt_injection': False}


def capture_rng(device):
    state = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()}
    if device.type == 'cuda': state['cuda'] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state, device):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
    if device.type == 'cuda': torch.cuda.set_rng_state(state['cuda'], device)


def state_digest(value):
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
            for key in sorted(item, key=lambda key: (type(key).__name__, repr(key))): visit(key); visit(item[key])
        elif isinstance(item, (list, tuple)):
            result.update(type(item).__name__.encode()); result.update(str(len(item)).encode())
            for child in item: visit(child)
        else:
            result.update(type(item).__name__.encode()); result.update(repr(item).encode())
    visit(value)
    return result.hexdigest()


def checkpoint_identity(directory, config=None):
    directory = Path(directory).resolve(); complete = read(directory / 'COMPLETE')
    require(complete['schema'] == 'sidreasoner_tiger_checkpoint_v1' and complete['status'] == 'PASS'
        and set(complete['files_sha256']) == {'model.pt', 'training_state.pt', 'config.json', 'progress.json'}, 'Incomplete TIGER checkpoint')
    for name, sha in complete['files_sha256'].items(): require(digest(directory / name) == sha, 'Checkpoint changed: ' + name)
    measured = read(directory / 'config.json'); require(config is None or measured == config, 'Checkpoint configuration differs')
    return {'path': str(directory), 'complete_sha256': digest(directory / 'COMPLETE'), 'files_sha256': complete['files_sha256'],
            'config': measured, 'progress': read(directory / 'progress.json')}


def save_checkpoint(out, model, optimizer, config, progress, device):
    out = Path(out); name = f"epoch_{progress['epoch']:03d}_step_{progress['update']:09d}"; path = out / 'checkpoints' / name
    if not path.exists():
        temp = path.with_name(name + f'.tmp.{os.getpid()}'); temp.mkdir(parents=True)
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, temp / 'model.pt')
        torch.save({'optimizer': optimizer.state_dict(), 'progress': progress, 'config': config,
                    'rng': capture_rng(device)}, temp / 'training_state.pt')
        atomic(temp / 'config.json', config); atomic(temp / 'progress.json', progress)
        names = ('model.pt', 'training_state.pt', 'config.json', 'progress.json')
        for filename in names:
            with (temp / filename).open('rb') as handle: os.fsync(handle.fileno())
        atomic(temp / 'COMPLETE', {'status': 'PASS', 'schema': 'sidreasoner_tiger_checkpoint_v1',
            'files_sha256': {filename: digest(temp / filename) for filename in names}})
        os.rename(temp, path)
    identity = checkpoint_identity(path, config); require(identity['progress'] == progress, 'Existing checkpoint cursor differs')
    atomic(out / 'latest_checkpoint.json', identity)
    return identity


def restore_checkpoint(path, model, optimizer, config, device):
    identity = checkpoint_identity(path, config); state = torch.load(Path(path) / 'training_state.pt', map_location='cpu', weights_only=False)
    require(state['config'] == config and state['progress'] == identity['progress'], 'Optimizer/cursor metadata differs')
    model.load_state_dict(torch.load(Path(path) / 'model.pt', map_location='cpu', weights_only=True), strict=True)
    optimizer.load_state_dict(state['optimizer']); restore_rng(state['rng'], device)
    require(state_digest(optimizer.state_dict()) == state_digest(state['optimizer'])
        and state_digest(capture_rng(device)) == state_digest(state['rng']), 'Optimizer/RNG restore is not exact')
    return identity['progress'], {'status': 'PASS', 'checkpoint': str(Path(path).resolve()), 'progress': identity['progress'],
        'optimizer_state_sha256': state_digest(optimizer.state_dict()), 'rng_state_sha256': state_digest(capture_rng(device)),
        'optimizer_restored': True, 'rng_restored': True}
