"""Frozen, causally bound content embeddings for the TIGER retrieval experiment.

Item indices come exclusively from the previous sealed T1 fit catalogue.  This
module never reads validation/test labels or reviews.  Metadata is the existing
static snapshot; an historical as-of version is not available and is not claimed.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3

import numpy as np

MODEL_ID = 'sentence-transformers/sentence-t5-base'
MODEL_REVISION = 'fc5d4628481afbbaaacd7af6bb07cf9d3865f781'
MODEL_SCHEMA = 'amazon_tiger_sentence_t5_snapshot_v1'
TEXT_SCHEMA = 'amazon_tiger_metadata_texts_v1'
EMBEDDING_SCHEMA = 'amazon_tiger_embeddings_v1'
DOMAINS = ('amazon_industrial', 'amazon_games', 'amazon_office')
ATTRIBUTES = ('Brand', 'Manufacturer', 'Material', 'Platform', 'Color', 'Size', 'Style')
MODEL_FILES = ('config.json', 'modules.json', 'config_sentence_transformers.json',
               'sentence_bert_config.json', 'model.safetensors', 'special_tokens_map.json',
               'spiece.model', 'tokenizer.json', 'tokenizer_config.json',
               '1_Pooling/config.json', '2_Dense/config.json', '2_Dense/model.safetensors')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('x') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                indent=2, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def file_proof(path):
    path = Path(path)
    return {'file': path.name, 'bytes': path.stat().st_size, 'sha256': digest(path)}


def bind_fit_catalogue(data, metadata_db):
    """Verify the fit catalogue and source contract without opening held-out labels."""
    data, metadata_db = Path(data).resolve(), Path(metadata_db).resolve()
    manifest = read(data / 'manifest.json')
    marker = read(data / 'COMPLETE')
    require(manifest.get('schema') == 'amazon_sasrec_v2_data_v1'
            and manifest.get('domain') in DOMAINS, 'Unsupported strict T1 data schema/domain')
    manifest_sha = digest(data / 'manifest.json')
    require(marker.get('status') == 'PASS' and marker.get('manifest_sha256') == manifest_sha,
            'Strict T1 data manifest is not sealed')
    audit = manifest['audit']
    require(audit.get('fit_uses_all_eligible_interactions_strictly_before_T1') is True
            and audit.get('train_heldout_physical_gt_overlap') == 0
            and audit.get('validation_test_physical_gt_overlap') == 0
            and audit['max_train_timestamp'] < manifest['cutoff'],
            'T1 fitting or held-out causal audit failed')
    vocab_path = data / 'vocab.json'
    vocab_sha = digest(vocab_path)
    require(vocab_sha == manifest['files']['vocab.json']['sha256']
            == marker['files_sha256']['vocab.json'], 'Strict fit vocabulary changed')
    vocab = read(vocab_path)
    items = vocab['items']
    require(items and items[0] is None and len(items) == manifest['item_count'] + 1
            and items[1:] == sorted(items[1:]) and len(set(items[1:])) == len(items) - 1
            and all(isinstance(item, str) and item for item in items[1:]),
            'Catalogue indices/order are invalid')
    require(vocab['item_to_index'] == {item: i for i, item in enumerate(items) if i},
            'Catalogue item-to-index mapping differs')
    metadata_sha = digest(metadata_db)
    require(metadata_sha == manifest['metadata_source']['sha256'],
            'Metadata bytes differ from the sealed SASRec source')
    # Identities are content-based so the CPU cache can be transferred between
    # the local preparation workspace and L20 without changing its evidence.
    return {'domain': manifest['domain'], 'data_directory_name': data.name,
            'data_manifest_sha256': manifest_sha, 'vocab_sha256': vocab_sha,
            'metadata_filename': metadata_db.name, 'metadata_sha256': metadata_sha,
            'cutoff': manifest['cutoff'], 'num_items': len(items) - 1}, items


def metadata_text(payload):
    """Allowlisted descriptive metadata only; identifiers/labels never enter text."""
    require(isinstance(payload, dict), 'Metadata payload must be an object')
    def clean(value):
        return ' '.join(value.split()) if isinstance(value, str) else ''
    values = {}
    for key, label in (('title', 'Title'), ('categories', 'Category')):
        value = clean(payload.get(key))
        if value:
            values[key] = f'{label}: {value}'
    attributes = payload.get('attributes')
    attrs = []
    if isinstance(attributes, dict):
        attrs = [f'{key}: {clean(attributes[key])}' for key in ATTRIBUTES
                 if clean(attributes.get(key))]
    if attrs:
        values['attributes'] = '; '.join(attrs)
    for key, label in (('features', 'Features'), ('description', 'Description')):
        value = clean(payload.get(key))
        if value:
            values[key] = f'{label}: {value}'
    # Missing-content items share a generic vector; the later collision token
    # distinguishes their catalogue identities.  ASIN hashes are not semantics.
    return (' | '.join(values.values()) if values else 'Product metadata unavailable.'), tuple(values)


def verify_text_cache(directory, binding):
    directory = Path(directory)
    manifest = read(directory / 'metadata_text_manifest.json')
    require(manifest.get('status') == 'PASS' and manifest.get('schema') == TEXT_SCHEMA
            and manifest.get('source') == binding, 'Metadata text cache identity changed')
    for name, proof in manifest['files'].items():
        path = directory / name
        require(path.stat().st_size == proof['bytes'] and digest(path) == proof['sha256'],
                'Metadata text cache file changed: ' + name)
    return manifest


def prepare_metadata_texts(data, metadata_db, out):
    """CPU-only fit-catalogue metadata projection with exact index order."""
    binding, items = bind_fit_catalogue(data, metadata_db)
    out = Path(out).resolve()
    require(not out.is_relative_to(Path(data).resolve()), 'TIGER artifacts may not overwrite strict T1 data')
    out.mkdir(parents=True, exist_ok=True)
    text_manifest = out / 'metadata_text_manifest.json'
    if text_manifest.exists():
        return verify_text_cache(out, binding)
    configuration = out / 'metadata_text_config.json'
    if configuration.exists():
        require(read(configuration) == binding, 'Partial text cache belongs to different sources')
    else:
        atomic_json(configuration, binding)
    path = out / 'metadata_texts.jsonl'
    temporary = out / f'metadata_texts.jsonl.tmp.{os.getpid()}'
    offsets = np.zeros(len(items), dtype='<i8')
    field_counts = Counter()
    missing_records = empty_content = 0
    connection = sqlite3.connect('file:' + str(Path(metadata_db).resolve()) + '?mode=ro', uri=True)
    try:
        with temporary.open('xb') as stream:
            for index, item in enumerate(items[1:], 1):
                source = connection.execute('SELECT payload FROM metadata WHERE domain=? AND item_id=?',
                                            (binding['domain'], item)).fetchone()
                payload = json.loads(source[0]) if source else {}
                text, used = metadata_text(payload)
                missing_records += source is None
                empty_content += not used
                field_counts.update(used)
                offsets[index - 1] = stream.tell()
                record = {'item_index': index, 'item_id': item, 'text': text,
                          'metadata_present': source is not None,
                          'used_fields': list(used), 'text_sha256': hashlib.sha256(text.encode()).hexdigest()}
                stream.write(canonical(record) + b'\n')
            offsets[-1] = stream.tell()
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        connection.close()
    offsets_path = out / 'metadata_text_offsets.npy'
    with offsets_path.open('wb') as stream:
        np.save(stream, offsets, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    result = {'schema': TEXT_SCHEMA, 'status': 'PASS', 'source': binding,
              'n_items': len(items) - 1, 'pad_item_index': 0,
              'files': {p.name: file_proof(p) for p in (path, offsets_path)},
              'audit': {'reads_heldout_labels': False, 'reads_review_text': False,
                        'catalogue_policy': 'Exact sealed eligible pre-T1 catalogue; no held-out additions.',
                        'fields': ['title', 'categories', 'attributes', 'features', 'description'],
                        'attribute_allowlist': list(ATTRIBUTES),
                        'as_of_snapshot_available': False,
                        'metadata_snapshot_limitation': 'Existing static metadata is not a historical as-of snapshot; metadata changes after T1 cannot be ruled out.',
                        'missing_metadata_records': missing_records,
                        'no_usable_metadata_items': empty_content,
                        'items_by_nonempty_field': dict(sorted(field_counts.items()))}}
    atomic_json(text_manifest, result)
    return result


class IndexedMetadataTexts:
    """Random access without duplicating all catalogue texts in each GPU process."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = read(self.directory / 'metadata_text_manifest.json')
        self.offsets = np.load(self.directory / 'metadata_text_offsets.npy', mmap_mode='r', allow_pickle=False)
        self.stream = (self.directory / 'metadata_texts.jsonl').open('rb')
        require(len(self.offsets) == self.manifest['n_items'] + 1 and self.offsets[0] == 0
                and self.offsets[-1] == (self.directory / 'metadata_texts.jsonl').stat().st_size,
                'Metadata text offsets are invalid')

    def batch(self, start, end):
        require(1 <= start <= end <= len(self.offsets), 'Text batch outside fit catalogue')
        self.stream.seek(int(self.offsets[start - 1]))
        records = [json.loads(self.stream.readline()) for _ in range(start, end)]
        require([row['item_index'] for row in records] == list(range(start, end)),
                'Metadata records differ from vocabulary order')
        require(self.stream.tell() == int(self.offsets[end - 1]), 'Metadata record offsets changed')
        for row in records:
            require(row['text_sha256'] == hashlib.sha256(row['text'].encode()).hexdigest(),
                    'Metadata text digest changed')
        return [row['text'] for row in records]

    def close(self):
        self.stream.close()


def rank_bounds(num_items, rank, world_size):
    require(type(num_items) is int and num_items > 0 and type(world_size) is int
            and 0 < world_size <= num_items and type(rank) is int and 0 <= rank < world_size,
            'Invalid contiguous catalogue sharding')
    return 1 + num_items * rank // world_size, 1 + num_items * (rank + 1) // world_size


def array_digest(array, start, end):
    result = hashlib.sha256()
    for a in range(start, end, 4096):
        result.update(np.asarray(array[a:min(a + 4096, end)], dtype='<f4').tobytes())
    return result.hexdigest()


def validate_embedding_rows(rows):
    require(rows.ndim == 2 and rows.shape[1] == 768 and rows.dtype == np.dtype('<f4')
            and bool(np.isfinite(rows).all()), 'Sentence-T5 embeddings have invalid shape/dtype/value')
    norms = np.linalg.norm(rows, axis=1)
    require(bool(np.allclose(norms, 1., atol=2e-5, rtol=2e-5)),
            'Sentence-T5 output must retain official L2 normalization')


def download_model_snapshot(directory, *, revision=MODEL_REVISION):
    """CPU-only pinned HF download, then seal exactly the files used for inference."""
    require(re.fullmatch('[0-9a-f]{40}', revision) is not None, 'Model revision must be a full immutable commit')
    from huggingface_hub import snapshot_download
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    requested = {'repo_id': MODEL_ID, 'revision': revision, 'required_files': list(MODEL_FILES)}
    config_path = directory / 'DOWNLOAD_CONFIG.json'
    if config_path.exists():
        require(read(config_path) == requested, 'Existing model download has a different pinned identity')
    else:
        require(not (directory / 'MODEL_COMPLETE').exists(), 'Model marker exists without download identity')
        atomic_json(config_path, requested)
    if (directory / 'MODEL_COMPLETE').exists():
        return verify_model_snapshot(directory)
    snapshot_download(repo_id=MODEL_ID, revision=revision, local_dir=str(directory),
                      allow_patterns=list(MODEL_FILES), max_workers=2)
    require(all((directory / path).is_file() for path in MODEL_FILES), 'Sentence-T5 snapshot is incomplete')
    manifest = {'schema': MODEL_SCHEMA, 'status': 'PASS', **requested,
                'files_sha256': {name: digest(directory / name) for name in MODEL_FILES},
                'embedding_chain': ['T5EncoderModel', 'masked mean pooling',
                                    'pretrained 768x768 Dense without bias', 'L2 normalize'],
                'dimension': 768, 'source': 'https://huggingface.co/' + MODEL_ID + '/tree/' + revision}
    atomic_json(directory / 'model_manifest.json', manifest)
    atomic_json(directory / 'MODEL_COMPLETE', {'status': 'PASS',
                'model_manifest_sha256': digest(directory / 'model_manifest.json')})
    return verify_model_snapshot(directory)


def verify_model_snapshot(directory):
    directory = Path(directory).resolve()
    manifest = read(directory / 'model_manifest.json')
    marker = read(directory / 'MODEL_COMPLETE')
    require(marker.get('status') == 'PASS'
            and marker.get('model_manifest_sha256') == digest(directory / 'model_manifest.json')
            and manifest.get('status') == 'PASS' and manifest.get('schema') == MODEL_SCHEMA
            and manifest.get('repo_id') == MODEL_ID
            and set(manifest['files_sha256']) == set(MODEL_FILES), 'Sentence-T5 model seal is invalid')
    for name, expected in manifest['files_sha256'].items():
        require(digest(directory / name) == expected, 'Frozen model file changed: ' + name)
    return manifest


def model_identity(directory):
    """Portable fully pinned identity used by the campaign's frozen plan."""
    directory = Path(directory).resolve()
    manifest = verify_model_snapshot(directory)
    return {'repo_id': manifest['repo_id'], 'revision': manifest['revision'],
            'model_manifest_sha256': digest(directory / 'model_manifest.json'),
            'files_sha256': manifest['files_sha256'],
            'dimension': manifest['dimension'], 'embedding_chain': manifest['embedding_chain']}


class FrozenSentenceT5:
    """Official sentence-t5-base module chain, using existing Transformers only."""
    def __init__(self, directory, device, *, max_tokens=256, dtype='float32'):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, T5EncoderModel
        directory = Path(directory)
        require(type(max_tokens) is int and 1 <= max_tokens <= 512, 'Invalid Sentence-T5 token budget')
        modules = read(directory / 'modules.json')
        require([row['type'].split('.')[-1] for row in modules] == ['Transformer', 'Pooling', 'Dense', 'Normalize'],
                'Official Sentence-T5 module chain changed')
        pooling = read(directory / '1_Pooling/config.json')
        require(pooling.get('word_embedding_dimension') == 768
                and pooling.get('pooling_mode_mean_tokens') is True
                and not any(value for key, value in pooling.items()
                            if key.startswith('pooling_mode_') and key != 'pooling_mode_mean_tokens'),
                'Only the official mean pooling is supported')
        dense_config = read(directory / '2_Dense/config.json')
        require(dense_config == {'in_features': 768, 'out_features': 768, 'bias': False,
                                 'activation_function': 'torch.nn.modules.linear.Identity'},
                'Official Sentence-T5 Dense configuration changed')
        require(dtype in ('float32', 'bfloat16'), 'Unsupported Sentence-T5 inference dtype')
        self.dtype = torch.float32 if dtype == 'float32' else torch.bfloat16
        self.encoder = T5EncoderModel.from_pretrained(str(directory), local_files_only=True,
                        torch_dtype=self.dtype).to(device).eval()
        self.encoder.requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
        self.dense = torch.nn.Linear(768, 768, bias=False)
        dense_state = load_file(str(directory / '2_Dense/model.safetensors'))
        require(set(dense_state) == {'linear.weight'} and dense_state['linear.weight'].shape == (768, 768),
                'Official Dense pretrained weight layout changed')
        self.dense.weight.data.copy_(dense_state['linear.weight'])
        self.dense.to(device=device, dtype=self.dtype).eval().requires_grad_(False)
        self.device, self.max_tokens = device, max_tokens

    def encode(self, texts):
        import torch
        import torch.nn.functional as F
        tokens = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_tokens,
                                return_tensors='pt')
        tokens = {key: value.to(self.device) for key, value in tokens.items()}
        with torch.inference_mode():
            hidden = self.encoder(**tokens).last_hidden_state
            weights = tokens['attention_mask'].unsqueeze(-1).float()
            # Float32 accumulation avoids low-precision mean pooling cancellation.
            pooled = (hidden.float() * weights).sum(1) / weights.sum(1).clamp_min(1e-9)
            embedded = F.normalize(self.dense(pooled.to(self.dtype)).float(), p=2, dim=-1)
        result = embedded.cpu().numpy().astype('<f4', copy=False)
        validate_embedding_rows(result)
        return result


def require_previous_campaign_complete(path):
    path = Path(path).resolve()
    require(path.is_file(), 'Previous SASRec/reranker campaign has not completed; no GPU may be allocated')
    marker = read(path)
    require(marker.get('status') == 'PASS', 'Previous SASRec/reranker completion is not PASS')
    return {'path': str(path), 'sha256': digest(path)}


def verify_embedding_cache(directory):
    directory = Path(directory).resolve()
    manifest = read(directory / 'embedding_manifest.json')
    marker = read(directory / 'COMPLETE')
    require(manifest.get('schema') == EMBEDDING_SCHEMA and manifest.get('status') == 'PASS'
            and marker.get('status') == 'PASS'
            and marker.get('embedding_manifest_sha256') == digest(directory / 'embedding_manifest.json'),
            'TIGER embedding completion seal is invalid')
    for name, expected in marker['files_sha256'].items():
        require(digest(directory / name) == expected, 'Sealed embedding artifact changed: ' + name)
    return manifest
