#!/usr/bin/env python3
"""Download frozen Sentence-T5 on CPU, project metadata, then encode on two GPUs.

Run GPU mode only after the previous SASRec + Decider report has a PASS COMPLETE
marker.  torchrun processes write disjoint contiguous catalogue rows and durable
per-rank cursors; restarting overwrites only rows after each committed cursor.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from decider_usersim import amazon_tiger_semantics as s
import numpy as np


def log(event, **fields):
    print(json.dumps({'time': datetime.now(timezone.utc).isoformat(), 'event': event, **fields},
                     ensure_ascii=False, allow_nan=False), flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', help='Previous sealed strict T1 domain data directory')
    p.add_argument('--metadata-db')
    p.add_argument('--model', required=True)
    p.add_argument('--out')
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--download-model-only', action='store_true')
    modes.add_argument('--prepare-text-only', action='store_true')
    p.add_argument('--revision', default=s.MODEL_REVISION)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--max-tokens', type=int, default=256)
    p.add_argument('--dtype', choices=('float32', 'bfloat16'), default='float32')
    p.add_argument('--world-size', type=int, default=2)
    p.add_argument('--checkpoint-batches', type=int, default=8)
    p.add_argument('--after-complete', help='Previous SASRec + reranker PASS COMPLETE; required for GPU mode')
    args = p.parse_args(argv)
    if not args.download_model_only:
        p.error('--data, --metadata-db, --out are required') if not all((args.data, args.metadata_db, args.out)) else None
    if not args.download_model_only and not args.prepare_text_only and not args.after_complete:
        p.error('GPU mode requires --after-complete and may only start after the previous campaign')
    s.require(args.batch_size > 0 and args.checkpoint_batches > 0 and args.world_size > 0,
              'Batch, checkpoint interval and world size must be positive')
    return args


def flush_array(array, path):
    array.flush()
    with Path(path).open('rb') as stream:
        os.fsync(stream.fileno())


def run_embedding_rank(directory, *, identity, rank, world_size, encoder, batch_size, checkpoint_batches):
    """No gradients/DDP collectives here: each process owns one disjoint row range."""
    directory = Path(directory)
    num_items = identity['num_items']
    start, end = s.rank_bounds(num_items, rank, world_size)
    path = directory / 'embeddings.npy'
    array = np.load(path, mmap_mode='r+', allow_pickle=False)
    s.require(array.shape == (num_items + 1, 768) and array.dtype == np.dtype('<f4')
              and bool((array[0] == 0).all()), 'Embedding memmap is not vocabulary-aligned')
    progress_path = directory / f'embedding_rank_{rank:02d}.json'
    cursor = start
    hasher = hashlib.sha256()
    if progress_path.exists():
        progress = s.read(progress_path)
        s.require(progress.get('identity') == identity and progress.get('rank') == rank
                  and progress.get('range') == [start, end]
                  and start <= progress['next_index'] <= end,
                  'Partial rank embeddings have a different identity/range')
        cursor = progress['next_index']
        for a in range(start, cursor, 4096):
            rows = np.asarray(array[a:min(a + 4096, cursor)], dtype='<f4')
            s.validate_embedding_rows(rows)
            hasher.update(rows.tobytes())
        s.require(hasher.hexdigest() == progress['committed_rows_sha256'], 'Committed embedding rows changed')
        s.require(progress.get('status') == ('PASS' if cursor == end else 'RUNNING'),
                  'Embedding cursor status disagrees with coverage')
    texts = s.IndexedMetadataTexts(directory)
    processed_batches = 0
    try:
        while cursor < end:
            stop = min(cursor + batch_size, end)
            embeddings = np.asarray(encoder.encode(texts.batch(cursor, stop)), dtype='<f4')
            s.require(embeddings.shape == (stop - cursor, 768), 'Encoder lost or added metadata rows')
            s.validate_embedding_rows(embeddings)
            array[cursor:stop] = embeddings
            hasher.update(embeddings.tobytes())
            cursor = stop
            processed_batches += 1
            if processed_batches % checkpoint_batches == 0 or cursor == end:
                flush_array(array, path)
                s.atomic_json(progress_path, {'status': 'PASS' if cursor == end else 'RUNNING',
                      'identity': identity, 'rank': rank, 'world_size': world_size,
                      'range': [start, end], 'next_index': cursor,
                      'committed_rows_sha256': hasher.hexdigest()})
                log('embedding_progress', rank=rank, next_index=cursor, end_index=end,
                    covered=cursor - start, total=end - start)
    finally:
        texts.close()
        del array
    return progress_path


def seal_embedding_cache(directory, identity, text_manifest, model_manifest, *, gate):
    directory = Path(directory)
    array = np.load(directory / 'embeddings.npy', mmap_mode='r', allow_pickle=False)
    s.require(array.shape == (identity['num_items'] + 1, 768) and bool((array[0] == 0).all()),
              'Final embedding shape/PAD differs from vocabulary')
    for rank in range(identity['world_size']):
        start, end = s.rank_bounds(identity['num_items'], rank, identity['world_size'])
        progress = s.read(directory / f'embedding_rank_{rank:02d}.json')
        s.require(progress['status'] == 'PASS' and progress['identity'] == identity
                  and progress['next_index'] == end and progress['range'] == [start, end]
                  and progress['committed_rows_sha256'] == s.array_digest(array, start, end),
                  'Embedding rank is incomplete, stale or altered')
    for start in range(1, len(array), 4096):
        s.validate_embedding_rows(np.asarray(array[start:start + 4096]))
    source = text_manifest['source']
    files = ['embeddings.npy', 'metadata_texts.jsonl', 'metadata_text_offsets.npy', 'metadata_text_manifest.json']
    files_sha = {name: s.digest(directory / name) for name in files}
    manifest = {'schema': s.EMBEDDING_SCHEMA, 'status': 'PASS', 'domain': source['domain'],
                'data_manifest_sha256': source['data_manifest_sha256'], 'vocab_sha256': source['vocab_sha256'],
                'source_sha256': {'metadata': source['metadata_sha256'],
                                  'metadata_text_manifest': files_sha['metadata_text_manifest.json'],
                                  'script': s.digest(__file__), 'module': s.digest(s.__file__)},
                'model_identity': {'repo_id': model_manifest['repo_id'], 'revision': model_manifest['revision'],
                                   'model_manifest_sha256': identity['model_manifest_sha256'],
                                   'files_sha256': model_manifest['files_sha256']},
                'shape': list(array.shape), 'dtype': 'float32', 'pad_item_index': 0,
                'normalization': 'L2', 'batch_size': identity['batch_size'],
                'max_tokens': identity['max_tokens'], 'compute_dtype': identity['dtype'],
                'catalogue_alignment': 'Exact original vocabulary item indices, no reordering or held-out expansion.',
                'previous_campaign_completion': gate, 'files_sha256': files_sha,
                'audit': text_manifest['audit'], 'rank_identity': identity}
    del array
    s.atomic_json(directory / 'embedding_manifest.json', manifest)
    sealed_files_sha = {**files_sha, 'embedding_manifest.json': s.digest(directory / 'embedding_manifest.json')}
    s.atomic_json(directory / 'COMPLETE', {'status': 'PASS',
                  'embedding_manifest_sha256': sealed_files_sha['embedding_manifest.json'], 'files_sha256': sealed_files_sha})
    return manifest


def main(argv=None):
    args = parse_args(argv)
    if args.download_model_only:
        result = s.download_model_snapshot(args.model, revision=args.revision)
        log('model_download_complete', repo_id=result['repo_id'], revision=result['revision'], model=args.model)
        return 0
    if args.prepare_text_only:
        result = s.prepare_metadata_texts(args.data, args.metadata_db, args.out)
        log('metadata_texts_complete', domain=result['source']['domain'], n_items=result['n_items'],
            audit=result['audit'], out=args.out)
        return 0
    # This check happens before querying CUDA or initializing any GPU runtime.
    gate = s.require_previous_campaign_complete(args.after_complete)
    rank = int(os.environ.get('RANK', '0'))
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    s.require(world_size == args.world_size == 2 and rank in range(world_size),
              'Production TIGER embeddings require torchrun --nproc-per-node=2')
    import torch
    import torch.distributed as dist
    torch.set_num_threads(2)
    dist.init_process_group(backend='gloo')
    directory = Path(args.out).resolve()
    if rank == 0:
        s.prepare_metadata_texts(args.data, args.metadata_db, directory)
    dist.barrier()
    text_manifest = s.read(directory / 'metadata_text_manifest.json')
    model_manifest = s.verify_model_snapshot(args.model)
    source = text_manifest['source']
    s.require(source['data_directory_name'] == Path(args.data).name
              and source['metadata_filename'] == Path(args.metadata_db).name,
              'Metadata text cache comes from different source names')
    identity = {'domain': source['domain'], 'num_items': source['num_items'],
                'data_manifest_sha256': source['data_manifest_sha256'], 'vocab_sha256': source['vocab_sha256'],
                'text_manifest_sha256': s.digest(directory / 'metadata_text_manifest.json'),
                'model_manifest_sha256': s.digest(Path(args.model) / 'model_manifest.json'),
                'batch_size': args.batch_size, 'max_tokens': args.max_tokens, 'dtype': args.dtype,
                'world_size': world_size, 'script_sha256': s.digest(__file__), 'module_sha256': s.digest(s.__file__)}
    if rank == 0:
        config_path = directory / 'embedding_config.json'
        if config_path.exists():
            s.require(s.read(config_path) == identity, 'Partial embedding configuration changed')
        else:
            s.require(not (directory / 'embeddings.npy').exists(), 'Unidentified preexisting embeddings')
            s.atomic_json(config_path, identity)
        path = directory / 'embeddings.npy'
        if not path.exists():
            temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
            embeddings = np.lib.format.open_memmap(temporary, mode='w+', dtype='<f4',
                            shape=(source['num_items'] + 1, 768))
            embeddings[:] = np.nan
            embeddings[0] = 0.
            flush_array(embeddings, temporary)
            del embeddings
            os.replace(temporary, path)
    dist.barrier()
    if (directory / 'COMPLETE').exists():
        if rank == 0:
            completed = s.verify_embedding_cache(directory)
            s.require(completed['rank_identity'] == identity, 'Sealed embedding identity changed')
            log('embedding_already_complete', domain=source['domain'])
        dist.barrier()
        dist.destroy_process_group()
        return 0
    torch.cuda.set_device(local_rank)
    # Dropout off and fixed batching/cursors reproduce resumed rows. TF32 disabled
    # so results do not silently depend on a previous process's CUDA settings.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    encoder = s.FrozenSentenceT5(args.model, f'cuda:{local_rank}', max_tokens=args.max_tokens, dtype=args.dtype)
    run_embedding_rank(directory, identity=identity, rank=rank, world_size=world_size,
                       encoder=encoder, batch_size=args.batch_size, checkpoint_batches=args.checkpoint_batches)
    del encoder
    torch.cuda.empty_cache()
    dist.barrier()
    if rank == 0:
        result = seal_embedding_cache(directory, identity, text_manifest, model_manifest, gate=gate)
        log('embeddings_complete', domain=source['domain'], shape=result['shape'], out=str(directory))
    dist.barrier()
    dist.destroy_process_group()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
