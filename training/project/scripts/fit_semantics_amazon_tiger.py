#!/usr/bin/env python3
"""Fit a real residual-quantized VAE on sealed fitted-catalog content embeddings."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import importlib.metadata
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from decider_usersim import amazon_tiger as tiger
import train_amazon_tiger as common

SOURCES = common.SOURCES
STOP = False


class EmbeddingItems(Dataset):
    def __init__(self, path):
        self.path = str(path); self.values = np.load(path, mmap_mode='r', allow_pickle=False)
        self.count = len(self.values) - 1

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if index == -1:
            return torch.zeros(self.values.shape[1]), torch.tensor(0.)
        return torch.from_numpy(np.array(self.values[index + 1], copy=True)), torch.tensor(1.)


def load_embeddings(directory, corpus):
    directory = Path(directory).resolve()
    marker, manifest = tiger.read(directory / 'COMPLETE'), tiger.read(directory / 'embedding_manifest.json')
    tiger.require(marker.get('status') == manifest.get('status') == 'PASS'
            and manifest.get('schema') == 'amazon_tiger_embeddings_v1'
            and marker['embedding_manifest_sha256'] == tiger.digest(directory / 'embedding_manifest.json'),
            'Unsealed TIGER content embeddings')
    for name, expected in marker['files_sha256'].items():
        path = (directory / name).resolve()
        tiger.require(path.is_relative_to(directory) and tiger.digest(path) == expected, 'Embedding file changed: ' + name)
    tiger.require(manifest['domain'] == corpus['manifest']['domain']
            and manifest['data_manifest_sha256'] == corpus['identity']['manifest_sha256']
            and manifest['vocab_sha256'] == corpus['identity']['vocab_sha256'], 'Embedding vocabulary/domain/cutoff changed')
    path = directory / 'embeddings.npy'; values = np.load(path, mmap_mode='r', allow_pickle=False)
    tiger.require(values.shape == tuple(manifest['shape']) == (len(corpus['vocab']['items']), 768)
            and values.dtype == np.float32 and bool((values[0] == 0).all()), 'Embedding shape/PAD changed')
    for start in range(1, len(values), 32768):
        block = values[start:start + 32768]
        tiger.require(np.isfinite(block).all() and np.allclose(np.linalg.norm(block, axis=1), 1., atol=1e-3),
                      'Embeddings must be finite L2-normalized static content vectors')
    identity = {'path': str(directory), 'complete_sha256': tiger.digest(directory / 'COMPLETE'),
                'embedding_manifest_sha256': marker['embedding_manifest_sha256'], 'files_sha256': marker['files_sha256']}
    return EmbeddingItems(path), identity


def prepare(args):
    corpus = tiger.load_corpus(args.data, training=False)
    dataset, embedding_identity = load_embeddings(args.embeddings, corpus)
    rqconfig = asdict(tiger.RQVAEConfig(codebook_size=args.codebook_size, latent_dim=args.latent_dim))
    # JSON normalization avoids tuple/list differences on exact frozen resumes.
    config = json.loads(json.dumps({key: value for key, value in vars(args).items() if key not in
        {'prepare_only', 'resume', 'stop_after_epoch', 'stop_after_warmup_updates'}}))
    config.update(schema='amazon_tiger_rqvae_training_v1', model=json.loads(json.dumps(rqconfig)),
        domain=corpus['manifest']['domain'], out=str(Path(args.out).resolve()), data=str(Path(args.data).resolve()),
        embeddings=str(Path(args.embeddings).resolve()), data_identity=corpus['identity'], embedding_identity=embedding_identity,
        source_sha256=common.source_identity(), n_questions=len(dataset),
        objective='Mean per-item squared L2 reconstruction plus sum across three codebooks of codebook L2 + beta .25 commitment L2; straight-through reconstruction gradient',
        initialization='200continuous autoencoder fit-only warmup updates before fit-only seeded residual k-means on up to8192 encoded item content vectors, 20iterations per codebook',
        test_used_for_selection=False, item_coverage='Every fitted item once per epoch; no interaction/rating/heldout feedback',
        physical_devices=[] if args.cpu else [6, 7], packages={name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'transformers')},
        paper_training_adaptation='Budget adaptation: 200continuous AE warmup updates then residual k-means initialization, Adam lr0.001 and30 full fitted-catalog RQ epochs instead of paper Adagrad lr0.4 and reported20k epochs. Code utilization and reconstruction are monitored on a frozen fit-only probe; no GT feedback or adaptive codebook resets',
        phase_optimizer_policy='Adam for continuous AE; fresh Adam moments at sealed residual-quantization phase boundary (codebooks initialized once); subsequent resumes restore the optimizer of their saved phase exactly',
        monitoring='Fixed seeded up8192 fitted item indices; before optimization and after every epoch; all three codebook utilizations/perplexities, residual-code uniqueness/collision maximum, reconstruction and latent variance')
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    probe = np.sort(np.random.default_rng(args.seed + 47).choice(len(dataset), min(8192, len(dataset)), replace=False) + 1).astype('<i8')
    probe_path = out / 'probe_item_indices.npy'
    if probe_path.exists():
        tiger.require(np.array_equal(np.load(probe_path, allow_pickle=False), probe), 'Frozen fit-only RQ probe changed')
    else:
        temporary = probe_path.with_name(probe_path.name + f'.tmp.{os.getpid()}')
        with temporary.open('wb') as stream:
            np.save(stream, probe, allow_pickle=False); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, probe_path)
    config['probe'] = {'n_items': len(probe), 'item_indices_file': probe_path.name,
        'item_indices_sha256': tiger.digest(probe_path), 'item_indices_content_sha256': hashlib.sha256(probe.tobytes()).hexdigest(),
        'policy': 'Seed+47 fixed uniform fitted catalog item probe, no GT or interaction labels; exact same vectors every epoch'}
    if (out / 'run_config.json').exists():
        tiger.require(tiger.read(out / 'run_config.json') == config, 'RQ-VAE configuration changed')
    else:
        tiger.atomic_json(out / 'run_config.json', config)
    return corpus, dataset, config


@torch.inference_mode()
def monitor_quantizer(model, dataset, config, out, epoch, rank, world, device, batch_size):
    """Fit-only diagnostics; never change optimizer, codebooks, or item identities."""
    probe_path = out / config['probe']['item_indices_file']
    tiger.require(tiger.digest(probe_path) == config['probe']['item_indices_sha256'], 'RQ probe identity changed')
    probe = np.load(probe_path, allow_pickle=False); items = probe[rank::world]
    was_training = model.training; model.eval()
    codes, totals = [], torch.zeros(5 + 2 * model.config.latent_dim, dtype=torch.float64, device=device)
    for start in range(0, len(items), batch_size):
        indices = items[start:start + batch_size]
        values = torch.from_numpy(np.array(dataset.values[indices], copy=True)).to(device)
        loss, reconstruction, codebook, commitment, code = model(values)
        latent = model.encoder(values).double()
        totals[:5] += torch.stack([loss.double().sum(), reconstruction.double().sum(), codebook.double().sum(),
                                    commitment.double().sum(), latent.norm(dim=-1).sum()])
        totals[5:5 + model.config.latent_dim] += latent.sum(0)
        totals[5 + model.config.latent_dim:] += latent.square().sum(0)
        codes.append(code.cpu().numpy().astype(np.int32))
    common.sum_all(totals, world)
    local = {'items': items, 'codes': np.concatenate(codes) if codes else np.empty((0, model.config.depth), np.int32)}
    gathered = [None] * world
    if world > 1:
        dist.all_gather_object(gathered, local)
    else:
        gathered[0] = local
    if rank == 0:
        ordered = np.full((len(probe), model.config.depth), -1, np.int32)
        for peer, shard in enumerate(gathered):
            tiger.require(np.array_equal(shard['items'], probe[peer::world]), 'RQ probe rank coverage differs')
            ordered[peer::world] = shard['codes']
        tiger.require(bool((ordered >= 0).all()), 'Incomplete RQ probe codes')
        _, group_counts = np.unique(ordered, axis=0, return_counts=True)
        distributions = [np.bincount(ordered[:, level], minlength=model.config.codebook_size) for level in range(model.config.depth)]
        usages = [int((counts > 0).sum()) for counts in distributions]
        perplexities = []
        for counts in distributions:
            probabilities = counts[counts > 0] / len(probe)
            perplexities.append(float(np.exp(-(probabilities * np.log(probabilities)).sum())))
        means = (totals[:5] / len(probe)).cpu().tolist()
        latent_mean = totals[5:5 + model.config.latent_dim] / len(probe)
        latent_variance = (totals[5 + model.config.latent_dim:] / len(probe) - latent_mean.square()).clamp_min(0).sum()
        record = {'schema': 'amazon_tiger_rqvae_fit_probe_v1', 'status': 'PASS', 'epoch': epoch,
            'probe': config['probe'], 'reconstruction_l2_mean': means[1], 'rqvae_loss_mean': means[0],
            'codebook_l2_mean': means[2], 'commitment_l2_mean': means[3], 'latent_l2_norm_mean': means[4],
            'latent_variance_sum': float(latent_variance), 'level_code_usage': usages,
            'level_code_utilization': [usage / model.config.codebook_size for usage in usages],
            'level_code_perplexity': perplexities, 'unique_residual_code_tuples': len(group_counts),
            'max_probe_collision': int(group_counts.max()), 'probe_collision_fraction': 1. - len(group_counts) / len(probe),
            'codes_sha256': hashlib.sha256(ordered.astype('<i4').tobytes()).hexdigest(),
            'scope': 'Fixed fit-only item content probe, not full catalog, no target/validation/test labels; diagnostics only, no adaptive updates'}
        tiger.atomic_json(out / f'probe.epoch{epoch:03d}.json', record)
        print(json.dumps({'rank': rank, 'event': 'rqvae_fit_probe', **record}), flush=True)
    if was_training:
        model.train()
    common.barrier(world)


def continuous_warmup(args, model, optimizer, dataset, config, progress, out, rank, world, device, log):
    """Precondition continuous latent geometry on fit vectors, with exact resumes."""
    continuous = torch.nn.Sequential(model.encoder, model.decoder)
    wrapped = torch.nn.parallel.DistributedDataParallel(continuous,
            device_ids=[device.index] if device.type == 'cuda' else None) if world > 1 else continuous
    sampler = tiger.BucketedDistributedSampler(np.ones(len(dataset)), rank, world, args.global_batch, args.seed + 1000)
    loader = DataLoader(dataset, batch_size=args.global_batch // world, sampler=sampler, num_workers=0,
        pin_memory=device.type == 'cuda', generator=torch.Generator().manual_seed(args.seed + 1000))
    while progress['warmup_update'] < args.continuous_warmup_updates:
        sampler.set_epoch(progress['warmup_epoch']); continuous.train()
        for batch_index, (values, valid) in enumerate(loader):
            if batch_index < progress['warmup_next_batch']:
                continue
            halt = torch.tensor(int(STOP), device=device)
            if world > 1:
                dist.all_reduce(halt, op=dist.ReduceOp.MAX)
            if int(halt):
                common.checkpoint(out, model, optimizer, config, progress, rank, world, device)
                return False
            values, valid = values.to(device), valid.to(device)
            count = common.sum_all(valid.sum().detach().clone(), world)
            optimizer.zero_grad(set_to_none=True)
            reconstruction = wrapped(values)
            losses = (reconstruction - values).square().sum(-1)
            loss_sum = (losses * valid).sum()
            tiger.require(bool(torch.isfinite(loss_sum)), 'Nonfinite continuous AE warmup loss')
            (loss_sum * (world / count)).backward()
            norm = torch.nn.utils.clip_grad_norm_(continuous.parameters(), 5.)
            tiger.require(bool(torch.isfinite(norm)), 'Nonfinite continuous AE warmup gradients')
            optimizer.step()
            total_loss = common.sum_all(loss_sum.detach().clone(), world)
            progress.update(warmup_update=progress['warmup_update'] + 1,
                warmup_next_batch=batch_index + 1, warmup_items_seen=progress['warmup_items_seen'] + int(count))
            if batch_index + 1 == len(loader):
                progress.update(warmup_epoch=progress['warmup_epoch'] + 1, warmup_next_batch=0)
            if progress['warmup_update'] % args.log_every == 0 or progress['warmup_update'] == args.continuous_warmup_updates:
                log('continuous_warmup_progress', warmup_update=progress['warmup_update'],
                    warmup_items_seen=progress['warmup_items_seen'], loss=float(total_loss / count),
                    gradient_norm=float(norm), quantization_updates=progress['update'])
            interrupted = args.stop_after_warmup_updates and progress['warmup_update'] >= args.stop_after_warmup_updates
            if interrupted or progress['warmup_update'] == args.continuous_warmup_updates:
                common.checkpoint(out, model, optimizer, config, progress, rank, world, device)
                if interrupted:
                    return False
                return True
    return True


def fit(args):
    rank, world, device = common.setup(args); lock = None
    try:
        out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
        if rank == 0:
            lock = (out / 'training.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        common.barrier(world)
        corpus, dataset, config = prepare(args)
        if (out / 'COMPLETE').exists():
            tiger.load_semantics(out, corpus['identity']); return
        random.seed(args.seed + rank); np.random.seed(args.seed + rank); torch.manual_seed(args.seed)
        if device.type == 'cuda':
            torch.cuda.manual_seed(args.seed)
        model = tiger.RQVAE(tiger.RQVAEConfig(**config['model'])).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(.9, .98))
        progress = {'phase': 'continuous_warmup', 'epoch': 0, 'next_batch': 0, 'update': 0, 'items_seen': 0,
            'warmup_update': 0, 'warmup_epoch': 0, 'warmup_next_batch': 0, 'warmup_items_seen': 0,
            'quantizer_initialized': False}
        resume = args.resume
        if resume == 'latest':
            resume = (out / 'latest_checkpoint.txt').read_text().strip() if (out / 'latest_checkpoint.txt').exists() else None
        if resume:
            progress = tiger.load_training_checkpoint(resume, model, optimizer, config, rank, world, device)
            tiger.atomic_json(out / f'resume_audit.rank{rank}.json', {'status': 'PASS', 'checkpoint': str(resume),
                'progress': progress, **tiger.resume_evidence(resume, optimizer, rank, device)})
        event_path = out / f'events.rank{rank}.jsonl'
        def log(event, **fields):
            row = {'time': common.now(), 'rank': rank, 'event': event, **fields}
            with event_path.open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
            print(json.dumps(row, allow_nan=False), flush=True)
        if progress['phase'] == 'continuous_warmup':
            if not continuous_warmup(args, model, optimizer, dataset, config, progress, out, rank, world, device, log):
                return
            tiger.require(progress['warmup_update'] == args.continuous_warmup_updates and not progress['quantizer_initialized']
                and progress['items_seen'] == progress['update'] == 0, 'Invalid warmup/quantization phase boundary')
            if rank == 0:
                rng = np.random.default_rng(args.seed)
                chosen = rng.choice(len(dataset), min(8192, len(dataset)), replace=False) + 1
                initial = torch.from_numpy(np.array(dataset.values[chosen], copy=True)).to(device)
                model.initialize(initial, args.seed)
            if world > 1:
                for parameter in model.parameters():
                    dist.broadcast(parameter.data, src=0)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(.9, .98))
            progress.update(phase='residual_quantization', quantizer_initialized=True, phase_optimizer_reset=True)
            common.checkpoint(out, model, optimizer, config, progress, rank, world, device)
            log('residual_phase_initialized', warmup_updates=progress['warmup_update'],
                warmup_items_seen=progress['warmup_items_seen'], optimizer_moments_reset=True,
                initialization='Fit-only residual k-means; warmup completed; quantizer initialized once')
        tiger.require(progress['phase'] == 'residual_quantization' and progress['quantizer_initialized'],
                      'Resumed RQ phase has no fitted quantizer initialization')
        wrapped = torch.nn.parallel.DistributedDataParallel(model,
                    device_ids=[device.index] if device.type == 'cuda' else None) if world > 1 else model
        sampler = tiger.BucketedDistributedSampler(np.ones(len(dataset)), rank, world, args.global_batch, args.seed)
        loader = DataLoader(dataset, batch_size=args.global_batch // world, sampler=sampler, num_workers=0,
            pin_memory=device.type == 'cuda', generator=torch.Generator().manual_seed(args.seed))
        if progress['epoch'] == progress['update'] == 0:
            monitor_quantizer(model, dataset, config, out, 0, rank, world, device, args.global_batch)
        while progress['epoch'] < args.epochs:
            if args.stop_after_epoch and progress['epoch'] >= args.stop_after_epoch:
                return
            sampler.set_epoch(progress['epoch']); model.train()
            for batch_index, (embeddings, valid) in enumerate(loader):
                if batch_index < progress['next_batch']:
                    continue
                halt = torch.tensor(int(STOP), device=device)
                if world > 1:
                    dist.all_reduce(halt, op=dist.ReduceOp.MAX)
                if int(halt):
                    common.checkpoint(out, model, optimizer, config, progress, rank, world, device); return
                embeddings, valid = embeddings.to(device), valid.to(device)
                count = common.sum_all(valid.sum().detach().clone(), world)
                optimizer.zero_grad(set_to_none=True)
                losses, reconstruction, codebook, commitment, codes = wrapped(embeddings)
                loss_sum = (losses * valid).sum()
                tiger.require(bool(torch.isfinite(loss_sum)), 'Nonfinite RQ-VAE loss')
                (loss_sum * (world / count)).backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                tiger.require(bool(torch.isfinite(norm)), 'Nonfinite RQ-VAE gradients')
                optimizer.step()
                stats = common.sum_all(torch.stack([(values.detach() * valid).sum() for values in
                                       (losses, reconstruction, codebook, commitment)]), world)
                progress.update(update=progress['update'] + 1, next_batch=batch_index + 1,
                                items_seen=progress['items_seen'] + int(count))
                if progress['update'] % args.log_every == 0 or batch_index + 1 == len(loader):
                    log('rqvae_progress', epoch=progress['epoch'] + 1, update=progress['update'], loss=float(stats[0] / count),
                        reconstruction_loss=float(stats[1] / count), codebook_loss=float(stats[2] / count),
                        commitment_loss=float(stats[3] / count), gradient_norm=float(norm))
            progress.update(epoch=progress['epoch'] + 1, next_batch=0)
            tiger.require(progress['items_seen'] == progress['epoch'] * len(dataset), 'RQ-VAE epoch coverage mismatch')
            monitor_quantizer(model, dataset, config, out, progress['epoch'], rank, world, device, args.global_batch)
            path = common.checkpoint(out, model, optimizer, config, progress, rank, world, device)
            if rank == 0 and not args.smoke:
                common.prune(out, [path])
            common.barrier(world)
        # Export residual IDs with the frozen final quantizer, distributed by item index.
        path = Path((out / 'latest_checkpoint.txt').read_text().strip())
        tiger.require(tiger.checkpoint_identity(path, config)['progress'] == progress,
                      'Final quantizer export does not match sealed latest checkpoint')
        model.eval(); local_items = np.arange(rank + 1, len(dataset.values), world)
        local_codes = []
        with torch.inference_mode():
            for start in range(0, len(local_items), args.global_batch):
                ids = local_items[start:start + args.global_batch]
                values = torch.from_numpy(np.array(dataset.values[ids], copy=True)).to(device)
                _, codes, _, _ = model.quantizer(model.encoder(values))
                local_codes.append(codes.cpu().numpy().astype(np.int32))
        payload = {'items': local_items, 'codes': np.concatenate(local_codes)}
        np.savez(out / f'codes.rank{rank}.npz', **payload)
        common.barrier(world)
        if rank == 0:
            raw = np.full((len(dataset.values), 3), -1, np.int32); seen = set()
            for peer in range(world):
                with np.load(out / f'codes.rank{peer}.npz', allow_pickle=False) as shard:
                    expected = np.arange(peer + 1, len(dataset.values), world)
                    tiger.require(np.array_equal(shard['items'], expected) and shard['codes'].shape == (len(expected), 3),
                                  'RQ-VAE distributed residual code coverage changed')
                    raw[expected] = shard['codes']; seen.update(expected.tolist())
            tiger.require(len(seen) == len(dataset), 'Incomplete RQ-VAE fitted item export')
            values, _, semantic_config = tiger.semantic_ids(raw, args.codebook_size)
            tiger.require(semantic_config['collision_size'] <= args.max_collision_size,
                'RQ-VAE largest collision group exceeds frozen safety bound; inspect quantizer collapse/content duplicates before retriever training')
            manifest = tiger.write_semantic_artifacts(out, raw, model, config, {'data_identity': corpus['identity'],
                'embedding_identity': config['embedding_identity'], 'training_config_sha256': tiger.digest(out / 'run_config.json'),
                'final_checkpoint': str(path), 'final_checkpoint_complete_sha256': tiger.checkpoint_identity(path, config)['complete_sha256'],
                'probe_evidence_sha256': {file.name: tiger.digest(file) for file in
                    [out / 'probe_item_indices.npy', *sorted(out.glob('probe.epoch*.json'))]},
                'final_fit_probe': tiger.read(out / f"probe.epoch{progress['epoch']:03d}.json")})
            log('rqvae_complete', **manifest['semantic_config'])
        common.barrier(world)
    finally:
        if lock is not None:
            lock.close()
        if world > 1:
            dist.destroy_process_group()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'embeddings', 'out'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--world-size', type=int, default=2); parser.add_argument('--global-batch', type=int, default=1024)
    parser.add_argument('--epochs', type=int, default=30); parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--codebook-size', type=int, default=256); parser.add_argument('--latent-dim', type=int, default=32)
    parser.add_argument('--seed', type=int, default=20261014); parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--max-collision-size', type=int, default=4096)
    parser.add_argument('--continuous-warmup-updates', type=int, default=200)
    parser.add_argument('--prepare-only', action='store_true'); parser.add_argument('--resume')
    parser.add_argument('--stop-after-epoch', type=int, default=0)
    parser.add_argument('--stop-after-warmup-updates', type=int, default=0)
    parser.add_argument('--cpu', action='store_true'); parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    tiger.require(args.world_size in (1, 2) and args.global_batch > 0 and args.global_batch % args.world_size == 0
        and args.epochs > 0 and args.codebook_size > 0 and args.latent_dim > 0 and args.log_every > 0
        and math.isfinite(args.lr) and args.lr > 0 and args.max_collision_size > 0
        and args.continuous_warmup_updates >= 0 and args.stop_after_warmup_updates >= 0, 'Invalid RQ-VAE recipe')
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.prepare_only:
        _, dataset, config = prepare(args)
        print(json.dumps({'status': 'PREFLIGHT_PASS', 'n_items': len(dataset), 'out': config['out']})); return
    def stop(signum, frame):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    fit(args)


if __name__ == '__main__':
    main()
