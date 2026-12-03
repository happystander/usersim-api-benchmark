"""Explicit, sealed relocation and two-to-four-rank TIGER migration.

Frozen original training/data/checkpoints are never changed. Path relocation is
accepted only when old and new paths resolve to the same actual local object.
"""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path
import random
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_ROOT = ROOT / 'archives/l20_return_20261015/root'
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import torch
from decider_usersim import amazon_tiger as _tiger


def __getattr__(name):
    return getattr(_tiger, name)


def historical_path(value, *, force=False):
    """Resolve only the two captured historical project prefixes to the archive.

    New owned outputs have no archived counterpart and keep their actual path.
    Callers reading an archived manifest force this resolver for its evidence.
    """
    path = Path(value)
    if path.is_relative_to(ARCHIVE_ROOT):
        return path.resolve()
    for prefix in (Path('/data2/lyq/laya_sim'), ROOT):
        if path.is_relative_to(prefix):
            candidate = ARCHIVE_ROOT / path.relative_to(prefix)
            if force or candidate.exists():
                return candidate.resolve()
    return path.resolve()


def canonical_paths(value):
    if isinstance(value, dict):
        return {key: str(historical_path(child)) if key == 'path' and isinstance(child, str)
                else canonical_paths(child) for key, child in value.items()}
    if isinstance(value, list):
        return [canonical_paths(child) for child in value]
    return value


def identity_equal(left, right):
    return canonical_paths(left) == canonical_paths(right)


def load_corpus(directory, *, training=False, full_hashes=True):
    result = _tiger.load_corpus(directory, training=training, full_hashes=False)
    if full_hashes:
        marker = _tiger.read(result['directory'] / 'COMPLETE')
        for name, spec in result['manifest']['files'].items():
            _tiger.require(_tiger.digest(result['directory'] / name) == spec['sha256'] == marker['files_sha256'][name],
                           'Relocated corpus file changed: ' + name)
        archived = result['directory'].is_relative_to(ARCHIVE_ROOT.resolve())
        for group in ('source_evidence_sha256', 'source_builder_sha256'):
            for name, expected in result['manifest'].get(group, {}).items():
                _tiger.require(_tiger.digest(historical_path(name, force=archived)) == expected,
                               'Relocated corpus evidence changed: ' + name)
    return result


class BucketedDistributedSampler:
    """Preserve original global batches even when their size is not divisible.

    Only invalid -1 padding rows are added to equalize local rank shapes. The
    original seeded global batch order, valid queries and epoch cursor survive.
    """
    def __init__(self, lengths, rank, world, global_batch, seed):
        _tiger.require(0 <= rank < world and world > 0, 'Invalid migrated sampler topology')
        self.original = _tiger.BucketedDistributedSampler(lengths, 0, 1, global_batch, seed)
        self.rank, self.world, self.global_batch = rank, world, global_batch
        self.local_batch = math.ceil(global_batch / world)

    @property
    def n_batches(self):
        return self.original.n_batches

    def set_epoch(self, epoch):
        self.original.set_epoch(epoch)

    def __len__(self):
        return self.n_batches * self.local_batch

    def __iter__(self):
        global_order = list(self.original)
        result = []
        for start in range(0, len(global_order), self.global_batch):
            batch = global_order[start:start + self.global_batch]
            batch += [-1] * (self.local_batch * self.world - self.global_batch)
            result.extend(batch[self.rank::self.world])
        return iter(result)


def load_semantics(directory, corpus_identity=None):
    result = _tiger.load_semantics(directory)
    if corpus_identity is not None:
        _tiger.require(identity_equal(result['manifest']['identity']['data_identity'], corpus_identity),
                       'Relocated semantics do not bind the identical sealed corpus')
    return result


def verify_sources(identity):
    _tiger.require(bool(identity['config'].get('source_sha256')), 'Checkpoint source identity is missing')
    archived = Path(identity['path']).resolve().is_relative_to(ARCHIVE_ROOT.resolve())
    for name, expected in identity['config']['source_sha256'].items():
        path = historical_path(name, force=archived) if Path(name).is_absolute() else (ARCHIVE_ROOT if archived else ROOT) / name
        _tiger.require(_tiger.digest(path) == expected, 'Original checkpoint source changed: ' + name)


def allowed_checkpoint_sources(identity, current_sources, legacy_proof=None):
    if identity['config']['source_sha256'] == current_sources:
        verify_sources(identity)
        return True
    _tiger.require(legacy_proof, 'Legacy checkpoint needs an explicitly sealed migration allowlist')
    proof = _tiger.read(legacy_proof)
    _tiger.require(proof.get('status') == 'PASS' and proof.get('schema') == 'amazon_tiger_legacy_checkpoint_allowlist_v1',
                   'Unknown legacy checkpoint proof schema')
    expected = proof.get('checkpoints', {}).get(identity['complete_sha256'])
    _tiger.require(expected is not None and identity_equal(expected, identity),
                   'Legacy checkpoint is absent from the exact authorized checkpoint allowlist')
    verify_sources(identity)
    return True


def migration_config(args, config):
    latest = _tiger.checkpoint_identity(args.migration_source_checkpoint)
    best = _tiger.checkpoint_identity(args.migration_best_checkpoint)
    _tiger.require(latest['config'] == best['config'] and latest['config']['world_size'] == 2
                   and latest['config']['schema'] == 'amazon_tiger_training_v1',
                   'Migration source latest/best must share the identical two-rank recipe')
    for identity in (latest, best):
        verify_sources(identity)
    old = latest['config']
    permitted = {'out', 'world_size', 'physical_devices', 'source_sha256', 'packages',
                 'migration_source_checkpoint', 'migration_best_checkpoint', 'migration', 'devices'}
    _tiger.require(set(old) - permitted == set(config) - permitted,
                   'Migration changed training configuration fields')
    for key in set(old) - permitted:
        left, right = old[key], config[key]
        if key in ('data', 'semantic'):
            same = historical_path(left) == historical_path(right)
        else:
            same = identity_equal(left, right)
        _tiger.require(same, 'Migration changed non-topology training recipe: ' + key)
    _tiger.require(config['world_size'] in (3, 4) and old['global_batch'] == config['global_batch'],
                   'Migration must preserve global batch and use four target ranks')
    _tiger.require(best['progress']['epoch'] == latest['progress']['best_epoch']
        and best['progress']['best_validation'] == latest['progress']['best_validation'],
        'Original latest does not identify the supplied validation-best endpoint')
    return {'schema': 'amazon_tiger_world_size_migration_v1',
            'original_latest_checkpoint': latest, 'original_best_checkpoint': best,
            'original_out': old['out'], 'old_world_size': 2, 'new_world_size': config['world_size'],
            'global_batch_unchanged': config['global_batch'],
            'rng_policy': 'Ranks 0/1 inherit old 0/1; added ranks use deterministic new seeds; future updates are not bitwise identical',
            'new_rank_seeds': {str(rank): config['seed'] + 1000003 * rank for rank in range(2, config['world_size'])},
            'original_config_sha256': latest['files_sha256']['config.json'],
            'checkpoint_conversion': 'Model file byte-identical; complete optimizer and progress retained; only config and per-rank RNG topology resealed'}


def migrated_rng(states, config, device):
    _tiger.require(len(states) == 2, 'Expected exactly two original RNG states')
    result = copy.deepcopy(states)
    for rank in range(2, config['world_size']):
        seed = config['migration']['new_rank_seeds'][str(rank)]
        generator = torch.Generator(device='cpu').manual_seed(seed)
        value = {'python': random.Random(seed).getstate(),
                 'numpy': np.random.RandomState(seed % (2 ** 32)).get_state(),
                 'torch': generator.get_state()}
        if device.type == 'cuda':
            value['cuda'] = torch.Generator(device=device).manual_seed(seed).get_state()
        result.append(value)
    if device.type == 'cuda':
        _tiger.require(all('cuda' in state for state in result), 'Original CUDA RNG is missing')
    return result


def _convert_checkpoint(source, out, config, device):
    source_path = Path(source['path']); target = out / 'checkpoints' / source_path.name
    payload = torch.load(source_path / 'training_state.pt', map_location='cpu', weights_only=False)
    _tiger.require(payload['config'] == source['config'] and payload['progress'] == source['progress'],
                   'Original training state differs from sealed metadata')
    optimizer_sha = _tiger.state_digest(payload['optimizer'])
    if not target.exists():
        temporary = target.with_name(target.name + f'.migration.{os.getpid()}')
        _tiger.require(not temporary.exists(), 'Unowned partial migration checkpoint')
        temporary.mkdir(parents=True)
        shutil.copyfile(source_path / 'model.pt', temporary / 'model.pt')
        payload['config'] = config
        payload['rng_by_rank'] = migrated_rng(payload['rng_by_rank'], config, device)
        torch.save(payload, temporary / 'training_state.pt')
        _tiger.atomic_json(temporary / 'config.json', config)
        _tiger.atomic_json(temporary / 'progress.json', source['progress'])
        names = ('model.pt', 'config.json', 'progress.json', 'training_state.pt')
        for name in names:
            with (temporary / name).open('rb') as handle:
                os.fsync(handle.fileno())
        _tiger.atomic_json(temporary / 'COMPLETE', {'status': 'PASS', 'schema': 'amazon_tiger_checkpoint_v1',
                          'files_sha256': {name: _tiger.digest(temporary / name) for name in names}})
        os.rename(temporary, target)
    identity = _tiger.checkpoint_identity(target, config)
    actual = torch.load(target / 'training_state.pt', map_location='cpu', weights_only=False)
    _tiger.require(identity['files_sha256']['model.pt'] == source['files_sha256']['model.pt']
        and identity['progress'] == source['progress']
        and _tiger.state_digest(actual['optimizer']) == optimizer_sha
        and len(actual['rng_by_rank']) == config['world_size']
        and all(_tiger.state_digest(actual['rng_by_rank'][rank]) == _tiger.state_digest(payload['rng_by_rank'][rank])
                for rank in (0, 1)), 'Migrated model, optimizer, cursor or inherited RNG changed')
    return {'source': source, 'target': identity,
            'model_file_byte_identical': True, 'optimizer_state_sha256': optimizer_sha,
            'progress_unchanged': True, 'original_rank_rng_unchanged': [0, 1],
            'rank_rng_state_sha256': [_tiger.state_digest(state) for state in actual['rng_by_rank']],
            'new_rank_seeds': config['migration']['new_rank_seeds']}


def import_migration_checkpoints(out, config, device):
    out = Path(out)
    if (out / 'migration.json').exists():
        return verify_migration(out, config=config)
    migration = config['migration']; records = {}
    for role in ('original_latest_checkpoint', 'original_best_checkpoint'):
        source = migration[role]
        records[role] = _convert_checkpoint(source, out, config, device)
    latest, best = (records[role]['target'] for role in ('original_latest_checkpoint', 'original_best_checkpoint'))
    (out / 'latest_checkpoint.txt').write_text(latest['path'] + '\n')
    _tiger.atomic_json(out / 'latest_checkpoint.json', {'path': latest['path'], 'progress': latest['progress']})
    (out / 'best_checkpoint.txt').write_text(best['path'] + '\n')
    _tiger.atomic_json(out / 'best_checkpoint.json', {'path': best['path'],
        'validation': latest['progress']['best_validation'], 'epoch': latest['progress']['best_epoch'],
        'complete_sha256': best['complete_sha256']})
    _tiger.atomic_json(out / 'migration.json', {'status': 'PASS', 'schema': migration['schema'],
        'original_out': migration['original_out'], 'config_sha256': _tiger.digest(out / 'run_config.json'),
        'old_world_size': 2, 'new_world_size': config['world_size'], 'global_batch': config['global_batch'],
        'imported_checkpoints': records, 'future_updates_bitwise_identical': False,
        'no_training_update_during_import': True})
    return verify_migration(out, config=config)


def verify_migration(out, *, config=None):
    out = Path(out); config = config or _tiger.read(out / 'run_config.json')
    proof = _tiger.read(out / 'migration.json')
    _tiger.require(proof['status'] == 'PASS' and proof['schema'] == 'amazon_tiger_world_size_migration_v1'
        and proof['config_sha256'] == _tiger.digest(out / 'run_config.json')
        and proof['old_world_size'] == 2 and proof['new_world_size'] == config['world_size']
        and proof['global_batch'] == config['global_batch'], 'Migration proof topology/config changed')
    lineage = config['migration']
    recomputed = migration_config(SimpleNamespace(
        migration_source_checkpoint=lineage['original_latest_checkpoint']['path'],
        migration_best_checkpoint=lineage['original_best_checkpoint']['path']), config)
    _tiger.require(lineage == recomputed and proof['original_out'] == lineage['original_out']
        and set(proof['imported_checkpoints']) == {'original_latest_checkpoint', 'original_best_checkpoint'}
        and proof['future_updates_bitwise_identical'] is False
        and proof['no_training_update_during_import'] is True, 'Migration lineage or receipt roles changed')
    evidence = {str(out / 'migration.json'): _tiger.digest(out / 'migration.json')}
    for role, record in proof['imported_checkpoints'].items():
        source = _tiger.checkpoint_identity(record['source']['path'])
        _tiger.require(source == record['source'] == config['migration'][role], 'Original migration endpoint changed')
        verify_sources(source)
        old = torch.load(Path(source['path']) / 'training_state.pt', map_location='cpu', weights_only=False)
        _tiger.require(_tiger.state_digest(old['optimizer']) == record['optimizer_state_sha256'],
                       'Original optimizer differs from migration proof')
        _tiger.require(record['target']['files_sha256']['model.pt'] == source['files_sha256']['model.pt']
            and record['target']['progress'] == source['progress']
            and record['model_file_byte_identical'] is True and record['progress_unchanged'] is True
            and record['original_rank_rng_unchanged'] == [0, 1]
            and record['new_rank_seeds'] == lineage['new_rank_seeds']
            and record['target']['config'] == config, 'Imported checkpoint lineage changed')
        # Normal best/latest pruning may remove imported snapshots after training.
        target_path = Path(record['target']['path'])
        if target_path.exists():
            target = _tiger.checkpoint_identity(target_path, config)
            _tiger.require(target == record['target'], 'Existing imported checkpoint changed')
            state = torch.load(target_path / 'training_state.pt', map_location='cpu', weights_only=False)
            _tiger.require(_tiger.state_digest(state['optimizer']) == record['optimizer_state_sha256']
                and len(state['rng_by_rank']) == config['world_size']
                and [_tiger.state_digest(rng) for rng in state['rng_by_rank']] == record['rank_rng_state_sha256']
                and all(_tiger.state_digest(state['rng_by_rank'][rank]) == _tiger.state_digest(old['rng_by_rank'][rank])
                        for rank in (0, 1)), 'Imported optimizer/RNG changed')
            evidence[str(target_path / 'COMPLETE')] = _tiger.digest(target_path / 'COMPLETE')
        evidence[str(Path(source['path']) / 'COMPLETE')] = _tiger.digest(Path(source['path']) / 'COMPLETE')
    return {'status': 'PASS', 'original_out': proof['original_out'], 'evidence_sha256': evidence}
