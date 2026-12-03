"""Reference-only mixed-domain RL data; sealed source tokens are never copied.

Each epoch mixes every original author-training row exactly once. A small
coordinate array fixes a global shuffle; JSONL byte offsets permit read-only
row access without retaining twelve domains/epochs of Python dictionaries.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import gc
import json
import os
from pathlib import Path

import numpy as np

from .amazon_natural_rerank import canonical, digest, require, require_gt_free
from .sidreasoner_domain_rl_var_k_data import FILES, TRAIN_COUNTS, rows
from .sidreasoner_rank_curriculum_data import (
    RATIOS as ABC_RATIOS, TrainingDataset as ABCTrainingDataset,
    stable_record, stable_labels, _rows_hash,
)
from .sidreasoner_tiger_prior_c_extension_data import TrainingDataset as CTrainingDataset
from . import sidreasoner_tiger as t

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'sidreasoner_joint_rl_reference_cache_v1'
EPOCH_SCHEMA = 'sidreasoner_joint_rl_reference_epoch_v1'
DOMAINS = tuple(TRAIN_COUNTS)
SCHEDULE = {**ABC_RATIOS, 4: {'A': 0., 'B': 0., 'C': 1.}}
DEFAULT_SEED = 20261018
DEFAULT_OUT = ROOT / 'data/processed/sidreasoner_joint_rl_20261021'
SOURCE_NAMES = ('src/decider_usersim/sidreasoner_joint_rl_data.py',
    'scripts/build_sidreasoner_joint_rl_cache.py',
    'src/decider_usersim/sidreasoner_rank_curriculum_data.py',
    'src/decider_usersim/sidreasoner_tiger_prior_c_extension_data.py',
    'src/decider_usersim/sidreasoner_domain_rl_var_k_data.py',
    'src/decider_usersim/sidreasoner_domain_rl_rank_data.py',
    'src/decider_usersim/sidreasoner_rank_training_rerank.py',
    'src/decider_usersim/sidreasoner_rank_hint.py',
    'src/decider_usersim/sidreasoner_tiger_candidate_score.py',
    'src/decider_usersim/sidreasoner_var_k_rerank.py',
    'src/decider_usersim/sidreasoner_rerank.py',
    'src/decider_usersim/amazon_natural_rerank.py',
    'src/decider_usersim/sidreasoner_tiger.py', 'vendor/decider/decider/prompt.py')


def source_identity(root=ROOT):
    return {name: digest(Path(root) / name) for name in SOURCE_NAMES}


def default_layout(*, curriculum_root=None, extension_root=None, author_root=None):
    curriculum_root = Path(curriculum_root or ROOT / 'data/processed/sidreasoner_domain_rl_rank_curriculum_20261018').resolve()
    extension_root = Path(extension_root or ROOT / 'data/processed/sidreasoner_tiger_prior_c_extension_20261019').resolve()
    author_root = Path(author_root or ROOT / 'data/processed/sidreasoner_tiger_20261015').resolve()
    return {'sources': {str(epoch): {domain: str((curriculum_root if epoch < 4 else extension_root) /
                 'train' / domain / f'epoch{epoch}') for domain in DOMAINS} for epoch in SCHEDULE},
            'author': {domain: str(author_root / domain) for domain in DOMAINS},
            'evaluation': {domain: {mode: {split: str(curriculum_root / 'eval' / mode / split / domain)
                for split in ('validation', 'test')} for mode in ('A', 'B', 'C')} for domain in DOMAINS},
            'all_c_proofs': {domain: str(extension_root / 'proofs' / (domain + '.json')) for domain in DOMAINS}}


def shuffled_coordinates(counts, epoch, seed=DEFAULT_SEED):
    require(tuple(counts) == DOMAINS and epoch in SCHEDULE
            and all(type(n) is int and n > 0 for n in counts.values()), 'Invalid joint counts or epoch')
    original = np.concatenate([np.column_stack((np.full(counts[domain], index, dtype='<u4'),
                    np.arange(counts[domain], dtype='<u4'))) for index, domain in enumerate(DOMAINS)])
    order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(len(original))
    return np.asarray(original[order], dtype='<u4')


def _file_spec(path, base):
    path = Path(path)
    return {'file': str(path.relative_to(base)), 'bytes': path.stat().st_size, 'sha256': digest(path)}


def _write_offsets(source, target):
    offsets = [0]
    with Path(source).open('rb') as stream:
        for line in stream:
            require(line.strip(), 'Empty source JSONL row')
            offsets.append(offsets[-1] + len(line))
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(target, np.asarray(offsets, dtype='<u8'), allow_pickle=False)
    return len(offsets) - 1


def _source_identity(data):
    path = data.directory; m = data.manifest
    return {'directory': str(path), 'manifest_sha256': digest(path / 'manifest.json'),
            'complete_sha256': digest(path / 'COMPLETE'), 'schema': m['schema'],
            'domain': m['domain'], 'curriculum_epoch': m['curriculum_epoch'],
            'n_questions': len(data), 'files': m['files'],
            'mode_counts': m['mode_counts'], 'visible_rank_counts': m['visible_rank_counts'],
            'option_counts_by_mode': m['option_counts_by_mode'],
            'tokenizer_files_sha256': m['tokenizer_files_sha256'],
            'rank_hint_seed': m['rank_hint_seed'], 'score_evidence_sha256': m['score_evidence_sha256'],
            'unchanged_record_fields_sha256': m['unchanged_rank_record_fields_sha256'],
            'unchanged_labels_sha256': m['unchanged_labels_sha256']}


def _verify_source(identity, *, full_hashes=False):
    path = Path(identity['directory']); m = t.read(path / 'manifest.json'); seal = t.read(path / 'COMPLETE')
    require(digest(path / 'manifest.json') == identity['manifest_sha256']
            and digest(path / 'COMPLETE') == identity['complete_sha256']
            and seal['status'] == m['status'] == 'PASS'
            and seal['manifest_sha256'] == identity['manifest_sha256']
            and m['schema'] == identity['schema'] and m['files'] == identity['files']
            and m['domain'] == identity['domain'] and m['split'] == 'train'
            and m['curriculum_epoch'] == identity['curriculum_epoch']
            and m['n_questions'] == identity['n_questions'], 'Joint source identity changed')
    for key, spec in identity['files'].items():
        file = (path / spec['file']).resolve()
        require(file.is_relative_to(path) and spec['file'] == FILES[key]
                and file.stat().st_size == spec['bytes']
                and seal['files_sha256'][spec['file']] == spec['sha256']
                and (not full_hashes or digest(file) == spec['sha256']), 'Joint source payload changed')
    return m


def _author_queries(directory, domain, count):
    directory = Path(directory); manifest = t.read(directory / 'manifest.json'); seal = t.read(directory / 'COMPLETE')
    require(manifest['domain'] == domain and manifest['counts']['train'] == count
            and seal['manifest_sha256'] == digest(directory / 'manifest.json'), 'Author source identity changed')
    values = {}; evidence = {'directory': str(directory), 'manifest_sha256': digest(directory / 'manifest.json'),
                            'complete_sha256': digest(directory / 'COMPLETE'), 'queries': {}}
    for split in ('train', 'validation', 'test'):
        path = directory / f'queries_{split}.jsonl'; spec = manifest['files'][path.name]
        require(digest(path) == spec['sha256'] == seal['files_sha256'][path.name], 'Author query bytes changed')
        records = list(rows(path)); require(len(records) == manifest['counts'][split], 'Author query coverage changed')
        for index, row in enumerate(records):
            require_gt_free(row)
            require(row['domain'] == domain and row['split'] == split
                    and row['sample_id'] == f'{domain}:{split}:{index:08d}', 'Author query identity changed')
        values[split] = records
        evidence['queries'][split] = {'path': str(path), 'sha256': digest(path),
                                     'bytes': path.stat().st_size, 'n_questions': len(records)}
    train = {row['sample_id'] for row in values['train']}
    overlap = {split: len(train & {row['sample_id'] for row in values[split]}) for split in ('validation', 'test')}
    require(not any(overlap.values()), 'Held-out author sample identities overlap train')
    evidence['overlap_counts'] = overlap
    return values['train'], evidence


def _evaluation_reference(directory, domain, mode, split, expected_query_count):
    directory = Path(directory); m = t.read(directory / 'manifest.json'); seal = t.read(directory / 'COMPLETE')
    declared_domains = {m['domain']} if 'domain' in m else set(m.get('domains', {}))
    require(declared_domains == {domain} and m['split'] == split and m['rank_hint_variant'] == mode
            and m['n_questions'] == expected_query_count and m['curriculum_epoch'] == 0
            and seal['status'] == 'PASS' and seal['manifest_sha256'] == digest(directory / 'manifest.json')
            and not {'labels', 'golds'}.intersection(m['files']), 'Invalid independent held-out reference')
    records = directory / m['files']['records']['file']
    require(digest(records) == m['files']['records']['sha256'] == seal['files_sha256'][records.name],
            'Held-out native query records changed')
    observed = 0
    for index, row in enumerate(rows(records)):
        require_gt_free(row)
        require(row['sample_id'] == f'{domain}:{split}:{index:08d}' and row['domain'] == domain
                and row['split'] == split, 'Held-out reference query identity changed')
        observed += 1
    require(observed == expected_query_count, 'Held-out native coverage changed')
    return {'directory': str(directory), 'manifest_sha256': digest(directory / 'manifest.json'),
            'complete_sha256': digest(directory / 'COMPLETE'), 'records_sha256': digest(records),
            'n_questions': observed, 'split': split, 'variant': mode,
            'labels_consumed': False}


def build_cache(out, *, layout=None, seed=DEFAULT_SEED, resume=False):
    """Fully audit each source once, then publish only small reference indices."""
    layout = default_layout() if layout is None else layout; out = Path(out).resolve()
    require(type(seed) is int and seed >= 0, 'Invalid joint shuffle seed')
    if out.exists():
        require(resume and (out / 'COMPLETE').is_file(), 'Existing joint output requires a complete --resume cache')
        m = check_data(out, full_hashes=True)
        require(m['layout'] == layout and m['seed'] == seed, 'Existing joint data arguments changed')
        return m
    protected = [Path(path).resolve() for domains in layout['sources'].values() for path in domains.values()]
    protected += [Path(path).resolve() for path in layout['author'].values()]
    require(all(out != path and not out.is_relative_to(path) and not path.is_relative_to(out)
                for path in protected), 'Joint output overlaps frozen source data')
    out.mkdir(parents=True, exist_ok=False)
    sources = source_identity(); author_evidence = {}; author_train = {}; evaluation = {}
    for domain in DOMAINS:
        author_train[domain], author_evidence[domain] = _author_queries(layout['author'][domain], domain, TRAIN_COUNTS[domain])
        evaluation[domain] = {mode: {split: _evaluation_reference(layout['evaluation'][domain][mode][split],
            domain, mode, split, author_evidence[domain]['queries'][split]['n_questions'])
            for split in ('validation', 'test')} for mode in ('A', 'B', 'C')}
    epochs = {}; canonical_records = {}; canonical_labels = {}; tokenizer_pins = None; all_c_audits = {}
    for epoch in SCHEDULE:
        directory = out / f'epoch{epoch}'; directory.mkdir()
        identities = {}; files = {}; modes = Counter(); visible = Counter(); options = Counter(); summaries = {}
        for domain in DOMAINS:
            source = Path(layout['sources'][str(epoch)][domain]).resolve()
            data = (ABCTrainingDataset if epoch < 4 else CTrainingDataset)(source, full_hashes=True)
            require(len(data) == TRAIN_COUNTS[domain] and data.manifest['domain'] == domain
                    and data.manifest['curriculum_epoch'] == epoch
                    and data.manifest['curriculum_ratios'] == SCHEDULE[epoch], 'Wrong complete source domain or epoch')
            m = data.manifest
            require(m['rank_hint_gt_blind'] is True and m['mask_does_not_use_gt_or_injected'] is True
                    and m['rendered_retrieval_scores'] is False and m['rendered_insertion_flags'] is False
                    and m['validation_test_rows_used'] is False
                    and m['injected_sample_weight'] == .1 and m['natural_sample_weight'] == 1.,
                    'Source mask, weights or supervision boundary changed')
            require(tokenizer_pins is None or tokenizer_pins == m['tokenizer_files_sha256'], 'Source tokenizers differ')
            tokenizer_pins = m['tokenizer_files_sha256']
            for index, (record, label, query) in enumerate(zip(data.records, data.rows, author_train[domain])):
                require_gt_free(record)
                require(record['sample_id'] == label['sample_id'] == query['sample_id']
                        and record['domain'] == label['domain'] == query['domain'] == domain
                        and record['user_id'] == label['user_id'] == query['user_id']
                        and record['split'] == label['split'] == 'train'
                        and record['index'] == label['index'] == index
                        and record['history_kept_count'] == len(query['history_item_ids']), 'Train source did not preserve author row')
                if epoch == 4:
                    require(record['rank_hint_mode'] == 'C' and not any(record['rank_hint_mask']), 'Fourth epoch includes ranks')
            stable_r = _rows_hash(data.records, stable_record); stable_l = _rows_hash(data.rows, stable_labels)
            if epoch == 1:
                canonical_records[domain] = stable_r; canonical_labels[domain] = stable_l
            require(stable_r == canonical_records[domain] and stable_l == canonical_labels[domain],
                    'Joint epochs changed pools, option position, K, history, TIGER prior or labels')
            identity = identities[domain] = _source_identity(data)
            for kind in ('records', 'labels'):
                target = directory / 'indices' / domain / (kind + '_offsets.npy')
                require(_write_offsets(source / FILES[kind], target) == len(data), 'JSONL offset coverage differs')
                key = domain + '/' + kind + '_offsets'
                files[key] = _file_spec(target, directory)
                identity[kind + '_offsets'] = files[key]['file']
            modes.update(m['mode_counts']); visible.update(m['visible_rank_counts']); options.update(m['option_counts_by_mode'])
            summaries[domain] = {'n_questions': len(data), 'mode_counts': m['mode_counts'],
                'k_counts': dict(sorted(Counter(map(int, data.nopts)).items())),
                'gt_injected_count': sum(label['gt_injected'] for label in data.rows),
                'native_ids_bitexact_to_source': True}
            if epoch == 4:
                proof_path = Path(layout['all_c_proofs'][domain]); proof = t.read(proof_path)
                audit = proof['full_prompt_text_audit']
                require(proof['manifest_sha256'] == identity['manifest_sha256']
                        and proof['complete_sha256'] == identity['complete_sha256']
                        and audit['status'] == 'PASS' and audit['decoded_rows'] == len(data)
                        and audit['forbidden_marker_hits'] == 0,
                        'All-C source lacks a complete no-rank prompt text proof')
                all_c_audits[domain] = {'path': str(proof_path), 'sha256': digest(proof_path), 'audit': audit}
            del data; gc.collect()
        coordinates = shuffled_coordinates(TRAIN_COUNTS, epoch, seed)
        np.save(directory / 'source_coordinates.npy', coordinates, allow_pickle=False)
        files['source_coordinates'] = _file_spec(directory / 'source_coordinates.npy', directory)
        em = {'schema': EPOCH_SCHEMA, 'status': 'PASS', 'split': 'train', 'domain': 'joint_three_domain',
            'curriculum_epoch': epoch, 'n_questions': sum(TRAIN_COUNTS.values()),
            'domain_order': list(DOMAINS), 'domain_counts': dict(TRAIN_COUNTS),
            'seed': seed, 'shuffle': 'numpy SeedSequence([seed, epoch]) over complete domain/local-row coordinates',
            'shuffled_once_in_coordinate_array': True, 'curriculum_ratios': SCHEDULE[epoch],
            'mode_counts': dict(modes), 'visible_rank_counts': dict(visible), 'option_counts_by_mode': dict(options),
            'source_caches': identities, 'source_summaries': summaries, 'files': files,
            'native_ids_bitexact_to_source': True, 'rank_masks_unchanged': True,
            'natural_sample_weight': 1., 'injected_sample_weight': .1,
            'extra_domain_resampling': False, 'all_official_rows_once': True,
            'validation_test_rows_used': False, 'labels_rendered': False,
            'tokenizer_files_sha256': tokenizer_pins, 'all_c_no_rank_labels': epoch == 4,
            'training_sample_id_set_unchanged_across_epochs': True}
        t.atomic(directory / 'manifest.json', em)
        t.atomic(directory / 'COMPLETE', {'schema': EPOCH_SCHEMA + '_seal', 'status': 'PASS',
            'manifest_sha256': digest(directory / 'manifest.json'),
            'files_sha256': {spec['file']: spec['sha256'] for spec in files.values()}})
        epochs[str(epoch)] = {'directory': f'epoch{epoch}', 'manifest_sha256': digest(directory / 'manifest.json'),
                             'complete_sha256': digest(directory / 'COMPLETE')}
    require(source_identity() == sources, 'Joint builder source changed during construction')
    manifest = {'schema': SCHEMA, 'status': 'PASS', 'split': 'train', 'seed': seed,
        'domain_order': list(DOMAINS), 'domain_counts': dict(TRAIN_COUNTS),
        'n_questions': sum(TRAIN_COUNTS.values()),
        'n_questions_per_epoch': sum(TRAIN_COUNTS.values()), 'n_epochs': 4,
        'total_training_presentations': 4 * sum(TRAIN_COUNTS.values()), 'epochs': epochs,
        'curriculum_schedule': {str(key): value for key, value in SCHEDULE.items()},
        'layout': layout, 'source_sha256': sources, 'author_sources': author_evidence,
        'evaluation': evaluation, 'all_c_prompt_audits': all_c_audits,
        'storage': 'references and JSONL byte-offset indices only; source tokens and metadata not copied',
        'domain_mixture': 'natural complete author train counts; no domain balancing or oversampling',
        'tokenizer_files_sha256': tokenizer_pins, 'validation_test_rows_used': False,
        'labels_rendered': False, 'rank_masks_unchanged': True,
        'natural_sample_weight': 1., 'injected_sample_weight': .1}
    t.atomic(out / 'manifest.json', manifest)
    t.atomic(out / 'COMPLETE', {'schema': SCHEMA + '_seal', 'status': 'PASS',
        'manifest_sha256': digest(out / 'manifest.json'),
        'epoch_complete_sha256': {key: value['complete_sha256'] for key, value in epochs.items()}})
    return check_data(out, full_hashes=False)


def check_data(directory, *, full_hashes=False):
    """Audit metadata/small indices; optionally hash large original payloads too."""
    directory = Path(directory).resolve(); manifest = t.read(directory / 'manifest.json'); seal = t.read(directory / 'COMPLETE')
    require(manifest['schema'] == SCHEMA and manifest['status'] == seal['status'] == 'PASS'
            and seal['schema'] == SCHEMA + '_seal' and seal['manifest_sha256'] == digest(directory / 'manifest.json')
            and tuple(manifest['domain_order']) == DOMAINS and manifest['domain_counts'] == dict(TRAIN_COUNTS)
            and manifest['n_epochs'] == 4 and manifest['n_questions_per_epoch'] == sum(TRAIN_COUNTS.values())
            and manifest['n_questions'] == sum(TRAIN_COUNTS.values())
            and set(manifest['epochs']) == set(map(str, SCHEDULE))
            and manifest['total_training_presentations'] == 4 * sum(TRAIN_COUNTS.values())
            and manifest['source_sha256'] == source_identity()
            and manifest['curriculum_schedule'] == {str(key): value for key, value in SCHEDULE.items()}
            and manifest['validation_test_rows_used'] is False and manifest['labels_rendered'] is False
            and manifest['natural_sample_weight'] == 1. and manifest['injected_sample_weight'] == .1,
            'Invalid joint RL manifest, source or coverage')
    for key, spec in manifest['epochs'].items():
        epoch = int(key); path = (directory / spec['directory']).resolve()
        require(path.is_relative_to(directory) and path.name == f'epoch{epoch}'
                and digest(path / 'manifest.json') == spec['manifest_sha256']
                and digest(path / 'COMPLETE') == spec['complete_sha256'] == seal['epoch_complete_sha256'][key],
                'Joint epoch identity changed')
        m, complete = t.read(path / 'manifest.json'), t.read(path / 'COMPLETE')
        require(m['schema'] == EPOCH_SCHEMA and m['status'] == complete['status'] == 'PASS'
                and complete['manifest_sha256'] == spec['manifest_sha256']
                and m['curriculum_epoch'] == epoch and m['curriculum_ratios'] == SCHEDULE[epoch]
                and m['domain_counts'] == dict(TRAIN_COUNTS) and m['n_questions'] == sum(TRAIN_COUNTS.values())
                and m['seed'] == manifest['seed'] and m['all_official_rows_once'] is True
                and m['native_ids_bitexact_to_source'] is True and m['labels_rendered'] is False
                and m['validation_test_rows_used'] is False and m['extra_domain_resampling'] is False,
                'Joint epoch protocol changed')
        for file in m['files'].values():
            target = (path / file['file']).resolve()
            require(target.is_relative_to(path) and target.stat().st_size == file['bytes']
                    and digest(target) == file['sha256'] == complete['files_sha256'][file['file']],
                    'Joint coordinate/offset index changed')
        coordinates = np.load(path / 'source_coordinates.npy', mmap_mode='r', allow_pickle=False)
        require(np.array_equal(coordinates, shuffled_coordinates(TRAIN_COUNTS, epoch, manifest['seed'])),
                'Joint row coordinates omit, duplicate or reroute training rows')
        require(set(m['source_caches']) == set(DOMAINS), 'Joint epoch omitted a source domain')
        for domain in DOMAINS:
            identity = m['source_caches'][domain]
            require(identity['domain'] == domain and identity['curriculum_epoch'] == epoch
                    and identity['n_questions'] == TRAIN_COUNTS[domain]
                    and identity['directory'] == manifest['layout']['sources'][key][domain],
                    'Joint source routing changed')
            _verify_source(identity, full_hashes=full_hashes)
    for domain, source in manifest['author_sources'].items():
        path = Path(source['directory'])
        require(digest(path / 'manifest.json') == source['manifest_sha256']
                and digest(path / 'COMPLETE') == source['complete_sha256']
                and source['overlap_counts'] == {'validation': 0, 'test': 0}, 'Joint author split provenance changed')
        for spec in source['queries'].values():
            require(Path(spec['path']).stat().st_size == spec['bytes']
                    and (not full_hashes or digest(Path(spec['path'])) == spec['sha256']),
                    'Joint author query source changed')
        for mode in ('A', 'B', 'C'):
            for split in ('validation', 'test'):
                ref = manifest['evaluation'][domain][mode][split]; path = Path(ref['directory'])
                require(digest(path / 'manifest.json') == ref['manifest_sha256']
                        and digest(path / 'COMPLETE') == ref['complete_sha256'], 'Held-out native reference changed')
        proof = manifest['all_c_prompt_audits'][domain]
        require(digest(Path(proof['path'])) == proof['sha256'], 'All-C prompt text evidence changed')
    return manifest


verify_manifest = check_data


class JsonlRows(Sequence):
    """Read-only random access using pre-audited byte boundaries and pread."""
    def __init__(self, path, offsets):
        self.path = Path(path); self.offsets = np.load(offsets, mmap_mode='r', allow_pickle=False); self.fd = None
        require(self.offsets.ndim == 1 and len(self.offsets) > 1 and self.offsets[0] == 0
                and np.all(np.diff(self.offsets) > 0) and self.offsets[-1] == self.path.stat().st_size,
                'Invalid lazy JSONL boundaries')
    def __len__(self): return len(self.offsets) - 1
    def __getitem__(self, index):
        if isinstance(index, slice): return [self[i] for i in range(*index.indices(len(self))) ]
        index = int(index)
        if index < 0: index += len(self)
        if not 0 <= index < len(self): raise IndexError(index)
        if self.fd is None: self.fd = os.open(self.path, os.O_RDONLY)
        start, stop = map(int, self.offsets[index:index + 2]); raw = os.pread(self.fd, stop - start, start)
        require(len(raw) == stop - start, 'Source JSONL was truncated')
        return json.loads(raw)
    def close(self):
        if self.fd is not None: os.close(self.fd); self.fd = None
    def __del__(self):
        try: self.close()
        except (AttributeError, OSError): pass
    def __getstate__(self):
        state = self.__dict__.copy(); state['fd'] = None; return state


class SourceDataset:
    def __init__(self, identity, epoch_directory):
        self.directory = Path(identity['directory']); self.manifest = _verify_source(identity)
        for name in ('token_offsets', 'lengths', 'slots', 'nopts', 'golds'):
            setattr(self, name, np.load(self.directory / FILES[name], mmap_mode='r', allow_pickle=False))
        self.tokens = np.memmap(self.directory / FILES['tokens'], dtype='<u4', mode='r')
        self.records = JsonlRows(self.directory / FILES['records'], epoch_directory / identity['records_offsets'])
        self.rows = JsonlRows(self.directory / FILES['labels'], epoch_directory / identity['labels_offsets'])
        require(len(self.records) == len(self.rows) == identity['n_questions'] == len(self.lengths), 'Lazy source row count changed')
    def __len__(self): return len(self.lengths)
    def __getitem__(self, index):
        start, stop = map(int, self.token_offsets[index:index + 2]); label = self.rows[index]
        return {'ids': self.tokens[start:stop].astype(np.int64).tolist(), 'slots': [int(self.slots[index])],
                'golds': [int(self.golds[index])], 'nopts': [int(self.nopts[index])],
                'task': label['domain'], 'ex_id': label['sample_id'],
                'rank_hint_mode': label['rank_hint_mode'], 'rank_hint_mask': label['rank_hint_mask']}
    def close(self): self.records.close(); self.rows.close()


class MappedRows(Sequence):
    def __init__(self, dataset, field): self.dataset = dataset; self.field = field
    def __len__(self): return len(self.dataset)
    def __getitem__(self, index):
        if isinstance(index, slice): return [self[i] for i in range(*index.indices(len(self))) ]
        domain, local = self.dataset.coordinate(index)
        return getattr(self.dataset.sources[domain], self.field)[local]


class JointTrainingDataset:
    def __init__(self, directory, epoch, *, full_hashes=True):
        self.directory = Path(directory).resolve(); require(epoch in SCHEDULE, 'Joint epoch must be 1..4')
        root = check_data(directory, full_hashes=full_hashes); self.root_manifest = root
        self.epoch_directory = self.directory / root['epochs'][str(epoch)]['directory']
        self.manifest = t.read(self.epoch_directory / 'manifest.json'); self.epoch = epoch
        self.source_coordinates = np.load(self.epoch_directory / 'source_coordinates.npy', mmap_mode='r', allow_pickle=False)
        expected = shuffled_coordinates(TRAIN_COUNTS, epoch, root['seed'])
        require(self.source_coordinates.shape == (root['n_questions_per_epoch'], 2)
                and np.array_equal(self.source_coordinates, expected), 'Joint row coordinates omit, duplicate or reroute training rows')
        self.domain_indices = self.source_coordinates[:, 0]; self.local_indices = self.source_coordinates[:, 1]
        self.sources = {}
        for domain in DOMAINS:
            identity = self.manifest['source_caches'][domain]
            if full_hashes:
                strict = (ABCTrainingDataset if epoch < 4 else CTrainingDataset)(identity['directory'], full_hashes=False)
                require(len(strict) == TRAIN_COUNTS[domain], 'Full source audit changed counts')
                del strict; gc.collect()
            self.sources[domain] = SourceDataset(identity, self.epoch_directory)
        for name in ('lengths', 'slots', 'nopts', 'golds'):
            combined = np.empty(len(self), dtype=np.asarray(getattr(self.sources[DOMAINS[0]], name)).dtype)
            for i, domain in enumerate(DOMAINS):
                mask = self.domain_indices == i; combined[mask] = getattr(self.sources[domain], name)[self.local_indices[mask]]
            setattr(self, name, combined)
        self.records = MappedRows(self, 'records'); self.rows = MappedRows(self, 'rows')
    def __len__(self): return len(self.source_coordinates)
    def coordinate(self, index):
        index = int(index)
        if index < 0: index += len(self)
        if not 0 <= index < len(self): raise IndexError(index)
        domain, local = map(int, self.source_coordinates[index]); return DOMAINS[domain], local
    def __getitem__(self, index):
        domain, local = self.coordinate(index); item = self.sources[domain][local]
        require(item['task'] == domain and item['ex_id'] == f'{domain}:train:{local:08d}', 'Joint source identity changed at access')
        return {**item, 'domain': domain, 'joint_index': int(index), 'source_row_index': local}
    def close(self):
        for source in self.sources.values(): source.close()
