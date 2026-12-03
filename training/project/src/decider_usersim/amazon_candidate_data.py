"""Frozen nominal Amazon next-item candidates with audited native token inputs.

Retrieval, GT insertion and option shuffling finish before this cache is sealed.
The trainer never calls SASRec or regenerates candidates during an epoch/resume.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import TokenizedQuestions, sha256_file

SCHEMA = 'amazon_sasrec_candidates_native_v1'
DOMAINS = ('amazon_industrial', 'amazon_games', 'amazon_office')
OPTION_COUNTS = tuple(range(5, 11))
TRAIN_ROWS = 50000
EVAL_ROWS = 5000
FILES = {'tokens', 'token_offsets', 'lengths', 'slots', 'golds', 'nopts', 'metadata', 'metadata_offsets'}
REQUIRED_AUDIT = {'status': 'PASS', 'no_target_leakage': True, 'sasrec_pre_target_cutoff': True,
                  'no_duplicate_candidates': True, 'gt_exactly_once': True,
                  'native_gold_flip_invariant': True, 'all_native_inputs_verified': True,
                  'split_target_overlap': 0}
BOUND_METADATA = ('domain', 'user_id', 'target_source_id', 'target_item_id', 'target_timestamp',
                  'candidate_item_ids', 'history_kept_count', 'history_available_count', 'gt_injected')


def input_sha256(ids):
    return hashlib.sha256(np.asarray(ids, dtype='<u4').tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def local_file(directory, name):
    path = (directory / name).resolve()
    if not path.is_relative_to(directory):
        raise ValueError('Candidate cache file escapes its immutable directory')
    return path


def distribution(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['domain'] + '/' + row['action']].append(row)
    result = {}
    for key, group in sorted(groups.items()):
        k = group[0]['n_options']
        if any(row['n_options'] != k for row in group):
            raise ValueError('Candidate option counts differ within an action')
        counts = Counter(row['correct_index'] for row in group)
        result[key] = {'n': len(group), 'n_options': k, 'class_counts': [counts[i] for i in range(k)]}
    return result


def verify_candidate_row(row, item, min_history_count):
    k, gold = row['n_options'], row['correct_index']
    if (row['domain'] not in DOMAINS or type(k) is not int or k not in OPTION_COUNTS
            or type(gold) is not int or not 0 <= gold < k
            or row['action'] != f'next_item_k{k}' or row.get('ordered') is not False
            or row.get('option_values') is not None):
        raise ValueError('Candidate task must be nominal next_item_k5 through next_item_k10')
    sid = row['sample_id']
    if not isinstance(sid, str) or not sid or row.get('id', sid) != sid:
        raise ValueError('Candidate sample identity is invalid')
    candidates = row['candidate_item_ids']
    if (not isinstance(candidates, list) or len(candidates) != k
            or any(not isinstance(value, str) or not value for value in candidates)
            or len(set(candidates)) != k or candidates[gold] != row['target_item_id']
            or candidates.count(row['target_item_id']) != 1 or type(row['gt_injected']) is not bool):
        raise ValueError('Candidate IDs or gold mapping changed')
    kept, available = row['history_kept_count'], row['history_available_count']
    if (type(kept) is not int or type(available) is not int or not min_history_count <= kept <= available
            or not isinstance(row['user_id'], (str, int)) or isinstance(row['user_id'], bool)
            or not isinstance(row['target_source_id'], str) or not row['target_source_id']
            or type(row['target_timestamp']) is not int or row['target_timestamp'] <= 0):
        raise ValueError('Candidate target identity or visible-history guard is invalid')
    if (item['ex_id'] != sid or item['task'] != row['action']
            or item['golds'] != [gold] or item['nopts'] != [k]
            or len(item['ids']) != row['sequence_length'] or not 0 < len(item['ids']) <= 10000
            or item['slots'] != [len(item['ids']) - 1]
            or input_sha256(item['ids']) != row['student_input_sha256']):
        raise ValueError('Candidate native tokens/slot/label differ from the frozen row')
    metadata = item['metadata']
    if any(metadata.get(key) != row[key] for key in BOUND_METADATA):
        raise ValueError('Candidate native metadata differs from its selected row')


class AmazonCandidateDataset:
    """Read-only native single-slot records; candidate order is immutable."""

    def __init__(self, directory, split='train'):
        if split not in ('train', 'validation', 'test'):
            raise ValueError('Candidate cache split must be train/validation/test')
        self.directory, self.split = Path(directory).resolve(), split
        self.manifest = read(self.directory / 'manifest.json')
        marker = read(self.directory / 'COMPLETE')
        if (self.manifest.get('schema') != SCHEMA or self.manifest.get('max_length') != 10000
                or self.manifest.get('layout') != 'plain'
                or set(self.manifest.get('splits', {})) != {'train', 'validation', 'test'}
                or marker.get('manifest_sha256') != sha256_file(self.directory / 'manifest.json')):
            raise ValueError('Candidate manifest seal/schema/native protocol changed')
        minimum = self.manifest.get('min_history_count')
        if type(minimum) is not int or minimum < 1:
            raise ValueError('A positive visible-history admission threshold is required')
        self.min_history_count = minimum
        spec = self.manifest['splits'][split]
        if set(spec['files']) != FILES:
            raise ValueError('Candidate native cache must retain the eight ragged-cache files')
        for entry in spec['files'].values():
            path = local_file(self.directory, entry['file'])
            if path.stat().st_size != entry['bytes']:
                raise ValueError('Candidate cache file size changed')
        selected = local_file(self.directory, spec['rows_file'])
        if sha256_file(selected) != spec['rows_sha256']:
            raise ValueError('Candidate selected rows changed')
        self.rows = [json.loads(line) for line in selected.read_text().splitlines()]
        if (len(self.rows) != spec['n_questions']
                or any(row['index'] != index for index, row in enumerate(self.rows))):
            raise ValueError('Candidate selected row coverage/index changed')
        self.native = TokenizedQuestions(self.directory, split)

    def __len__(self):
        return len(self.rows)

    @property
    def lengths(self):
        return self.native.lengths

    def __getitem__(self, index):
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(self.rows):
            raise IndexError('Candidate row index must be a valid nonnegative integer')
        item = self.native[index]
        verify_candidate_row(self.rows[index], item, self.min_history_count)
        return item


def smoke_indices(rows, size, seed):
    """Cover every domain/K and longest inputs; never alter production order.

    Every gold position is covered across domains for each K when capacity
    permits. Remaining unique rows are chosen by a stable identity hash.
    """
    if type(size) is not int or not 18 <= size <= len(rows):
        raise ValueError('Candidate smoke requires at least all 18 domain/K cells')
    def key(index):
        row = rows[index]
        tie = hashlib.sha256(f'{seed}\0smoke\0{row["sample_id"]}'.encode()).hexdigest()
        return (-row['sequence_length'], tie, row['sample_id'])
    cells, labels = defaultdict(list), defaultdict(list)
    for index, row in enumerate(rows):
        cells[(row['domain'], row['n_options'])].append(index)
        labels[(row['n_options'], row['correct_index'])].append(index)
    expected = {(domain, k) for domain in DOMAINS for k in OPTION_COUNTS}
    if set(cells) != expected:
        raise ValueError('Candidate smoke source does not cover all 18 domain/K cells')
    selected = {min(group, key=key) for group in cells.values()}
    for label, group in sorted(labels.items()):
        if len(selected) >= size:
            break
        if not any((rows[i]['n_options'], rows[i]['correct_index']) == label for i in selected):
            selected.add(min(group, key=key))
    candidates = sorted(range(len(rows)), key=lambda index:
                        hashlib.sha256(f'{seed}\0smoke-fill\0{rows[index]["sample_id"]}'.encode()).hexdigest())
    for index in candidates:
        if len(selected) == size:
            break
        selected.add(index)
    return sorted(selected, key=lambda index:
                  hashlib.sha256(f'{seed}\0smoke-order\0{rows[index]["sample_id"]}'.encode()).hexdigest())


class AmazonCandidateSubset:
    """Smoke-only index view retaining the original tokens/options and hashes."""

    def __init__(self, dataset, indices):
        if len(indices) != len(set(indices)) or any(not 0 <= i < len(dataset) for i in indices):
            raise ValueError('Smoke subset must contain unique valid source indices')
        self.dataset, self.source_indices = dataset, list(indices)
        self.manifest = dataset.manifest
        self.rows = [{**dataset.rows[source], 'index': index, 'smoke_source_index': source}
                     for index, source in enumerate(indices)]
        self.lengths = np.asarray([row['sequence_length'] for row in self.rows], dtype=np.int64)

    def __len__(self):
        return len(self.source_indices)

    def __getitem__(self, index):
        return self.dataset[self.source_indices[index]]


def verify_amazon_candidate_dataset(directory, *, full_hashes=True):
    """Verify provenance, balance, distinct temporal targets and every native row."""
    directory = Path(directory).resolve()
    datasets = {split: AmazonCandidateDataset(directory, split) for split in ('train', 'validation', 'test')}
    manifest = datasets['train'].manifest
    audit_path = local_file(directory, manifest.get('data_audit_file', 'data_audit.json'))
    if sha256_file(audit_path) != manifest['data_audit_sha256']:
        raise ValueError('Candidate source/native audit changed')
    audit = read(audit_path)
    for key, value in REQUIRED_AUDIT.items():
        if type(audit.get(key)) is not type(value) or audit.get(key) != value:
            raise ValueError('Required candidate audit failed: ' + key)
    if not isinstance(audit.get('split_user_policy'), str) or not audit['split_user_policy']:
        raise ValueError('Candidate split user policy must be explicit')
    evidence = manifest.get('source_evidence_sha256', {})
    if not evidence:
        raise ValueError('Candidate source/retrieval provenance evidence is required')
    if full_hashes:
        for name, expected in evidence.items():
            if sha256_file(name) != expected:
                raise ValueError('Candidate source/retrieval evidence changed: ' + name)
    seen_ids, targets, physical_targets, summary = set(), set(), set(), {}
    for split, dataset in datasets.items():
        if len(dataset) != (TRAIN_ROWS if split == 'train' else EVAL_ROWS):
            raise ValueError('Candidate cache must contain 50000 train and 5000 validation/test questions')
        spec = manifest['splits'][split]
        if full_hashes:
            for entry in spec['files'].values():
                if sha256_file(local_file(directory, entry['file'])) != entry['sha256']:
                    raise ValueError('Candidate native file checksum changed')
        actual = distribution(dataset.rows)
        if actual != spec['distribution']:
            raise ValueError('Candidate option distribution changed')
        expected_tasks = {domain + f'/next_item_k{k}' for domain in DOMAINS for k in OPTION_COUNTS}
        if set(actual) != expected_tasks:
            raise ValueError('Candidate cache requires all three domains and all six option counts')
        for counts in actual.values():
            labels = counts['class_counts']
            if min(labels) < 1 or max(labels) - min(labels) > 1:
                raise ValueError('Candidate gold positions must be balanced within every domain/K')
        domain_counts = Counter(row['domain'] for row in dataset.rows)
        if set(domain_counts) != set(DOMAINS) or max(domain_counts.values()) - min(domain_counts.values()) > 1:
            raise ValueError('Candidate domain counts must be as equal as possible')
        if split == 'train' and dict(domain_counts) != manifest['domain_counts']:
            raise ValueError('Candidate training domain mixture changed')
        for domain in DOMAINS:
            k_counts = [actual[domain + f'/next_item_k{k}']['n'] for k in OPTION_COUNTS]
            if max(k_counts) - min(k_counts) > 1:
                raise ValueError('Candidate K frequencies must be as equal as possible in every domain')
        for index, row in enumerate(dataset.rows):
            if row['sample_id'] in seen_ids:
                raise ValueError('Duplicate candidate question or split overlap')
            seen_ids.add(row['sample_id'])
            target = (row['domain'], row['target_source_id'])
            if target in targets:
                raise ValueError('Repeated candidate target event or split target leakage')
            targets.add(target)
            physical_target = (str(row['user_id']), str(row['target_item_id']), int(row['target_timestamp']))
            if physical_target in physical_targets:
                raise ValueError('Repeated physical candidate review across domains or splits')
            physical_targets.add(physical_target)
            dataset[index]
        summary[split] = {'n_questions': len(dataset), 'domain_counts': dict(domain_counts), 'distribution': actual}
    return {'status': 'PASS', 'manifest_sha256': sha256_file(directory / 'manifest.json'),
            'all_selected_native_tokens_verified': True, 'source_file_hashes_verified': full_hashes,
            'split_target_overlap': 0, 'ordered': False, 'reward': 'exact_match',
            'minimum_visible_history': manifest['min_history_count'], 'splits': summary}
