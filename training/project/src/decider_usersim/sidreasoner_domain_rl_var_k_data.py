"""Author-train-only choices: independently draw K in 8..14, then insert GT if absent."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from .amazon_natural_rerank import canonical, digest, input_hash, require, require_gt_free
from .sidreasoner_var_k_rerank import groups_from_catalog, pack_sid_query, project_query

SCHEMA = 'sidreasoner_domain_rl_var_k_native_v4'
K_VALUES = tuple(range(8, 15))
TRAIN_COUNTS = {'amazon_industrial': 36259, 'amazon_games': 49133, 'amazon_office': 38924}
FILES = {'tokens': 'tokens.bin', 'token_offsets': 'token_offsets.npy', 'lengths': 'lengths.npy',
         'slots': 'slots.npy', 'nopts': 'nopts.npy', 'golds': 'golds.npy',
         'records': 'records.jsonl', 'labels': 'labels.jsonl'}


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            require(bool(line.strip()), 'Blank JSONL line')
            yield json.loads(line)


def atomic(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_bytes(canonical(value) + b'\n')
    temp.replace(path)


def candidate_k(seed, sample_id):
    """An independent GT-blind draw, frozen for both epochs in the native cache."""
    salt = hashlib.sha256(f'{seed}\0domain-rl-var-k-size-v4\0{sample_id}'.encode()).digest()
    return random.Random(int.from_bytes(salt, 'big')).randint(8, 14)


def replacement_slot(seed, sample_id, k):
    """An independent reproducible uniform draw over all original Top-K slots."""
    require(type(k) is int and k > 0, 'Cannot replace an empty candidate pool')
    salt = hashlib.sha256(f'{seed}\0domain-rl-var-k-replacement-v4\0{sample_id}'.encode()).digest()
    return random.Random(int.from_bytes(salt, 'big')).randrange(k)


def training_ranking(row, ranking, groups, *, seed=42):
    """Choose the natural Top-K prefix before inspecting GT, then insert if absent."""
    require(row['split'] == ranking.get('split', 'train') == 'train',
            'GT insertion is forbidden outside the official train split')
    query = project_query(row)
    require(all(query[key] == ranking[key] for key in ('sample_id', 'domain', 'user_id')),
            'Training ranking identity differs from the official row')
    # Fully validate the natural pool before performing any label-dependent edit.
    full_sids, full_scores = list(ranking['candidate_sids']), list(ranking['candidate_scores'])
    require(len(full_sids) == len(full_scores) == 14 and len(full_sids) == len(set(full_sids)),
            'Expected fourteen distinct natural train SID candidates')
    sids, scores = full_sids, full_scores
    require(all(sid in groups for sid in sids)
            and all(type(score) in (int, float) and np.isfinite(score) for score in scores)
            and all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)),
            'Invalid natural SID candidates or descending retrieval scores')
    require(ranking['candidate_item_groups'] == [[item['item_id'] for item in groups[sid]] for sid in sids],
            'Natural train SID group aliases changed')
    for key in ('history_item_ids', 'history_item_titles', 'history_sids'):
        if key in ranking:
            require(ranking[key] == query[key], 'Natural ranking history differs from the author row')
    # Draw before reading any target field. Separate streams govern K, insertion
    # slot and option shuffle, so label changes cannot alter K or its random draw.
    k = candidate_k(seed, row['sample_id'])
    sids, scores = list(full_sids[:k]), list(full_scores[:k])
    target = row['target_sid']
    require(target in groups and row['target_item_id'] in {item['item_id'] for item in groups[target]},
            'Target item does not belong to its unchanged author SID group')
    absent = target not in sids
    slot = replacement_slot(seed, row['sample_id'], len(sids)) if absent else None
    removed = sids[slot] if absent else None
    if absent:
        sids[slot] = target
    # The retained diagnostic score denotes the original slot, not the injected
    # GT's retrieval likelihood. Scores, slot and insertion flag are never text.
    result = {key: query[key] for key in ('sample_id', 'domain', 'user_id')}
    result.update(candidate_sids=sids, candidate_scores=scores,
                  candidate_item_groups=[[item['item_id'] for item in groups[sid]] for sid in sids])
    audit = {'gt_injected': absent, 'replacement_slot_original_zero_based': slot,
             'removed_sid': removed, 'natural_candidate_sids': list(full_sids[:k]),
             'source_top14_sids': list(full_sids), 'drawn_k': k,
             'natural_target_in_top14': target in full_sids,
             'natural_target_in_pool': not absent,
             'replacement_policy': 'train_only_uniform_selected_topk_slot_seeded_by_sample_id',
             'candidate_score_semantics': 'original_slot_diagnostic_only_never_rendered'}
    return result, audit


def write_training_cache(raw_rows, rankings, catalog, tokenizer, out, *, domain, seed=42,
                         evidence=None, tokenizer_pins=None, expected_count=None):
    """Preserve all train rows, with explicit independent gold and audit files."""
    require(domain in TRAIN_COUNTS, 'Unknown author domain')
    count_required = TRAIN_COUNTS[domain] if expected_count is None else expected_count
    require(type(count_required) is int and count_required > 0, 'Invalid expected train count')
    out = Path(out).resolve()
    require(not out.exists(), 'Refuse overwriting an existing training cache')
    raw, ranked = list(raw_rows), list(rankings)
    rankmap = {row['sample_id']: row for row in ranked}
    require(len(raw) == count_required and len(rankmap) == len(ranked) == len(raw)
            and set(rankmap) == {row['sample_id'] for row in raw},
            'Training cache must contain every official row and ranking exactly once')
    groups = groups_from_catalog(catalog)
    require(len(groups) >= 14, 'Training requires fourteen distinct source SID classes')
    out.mkdir(parents=True)
    offsets, lengths, slots, nopts, golds = [0], [], [], [], []
    injected, positions, k_counts, injected_by_k = Counter(), Counter(), Counter(), Counter()
    positions_by_k = {k: Counter() for k in K_VALUES}
    with (out / FILES['tokens']).open('xb') as tokens, (out / FILES['records']).open('wb') as records, \
            (out / FILES['labels']).open('wb') as labels:
        for index, row in enumerate(raw):
            require(row['domain'] == domain and row['split'] == 'train'
                    and row['sample_id'] == f'{domain}:train:{index:08d}',
                    'Train rows must preserve the original author row order and identities')
            ranked_row, audit = training_ranking(row, rankmap[row['sample_id']], groups, seed=seed)
            native, record = pack_sid_query(project_query(row), ranked_row, groups, tokenizer, seed=seed)
            gold = record['prompt_candidate_item_ids'].index(row['target_sid'])
            record['index'] = index
            label = {key: row[key] for key in ('sample_id', 'domain', 'user_id', 'split', 'target_item_id', 'target_sid')}
            k = len(ranked_row['candidate_sids'])
            label.update(index=index, correct_index=gold, n_options=k,
                         target_group_size=len(groups[row['target_sid']]),
                         student_input_sha256=record['input_ids_sha256'], **audit)
            tokens.write(np.asarray(native['ids'], dtype='<u4').tobytes())
            records.write(canonical(record) + b'\n')
            labels.write(canonical(label) + b'\n')
            offsets.append(offsets[-1] + len(native['ids']))
            lengths.append(len(native['ids'])); slots.append(native['slots'][0])
            nopts.append(native['nopts'][0]); golds.append(gold)
            injected[bool(audit['gt_injected'])] += 1; positions[gold] += 1
            k_counts[k] += 1; injected_by_k[k] += bool(audit['gt_injected']); positions_by_k[k][gold] += 1
    for key, values, dtype in (('token_offsets', offsets, '<u8'), ('lengths', lengths, '<u4'),
            ('slots', slots, '<i4'), ('nopts', nopts, '<u2'), ('golds', golds, '<i2')):
        np.save(out / FILES[key], np.asarray(values, dtype=dtype), allow_pickle=False)
    manifest = {'schema': SCHEMA, 'status': 'PASS', 'split': 'train', 'source_split': 'train', 'domain': domain,
        'n_questions': len(raw), 'official_train_count': count_required,
        'domain_counts': {domain: len(raw)}, 'gt_injected_count': injected[True],
        'natural_gt_in_pool_count': injected[False],
        'gold_position_counts': {str(key): value for key, value in sorted(positions.items())},
        'max_length': 10000, 'permutation_seed': seed, 'candidate_k_range': [8, 14],
        'candidate_k_policy': 'sample_id_seeded_uniform_integer_gt_independent_draw_once_before_truncation',
        'candidate_k_fixed_across_epochs': True, 'source_natural_pool_size': 14,
        'k_counts': {str(k): k_counts[k] for k in K_VALUES},
        'injected_counts_by_k': {str(k): injected_by_k[k] for k in K_VALUES},
        'gold_positions_by_k': {str(k): {str(position): positions_by_k[k][position] for position in range(k)} for k in K_VALUES},
        'option_rendering_policy': 'canonical Decider narrow for K<=10; one native label token per option for K>10',
        'replacement_policy': 'uniform_selected_topk_slot_only_if_train_gt_absent',
        'context_policy': 'Exact author history <=10; no fabricated timestamps or ratings',
        'candidate_unit': 'unchanged_author_sid_group_all_item_aliases',
        'rendered_retrieval_scores': False, 'rendered_insertion_flags': False,
        'all_official_train_rows_preserved': True, 'author_rows_unchanged': True,
        'original_rows_sha256': (evidence or {}).get('author_train'), 'validation_test_rows_used': False,
        'source_evidence_sha256': evidence or {}, 'tokenizer_files_sha256': tokenizer_pins or {},
        'files': {key: {'file': name, 'bytes': (out / name).stat().st_size, 'sha256': digest(out / name)}
                  for key, name in FILES.items()}}
    atomic(out / 'manifest.json', manifest)
    atomic(out / 'COMPLETE', {'status': 'PASS', 'manifest_sha256': digest(out / 'manifest.json'),
        'files_sha256': {name: manifest['files'][key]['sha256'] for key, name in FILES.items()}})
    TrainingDataset(out)
    return manifest


class TrainingDataset:
    """Memory-mapped native inputs; labels remain outside rendered model text."""
    def __init__(self, directory, *, full_hashes=True):
        self.directory = Path(directory).resolve()
        self.manifest = json.loads((self.directory / 'manifest.json').read_text())
        seal = json.loads((self.directory / 'COMPLETE').read_text())
        m = self.manifest
        require(m.get('schema') == SCHEMA and m['status'] == seal['status'] == 'PASS'
                and seal['manifest_sha256'] == digest(self.directory / 'manifest.json')
                and m['split'] == 'train' and m['domain'] in TRAIN_COUNTS
                and m.get('candidate_k_range') == [8, 14] and m.get('source_natural_pool_size') == 14
                and m.get('candidate_k_fixed_across_epochs') is True
                and m.get('candidate_k_policy') == 'sample_id_seeded_uniform_integer_gt_independent_draw_once_before_truncation'
                and m['validation_test_rows_used'] is False and set(m['files']) == set(FILES),
                'Wrong or unsealed single-domain training cache')
        for key, spec in m['files'].items():
            path = (self.directory / spec['file']).resolve()
            require(spec['file'] == FILES[key] and path.is_relative_to(self.directory)
                    and path.stat().st_size == spec['bytes'], 'Cache filename, path or size changed')
            require(spec['sha256'] == seal['files_sha256'][spec['file']]
                    and (not full_hashes or digest(path) == spec['sha256']), 'Training cache SHA changed')
            if key not in ('tokens', 'records', 'labels'):
                setattr(self, key, np.load(path, mmap_mode='r', allow_pickle=False))
        self.tokens = np.memmap(self.directory / FILES['tokens'], dtype='<u4', mode='r')
        self.rows = list(rows(self.directory / FILES['labels']))
        records = list(rows(self.directory / FILES['records']))
        n = m['n_questions']
        require(n > 0 and n == m['official_train_count'] == len(self.rows) == len(records)
                == len(self.lengths) == len(self.slots) == len(self.golds) == len(self.nopts)
                and len(self.token_offsets) == n + 1 and int(self.token_offsets[0]) == 0
                and int(self.token_offsets[-1]) == len(self.tokens)
                and np.all(np.diff(self.token_offsets) == self.lengths)
                and np.all((self.lengths > 0) & (self.lengths <= 10000))
                and np.all(self.slots == self.lengths.astype(np.int64) - 1)
                and np.all((self.nopts >= 8) & (self.nopts <= 14))
                and np.all((self.golds >= 0) & (self.golds < self.nopts)),
                'Invalid native offsets, options or label arrays')
        for index, (label, record) in enumerate(zip(self.rows, records)):
            require_gt_free(record)
            start, stop = int(self.token_offsets[index]), int(self.token_offsets[index + 1])
            require(label['sample_id'] == record['sample_id'] == f'{m["domain"]}:train:{index:08d}'
                    and label['domain'] == record['domain'] == m['domain']
                    and label['split'] == record['split'] == 'train'
                    and label['index'] == record['index'] == index
                    and label['correct_index'] == int(self.golds[index])
                    and label['n_options'] == label['drawn_k'] == record['n_options'] == record['requested_k'] == int(self.nopts[index])
                    == candidate_k(m['permutation_seed'], label['sample_id'])
                    and len(record['candidate_item_ids']) == len(record['prompt_candidate_item_ids']) == int(self.nopts[index])
                    and sorted(record['candidate_item_ids']) == sorted(record['prompt_candidate_item_ids'])
                    and record['prompt_candidate_item_ids'][int(self.golds[index])] == label['target_sid']
                    and label['student_input_sha256'] == record['input_ids_sha256']
                    and record['input_ids_sha256'] == input_hash(self.tokens[start:stop]),
                    'Training gold, prompt permutation or token hash does not match the author row')
            k = int(self.nopts[index]); natural = label['natural_candidate_sids']; source = label['source_top14_sids']
            require(record['option_rendering'] == ('canonical_wide_single_token_letters' if k > 10 else 'canonical_narrow_letters')
                    and (k <= 10 or len(record['option_label_names']) == len(record['option_label_token_ids'])
                         == len(set(record['option_label_token_ids'])) == k), 'Native wide option labels are incomplete')
            require(len(source) == len(set(source)) == 14 and natural == source[:k]
                    and label['natural_target_in_pool'] == (label['target_sid'] in natural)
                    and label['gt_injected'] == (label['target_sid'] not in natural),
                    'Selection did not take the unchanged GT-independent natural Top-K prefix')
            expected = list(natural)
            if label['gt_injected']:
                position = replacement_slot(m['permutation_seed'], label['sample_id'], k)
                require(label['replacement_slot_original_zero_based'] == position and label['removed_sid'] == natural[position],
                        'GT replacement did not use its independent uniform selected-pool slot')
                expected[position] = label['target_sid']
            else:
                require(label['replacement_slot_original_zero_based'] is None and label['removed_sid'] is None,
                        'A naturally retrieved selected-pool target was replaced')
            require(record['candidate_item_ids'] == expected, 'Training pool differs from its audited Top-K and replacement')
        observed_k = Counter(map(int, self.nopts)); observed_injected = Counter()
        observed_positions = {k: Counter() for k in K_VALUES}
        for label in self.rows:
            k = label['n_options']; observed_injected[k] += bool(label['gt_injected']); observed_positions[k][label['correct_index']] += 1
        require(m['k_counts'] == {str(k): observed_k[k] for k in K_VALUES}
                and m['injected_counts_by_k'] == {str(k): observed_injected[k] for k in K_VALUES}
                and m['gold_positions_by_k'] == {str(k): {str(position): observed_positions[k][position] for position in range(k)} for k in K_VALUES},
                'Per-K candidate, insertion or shuffled-gold distribution disagrees with native rows')
        require(sum(observed_k.values()) == n and sum(observed_injected.values()) == m['gt_injected_count']
                and n - sum(observed_injected.values()) == m['natural_gt_in_pool_count']
                and m['gold_position_counts'] == {str(position): count for position, count in sorted(Counter(map(int, self.golds)).items())},
                'Global insertion or shuffled-gold statistics disagree with the per-K distributions')

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, index):
        start, stop = int(self.token_offsets[index]), int(self.token_offsets[index + 1])
        return {'ids': self.tokens[start:stop].astype(np.int64).tolist(), 'slots': [int(self.slots[index])],
                'golds': [int(self.golds[index])], 'nopts': [int(self.nopts[index])],
                'task': self.rows[index]['domain'], 'ex_id': self.rows[index]['sample_id']}
