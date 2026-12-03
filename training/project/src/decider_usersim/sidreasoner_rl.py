"""Train-only SID choice cache and exact finite-option RL bookkeeping."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .amazon_natural_rerank import canonical, digest, input_hash, require
from .sidreasoner_rerank import groups_from_catalog, pack_sid_query, project_query

SCHEMA = 'sidreasoner_decider_rl_native_v1'
STAGE = 'sidreasoner_decider_train_only_exact_reward_v1'
DOMAINS = ('amazon_industrial', 'amazon_games', 'amazon_office')
TRAIN_COUNTS = dict(zip(DOMAINS, (36259, 49133, 38924)))
FILES = {'tokens': 'tokens.bin', 'token_offsets': 'token_offsets.npy', 'lengths': 'lengths.npy',
         'slots': 'slots.npy', 'nopts': 'nopts.npy', 'golds': 'golds.npy',
         'records': 'records.jsonl', 'labels': 'labels.jsonl'}


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            require(bool(line.strip()), 'Blank cache input line')
            yield json.loads(line)


def train_ranking(row, ranking, groups):
    """Only a train label may replace the final natural SID candidate."""
    require(row['split'] == 'train', 'GT insertion is forbidden outside the official train split')
    require(all(row[key] == ranking[key] for key in ('sample_id', 'domain', 'user_id')),
            'Training ranking identity differs from row')
    sids, scores = list(ranking['candidate_sids']), list(ranking['candidate_scores'])
    require(len(sids) == len(scores) == min(10, len(groups)) and len(sids) == len(set(sids)),
            'Expected complete distinct natural train Top-10')
    require(all(sid in groups for sid in sids) and all(np.isfinite(score) for score in scores)
            and all(scores[index] >= scores[index + 1] for index in range(len(scores) - 1)),
            'Natural train scores/classes are invalid')
    require(ranking['candidate_item_groups'] == [[item['item_id'] for item in groups[sid]] for sid in sids],
            'Natural train SID group members changed')
    target = row['target_sid']
    require(target in groups and row['target_item_id'] in {item['item_id'] for item in groups[target]},
            'Target has no unchanged author SID group')
    injected = target not in sids
    if injected:
        sids[-1] = target  # Deterministic training-only bottom replacement; no fabricated GT retrieval score.
    result = {key: ranking[key] for key in ('sample_id', 'domain', 'user_id')}
    result.update(candidate_sids=sids, candidate_scores=scores,
                  candidate_item_groups=[[item['item_id'] for item in groups[sid]] for sid in sids])
    audit = {'gt_injected': injected, 'replacement_policy': 'train_only_replace_bottom_keep_score',
             'natural_candidate_sids': list(ranking['candidate_sids']),
             'natural_target_in_pool': not injected}
    return result, audit


def write_training_cache(domain_inputs, tokenizer, out, *, seed=42, evidence=None, tokenizer_pins=None,
                         expected_counts=TRAIN_COUNTS):
    """Stream every official train row exactly once; shuffle only its options."""
    out = Path(out).resolve()
    require(not out.exists(), 'Refuse overwriting training cache')
    out.mkdir(parents=True)
    offsets, lengths, slots, nopts, golds = [0], [], [], [], []
    domain_counts, injected_counts, gold_positions = Counter(), Counter(), Counter()
    seen = set()
    with (out / FILES['tokens']).open('xb') as tokens, (out / FILES['records']).open('wb') as records, \
            (out / FILES['labels']).open('wb') as labels:
        for domain, source in domain_inputs.items():
            raw_rows, rankings, catalog = source
            groups = groups_from_catalog(catalog)
            rankings = {row['sample_id']: row for row in rankings}
            used = set()
            for row in raw_rows:
                sample = row['sample_id']
                require(row['domain'] == domain and row['split'] == 'train' and sample not in seen,
                        'Non-training, duplicate or wrong-domain cache row')
                require(sample in rankings, 'Official training query lacks a natural ranking')
                ranked, audit = train_ranking(row, rankings[sample], groups)
                native, record = pack_sid_query(project_query(row), ranked, groups, tokenizer, seed=seed)
                gold = record['prompt_candidate_item_ids'].index(row['target_sid'])
                record.update(index=len(lengths), **audit)
                label = {key: row[key] for key in ('sample_id', 'domain', 'user_id', 'split', 'target_item_id', 'target_sid')}
                label.update(index=len(lengths), correct_index=gold, n_options=len(ranked['candidate_sids']),
                             target_group_size=len(groups[row['target_sid']]), **audit)
                tokens.write(np.asarray(native['ids'], dtype='<u4').tobytes())
                records.write(canonical(record) + b'\n')
                labels.write(canonical(label) + b'\n')
                offsets.append(offsets[-1] + len(native['ids']))
                lengths.append(len(native['ids'])); slots.append(native['slots'][0])
                nopts.append(native['nopts'][0]); golds.append(gold)
                domain_counts[domain] += 1; injected_counts[domain] += audit['gt_injected']
                gold_positions[gold] += 1
                seen.add(sample); used.add(sample)
            require(used == set(rankings), 'Train ranking contains omitted or extra queries')
    require(dict(domain_counts) == dict(expected_counts), 'Cache must preserve every official train row without sampling')
    for key, values, dtype in (('token_offsets', offsets, '<u8'), ('lengths', lengths, '<u4'),
            ('slots', slots, '<i4'), ('nopts', nopts, '<u2'), ('golds', golds, '<i2')):
        np.save(out / FILES[key], np.asarray(values, dtype=dtype), allow_pickle=False)
    manifest = {'schema': SCHEMA, 'status': 'PASS', 'split': 'train', 'n_questions': len(lengths),
        'domain_counts': dict(domain_counts), 'injected_counts': dict(injected_counts),
        'gold_position_counts': {str(key): value for key, value in sorted(gold_positions.items())},
        'max_length': 10000, 'n_options': 10, 'permutation_seed': seed,
        'context_policy': 'Exact author history window, at most 10; no fabricated timestamps or ratings',
        'target_policy': 'Author SID class with all physical item aliases retained',
        'candidate_policy': 'Train-only TIGER natural Top-10, missing target SID replaces final candidate; '
                            'all option positions deterministically shuffled by sample ID',
        'all_official_train_rows_preserved': True, 'validation_test_rows_used': False,
        'source_evidence_sha256': evidence or {}, 'tokenizer_files_sha256': tokenizer_pins or {},
        'files': {key: {'file': name, 'bytes': (out / name).stat().st_size, 'sha256': digest(out / name)}
                  for key, name in FILES.items()}}
    (out / 'manifest.json').write_bytes(canonical(manifest) + b'\n')
    (out / 'COMPLETE').write_bytes(canonical({'status': 'PASS',
        'manifest_sha256': digest(out / 'manifest.json'),
        'files_sha256': {name: manifest['files'][key]['sha256'] for key, name in FILES.items()}}) + b'\n')
    TrainingDataset(out)
    return manifest


class TrainingDataset:
    def __init__(self, directory, *, full_hashes=True):
        self.directory = Path(directory).resolve()
        self.manifest = json.loads((self.directory / 'manifest.json').read_text())
        seal = json.loads((self.directory / 'COMPLETE').read_text())
        require(self.manifest.get('schema') == SCHEMA and self.manifest['status'] == seal['status'] == 'PASS'
                and seal['manifest_sha256'] == digest(self.directory / 'manifest.json')
                and self.manifest['split'] == 'train' and self.manifest['validation_test_rows_used'] is False
                and set(self.manifest['files']) == set(FILES), 'Wrong or unsealed training-only cache')
        for key, spec in self.manifest['files'].items():
            path = (self.directory / spec['file']).resolve()
            require(path.is_relative_to(self.directory) and path.stat().st_size == spec['bytes'], 'Cache path/size changed')
            require(not full_hashes or digest(path) == spec['sha256'] == seal['files_sha256'][spec['file']],
                    'Training cache SHA changed')
            if key not in ('tokens', 'records', 'labels'):
                setattr(self, key, np.load(path, mmap_mode='r', allow_pickle=False))
        self.tokens = np.memmap(self.directory / FILES['tokens'], dtype='<u4', mode='r')
        self.rows = list(rows(self.directory / FILES['labels']))
        n = self.manifest['n_questions']
        require(len(self.rows) == n == len(self.lengths) == len(self.slots) == len(self.golds) == len(self.nopts)
                and len(self.token_offsets) == n + 1 and self.token_offsets[0] == 0
                and int(self.token_offsets[-1]) == len(self.tokens)
                and np.all(np.diff(self.token_offsets) == self.lengths)
                and np.all((self.lengths > 0) & (self.lengths <= 10000))
                and np.all(self.slots == self.lengths.astype(np.int64) - 1)
                and np.all(self.nopts == 10) and np.all((self.golds >= 0) & (self.golds < self.nopts)),
                'Invalid native training offsets/slots/options/labels')
        require(len({row['sample_id'] for row in self.rows}) == n and all(
            row['index'] == i and row['split'] == 'train' and row['correct_index'] == int(self.golds[i])
            and row['n_options'] == int(self.nopts[i]) for i, row in enumerate(self.rows)),
            'Training labels do not match native arrays')

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, index):
        start, stop = int(self.token_offsets[index]), int(self.token_offsets[index + 1])
        return {'ids': self.tokens[start:stop].astype(np.int64).tolist(), 'slots': [int(self.slots[index])],
                'golds': [int(self.golds[index])], 'nopts': [int(self.nopts[index])],
                'task': self.rows[index]['domain'], 'ex_id': self.rows[index]['sample_id']}


def advance_progress(progress, epoch, batch_number, n_questions, n_tokens, *, n_train, batch_size):
    result = dict(progress)
    result['update'] += 1; result['questions_seen'] += n_questions; result['tokens_seen'] += n_tokens
    endpoint = batch_number + 1 == math.ceil(n_train / batch_size)
    result.update(epoch=epoch + 1 if endpoint else epoch, next_batch=0 if endpoint else batch_number + 1,
                  epoch_endpoint=endpoint)
    return result
