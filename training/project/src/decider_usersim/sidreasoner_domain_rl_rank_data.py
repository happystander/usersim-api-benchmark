"""Complete author training pools with real, GT-blind TIGER rank suffixes."""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from .amazon_natural_rerank import canonical, digest, input_hash, require, require_gt_free
from .sidreasoner_domain_rl_var_k_data import (FILES, TRAIN_COUNTS, K_VALUES, candidate_k, replacement_slot, rows, atomic, TrainingDataset as OriginalTrainingDataset)
from .sidreasoner_rank_training_rerank import (RANK_SUFFIX, PROMPT_VARIANT, pack_rank_training_query, unchanged_record)
from .sidreasoner_tiger_candidate_score import RANK_SIGNAL_SOURCE, SCORE_SCHEMA, candidate_ranks
from .sidreasoner_var_k_rerank import groups_from_catalog

SCHEMA = 'sidreasoner_domain_rl_rank_native_v5'
RANK_SEMANTICS = 'within_final_candidate_pool_by_true_tiger_full_sequence_loglikelihood'


def write_training_cache(original, queries, catalog, scored_rows, tokenizer, out, *, score_evidence, source_evidence=None):
    original = original if isinstance(original, OriginalTrainingDataset) else OriginalTrainingDataset(original)
    queries, scored_rows = list(queries), list(scored_rows)
    require(len(original) == len(queries) == len(scored_rows), 'Rank cache must preserve every original training row')
    records = list(rows(original.directory / FILES['records']))
    require(len(records) == len(original), 'Original native records changed')
    groups = groups_from_catalog(catalog)
    out = Path(out).resolve(); require(not out.exists(), 'Refuse overwriting rank training cache')
    out.mkdir(parents=True)
    offsets, lengths, slots, nopts, golds = [0], [], [], [], []
    target_ranks, injected_target_ranks = Counter(), Counter()
    with (out / FILES['tokens']).open('xb') as tokens, (out / FILES['records']).open('wb') as record_file, (out / FILES['labels']).open('wb') as label_file:
        for index, (query, source_record, score, old_label) in enumerate(zip(queries, records, scored_rows, original.rows)):
            baseline_native, native, record = pack_rank_training_query(query, source_record, score, groups, tokenizer)
            old = original[index]
            require(baseline_native == {key: old[key] for key in ('ids', 'slots', 'nopts')}, 'Original prompt token reconstruction differs')
            label = deepcopy(old_label); label['student_input_sha256'] = record['input_ids_sha256']
            label['target_tiger_rank'] = record['prompt_tiger_ranks'][label['correct_index']]
            tokens.write(np.asarray(native['ids'], dtype='<u4').tobytes())
            record_file.write(canonical(record) + b'\n'); label_file.write(canonical(label) + b'\n')
            offsets.append(offsets[-1] + len(native['ids'])); lengths.append(len(native['ids']))
            slots.append(native['slots'][0]); nopts.append(native['nopts'][0]); golds.append(label['correct_index'])
            target_ranks[label['target_tiger_rank']] += 1
            if label['gt_injected']: injected_target_ranks[label['target_tiger_rank']] += 1
    for key, values, dtype in (('token_offsets', offsets, '<u8'), ('lengths', lengths, '<u4'), ('slots', slots, '<i4'), ('nopts', nopts, '<u2'), ('golds', golds, '<i2')):
        np.save(out / FILES[key], np.asarray(values, dtype=dtype), allow_pickle=False)
    for key in ('nopts', 'golds'):
        require(np.array_equal(np.load(out / FILES[key], allow_pickle=False), getattr(original, key)), 'Original K or option gold changed')
    m = deepcopy(original.manifest)
    m.update(schema=SCHEMA, rendered_retrieval_ranks=True, rendered_retrieval_scores=False,
        rendered_insertion_flags=False, rank_hint_template=RANK_SUFFIX, prompt_variant=PROMPT_VARIANT,
        rank_signal_source=RANK_SIGNAL_SOURCE, candidate_rank_semantics=RANK_SEMANTICS,
        rank_signal_gt_blind=True, candidate_pool_shuffle_unchanged=True, candidate_k_fixed_across_epochs=True,
        source_original_manifest_sha256=digest(original.directory / 'manifest.json'),
        source_original_complete_sha256=digest(original.directory / 'COMPLETE'),
        source_score_manifest_sha256=score_evidence['score_manifest_sha256'],
        source_score_complete_sha256=score_evidence['score_complete_sha256'],
        source_score_predictions_sha256=score_evidence['score_predictions_sha256'],
        source_tiger_checkpoint_complete_sha256=score_evidence['checkpoint_complete_sha256'],
        score_evidence_sha256=score_evidence, rank_source_sha256=source_evidence or {},
        original_pools_histories_shuffle_gold_preserved=True, paired_original_prompt_tokens_verified=True,
        target_tiger_rank_counts={str(k): v for k, v in sorted(target_ranks.items())},
        injected_target_tiger_rank_counts={str(k): v for k, v in sorted(injected_target_ranks.items())},
        candidate_score_semantics='candidate_scores retains original slot diagnostics; candidate_tiger_scores contains recomputed real likelihoods; neither rendered',
        files={key: {'file': name, 'bytes': (out / name).stat().st_size, 'sha256': digest(out / name)} for key, name in FILES.items()})
    atomic(out / 'manifest.json', m)
    atomic(out / 'COMPLETE', {'status':'PASS', 'manifest_sha256':digest(out / 'manifest.json'),
        'files_sha256':{name:m['files'][key]['sha256'] for key,name in FILES.items()}})
    TrainingDataset(out)
    return m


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
                and m['validation_test_rows_used'] is False and set(m['files']) == set(FILES)
                and m.get('rendered_retrieval_ranks') is True and m.get('rendered_retrieval_scores') is False
                and m.get('rank_hint_template') == RANK_SUFFIX
                and m.get('rank_signal_source') == RANK_SIGNAL_SOURCE
                and m.get('candidate_rank_semantics') == RANK_SEMANTICS
                and m.get('rank_signal_gt_blind') is True
                and m.get('candidate_pool_shuffle_unchanged') is True,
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
            require(record.get('prompt_variant') == PROMPT_VARIANT
                    and record.get('candidate_tiger_ranks') == candidate_ranks(record['candidate_item_ids'], record.get('candidate_tiger_scores', []))
                    and record.get('prompt_tiger_ranks') == [dict(zip(record['candidate_item_ids'], record['candidate_tiger_ranks']))[sid]
                                                          for sid in record['prompt_candidate_item_ids']]
                    and label['target_tiger_rank'] == record['prompt_tiger_ranks'][int(self.golds[index])],
                    'Real likelihood rank or option-to-rank mapping changed')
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
