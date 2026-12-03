"""A separate sealed fourth epoch: every existing author-train row has no ranks.

Native inputs are copied from the original sealed no-hint cache.  Labels and
real TIGER likelihoods come from the completed ABC cache; none are rendered.
The original three-epoch curriculum schema is deliberately not reused.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np

from .amazon_natural_rerank import canonical, digest, input_hash, require, require_gt_free
from .sidreasoner_domain_rl_var_k_data import FILES, TRAIN_COUNTS, atomic, rows
from .sidreasoner_rank_curriculum_data import (
    CURRICULUM_FIELDS, TrainingDataset as ParentTrainingDataset,
    _rows_hash, stable_labels, stable_record,
)
from .sidreasoner_rank_training_rerank import unchanged_record
from .sidreasoner_tiger_candidate_score import candidate_ranks

SCHEMA = 'sidreasoner_tiger_prior_c_extension_train_v1'
PROMPT_VARIANT = 'tiger_prior_c_extension_v1'
REVISION = 'full_author_epoch4_all_C_v1'
EPOCH = 4
RATIOS = {'A': 0., 'B': 0., 'C': 1.}


def nohint_stable_record(record):
    """Drop only pre-existing rank-only diagnostics and prompt-bound fields."""
    return unchanged_record({k: v for k, v in record.items() if k not in CURRICULUM_FIELDS})


def nohint_stable_label(label):
    return {k: v for k, v in stable_labels(label).items() if k != 'target_tiger_rank'}


def write_cache(parent, nohint, out, *, eval_sample_ids, evaluation_evidence,
                source_sha256=None):
    """Build without retokenizing, selecting rows, reshuffling, or reading GT in rendering."""
    out = Path(out).resolve()
    require(not out.exists(), 'Refuse overwriting an extension cache')
    n = len(parent)
    require(n > 0 and n == len(nohint) and parent.manifest['curriculum_epoch'] == 3,
            'Extension requires the complete parent third epoch and no-hint source')
    require(parent.manifest['source_nohint_native_manifest_sha256'] == digest(nohint.directory / 'manifest.json')
            and parent.manifest['source_nohint_native_complete_sha256'] == digest(nohint.directory / 'COMPLETE')
            and parent.manifest['tokenizer_files_sha256'] == nohint.manifest['tokenizer_files_sha256'],
            'Parent no-hint source or tokenizer provenance changed')
    require(evaluation_evidence and set(eval_sample_ids) == {'validation', 'test'},
            'Explicit validation and test overlap evidence is required')
    identities = [r['sample_id'] for r in parent.records]
    require(len(set(identities)) == n, 'Duplicate parent identities')
    overlaps = {split: len(set(identities).intersection(ids)) for split, ids in eval_sample_ids.items()}
    require(not any(overlaps.values()), 'Evaluation sample identities overlap training')
    require(np.array_equal(parent.nopts, nohint.nopts) and np.array_equal(parent.golds, nohint.golds),
            'Parent and no-hint K or golds differ')
    baseline_records = list(rows(nohint.directory / 'records.jsonl'))
    require(len(baseline_records) == n, 'No-hint record coverage changed')
    changed_records, changed_labels = [], []
    for index, (record, label, baseline, old_label) in enumerate(
            zip(parent.records, parent.rows, baseline_records, nohint.rows)):
        require(record['sample_id'] == baseline['sample_id'] == label['sample_id'] == old_label['sample_id']
                and record['index'] == baseline['index'] == index,
                'No-hint source identity/order changed')
        require(nohint_stable_record(record) == nohint_stable_record(baseline)
                and nohint_stable_label(label) == nohint_stable_label(old_label),
                'No-hint candidate pool, shuffle, history or supervision differs')
        k = int(parent.nopts[index])
        metadata = dict(rank_hint_mode='C', rank_hint_mask=[False] * k,
                        curriculum_epoch=EPOCH, rank_hint_seed=parent.manifest['rank_hint_seed'])
        changed = deepcopy(record)
        changed.update(metadata, sequence_length=int(nohint.lengths[index]),
                       input_ids_sha256=baseline['input_ids_sha256'], prompt_variant=PROMPT_VARIANT)
        new_label = deepcopy(label)
        new_label.update(metadata, student_input_sha256=changed['input_ids_sha256'])
        require(stable_record(changed) == stable_record(record)
                and stable_labels(new_label) == stable_labels(label),
                'Extension changed non-prompt parent fields')
        require_gt_free(changed)
        changed_records.append(changed); changed_labels.append(new_label)
    out.mkdir(parents=True)
    # Independent copies avoid linking mutable output to any frozen source.
    for key, name in FILES.items():
        if key not in ('records', 'labels'):
            shutil.copyfile(nohint.directory / name, out / name)
    for key, values in (('records', changed_records), ('labels', changed_labels)):
        with (out / FILES[key]).open('xb') as stream:
            for value in values: stream.write(canonical(value) + b'\n')
    m = deepcopy(parent.manifest)
    m.update(schema=SCHEMA, prompt_variant=PROMPT_VARIANT, extension_revision=REVISION,
        curriculum_epoch=EPOCH, rank_hint_variant='C', rank_hint_mode='C',
        curriculum_ratios=RATIOS, mode_counts={'A': 0, 'B': 0, 'C': n},
        visible_rank_counts={'A': 0, 'B': 0, 'C': 0},
        option_counts_by_mode={'A': 0, 'B': 0, 'C': int(np.asarray(nohint.nopts).sum())},
        mode_assignment='all_C_no_ranking_tags_for_every_author_train_row',
        partial_rank_policy='not_used_all_rank_masks_false',
        rendered_retrieval_ranks=False, rendered_retrieval_scores=False,
        rendered_insertion_flags=False, fixed_eval_masks_across_checkpoints=False,
        source_parent_curriculum_manifest_sha256=digest(parent.directory / 'manifest.json'),
        source_parent_curriculum_complete_sha256=digest(parent.directory / 'COMPLETE'),
        extension_source_sha256=source_sha256 or {},
        extension_evaluation_evidence=evaluation_evidence,
        extension_eval_overlap_counts=overlaps,
        parent_record_fields_sha256=_rows_hash(parent.records, stable_record),
        parent_label_fields_sha256=_rows_hash(parent.rows, stable_labels),
        source_nohint_tokens_sha256=digest(nohint.directory / FILES['tokens']),
        a_native_ids_bitexact_to_source=False, c_native_ids_bitexact_to_source=True,
        original_pools_histories_shuffle_gold_preserved=True,
        training_sample_id_order_sha256=_rows_hash(identities, lambda value: value),
        labels_rendered=False,
        files={key: {'file': name, 'bytes': (out / name).stat().st_size,
                     'sha256': digest(out / name)} for key, name in FILES.items()})
    atomic(out / 'manifest.json', m)
    atomic(out / 'COMPLETE', {'status': 'PASS', 'manifest_sha256': digest(out / 'manifest.json'),
        'files_sha256': {name: m['files'][key]['sha256'] for key, name in FILES.items()}})
    TrainingDataset(out)
    return m


class TrainingDataset:
    """Strict extension loader; a fourth epoch never impersonates ABC epoch 3."""
    def __init__(self, directory, *, full_hashes=True):
        self.directory = Path(directory).resolve()
        m = self.manifest = json.loads((self.directory / 'manifest.json').read_text())
        seal = json.loads((self.directory / 'COMPLETE').read_text())
        require(m.get('schema') == SCHEMA and m.get('extension_revision') == REVISION
            and m['status'] == seal['status'] == 'PASS'
            and seal['manifest_sha256'] == digest(self.directory / 'manifest.json')
            and m['split'] == 'train' and m['domain'] in TRAIN_COUNTS
            and m['curriculum_epoch'] == EPOCH and m['curriculum_ratios'] == RATIOS
            and m['prompt_variant'] == PROMPT_VARIANT
            and m['rank_hint_mode'] == m['rank_hint_variant'] == 'C'
            and m['rendered_retrieval_ranks'] is False and m['rendered_retrieval_scores'] is False
            and m['rendered_insertion_flags'] is False and m['labels_rendered'] is False
            and m['rank_hint_gt_blind'] is True and m['mask_does_not_use_gt_or_injected'] is True
            and m['c_native_ids_bitexact_to_source'] is True
            and m['original_pools_histories_shuffle_gold_preserved'] is True
            and m['validation_test_rows_used'] is False
            and m['injected_sample_weight'] == .1 and m['natural_sample_weight'] == 1.
            and m['extension_eval_overlap_counts'] == {'validation': 0, 'test': 0}
            and set(m['files']) == set(FILES), 'Invalid all-C extension cache or seal')
        for key, name in FILES.items():
            spec = m['files'][key]; path = (self.directory / spec['file']).resolve()
            require(spec['file'] == name and path.is_relative_to(self.directory)
                and path.stat().st_size == spec['bytes']
                and seal['files_sha256'][name] == spec['sha256']
                and (not full_hashes or digest(path) == spec['sha256']),
                'Extension file hash, path or size changed')
            if key not in ('tokens', 'records', 'labels'):
                setattr(self, key, np.load(path, mmap_mode='r', allow_pickle=False))
        self.tokens = np.memmap(self.directory / FILES['tokens'], dtype='<u4', mode='r')
        self.offsets = self.token_offsets
        self.records = list(rows(self.directory / FILES['records']))
        self.rows = list(rows(self.directory / FILES['labels']))
        n = m['n_questions']
        require(n > 0 and n == m['official_train_count'] == len(self.records) == len(self.rows)
            == len(self.lengths) == len(self.slots) == len(self.nopts) == len(self.golds)
            and len(self.token_offsets) == n + 1 and int(self.token_offsets[0]) == 0
            and int(self.token_offsets[-1]) == len(self.tokens)
            and np.all(np.diff(self.token_offsets) == self.lengths)
            and np.all((self.lengths > 0) & (self.lengths <= 10000))
            and np.all(self.slots == self.lengths.astype(np.int64) - 1)
            and m['files']['tokens']['sha256'] == m['source_nohint_tokens_sha256'],
            'All-C native inputs or full author coverage differ')
        require(_rows_hash(self.records, stable_record) == m['parent_record_fields_sha256']
                == m['unchanged_rank_record_fields_sha256']
            and _rows_hash(self.rows, stable_labels) == m['parent_label_fields_sha256']
                == m['unchanged_labels_sha256'], 'All-C parent fields or labels changed')
        identities = [r['sample_id'] for r in self.records]
        require(len(set(identities)) == n and _rows_hash(identities, lambda v: v)
                == m['training_sample_id_order_sha256'], 'All-C identity order changed')
        for i, (record, label) in enumerate(zip(self.records, self.rows)):
            require_gt_free(record)
            k = int(self.nopts[i]); gold = int(self.golds[i])
            start, stop = map(int, self.token_offsets[i:i + 2])
            require(record['sample_id'] == label['sample_id'] == f'{m["domain"]}:train:{i:08d}'
                and record['domain'] == label['domain'] == m['domain']
                and record['split'] == label['split'] == 'train'
                and record['index'] == label['index'] == i
                and record['prompt_variant'] == PROMPT_VARIANT
                and record['rank_hint_mode'] == 'C' and record['rank_hint_mask'] == [False] * k
                and record['curriculum_epoch'] == EPOCH
                and record['rank_hint_seed'] == m['rank_hint_seed']
                and all(record[field] == label[field] for field in CURRICULUM_FIELDS)
                and 8 <= k <= 14 and 0 <= gold < k
                and record['n_options'] == record['requested_k'] == label['n_options'] == k
                and label['correct_index'] == gold
                and record['sequence_length'] == stop - start
                and record['input_ids_sha256'] == label['student_input_sha256']
                    == input_hash(self.tokens[start:stop]), 'All-C mask, identity, label or tokens changed')
            require(len(record['candidate_item_ids']) == len(set(record['candidate_item_ids'])) == k
                and sorted(record['candidate_item_ids']) == sorted(record['prompt_candidate_item_ids'])
                and record['prompt_candidate_item_ids'][gold] == label['target_sid']
                and record['candidate_tiger_ranks'] == candidate_ranks(
                    record['candidate_item_ids'], record['candidate_tiger_scores'])
                and record['prompt_tiger_ranks'] == [dict(zip(record['candidate_item_ids'],
                    record['candidate_tiger_ranks']))[sid] for sid in record['prompt_candidate_item_ids']]
                and label['target_tiger_rank'] == record['prompt_tiger_ranks'][gold]
                and type(label['gt_injected']) is bool,
                'All-C pool, real TIGER likelihood or GT binding changed')
        require(m['mode_counts'] == {'A': 0, 'B': 0, 'C': n}
            and m['visible_rank_counts'] == {'A': 0, 'B': 0, 'C': 0}
            and m['option_counts_by_mode'] == {'A': 0, 'B': 0, 'C': int(np.asarray(self.nopts).sum())},
            'All-C coverage counts changed')

    def __len__(self): return len(self.lengths)

    def __getitem__(self, index):
        start, stop = map(int, self.token_offsets[index:index + 2])
        return {'ids': self.tokens[start:stop].astype(np.int64).tolist(),
            'slots': [int(self.slots[index])], 'golds': [int(self.golds[index])],
            'nopts': [int(self.nopts[index])], 'task': self.rows[index]['domain'],
            'ex_id': self.rows[index]['sample_id'], 'rank_hint_mode': 'C',
            'rank_hint_mask': [False] * int(self.nopts[index])}


def audit_prompt_texts(data, tokenizer):
    """Decode every native input to check that no rank/label annotation is present."""
    forbidden = ('TIGER retrieval rank:', 'gt_injected', 'target_sid',
                 'correct_index', 'replacement_slot_original_zero_based', 'candidate_tiger_scores')
    checked = 0
    for start in range(0, len(data), 128):
        batch = [data[i]['ids'] for i in range(start, min(start + 128, len(data)))]
        texts = tokenizer.batch_decode(batch, skip_special_tokens=False)
        for text in texts:
            require(not any(marker in text for marker in forbidden),
                    'Rank or supervision annotation found in all-C prompt text')
            checked += 1
    require(checked == len(data), 'Prompt text audit lost rows')
    return {'status': 'PASS', 'decoded_rows': checked, 'forbidden_markers': list(forbidden),
            'forbidden_marker_hits': 0, 'all_native_ids_bitexact_to_label_blind_source': True}
