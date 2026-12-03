"""Sealed, GT-blind rank-hint curriculum over the unchanged TIGER pools.

Mode assignment sees only sample IDs.  B masks use a separate hash stream for
each option and do not condition on whether any other rank is visible.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .amazon_natural_rerank import (NaturalRerankDataset, canonical, digest,
    input_hash, require, require_gt_free)
from .sidreasoner_domain_rl_var_k_data import FILES, TRAIN_COUNTS, atomic, rows
from .sidreasoner_rank_training_rerank import RANK_SUFFIX
from .sidreasoner_var_k_rerank import FixedOptions, QUESTION, groups_from_catalog, project_query

TRAIN_SCHEMA = 'sidreasoner_domain_rl_rank_curriculum_train_v1'
EVAL_SCHEMA = 'sidreasoner_domain_rl_rank_curriculum_eval_v1'
PROMPT_VARIANT = 'rank_hint_curriculum_v1'
DEFAULT_SEED = 20261018
MODES = ('A', 'B', 'C')
RATIOS = {1: {'A': .8, 'B': .1, 'C': .1},
          2: {'A': .4, 'B': .3, 'C': .3},
          3: {'A': 0., 'B': .3, 'C': .7}}
CURRICULUM_FIELDS = ('rank_hint_mode', 'rank_hint_mask', 'curriculum_epoch', 'rank_hint_seed')


def _salt(seed, stream, *parts):
    return hashlib.sha256('\0'.join(map(str, (seed, 'rank-hint-curriculum-v1', stream, *parts))).encode()).digest()


def mode_counts(n, epoch):
    """Exact largest-remainder counts; ties consistently use A, B, C order."""
    require(type(n) is int and n >= 0 and epoch in RATIOS, 'Invalid curriculum size or epoch')
    exact = {m: n * Fraction(str(RATIOS[epoch][m])) for m in MODES}
    counts = {m: int(exact[m]) for m in MODES}
    remainder_order = sorted(MODES, key=lambda m: (-(exact[m] - counts[m]), MODES.index(m)))
    for m in remainder_order[:n - sum(counts.values())]: counts[m] += 1
    require(sum(counts.values()) == n, 'Largest remainder lost rows')
    return counts


def assign_modes(sample_ids, epoch, seed=DEFAULT_SEED):
    """Sort a seeded hash of identities; input order and supervision are irrelevant."""
    sample_ids = list(sample_ids)
    require(len(set(sample_ids)) == len(sample_ids), 'Duplicate curriculum sample IDs')
    counts = mode_counts(len(sample_ids), epoch)
    ordered = sorted(sample_ids, key=lambda sid: (_salt(seed, 'mode', epoch, sid), sid))
    assigned = {}; start = 0
    for mode in MODES:
        for sid in ordered[start:start + counts[mode]]: assigned[sid] = mode
        start += counts[mode]
    return assigned


def rank_mask(mode, sample_id, k, *, epoch, seed=DEFAULT_SEED):
    require(mode in MODES and type(k) is int and k > 0 and type(epoch) is int
            and epoch in (0, 1, 2, 3), 'Invalid rank mask arguments')
    if mode == 'A': return [True] * k
    if mode == 'C': return [False] * k
    # One independent unbiased bit per option.  No rejection or resampling when
    # the result happens to be all visible or all hidden.
    return [bool(_salt(seed, 'mask', epoch, sample_id, position)[0] & 1)
            for position in range(k)]


def stable_record(record):
    changing = {'sequence_length', 'input_ids_sha256', 'prompt_variant', *CURRICULUM_FIELDS}
    return {key: value for key, value in record.items() if key not in changing}


def stable_labels(label):
    return {key: value for key, value in label.items()
            if key not in {'student_input_sha256', *CURRICULUM_FIELDS}}


def _rows_hash(values, transform):
    h = hashlib.sha256()
    for value in values: h.update(canonical(transform(value)) + b'\n')
    return h.hexdigest()


def pack_masked_query(query, ranked_record, groups, tokenizer, mask):
    """Re-render only the selected option suffixes, without taking any labels."""
    from decider.prompt import build, MAX_OPTIONS
    require_gt_free(query); require_gt_free(ranked_record)
    require(query == project_query(query), 'Only projected GT-free queries are accepted')
    k = ranked_record['n_options']
    require(query['sample_id'] == ranked_record['sample_id'] and len(mask) == k
            and all(type(bit) is bool for bit in mask), 'Invalid option mask')
    ranks = ranked_record['prompt_tiger_ranks'] if 'prompt_tiger_ranks' in ranked_record else ranked_record['prompt_original_ranks']
    require(sorted(ranks) == list(range(1, k + 1)), 'Ranks must cover the unchanged candidate pool')
    options = []
    for sid, rank, visible in zip(ranked_record['prompt_candidate_item_ids'], ranks, mask):
        text = f'SID {sid} | Catalog items: ' + json.dumps(
            [{'item_id': item['item_id'], 'title': item['title']} for item in groups[sid]], ensure_ascii=False)
        if visible: text += RANK_SUFFIX.format(rank=rank, k=k)
        options.append(text)
    lines = [f'{i+1}. Item {item} | SID {sid} | Title: {json.dumps(title, ensure_ascii=False)}'
        for i, (item, sid, title) in enumerate(zip(query['history_item_ids'], query['history_sids'], query['history_item_titles']))]
    packed = build(SimpleNamespace(context='Amazon user interaction history, oldest to newest.\n' + '\n'.join(lines),
        qs=[SimpleNamespace(text=QUESTION, options=options, gold=None)]), tokenizer,
        rng=FixedOptions(), max_options=MAX_OPTIONS, max_ctx_tokens=2**31-1, layout='state_first', chat=None)
    require(packed['golds'] == [-1] and packed['perms'] == [list(range(k))]
            and packed['slots'] == [len(packed['ids']) - 1] and packed['nopts'] == [k]
            and len(packed['ids']) <= 10000, 'Curriculum changed native option encoding or exceeded budget')
    return {key: packed[key] for key in ('ids', 'slots', 'nopts')}


def _native(item): return {key: item[key] for key in ('ids', 'slots', 'nopts')}


def write_cache(ranked, nohint, queries, catalog, tokenizer, out, *, epoch=0, mode=None,
                seed=DEFAULT_SEED, source_sha256=None):
    """Build one full-coverage train epoch or one fixed natural eval variant."""
    training = mode is None
    require((epoch in RATIOS if training else epoch == 0 and mode in MODES), 'Invalid curriculum cache selection')
    out = Path(out).resolve(); require(not out.exists(), 'Refuse overwriting a curriculum cache')
    queries = list(queries)
    ranked_records = list(rows(ranked.directory / 'records.jsonl'))
    baseline_records = list(rows(nohint.directory / 'records.jsonl'))
    n = len(ranked)
    require(n > 0 and len(nohint) == len(queries) == len(ranked_records) == len(baseline_records) == n,
            'Curriculum must retain every original row exactly once')
    groups = groups_from_catalog(catalog)
    require(ranked.manifest['tokenizer_files_sha256'] == nohint.manifest['tokenizer_files_sha256'], 'Tokenizer provenance differs')
    assigned = assign_modes([r['sample_id'] for r in ranked_records], epoch, seed) if training else None
    counts = Counter(); visible_counts = Counter(); visible_option_counts = Counter()
    names = dict(FILES) if training else {key: value for key, value in FILES.items() if key not in ('golds', 'labels')}
    arrays = {'token_offsets': [0], 'lengths': [], 'slots': [], 'nopts': []}
    if training: arrays['golds'] = []
    out.mkdir(parents=True)
    labels_file = (out / names['labels']).open('wb') if training else None
    try:
        with (out / names['tokens']).open('wb') as token_file, (out / names['records']).open('wb') as record_file:
            for index, (query, record, original_record) in enumerate(zip(queries, ranked_records, baseline_records)):
                require_gt_free(query)
                require(query == project_query(query), 'Only projected GT-free queries are accepted')
                require(query['sample_id'] == record['sample_id'] == original_record['sample_id'], 'Author query ordering changed')
                require(record['prompt_candidate_item_ids'] == original_record['prompt_candidate_item_ids']
                        and record['candidate_item_ids'] == original_record['candidate_item_ids']
                        and record['index'] == original_record['index'] == index,
                        'Ranked and no-hint candidate pools or option orders differ')
                selected = assigned[record['sample_id']] if training else mode
                k = record['n_options']; mask = rank_mask(selected, record['sample_id'], k, epoch=epoch, seed=seed)
                if selected == 'A': native = _native(ranked[index])
                elif selected == 'C': native = _native(nohint[index])
                else: native = pack_masked_query(query, record, groups, tokenizer, mask)
                require(native['nopts'] == [k] and native['slots'] == [len(native['ids']) - 1], 'Masked encoding changed pool size')
                metadata = dict(rank_hint_mode=selected, rank_hint_mask=mask, curriculum_epoch=epoch, rank_hint_seed=seed)
                changed = deepcopy(record)
                changed.update(metadata, sequence_length=len(native['ids']), input_ids_sha256=input_hash(native['ids']), prompt_variant=PROMPT_VARIANT)
                require(stable_record(changed) == stable_record(record), 'Curriculum changed non-prompt source fields')
                require_gt_free(changed)
                token_file.write(np.asarray(native['ids'], dtype='<u4').tobytes()); record_file.write(canonical(changed) + b'\n')
                arrays['token_offsets'].append(arrays['token_offsets'][-1] + len(native['ids']))
                arrays['lengths'].append(len(native['ids'])); arrays['slots'].append(native['slots'][0]); arrays['nopts'].append(k)
                counts[selected] += 1; visible_counts[selected] += sum(mask); visible_option_counts[selected] += k
                if training:
                    label = deepcopy(ranked.rows[index]); require(label['sample_id'] == record['sample_id'], 'Label identity changed')
                    label.update(metadata, student_input_sha256=changed['input_ids_sha256'])
                    require(stable_labels(label) == stable_labels(ranked.rows[index]), 'Curriculum changed training supervision')
                    labels_file.write(canonical(label) + b'\n'); arrays['golds'].append(label['correct_index'])
    finally:
        if labels_file: labels_file.close()
    for key, values in arrays.items():
        dtype = {'token_offsets': '<u8', 'lengths': '<u4', 'slots': '<i4', 'nopts': '<u2', 'golds': '<i2'}[key]
        np.save(out / names[key], np.asarray(values, dtype=dtype), allow_pickle=False)
    m = deepcopy(ranked.manifest)
    m.update(schema=TRAIN_SCHEMA if training else EVAL_SCHEMA, prompt_variant=PROMPT_VARIANT,
        curriculum_epoch=epoch, rank_hint_seed=seed, rank_hint_variant='curriculum_mixture' if training else mode,
        rank_hint_mode='curriculum_mixture' if training else mode, rank_hint_gt_blind=True,
        curriculum_ratios=RATIOS[epoch] if training else {m: float(m == mode) for m in MODES},
        mode_counts={m: counts[m] for m in MODES},
        visible_rank_counts={m: visible_counts[m] for m in MODES},
        option_counts_by_mode={m: visible_option_counts[m] for m in MODES},
        mode_assignment='exact_largest_remainder_seeded_sample_id_hash_order',
        partial_rank_policy='independent_bernoulli_0p5_per_prompt_option_allow_all_or_none',
        mask_does_not_use_gt_or_injected=True, fixed_eval_masks_across_checkpoints=not training,
        rendered_retrieval_ranks=mode != 'C', rendered_retrieval_scores=False,
        source_rank_native_manifest_sha256=digest(ranked.directory / 'manifest.json'),
        source_rank_native_complete_sha256=digest(ranked.directory / 'COMPLETE'),
        source_nohint_native_manifest_sha256=digest(nohint.directory / 'manifest.json'),
        source_nohint_native_complete_sha256=digest(nohint.directory / 'COMPLETE'),
        unchanged_rank_record_fields_sha256=_rows_hash(ranked_records, stable_record),
        source_sha256=source_sha256 or {}, curriculum_source_sha256=source_sha256 or {},
        a_native_ids_bitexact_to_source=True, c_native_ids_bitexact_to_source=True,
        original_pools_histories_shuffle_gold_preserved=True,
        files={key: {'file': name, 'bytes': (out / name).stat().st_size, 'sha256': digest(out / name)} for key, name in names.items()})
    if training:
        m.update(injected_sample_weight=.1, natural_sample_weight=1.,
            unchanged_labels_sha256=_rows_hash(ranked.rows, stable_labels))
        require(m['mode_counts'] == mode_counts(n, epoch), 'Exact training mode coverage changed')
        require(np.array_equal(arrays['golds'], ranked.golds) and np.array_equal(arrays['nopts'], ranked.nopts), 'Training gold/K arrays changed')
    else:
        m.update(baseline_native_manifest_sha256=digest(nohint.directory / 'manifest.json'),
            baseline_complete_sha256=digest(nohint.directory / 'COMPLETE'))
        require_gt_free(m)
    atomic(out / 'manifest.json', m)
    atomic(out / 'COMPLETE', {'status': 'PASS', 'manifest_sha256': digest(out / 'manifest.json'),
        'files_sha256': {name: m['files'][key]['sha256'] for key, name in names.items()}})
    (TrainingDataset if training else RankCurriculumDataset)(out)
    return m


def _load(dataset, directory, *, training, verify_hashes):
    dataset.directory = Path(directory).resolve()
    m = dataset.manifest = json.loads((dataset.directory / 'manifest.json').read_text())
    seal = json.loads((dataset.directory / 'COMPLETE').read_text())
    names = dict(FILES) if training else {key: value for key, value in FILES.items() if key not in ('golds', 'labels')}
    require(m.get('schema') == (TRAIN_SCHEMA if training else EVAL_SCHEMA)
        and m.get('status') == seal.get('status') == 'PASS'
        and seal['manifest_sha256'] == digest(dataset.directory / 'manifest.json')
        and m.get('prompt_variant') == PROMPT_VARIANT and set(m['files']) == set(names)
        and m.get('rank_hint_gt_blind') is True and m.get('mask_does_not_use_gt_or_injected') is True
        and m.get('partial_rank_policy') == 'independent_bernoulli_0p5_per_prompt_option_allow_all_or_none'
        and m.get('a_native_ids_bitexact_to_source') is True and m.get('c_native_ids_bitexact_to_source') is True,
        'Invalid curriculum cache seal or provenance')
    paths = {}
    for key, name in names.items():
        spec = m['files'][key]; path = (dataset.directory / spec['file']).resolve()
        require(spec['file'] == name and path.is_relative_to(dataset.directory) and path.stat().st_size == spec['bytes']
            and seal['files_sha256'][name] == spec['sha256']
            and (not verify_hashes or digest(path) == spec['sha256']), 'Curriculum file hash, path or size changed')
        paths[key] = path
    dataset.records = list(rows(paths['records']))
    dataset.rows = list(rows(paths['labels'])) if training else dataset.records
    for key in names:
        if key not in ('tokens', 'records', 'labels'): setattr(dataset, key, np.load(paths[key], mmap_mode='r', allow_pickle=False))
    dataset.offsets = dataset.token_offsets
    dataset.tokens = np.memmap(paths['tokens'], dtype='<u4', mode='r')
    n = m['n_questions']; epoch = m['curriculum_epoch']
    require(n > 0 and len(dataset.records) == len(dataset.rows) == len(dataset.lengths) == len(dataset.slots) == len(dataset.nopts) == n
        and len(dataset.token_offsets) == n + 1 and int(dataset.token_offsets[0]) == 0
        and int(dataset.token_offsets[-1]) == len(dataset.tokens)
        and np.all(np.diff(dataset.token_offsets) == dataset.lengths)
        and np.all((dataset.lengths > 0) & (dataset.lengths <= 10000))
        and np.all(dataset.slots == dataset.lengths.astype(np.int64) - 1), 'Invalid curriculum offsets or coverage')
    require(len({record['sample_id'] for record in dataset.records}) == n, 'Duplicate curriculum query identities')
    require(_rows_hash(dataset.records, stable_record) == m['unchanged_rank_record_fields_sha256'], 'Unchanged candidate/history fields differ')
    if training:
        require(m['split'] == 'train' and epoch in RATIOS and m['curriculum_ratios'] == RATIOS[epoch]
                and m['n_questions'] == m['official_train_count'] and m.get('injected_sample_weight') == .1
                and m.get('natural_sample_weight') == 1. and len(dataset.golds) == n
                and _rows_hash(dataset.rows, stable_labels) == m['unchanged_labels_sha256'], 'Training curriculum or labels changed')
        expected_modes = assign_modes([r['sample_id'] for r in dataset.records], epoch, m['rank_hint_seed'])
    else:
        require_gt_free(m)
        require(epoch == 0 and m['rank_hint_variant'] in MODES and m['rank_hint_mode'] == m['rank_hint_variant']
                and m['split'] in ('validation', 'test'), 'Invalid fixed eval variant')
        expected_modes = {r['sample_id']: m['rank_hint_variant'] for r in dataset.records}
    observed = Counter(); visible = Counter(); options = Counter()
    for index, record in enumerate(dataset.records):
        require_gt_free(record)
        sid = record['sample_id']; selected = expected_modes[sid]; k = int(dataset.nopts[index])
        expected_mask = rank_mask(selected, sid, k, epoch=epoch, seed=m['rank_hint_seed'])
        require(record['rank_hint_mode'] == selected and record['rank_hint_mask'] == expected_mask
                and record['curriculum_epoch'] == epoch and record['rank_hint_seed'] == m['rank_hint_seed']
                and record['prompt_variant'] == PROMPT_VARIANT and record['index'] == index
                and record['n_options'] == record['requested_k'] == k
                and 8 <= k <= 14 and (training or k == 10), 'Deterministic rank mask, option mapping or identity changed')
        start, stop = map(int, dataset.token_offsets[index:index + 2])
        require(record['sequence_length'] == stop-start and record['input_ids_sha256'] == input_hash(dataset.tokens[start:stop])
                and len(set(record['candidate_item_ids'])) == k
                and sorted(record['candidate_item_ids']) == sorted(record['prompt_candidate_item_ids'])
                and record['history_start_index'] == 0 and record['history_kept_count'] == record['history_available_count'] <= 10,
                'Native token, candidate pool or history changed')
        ranks = record['prompt_tiger_ranks'] if 'prompt_tiger_ranks' in record else record['prompt_original_ranks']
        require(sorted(ranks) == list(range(1, k + 1)), 'Invalid true candidate ranks')
        if training:
            label = dataset.rows[index]
            require(label['sample_id'] == sid and label['correct_index'] == int(dataset.golds[index])
                    and 0 <= label['correct_index'] < k and label['n_options'] == k
                    and record['prompt_candidate_item_ids'][label['correct_index']] == label['target_sid']
                    and label['student_input_sha256'] == record['input_ids_sha256']
                    and all(label[field] == record[field] for field in CURRICULUM_FIELDS)
                    and type(label['gt_injected']) is bool, 'Curriculum gold/label binding changed')
        observed[selected] += 1; visible[selected] += sum(expected_mask); options[selected] += k
    require(m['mode_counts'] == {mode: observed[mode] for mode in MODES}
        and m['visible_rank_counts'] == {mode: visible[mode] for mode in MODES}
        and m['option_counts_by_mode'] == {mode: options[mode] for mode in MODES}, 'Curriculum mask/count manifest mismatch')
    if training: require(m['mode_counts'] == mode_counts(n, epoch), 'Curriculum exact largest-remainder counts changed')


class TrainingDataset:
    def __init__(self, directory, *, full_hashes=True): _load(self, directory, training=True, verify_hashes=full_hashes)
    def __len__(self): return len(self.lengths)
    def __getitem__(self, index):
        start, stop = int(self.token_offsets[index]), int(self.token_offsets[index + 1]); label = self.rows[index]
        return {'ids': self.tokens[start:stop].astype(np.int64).tolist(), 'slots': [int(self.slots[index])],
            'golds': [int(self.golds[index])], 'nopts': [int(self.nopts[index])],
            'task': label['domain'], 'ex_id': label['sample_id'],
            'rank_hint_mode': label['rank_hint_mode'], 'rank_hint_mask': label['rank_hint_mask']}


class RankCurriculumDataset(NaturalRerankDataset):
    def __init__(self, directory, *, verify_hashes=True): _load(self, directory, training=False, verify_hashes=verify_hashes)
