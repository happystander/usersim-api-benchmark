"""Paired, GT-blind natural Top-10 prompts with true TIGER retrieval ranks.

This is an inference-only prompt ablation. Author history, candidate aliases,
pool, scores and shuffled option order are checked against the frozen baseline
cache before the sole text change is made: one retrieval-rank suffix per option.
No supervision file is opened by this module.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .amazon_natural_rerank import (
    FILES, NaturalRerankDataset, canonical, digest, input_hash, require,
    require_gt_free,
)
from .sidreasoner_rerank import (
    FixedOptions, QUESTION, groups_from_catalog, pack_sid_query, project_query,
)

SCHEMA = 'sidreasoner_rank_hint_native_v1'
PROMPT_VARIANT = 'rank_hint_v1'
RANK_SUFFIX = ' | TIGER retrieval rank: {rank} of 10'
SOURCE_FILES = (
    'src/decider_usersim/sidreasoner_rank_hint.py',
    'src/decider_usersim/sidreasoner_rerank.py',
    'src/decider_usersim/amazon_natural_rerank.py',
    'scripts/build_sidreasoner_rank_hint_cache.py',
    'vendor/decider/decider/prompt.py',
)


def unchanged_record(row):
    """Fields that must match byte-for-byte across the paired prompt variants."""
    return {key: value for key, value in row.items()
            if key not in ('sequence_length', 'input_ids_sha256', 'prompt_variant')}


def unchanged_records_digest(rows):
    h = hashlib.sha256()
    for row in rows:
        h.update(canonical(unchanged_record(row)) + b'\n')
    return h.hexdigest()


def pack_rank_hint(query, baseline_record, groups, tokenizer):
    """Return the original reconstruction and suffix-only rank-hint variant."""
    from decider.prompt import build, MAX_OPTIONS
    require_gt_free(query)
    require(query == project_query(query), 'Unexpected author query fields')
    require_gt_free(baseline_record)
    require(baseline_record.get('n_options') == baseline_record.get('requested_k') == 10,
            'Rank-hint experiment requires the unchanged natural Top-10 pool')
    ranking = {key: baseline_record[key] for key in ('sample_id', 'domain', 'user_id')}
    ranking.update(candidate_sids=baseline_record['candidate_item_ids'],
                   candidate_scores=baseline_record['candidate_scores'],
                   candidate_item_groups=baseline_record['candidate_sid_item_groups'])
    original_native, original_record = pack_sid_query(
        query, ranking, groups, tokenizer, seed=baseline_record['permutation_seed'])
    original_record['index'] = baseline_record['index']
    require(original_record == baseline_record,
            'Author history, pool, aliases, shuffle, tokenizer or original rendering changed')
    options = []
    for sid, rank in zip(baseline_record['prompt_candidate_item_ids'],
                         baseline_record['prompt_original_ranks']):
        require(baseline_record['candidate_item_ids'][rank - 1] == sid,
                'Hint is not the true original TIGER retrieval rank')
        text = f'SID {sid} | Catalog items: ' + json.dumps(
            [{'item_id': item['item_id'], 'title': item['title']} for item in groups[sid]],
            ensure_ascii=False)
        options.append(text + RANK_SUFFIX.format(rank=rank))
    lines = [f'{i+1}. Item {item} | SID {sid} | Title: {json.dumps(title, ensure_ascii=False)}'
             for i, (item, sid, title) in enumerate(zip(query['history_item_ids'],
                 query['history_sids'], query['history_item_titles']))]
    context = 'Amazon user interaction history, oldest to newest.\n' + '\n'.join(lines)
    packed = build(SimpleNamespace(context=context, qs=[SimpleNamespace(
        text=QUESTION, options=options, gold=None)]), tokenizer, rng=FixedOptions(),
        max_options=MAX_OPTIONS, max_ctx_tokens=2**31-1, layout='state_first', chat=None)
    require(packed['golds'] == [-1] and packed['perms'] == [list(range(10))]
            and packed['slots'] == [len(packed['ids']) - 1] and packed['nopts'] == [10],
            'Rank hint changed canonical single-slot choice encoding')
    require(len(packed['ids']) <= 10000,
            'Full history plus rank hints exceeds 10000 tokens; refusing truncation')
    native = {key: packed[key] for key in ('ids', 'slots', 'nopts')}
    record = deepcopy(baseline_record)
    record.update(sequence_length=len(native['ids']), input_ids_sha256=input_hash(native['ids']),
                  prompt_variant=PROMPT_VARIANT)
    require(unchanged_record(record) == unchanged_record(baseline_record),
            'Rank hint modified fields outside the intended prompt variant')
    require_gt_free(native); require_gt_free(record)
    return original_native, native, record


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(canonical(value) + b'\n')
    temporary.replace(path)


def write_rank_hint_cache(baseline, queries, catalog, tokenizer, out, *, domain=None,
                          author_evidence=None, tokenizer_pins=None, source_sha256=None):
    """Write six native files, retaining labels exclusively in the old directory."""
    baseline = baseline if isinstance(baseline, NaturalRerankDataset) else NaturalRerankDataset(baseline)
    require(not isinstance(baseline, RankHintDataset), 'A rank-hint cache cannot be its own baseline')
    out = Path(out).resolve()
    require(not out.exists(), 'Refuse to overwrite a rank-hint cache')
    query_rows = list(queries)
    require(len(query_rows) == len(baseline) and len(baseline) > 0,
            'Rank-hint inputs must cover every original query exactly once')
    if domain is None:
        domain = baseline.rows[0]['domain']
    require(all(row['domain'] == domain for row in baseline.rows), 'Mixed baseline domains')
    groups = groups_from_catalog(catalog)
    if tokenizer_pins is not None:
        require(tokenizer_pins == baseline.manifest['tokenizer_files_sha256'],
                'Rank-hint tokenizer differs from the original cache tokenizer')
    out.mkdir(parents=True)
    names = {'tokens': 'tokens.bin', 'records': 'records.jsonl',
             **{key: key + '.npy' for key in ('token_offsets', 'lengths', 'slots', 'nopts')}}
    arrays = {'token_offsets': [0], 'lengths': [], 'slots': [], 'nopts': []}
    with (out / names['tokens']).open('wb') as tokens, (out / names['records']).open('wb') as records:
        for index, (query, original_record) in enumerate(zip(query_rows, baseline.rows)):
            require_gt_free(query)
            require(query == project_query(query), 'Only projected GT-free author queries are accepted')
            original_native, native, record = pack_rank_hint(query, original_record, groups, tokenizer)
            require(original_native == baseline[index], 'Original prompt token reconstruction differs')
            tokens.write(np.asarray(native['ids'], dtype='<u4').tobytes())
            records.write(canonical(record) + b'\n')
            arrays['token_offsets'].append(arrays['token_offsets'][-1] + len(native['ids']))
            arrays['lengths'].append(len(native['ids']))
            arrays['slots'].append(native['slots'][0]); arrays['nopts'].append(10)
    for key, dtype in {'token_offsets': '<u8', 'lengths': '<u4', 'slots': '<i4', 'nopts': '<u2'}.items():
        np.save(out / names[key], np.asarray(arrays[key], dtype=dtype), allow_pickle=False)
    manifest = deepcopy(baseline.manifest)
    manifest.update(schema=SCHEMA, prompt_variant=PROMPT_VARIANT,
        baseline_native_manifest_sha256=digest(baseline.directory / 'manifest.json'),
        baseline_complete_sha256=digest(baseline.directory / 'COMPLETE'),
        unchanged_fields_sha256=unchanged_records_digest(baseline.rows),
        rendered_retrieval_ranks=True, rendered_retrieval_scores=False,
        rank_hint_template=RANK_SUFFIX,
        rank_hint_source='true original natural TIGER candidate position, before prompt shuffle',
        paired_original_prompt_tokens_verified=True,
        paired_pool_history_shuffle_verified=True,
        author_evidence_sha256=author_evidence or {}, source_sha256=source_sha256 or {},
        files={key: {'file': name, 'bytes': (out / name).stat().st_size,
                     'sha256': digest(out / name)} for key, name in names.items()})
    require_gt_free(manifest)
    atomic_json(out / 'manifest.json', manifest)
    atomic_json(out / 'COMPLETE', {'status': 'PASS', 'manifest_sha256': digest(out / 'manifest.json')})
    hinted = RankHintDataset(out)
    validate_paired_cache(baseline, hinted)
    return manifest


class RankHintDataset(NaturalRerankDataset):
    """The unchanged six-file inference contract with a distinct prompt schema."""
    def __init__(self, directory, *, verify_hashes=True):
        self.directory = Path(directory).resolve()
        self.manifest = json.loads((self.directory / 'manifest.json').read_text())
        marker = json.loads((self.directory / 'COMPLETE').read_text())
        m = self.manifest
        require(marker.get('status') == m.get('status') == 'PASS'
                and marker.get('manifest_sha256') == digest(self.directory / 'manifest.json')
                and m.get('schema') == SCHEMA and m.get('prompt_variant') == PROMPT_VARIANT
                and m.get('max_length') == 10000 and set(m.get('files', {})) == set(FILES),
                'Invalid rank-hint native cache seal')
        require(m.get('rendered_retrieval_ranks') is True
                and m.get('rendered_retrieval_scores') is False
                and m.get('rank_hint_template') == RANK_SUFFIX
                and m.get('paired_original_prompt_tokens_verified') is True
                and m.get('paired_pool_history_shuffle_verified') is True,
                'Rank-hint prompt provenance declaration changed')
        for key in ('baseline_native_manifest_sha256', 'baseline_complete_sha256', 'unchanged_fields_sha256'):
            require(isinstance(m.get(key), str) and len(m[key]) == 64
                    and all(c in '0123456789abcdef' for c in m[key]), 'Invalid baseline proof SHA')
        require_gt_free(m)
        paths = {}
        for name, spec in m['files'].items():
            path = (self.directory / spec['file']).resolve()
            require(path.is_relative_to(self.directory) and path.stat().st_size == spec['bytes'],
                    'Rank-hint native file escaped or changed size')
            if verify_hashes:
                require(digest(path) == spec['sha256'], 'Rank-hint native file hash changed: ' + name)
            paths[name] = path
        self.rows = [json.loads(line) for line in paths['records'].read_text().splitlines()]
        require(len(self.rows) == m['n_questions']
                and len({row['sample_id'] for row in self.rows}) == len(self.rows),
                'Rank-hint query coverage changed')
        self.tokens = np.memmap(paths['tokens'], mode='r', dtype='<u4') if paths['tokens'].stat().st_size else np.array([], dtype='<u4')
        self.offsets = np.load(paths['token_offsets'], mmap_mode='r', allow_pickle=False)
        self.lengths = np.load(paths['lengths'], mmap_mode='r', allow_pickle=False)
        self.slots = np.load(paths['slots'], mmap_mode='r', allow_pickle=False)
        self.nopts = np.load(paths['nopts'], mmap_mode='r', allow_pickle=False)
        require(len(self.offsets) == len(self.rows) + 1
                and all(len(x) == len(self.rows) for x in (self.lengths, self.slots, self.nopts))
                and self.offsets[0] == 0 and self.offsets[-1] == len(self.tokens),
                'Rank-hint ragged coverage differs')
        require(unchanged_records_digest(self.rows) == m['unchanged_fields_sha256'],
                'Rank-hint unchanged row proof differs')
        for index, row in enumerate(self.rows):
            require(row.get('prompt_variant') == PROMPT_VARIANT and row['n_options'] == row['requested_k'] == 10
                    and row['candidate_unit'] == 'author_semantic_id_group'
                    and row['history_available_count'] == row['history_kept_count'] <= 10
                    and row['history_start_index'] == 0,
                    'Rank-hint candidate/history/variant contract changed')
            self[index]  # Reuse all original row, tokens, slot and mapping checks.


def validate_paired_cache(baseline, hinted):
    require(hinted.manifest['baseline_native_manifest_sha256'] == digest(baseline.directory / 'manifest.json')
            and hinted.manifest['baseline_complete_sha256'] == digest(baseline.directory / 'COMPLETE')
            and len(baseline) == len(hinted), 'Rank-hint cache does not identify the original cache')
    require(unchanged_records_digest(baseline.rows) == hinted.manifest['unchanged_fields_sha256'],
            'Baseline pool/history/shuffle proof differs')
    for original, changed in zip(baseline.rows, hinted.rows):
        require(unchanged_record(original) == unchanged_record(changed),
                'Paired cache pool, score, history, identity, aliases or shuffle changed')
    return {'status': 'PASS', 'n_questions': len(baseline),
            'unchanged_fields_sha256': hinted.manifest['unchanged_fields_sha256']}
