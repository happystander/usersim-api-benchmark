#!/usr/bin/env python3
"""Build a sealed 48,019-query SFT4375 reward cache for the matched student."""

import argparse
from collections import Counter
from itertools import zip_longest
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from score_sft4375 import (ADAPTER_SHA, CORE_SHA, DEFAULT_ASSETS, EXPECTED_ROWS, LOCK_SHA,
                           NATIVE, ORIGINAL_SCORER_SHA, PROJECT_SOURCE_SHA, RATING_SHA, SCHEMA,
                           assigned_rows, checked_sha,
                           install_input_guard, load_core, output_lock, read, require, sha)


MERGED_SCHEMA = 'wmg_frozen_sft4375_expected_rating_cache_v1'
MCQ_SHA = 'cb8d15a893ccb80344ea5c2cbca1ee9a7cf96245dd2fbc640d7fe9773c400ba2'
TEMPLATE_SHA = 'cddff3c7315388f68cf1a62a28e270f0d984499b2b8a1d92f9058a67b256cda3'
TEMPLATE_RELATIVE = 'data/train/actors/rl4/actor_inputs.jsonl'
CHOICES = 'ABCD'


def json_rows(path):
    with path.open() as handle:
        for line in handle:
            yield json.loads(line)


def write_row(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def read_shard(core, directory, index, count):
    proof = read(directory / 'COMPLETE.json')
    require(proof['status'] == 'PASS' and proof['schema'] == SCHEMA and
            proof['production_result_eligible'] is True and proof['real_target_labels_read'] is False,
            f'No production completion seal for {directory}')
    files = proof['files_sha256']
    required = {'run_config.json', 'loading_info.json', 'rewards.jsonl'}
    optional = {'portable_runtime.json', 'portable_loading_info.json'}
    require(required <= set(files) <= required | optional, 'Unexpected shard payload')
    for name, pin in files.items():
        checked_sha(directory / name, pin)
    config = read(directory / 'run_config.json')
    require(core.digest(config) == proof['config_sha256'] and config['schema'] == SCHEMA,
            'Shard configuration receipt mismatch')
    require(config['shard_index'] == index and config['n_shards'] == count and config['limit'] == 0 and
            proof['n_rows'] == len(range(index, EXPECTED_ROWS, count)), 'Wrong production shard coverage')
    require(config['source_sha256'] == RATING_SHA and config['temperature'] == 1.0 and
            config['core_sha256'] == CORE_SHA and config['project_source_sha256'] == PROJECT_SOURCE_SHA,
            'Scoring provenance changed')
    require(config['base']['model_lock_sha256'] == LOCK_SHA and
            config['adapter']['files_sha256']['adapter_model.safetensors'] == ADAPTER_SHA and
            config['adapter']['progress']['update'] == 4375, 'Non-SFT4375 adapter in rating cache')
    require(read(directory / 'loading_info.json')['adapter_tensors_exactly_verified'] == 372,
            'Incomplete loading receipt')
    require(config['script_sha256'] == ORIGINAL_SCORER_SHA, 'Original SFT scorer identity differs')
    checked_sha(NATIVE / 'original_score_sft4375.py', ORIGINAL_SCORER_SHA)
    if 'portable_runtime.json' in files:
        portable = read(directory / 'portable_runtime.json')
        require(portable['schema'] == 'wmg_sft4375_portable_run_v1' and
                portable['original_config_sha256'] == proof['config_sha256'] and
                portable['base']['files_sha256'] == config['base']['files_sha256'] and
                portable['adapter']['files_sha256'] == config['adapter']['files_sha256'],
                'Portable runtime differs from the original shard configuration')
        checked_sha(Path(__file__).resolve().with_name('score_sft4375.py'), portable['portable_script_sha256'])
    if 'portable_loading_info.json' in files:
        require(read(directory / 'portable_loading_info.json')['adapter_tensors_exactly_verified'] == 372,
                'Transported model loading receipt is incomplete')
    return config, proof, json_rows(directory / 'rewards.jsonl')


def make_teacher(config):
    return {'schema': MERGED_SCHEMA, 'kind': 'frozen_sft4375_native_rating', 'adapter_sha256': ADAPTER_SHA,
            'base_model_sha256': config['base']['files_sha256']['model.safetensors'],
            'temperature': 1.0, 'inference_temperature': 1.0, 'rating_values': [1, 2, 3, 4, 5],
            'reward_transform': 'expected_rating', 'main_reward': 'expected rating sum_{r=1}^5 r*p_r; T=1'}


def reward_for_candidate(core, canonical, source, record, candidate_index, config_sha):
    require(source['row_uid'] == canonical['row_uid'] and source['domain'] == canonical['domain'] and
            source['candidate_index'] == candidate_index and source['candidate'] == canonical['candidates'][candidate_index] and
            source['history_lines'] == canonical['history_lines'], 'MCQ candidate or history correspondence changed')
    core.validate_input(source)
    metadata = {'reward_uid': source['reward_uid'], 'row_uid': source['row_uid'], 'candidate_index': candidate_index,
                'candidate_item_id': source['candidate']['item_id'], 'input_sha256': core.digest(source),
                'history_sha256': core.digest(source['history_lines'])}
    core.check_record(record, metadata, config_sha)
    require(record['teacher_adapter_sha256'] == ADAPTER_SHA, 'Candidate score uses another adapter')
    reward = math.fsum((i + 1) * p for i, p in enumerate(record['probabilities']))
    require(1 <= reward <= 5, 'Expected rating outside original scale')
    return reward


def build_cache(core, out, mcq, rating, template, shards):
    count = len(shards)
    configs, proofs, tables = zip(*(read_shard(core, path, i, count) for i, path in enumerate(shards)))
    teacher = make_teacher(configs[0])
    require(all(make_teacher(config) == teacher for config in configs), 'Shards use different teacher weights')
    ratings = assigned_rows(rating, 0, 1)
    domains = Counter()
    tied = 0
    seen = set()
    with output_lock(out), TemporaryDirectory(prefix='.merge.', dir=out) as temporary:
        if (out / 'COMPLETE.json').exists():
            raise ValueError('Existing sealed actor cache is immutable')
        temporary = Path(temporary)
        cache = temporary / 'reward_cache.jsonl'
        actor = temporary / 'actor_inputs.jsonl'
        with cache.open('x') as handle:
            for index, canonical in enumerate(json_rows(mcq)):
                sample_id = canonical['row_uid']
                require(sample_id not in seen and canonical['split'] == 'train', 'Invalid or duplicate training question')
                seen.add(sample_id)
                rewards, sources = {}, {}
                for candidate_index, option in enumerate(CHOICES):
                    shard = (4 * index + candidate_index) % count
                    source = next(ratings, None)
                    record = next(tables[shard], None)
                    require(source is not None and record is not None, 'Missing candidate score')
                    rewards[option] = reward_for_candidate(core, canonical, source, record,
                                                           candidate_index, proofs[shard]['config_sha256'])
                    sources[option] = record['record_sha256']
                row = {'sample_id': sample_id, 'domain': canonical['domain'], 'input_sha256': core.digest(canonical),
                       'reward_by_choice': rewards, 'teacher_identity': teacher, 'source_record_sha256': sources}
                row['cache_record_sha256'] = core.digest(row)
                write_row(handle, row)
                domains[canonical['domain']] += 1
                tied += len(set(rewards.values())) == 1
        require(len(seen) == EXPECTED_ROWS // 4 and next(ratings, None) is None and
                all(next(table, None) is None for table in tables), 'Merged candidate coverage changed')
        cache_sha = sha(cache)
        with actor.open('x') as handle:
            for row, original in zip_longest(json_rows(cache), json_rows(template)):
                require(row is not None and original is not None and
                        all(row[key] == original[key] for key in ('sample_id', 'domain', 'input_sha256')),
                        'Canonical question order differs from the short-think RL4 actor')
                messages = original['prompt']
                require(isinstance(messages, list) and messages and messages[-1]['role'] == 'user' and
                        all(set(item) == {'role', 'content'} and item['role'] in ('system', 'user') for item in messages),
                        'Unexpected short-think actor prompt')
                selected = {key: row[key] for key in ('sample_id', 'domain', 'input_sha256', 'reward_by_choice',
                                                     'teacher_identity', 'cache_record_sha256')}
                write_row(handle, dict(selected, cache_sha256=cache_sha, prompt=messages))
        result = {'schema': MERGED_SCHEMA, 'status': 'PASS', 'split': 'train', 'n_queries': len(seen),
                  'n_candidate_rewards': EXPECTED_ROWS, 'teacher_identity': teacher, 'cache_sha256': cache_sha,
                  'files_sha256': {cache.name: cache_sha, actor.name: sha(actor)}, 'domain_counts': dict(domains),
                  'same_reward_for_all_four': tied, 'real_target_labels_read': False,
                  'canonical_inputs_sha256': MCQ_SHA, 'rating_inputs_sha256': RATING_SHA,
                  'shortthink_actor_template_sha256': TEMPLATE_SHA, 'production_result_eligible': True,
                  'shard_reward_sha256': [proof['files_sha256']['rewards.jsonl'] for proof in proofs]}
        for path in (cache, actor):
            path.replace(out / path.name)
        core.atomic(out / 'COMPLETE.json', result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=DEFAULT_ASSETS)
    parser.add_argument('--template', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--shards', type=Path, nargs='+', required=True, help='Shard directories in shard-index order')
    args = parser.parse_args()
    assets = args.assets.resolve()
    mcq, rating = (assets / f'data/train/{name}' for name in ('inputs.jsonl', 'rating_reward_inputs.jsonl'))
    template = (args.template or assets / TEMPLATE_RELATIVE).resolve()
    out = args.out.resolve()
    require((not out.is_relative_to(assets) or out == assets / 'data/train/actors/sft4375') and
            not any(path.is_relative_to(out) for path in (mcq, rating, template)),
            'Use a separate output directory or the SFT4375 actor destination')
    install_input_guard(assets, [mcq, rating, template], out=out)
    for path, pin in ((mcq, MCQ_SHA), (rating, RATING_SHA), (template, TEMPLATE_SHA)):
        checked_sha(path, pin)
    core = load_core(assets)
    build_cache(core, out, mcq, rating, template, args.shards)


if __name__ == '__main__':
    main()
