#!/usr/bin/env python3
"""Score frozen matched-CE reranking predictions, joining GT only at the end.

All author queries and natural Top10 SID groups are retained. R@10 is invariant
under reranking. CE and RL use the same completed epoch, and SFT4375 is fixed.
No test-based selection, target insertion, candidate reordering before inference,
or learned fusion of TIGER scores is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/data3/lyq/usersim_baselines_20261022')
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT/'scripts'), str(ROOT/'src')]
import numpy as np
import ce_decider_adapter_v2 as ce
import score_fixed_tiger_controls as rank_scores
from decider_usersim.amazon_natural_rerank import prediction_record, canonical as native_canonical
from decider_usersim.sidreasoner_rank_curriculum_data import RankCurriculumDataset

read = ce.trainer.read
sha = ce.common.digest
atomic = ce.common.atomic_json
jhash = ce.common.json_hash
require = ce.require
COUNTS = {'amazon_industrial': {'validation': 4532, 'test': 4533},
          'amazon_games': {'validation': 6142, 'test': 6142},
          'amazon_office': {'validation': 4866, 'test': 4866}}


def rows(path):
    with Path(path).open() as handle:
        for raw in handle:
            require(raw.strip(), 'Blank journal/metadata row')
            yield json.loads(raw)


def verify_payload(directory, evidence, *, complete='COMPLETE'):
    directory = Path(directory).resolve()
    seal = read(directory/complete)
    require(seal['status'] == 'PASS', 'Unsealed or failed producer')
    evidence[str(directory/complete)] = sha(directory/complete)
    for filename, expected in seal['files_sha256'].items():
        path = (directory/filename).resolve()
        require(path.is_relative_to(directory) and sha(path) == expected, 'Changed sealed payload: '+filename)
        evidence[str(path)] = expected
    return seal


def validate_source_mapping(meta, source, native_item):
    """Bind prompt-order logits to their exact native SID option permutation."""
    require(meta['row_uid'] == meta['id'] == source['sample_id'] and
            meta['domain'] == source['domain'] and str(meta['user_id']) == str(source['user_id']) and
            meta['n_options'] == source['n_options'] == 10 and
            meta['options'] == source['prompt_candidate_item_ids'] and
            meta['input_row_sha256'] == hashlib.sha256(native_canonical(source)).hexdigest(),
            'Compiled UID/prompt mapping differs')
    require(meta['native_input_ids_sha256'] == jhash(native_item['ids']) and
            meta['n_tokens'] == len(native_item['ids']), 'Compiled native IDs differ from source cache')


def load_predictions(compiled, evaluation, native, epoch, evidence):
    """Validate prediction and original input seals before opening any labels."""
    compiled, evaluation = Path(compiled).resolve(), Path(evaluation).resolve()
    engine = ce.private_engine()  # No CompiledShard: its GT guard must not affect this separate scorer.
    root, _ = engine.sealed_manifest(compiled)
    verify_payload(compiled, evidence, complete='COMPLETE.json')
    require(root['production_result_eligible'] is True and root['labels_read'] is False and
            root['all_native_id_hashes_equal'] is True and len(root['shards']) == 4 and
            root['n_questions'] == len(native), 'Wrong compiled reranking cohort')
    require(Path(root['original_native_directory']).resolve() == native.directory and
            root['original_native_manifest_sha256'] == sha(native.directory/'manifest.json') and
            root['original_native_complete_sha256'] == sha(native.directory/'COMPLETE'),
            'Compiled cache does not bind the original native dataset')
    verified = []
    common_adapter = None
    seen = set()
    for shard_index, assigned in enumerate(root['shards']):
        shard = compiled/f'shard{shard_index}'
        sr, sc = engine.sealed_manifest(shard)
        require(assigned['ready_sha256'] == sha(shard/'READY.json') and
                assigned['complete_sha256'] == sha(shard/'COMPLETE.json'), 'Compiled shard differs from root')
        verify_payload(shard, evidence, complete='COMPLETE.json')
        table = engine.table_from_ready(sr, sc)
        for filename, info in table.items():
            p = (shard/filename).resolve()
            require(p.is_relative_to(shard) and sha(p) == info['sha256'], 'Changed compiled payload')
            evidence[str(p)] = info['sha256']
        metas = list(rows(shard/'uids.jsonl'))
        directory = evaluation/f'shard{shard_index}'
        complete = verify_payload(directory, evidence)
        cfg = read(directory/'run_config.json')
        require(cfg['schema'] == ce.SCHEMA and cfg['policy'] == f'matched_ce_same_kl_epoch{epoch}' and
                cfg['source_sha256'] == ce.source_identity() and cfg['temperature'] == 1. and
                cfg['calibration'] == 'none' and cfg['test_labels_read'] is False and
                cfg['production_result_eligible'] is True and
                cfg['input']['root_ready_sha256'] == sha(compiled/'READY.json') and
                cfg['input']['root_complete_sha256'] == sha(compiled/'COMPLETE.json') and
                cfg['input']['shard_index'] == shard_index and
                cfg['input']['shard_ready_sha256'] == sha(shard/'READY.json') and
                cfg['compiled_root_ready'] == root and cfg['out'] == str(directory),
                'CE prediction recipe/cohort differs')
        require(complete['config_sha256'] == jhash(cfg) and complete['n_failures'] == 0 and
                complete['n_rows'] == len(metas) == assigned['n_questions'], 'Incomplete CE shard')
        if common_adapter is None:
            checked = ce.checked_identity(cfg['adapter']['path'], epoch, cfg['base']['model_lock_path'])
            common_adapter = cfg['adapter']
            for group in (cfg['base'], cfg['adapter']):
                for filename, expected in group['files_sha256'].items():
                    p = (Path(group['path'])/filename).resolve()
                    require(p.is_relative_to(Path(group['path']).resolve()) and sha(p) == expected,
                            'Changed measured CE/base checkpoint payload')
                    evidence[str(p)] = expected
            lock = Path(cfg['base']['model_lock_path']).resolve()
            evidence[str(lock)] = cfg['base']['model_lock_sha256']
            train_cfg = read(Path(cfg['adapter']['path'])/'run_config.json')
            for filename, expected in ((train_cfg['protocol'], train_cfg['control_protocol_sha256']),
                                       (train_cfg['matched_rl_config_path'], train_cfg['matched_rl_config_sha256'])):
                require(sha(filename) == expected, 'Changed CE matched protocol/reference config')
                evidence[str(Path(filename).resolve())] = expected
        require(cfg['base'] == checked[2] and cfg['adapter'] == checked[3] == common_adapter and
                cfg['reference'] == checked[4] and cfg['model'] == {
                    'policy': f'matched_ce_same_kl_epoch{epoch}',
                    'base_model_sha256': checked[2]['files_sha256']['model.safetensors'],
                    'adapter_sha256': checked[3]['files_sha256']['adapter_model.safetensors']},
                'CE shards changed base/adapter/reference identity')
        ce.verify_guard_config(cfg, checked)
        validation_engine = ce.configure_engine(ce.private_engine(), argparse.Namespace(epoch=epoch), checked)
        predictions = list(rows(directory/'predictions.jsonl'))
        require(len(predictions) == len(metas), 'CE journal denominator differs')
        for meta, prediction in zip(metas, predictions):
            engine.reject_gt(meta)
            index = meta['source_row_index']
            require(type(index) is int and 0 <= index < len(native) and index not in seen,
                    'Extra/duplicate/missing CE source index')
            seen.add(index)
            validate_source_mapping(meta, native.rows[index], native[index])
            validation_engine.validate_record(prediction, meta, jhash(cfg), cfg['model'])
            verified.append((index, prediction_record(native.rows[index], prediction['logits'], prediction['probabilities'])))
    require(seen == set(range(len(native))), 'CE predictions omit natural queries')
    return [r for _, r in sorted(verified)], common_adapter


def reference_paths(domain, variant, split, epoch):
    return {'sft4375': ROOT/'runs/sidreasoner_tiger_prior_soft_20261018/eval'/domain/'sft'/variant/'epoch0'/split,
            f'joint_rl_epoch{epoch}': ROOT/f'runs/sidreasoner_joint_rl4_20261021_v2/eval/epoch{epoch}/tiger_sid'/domain/variant/split}


def load_reference(path, name, native, epoch, evidence):
    verify_payload(path, evidence)
    cfg = read(path/'run_config.json')
    expected_epoch, step = (1, 4375) if name == 'sft4375' else (epoch, epoch*2590)
    progress = cfg['adapter']['progress']
    require(progress['epoch'] == expected_epoch and progress['update'] == step and progress['epoch_endpoint'] is True,
            'Reference is not the requested fixed endpoint')
    if name == 'sft4375':
        require(cfg['adapter']['files_sha256']['adapter_model.safetensors'] ==
                '74e66777775fc1b3c811a7564dc46b6481170b6c3075392576d78d5e473051be', 'Wrong fixed SFT reference')
    else:
        expected = (ROOT/f'runs/sidreasoner_joint_rl4_20261021_v2/train/checkpoints/step_{step:08d}').resolve()
        require(Path(cfg['adapter']['path']).resolve() == expected, 'Wrong matched RL experiment')
        require(sha(expected/'run_config.json') == ce.trainer.MATCHED_RL_CONFIG_SHA256,
                'Matched RL config differs from predeclared control')
        require(sha(expected/'adapter_model.safetensors') == cfg['adapter']['files_sha256']['adapter_model.safetensors'],
                'Matched RL checkpoint weights changed')
    for filename, expected in cfg['adapter']['files_sha256'].items():
        p = (Path(cfg['adapter']['path'])/filename).resolve()
        require(p.is_relative_to(Path(cfg['adapter']['path']).resolve()) and sha(p) == expected,
                'Changed measured historical checkpoint payload')
        evidence[str(p)] = expected
    require(cfg['temperature'] == 1. and cfg['data_manifest_sha256'] == sha(native.directory/'manifest.json') and
            cfg['n_questions'] == len(native), 'Reference uses a different cohort/scoring recipe')
    values = list(rows(path/'predictions.jsonl'))
    require(len(values) == len(native), 'Reference query denominator differs')
    for source, value in zip(native.rows, values):
        require(all(value.get(k) == v for k, v in source.items()), 'Reference UID/pool/prompt/history differs')
        require(value == prediction_record(source, value['logits'], value['probabilities']),
                'Reference probability/prompt permutation differs')
    return values


def score(args):
    out = Path(args.out).resolve()
    require(out.is_relative_to(BASE), 'New CE results must be on data3')
    recipe = {'epoch': args.epoch, 'domain': args.domain, 'variant': args.variant,
              'split': args.split, 'resamples': args.resamples,
              'paths': {k: str(Path(getattr(args, k)).resolve()) for k in ('compiled','native','evaluation','labels')},
              'source_sha256': {**ce.source_identity(), 'scripts/baselines/score_ce_tiger_v2.py': sha(__file__)
                                , 'scripts/baselines/score_ce_tiger.py': sha(Path(__file__).with_name('score_ce_tiger.py')),
                                'scripts/baselines/score_fixed_tiger_controls.py': sha(rank_scores.__file__),
                                'scripts/baselines/rerank_fixed_tiger.py': sha(Path(rank_scores.__file__).with_name('rerank_fixed_tiger.py'))}}
    if (out/'COMPLETE').exists():
        complete = read(out/'COMPLETE')
        require(complete['recipe'] == recipe, 'Changed completed scoring recipe')
        for p, expected in complete['evidence_sha256'].items(): require(sha(p) == expected, 'Changed completed evidence')
        require(sha(out/'metrics.json') == complete['metrics_sha256'], 'Changed completed metrics')
        return read(out/'metrics.json')
    require(not out.exists(), 'Unsealed scoring output retained; do not overwrite')
    native = RankCurriculumDataset(args.native)
    nm = native.manifest
    require(len(native) == COUNTS[args.domain][args.split] and nm['split'] == args.split and
            nm['rank_hint_variant'] == args.variant and nm['candidate_unit'] == 'author_semantic_id_group',
            'Need full fixed domain/split/variant natural SID pool')
    evidence = {str(native.directory/'manifest.json'): sha(native.directory/'manifest.json'),
                str(native.directory/'COMPLETE'): sha(native.directory/'COMPLETE')}
    evidence.update({str((native.directory/spec['file']).resolve()): spec['sha256'] for spec in nm['files'].values()})
    predictions, adapter = load_predictions(args.compiled, args.evaluation, native, args.epoch, evidence)
    named = {f'matched_ce_epoch{args.epoch}': predictions}
    unavailable = {}
    for name, path in reference_paths(args.domain, args.variant, args.split, args.epoch).items():
        try:
            named[name] = load_reference(path, name, native, args.epoch, evidence)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            unavailable[name] = {'status': 'NA', 'reason': str(exc), 'directory': str(path)}
    # This is the first label-file open. Every prediction, exact input mapping,
    # model proof and eligible reference has already passed validation above.
    labeldir = Path(args.labels).resolve()
    lm, ls = read(labeldir/'manifest.json'), read(labeldir/'COMPLETE')
    require(ls['status'] == 'PASS' and ls['manifest_sha256'] == sha(labeldir/'manifest.json') and
            lm['schema'] == 'sidreasoner_rerank_labels_v1' and lm['n_questions'] == len(native) and
            lm['native_manifest_sha256'] == nm['baseline_native_manifest_sha256'], 'Labels bind another natural pool')
    labelpath = (labeldir/lm['labels_file']).resolve()
    require(labelpath.is_relative_to(labeldir) and sha(labelpath) == lm['labels_sha256'], 'Changed heldout labels')
    labels = list(rows(labelpath))
    require(len(labels) == len(native), 'Missing/extra labels')
    for row, label in zip(native.rows, labels):
        require(all(row[k] == label[k] for k in ('sample_id','domain','user_id','split')), 'GT/query ordering differs')
    evidence.update({str(labeldir/'manifest.json'): sha(labeldir/'manifest.json'),
                     str(labeldir/'COMPLETE'): sha(labeldir/'COMPLETE'), str(labelpath): sha(labelpath)})
    orders = {'tiger': [r['candidate_item_ids'] for r in native.rows],
              **{name: [r['reranked_item_ids'] for r in values] for name, values in named.items()}}
    result, matrices = rank_scores.metrics_for_orders(orders, labels, args.resamples)
    ce_key = f'matched_ce_epoch{args.epoch}'
    users = [r['user_id'] for r in labels]
    contrasts = {}
    for name, matrix in matrices.items():
        if name == ce_key: continue
        delta = matrices[ce_key]-matrix
        contrasts['ce_minus_'+name] = {
            'point': {key: float(delta[:, i].mean()) for i, key in enumerate(rank_scores.KEYS)},
            'bootstrap95': rank_scores.bootstrap_delta(delta, users, args.resamples)}
    result.update(schema='matched_ce_same_kl_tiger_comparison_v1', status='PASS', recipe=recipe,
        epoch=args.epoch, domain=args.domain, variant=args.variant, split=args.split,
        matched_contrasts=contrasts, unavailable_references=unavailable, adapter=adapter,
        evidence_sha256=evidence, interpretation='Fixed natural Top10 author SID-group relevance, full query denominator. CE uses the identical extra data, ABC curriculum, optimizer, epoch budget and KL anchor as matched joint RL. No OOD/test selection. Higher ranking metrics are better; C has no rendered ranks, A supplies true TIGER rank.')
    out.mkdir(parents=True)
    atomic(out/'metrics.json', result)
    atomic(out/'COMPLETE', {'status': 'PASS', 'recipe': recipe, 'evidence_sha256': evidence,
                          'metrics_sha256': sha(out/'metrics.json')})
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('compiled','native','evaluation','labels','out'): p.add_argument('--'+name, required=True)
    p.add_argument('--epoch', type=int, choices=range(1, 5), required=True)
    p.add_argument('--domain', choices=tuple(COUNTS), required=True)
    p.add_argument('--variant', choices=('A','C'), required=True)
    p.add_argument('--split', choices=('validation','test'), required=True)
    p.add_argument('--resamples', type=int, default=1000)
    a = p.parse_args(argv)
    result = score(a)
    print(json.dumps({'status': result['status'], 'n_questions': result['n_questions'], 'out': a.out}), flush=True)


if __name__ == '__main__': main()
