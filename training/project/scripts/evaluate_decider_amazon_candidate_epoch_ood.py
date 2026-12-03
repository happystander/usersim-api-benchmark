#!/usr/bin/env python3
"""Seal per-epoch Amazon-candidate RL OOD results against its exact SFT4375 policy.

This wrapper owns no training or GPU lock. Execution requires the campaign
controller to hold the GPU locks for 6,7; --prepare-only performs CPU checks.
Existing zero-shot and SFT4375 predictions are immutable, read-only references.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
import evaluate_decider_amazon_candidate_rating_ood as rating
import evaluate_decider_joint_epoch_ood as historical_rating
from audit_decider_amazon_candidate_usersim_ood import verify_saved_evaluation as verify_two_rank_usersim
from amazon_candidate_resources import PHYSICAL_DEVICES, WORLD_SIZE, CUDA_DEVICE_MASK
import report_decider_usersim_ood4_rl_pair as four
import train_decider_amazon_candidate_rl as trainer
from usersim_ood4_common import UserSimCache, common, require
from report_decider_stage3_hist50_ood import compare, result_files

CAMPAIGN = ROOT / 'runs/decider_amazon_sasrec_rl50k_20261011'
INIT = trainer.SFT_RUN / 'checkpoints/step_00004375'
RATING_SFT = trainer.JOINT_RUN / 'ood/sft_epoch1'
USERSIM_HISTORY = ROOT / 'runs/decider_usersim_ood4_sft_epoch1_20261009'
USERSIM_CACHE = ROOT / 'data/processed/decider_usersim_ood4_20261009/native/combined'
USERSIM_SHA = '1f92b3186a391e36edc56918a12a606e761136fb0140b0404037e9fe07e9a88a'
DEVICES = PHYSICAL_DEVICES
SOURCES = tuple(dict.fromkeys([
    'scripts/evaluate_decider_amazon_candidate_epoch_ood.py', *trainer.SOURCES, *rating.SOURCES,
    'scripts/evaluate_decider_usersim_ood.py', 'scripts/usersim_ood4_common.py',
    'scripts/report_decider_usersim_ood4_rl_pair.py', 'scripts/audit_report_decider_usersim_ood.py',
    'scripts/run_decider_usersim_ood4_rl_pair.py',
    'scripts/amazon_candidate_resources.py', 'scripts/evaluate_decider_amazon_candidate_usersim_ood.py',
    'scripts/audit_decider_amazon_candidate_usersim_ood.py',
]))
EVIDENCE_PATHS = tuple(dict.fromkeys([
    *rating.EVIDENCE_PATHS, RATING_SFT / 'COMPLETE', RATING_SFT / 'epoch_config.json',
    USERSIM_CACHE / 'manifest.json', USERSIM_CACHE / 'COMPLETE',
    USERSIM_HISTORY / 'dataset_audit.json', USERSIM_HISTORY / 'COMPLETE',
    USERSIM_HISTORY / 'comparison.json', USERSIM_HISTORY / 'report.md',
]))


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def validate_endpoint(adapter, epoch):
    progress = adapter['progress']
    expected = {'update': 1042 * epoch, 'epoch': epoch, 'questions_seen': 50000 * epoch,
                'next_batch': 0, 'last_eval_step': 1042 * epoch, 'epoch_endpoint': True}
    require(epoch in (1, 2) and all(type(progress.get(key)) is type(value) and progress[key] == value
                                  for key, value in expected.items()), 'Wrong candidate-RL completed epoch checkpoint')
    require(Path(adapter['path']).resolve() == CAMPAIGN / 'rl/checkpoints' / f"step_{1042 * epoch:08d}",
            'Candidate checkpoint belongs to another run')


def validate_lineage(run, initialization):
    required = {'stage': trainer.STAGE, 'smoke': False, 'epochs': 2, 'n_train': 50000,
                'n_validation': 5000, 'global_batch': 48, 'world_size': WORLD_SIZE,
                'updates_per_epoch': 1042, 'total_updates': 2084, 'max_length': 10000,
                'adaptation': 'lora_only', 'reward_weight': .7, 'ce_weight': .3, 'kl_weight': .001,
                'nominal_exact_match_reward': True, 'ordered': False,
                'training_dropout': 'disabled', 'physical_devices': list(DEVICES)}
    require(all(type(run.get(key)) is type(value) and run[key] == value for key, value in required.items()),
            'Candidate-RL stage/objective/training provenance differs')
    for name in ('init_adapter', 'reference_adapter'):
        require(Path(run[name]).resolve() == Path(initialization['path']).resolve()
                and run[name + '_identity'] == initialization['files_sha256'],
                'Candidate RL initialization/reference is not the exact SFT4375 checkpoint')
    require(Path(run['data']).resolve() == trainer.FRESH_DATA
            and Path(run['out']).resolve() == CAMPAIGN / 'rl', 'Candidate data/output belongs to another experiment')


def check_pair_protocol(left, right):
    require(left['base'] == right['base'], 'Paired released bases differ')
    require(left['world_size'] == 4 and left['physical_devices'] == [0, 3, 6, 7]
            and right['world_size'] == WORLD_SIZE and right['physical_devices'] == list(DEVICES),
            'Paired inference differs: expected historical four-rank and current two-rank topology')
    for key in four.PAIR_KEYS:
        if key in ('world_size', 'physical_devices', 'source_sha256'):
            continue  # Each result is independently audited with its actual topology.
        require(left[key] == right[key], 'Paired inference differs: ' + key)
    old, new = left['source_sha256'], right['source_sha256']
    old_entry = 'scripts/evaluate_decider_usersim_ood.py'
    new_entries = {'scripts/evaluate_decider_amazon_candidate_usersim_ood.py',
                   'scripts/amazon_candidate_resources.py'}
    require(set(old) - set(new) == {old_entry} and set(new) - set(old) == new_entries,
            'Paired inference differs: source_sha256 entry points')
    require(all(old[key] == new[key] for key in set(old) & set(new)),
            'Paired inference differs: source_sha256 shared scoring code')


def verify_reference_cache(run, evidence):
    """Bind every reference shard to the pinned SFT4375 and selected native rows."""
    from decider_usersim.amazon_candidate_data import AmazonCandidateDataset
    directory = Path(run['out']) / 'reference'
    identity = trainer.reference_identity(run)
    identity_sha = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    require(read(directory / 'identity.json') == identity, 'Candidate fixed-reference identity differs')
    complete = read(directory / 'COMPLETE')
    require(complete.get('identity_sha256') == identity_sha and set(complete.get('shards', {})) == {'train', 'validation'},
            'Candidate fixed-reference completion is incomplete')
    for path in (directory / 'identity.json', directory / 'COMPLETE'):
        four.bind(path, evidence)
    for split in ('train', 'validation'):
        dataset = AmazonCandidateDataset(run['data'], split)
        size = run['n_train' if split == 'train' else 'n_validation']
        require(run['world_size'] == WORLD_SIZE and size == len(dataset)
                and len(complete['shards'][split]) == WORLD_SIZE, 'Reference row/rank coverage differs')
        for rank, spec in enumerate(complete['shards'][split]):
            part = directory / split / f'rank_{rank}'
            require(spec['file'] == str((part / 'COMPLETE').relative_to(directory)), 'Reference rank path differs')
            four.bind(part / 'COMPLETE', evidence, spec['sha256'])
            marker = read(part / 'COMPLETE')
            assigned = list(range(rank, size, WORLD_SIZE))
            chunk_rows = run['reference_shard_rows']
            require(marker['identity_sha256'] == identity_sha and marker['n_records'] == len(assigned)
                    and len(marker['files']) == (len(assigned) + chunk_rows - 1) // chunk_rows,
                    'Reference rank row/chunk coverage differs')
            for chunk, shard in enumerate(marker['files']):
                path = part / f'chunk_{chunk:05d}.jsonl'
                require(shard['file'] == str(path.relative_to(directory)), 'Reference chunk path differs')
                four.bind(path, evidence, shard['sha256'])
                four.bind(path.with_suffix('.seal.json'), evidence)
                indices = assigned[chunk * chunk_rows:(chunk + 1) * chunk_rows]
                trainer.shard_read(path, indices, dataset, identity_sha)


def bind_relative_seal(directory, evidence):
    directory = Path(directory).resolve()
    marker = read(directory / 'COMPLETE')
    require(marker.get('status') == 'PASS' and bool(marker.get('files_sha256')), 'Incomplete epoch reference')
    four.bind(directory / 'COMPLETE', evidence)
    for name, expected in marker['files_sha256'].items():
        path = (directory / name).resolve()
        require(not Path(name).is_absolute() and path.is_relative_to(directory), 'Epoch seal path escapes output')
        four.bind(path, evidence, expected)
    return marker


def rating_args(args, *, prepare_only=False):
    command = ['--adapter', str(args.adapter), '--out', str(args.out / 'rating'),
               '--label', f'amazon_candidate_rl_epoch{args.epoch}', '--parent-locks-held']
    return rating.parse_args(command + (['--prepare-only'] if prepare_only else []))


def verify_frozen(config):
    for field in ('source_sha256', 'evidence_sha256'):
        for path, expected in config[field].items():
            require(common.digest(path) == expected, 'Frozen candidate epoch evidence changed: ' + path)
    for identity in (config['adapter'], config['initialization']):
        for name, expected in identity['files_sha256'].items():
            require(common.digest(Path(identity['path']) / name) == expected, 'Frozen epoch adapter changed')


def prepare(args):
    args.out, args.adapter = Path(args.out).resolve(), Path(args.adapter).resolve()
    require(args.out == CAMPAIGN / 'ood' / f'epoch{args.epoch}', 'OOD output must be this separate candidate epoch directory')
    base, adapter = common.model_identity(rating.MODEL, args.adapter, rating.MODEL_LOCK)
    header = rating.checkpoint_proof(adapter, base['path'])
    validate_endpoint(adapter, args.epoch)
    _, initialization = common.model_identity(rating.MODEL, INIT, rating.MODEL_LOCK)
    init_args = argparse.Namespace(init_adapter=str(INIT), smoke=False, model_lock=str(rating.MODEL_LOCK))
    init_files, _, _ = trainer.verify_joint_sft_initialization(init_args, rating.MODEL,
        {name: base['files_sha256'][name] for name in
         set(n for n in base['files_sha256'] if n.endswith('.safetensors')) |
         {'config.json', 'decider_config.json', 'tokenizer.json', 'tokenizer_config.json'}})
    require(init_files == initialization['files_sha256'], 'Initialization identity differs across auditors')
    run = read(args.adapter / 'run_config.json')
    validate_lineage(run, initialization)
    trainer.validate_checkpoint(args.adapter, CAMPAIGN / 'rl', run)
    require(read(CAMPAIGN / 'rl/run_config.json') == run, 'Candidate checkpoint/source run configurations differ')
    if args.epoch == 2:
        finished = read(CAMPAIGN / 'rl/FINISHED.json')
        require(finished.get('progress') == adapter['progress']
                and Path(finished.get('checkpoint', '')).resolve() == args.adapter,
                'Candidate final epoch lacks matching FINISHED proof')
    evidence = {}
    for name, expected in run['source_sha256'].items():
        four.bind(ROOT / name, evidence, expected)
        four.bind(CAMPAIGN / 'rl/provenance' / name, evidence, expected)
    for path, expected in run['init_provenance_evidence_sha256'].items():
        four.bind(path, evidence, expected)
    four.bind(CAMPAIGN / 'rl/run_config.json', evidence)
    four.bind(Path(run['data']) / 'manifest.json', evidence, run['data_sha256'])
    four.bind(CAMPAIGN / 'rl/initialization_proof.json', evidence)
    four.bind(CAMPAIGN / 'rl/reference/COMPLETE', evidence)
    verify_reference_cache(run, evidence)
    four.bind(args.adapter / 'trainer_state.pt', evidence, read(args.adapter / 'COMPLETE')['trainer_state_sha256'])
    four.bind(rating.MODEL_LOCK, evidence, base['model_lock_sha256'])
    for name, expected in base['files_sha256'].items():
        four.bind(Path(base['path']) / name, evidence, expected)
    bind_relative_seal(RATING_SFT, evidence)
    old_rating_config = read(RATING_SFT / 'epoch_config.json')
    require(old_rating_config['adapter'] == initialization
            and old_rating_config['cache_manifest_sha256'] == rating.CACHE_SHA,
            'Historical rating baseline is not the exact SFT4375 cohort/model')
    for path in EVIDENCE_PATHS:
        four.bind(path, evidence)
    cache = UserSimCache(USERSIM_CACHE)
    require(cache.manifest_sha256 == USERSIM_SHA and len(cache) == 15200, 'Four-domain cohort changed')
    four.verify_dataset_audit(cache, USERSIM_HISTORY / 'dataset_audit.json', evidence)
    historical = four.historical_reference(USERSIM_HISTORY, cache, base, evidence)
    sft_cfg, _, _ = four.verify_saved_evaluation(USERSIM_HISTORY / 'sft_epoch1_step4375', cache, evidence)
    require(sft_cfg['adapter'] == initialization and sft_cfg['base'] == base, 'Four-domain baseline is not this SFT4375')
    require(historical['metrics']['sft_epoch1_step4375']['adapter'] == initialization, 'Historical comparison adapter differs')
    packages = {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'peft')}
    require(sft_cfg['packages'] == packages and old_rating_config['packages'] == packages,
            'Baseline/current inference packages differ')
    args.out.mkdir(parents=True, exist_ok=True)
    rating_config, _, _ = rating.prepare(rating_args(args, prepare_only=True))
    require(rating_config['adapter'] == adapter and rating_config['base'] == base, 'Rating component identity differs')
    config = {'schema': 'amazon_candidate_rl_epoch_ood_v1', 'epoch': args.epoch,
              'out': str(args.out), 'base': base, 'adapter': adapter, 'initialization': initialization,
              'adapter_header': header, 'training_stage': trainer.STAGE,
              'reference_label': 'sft_epoch1_step4375', 'candidate_label': f'amazon_candidate_rl_epoch{args.epoch}',
              'contrast': 'candidate RL minus exact SFT4375 initialization',
              'rating_cache_sha256': rating.CACHE_SHA, 'usersim_cache_sha256': USERSIM_SHA,
              'rating_n': 16495, 'usersim_n': 15200, 'physical_devices': list(DEVICES), 'world_size': WORLD_SIZE,
              'packages': packages, 'micro_max_rows': sft_cfg['micro_max_rows'],
              'micro_max_tokens': sft_cfg['micro_max_tokens'],
              'source_sha256': {str(ROOT / name): common.digest(ROOT / name) for name in SOURCES},
              'evidence_sha256': evidence, 'baseline_rerun': False, 'training_resume': False,
              'ood_checkpoint_selection': False}
    path = args.out / 'epoch_config.json'
    if path.exists():
        require(read(path) == config, 'Candidate epoch resume requires identical checkpoint/data/source/baseline')
    else:
        require(not (args.out / 'usersim4/inference').exists() and not (args.out / 'COMPLETE').exists(),
                'Existing unowned four-domain result lacks epoch configuration')
        common.atomic_json(path, config)
    verify_frozen(config)
    return config


def usersim_command(config):
    target = Path(config['out']) / 'usersim4/inference'
    command = [str(ROOT / '.venv-decider/bin/python'), '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={WORLD_SIZE}',
               str(ROOT / 'scripts/evaluate_decider_amazon_candidate_usersim_ood.py'), '--adapter', config['adapter']['path'],
               '--cache', str(USERSIM_CACHE), '--out', str(target),
               '--micro-max-rows', str(config['micro_max_rows']), '--micro-max-tokens', str(config['micro_max_tokens'])]
    if (target / 'run_config.json').exists():
        command.append('--resume')
    return command


def launch_usersim(config):
    from run_decider_usersim_ood4_rl_pair import environment
    out = Path(config['out'])
    (out / 'usersim4').mkdir(exist_ok=True)
    with (out / 'usersim4/inference.log').open('a', buffering=1) as log:
        env = environment()
        env['CUDA_VISIBLE_DEVICES'] = CUDA_DEVICE_MASK
        child = subprocess.Popen(usersim_command(config), cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            common.atomic_json(out / 'usersim4/launch.json', {'pid': child.pid, 'started_at': now()})
            code = child.wait()
        except BaseException:
            if child.poll() is None:
                try: os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError: pass
                try: child.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    try: os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
                    child.wait()
            raise
    require(code == 0, f'Four-domain evaluator failed: {code}')


def delta_metrics(left, right):
    return {key: right.get(key) - left.get(key)
            if type(left.get(key)) in (int, float) and type(right.get(key)) in (int, float) else None
            for key in four.TASK_DELTA_KEYS}


def audit_components(config, evidence):
    out, label = Path(config['out']), config['candidate_label']
    cache = UserSimCache(USERSIM_CACHE)
    sft_cfg, sft, sft_rows = four.verify_saved_evaluation(USERSIM_HISTORY / 'sft_epoch1_step4375', cache, evidence)
    rl_cfg, rl, rl_rows = verify_two_rank_usersim(out / 'usersim4/inference', cache, evidence)
    check_pair_protocol(sft_cfg, rl_cfg)
    require(sft_cfg['adapter'] == config['initialization'] and rl_cfg['adapter'] == config['adapter'], 'Four-domain checkpoint differs')
    validate_lineage(read(Path(rl_cfg['adapter']['path']) / 'run_config.json'), sft_cfg['adapter'])
    tasks = {}
    for key, spec in cache.manifest['tasks'].items():
        lo, hi = spec['first_index'], spec['first_index'] + spec['n_questions']
        tasks[key] = {'delta_rl_minus_sft': delta_metrics(sft['tasks'][key], rl['tasks'][key]),
                      'paired_user_bootstrap': four.paired_rl_bootstrap(sft_rows[lo:hi], rl_rows[lo:hi])}
    history = four.historical_reference(USERSIM_HISTORY, cache, config['base'], evidence)
    usersim = {'status': 'PASS', 'n_questions': len(cache), 'cache_manifest_sha256': USERSIM_SHA,
               'reference': 'sft_epoch1_step4375', 'candidate': label,
               'metrics': {'base_zero_shot': history['metrics']['base_zero_shot'], 'sft_epoch1_step4375': sft, label: rl},
               'tasks': tasks, 'domain_deltas': {domain: {
                   'accuracy': rl['domains'][domain]['accuracy'] - sft['domains'][domain]['accuracy'],
                   'task_macro_f1': rl['domains'][domain]['task_macro_f1'] - sft['domains'][domain]['task_macro_f1'],
                   'nll': rl['domains'][domain]['nll'] - sft['domains'][domain]['nll']}
                   for domain in cache.manifest['domains']}}
    bind_relative_seal(out / 'rating', evidence)
    rating_cache, _ = rating.verify_cache(rating.CACHE, rating.CACHE_SHA)
    old_model, _, old_decisions = rating.audit_saved_model(RATING_SFT / 'inference', rating.CACHE, rating_cache, rating.CACHE_SHA)
    new_model, _, new_decisions = rating.audit_saved_model(out / 'rating/inference', rating.CACHE, rating_cache, rating.CACHE_SHA)
    historical_rating.loading_proof(RATING_SFT / 'inference')
    rating.loading_proof(out / 'rating/inference')
    require(old_model['adapter'] == config['initialization'] and new_model['adapter'] == config['adapter']
            and old_model['base'] == new_model['base'], 'Rating pair uses another checkpoint/base')
    old_cfg, new_cfg = read(RATING_SFT / 'inference/run_config.json'), read(out / 'rating/inference/run_config.json')
    require(old_cfg['world_size'] == 4 and new_cfg['world_size'] == WORLD_SIZE,
            'Rating pair must retain historical four-rank and current two-rank provenance')
    for key in ('cache_manifest_sha256', 'protocol', 'source_sha256', 'packages', 'micro_max_rows', 'micro_max_tokens'):
        require(old_cfg[key] == new_cfg[key], 'Rating pair inference differs: ' + key)
    for path in result_files(RATING_SFT / 'inference'):
        four.bind(path, evidence)
    rating_report = read(out / 'rating/comparison.json')
    rating_result = {'status': 'PASS', 'n_questions': 16495, 'cache_manifest_sha256': rating.CACHE_SHA,
                     'reference': 'sft_epoch1_step4375', 'candidate': label,
                     'models': {'base_zero_shot': rating_report['models']['base_zero_shot'],
                                'sft_epoch1_step4375': old_model, label: new_model},
                     'comparisons': compare(old_model, new_model, old_decisions, new_decisions, rating_cache)}
    common.atomic_json(out / 'usersim4/comparison.json', usersim)
    common.atomic_json(out / 'rating/sft4375_comparison.json', rating_result)
    return rating_result, usersim


def report_lines(config, ratings, usersim):
    label = config['candidate_label']
    lines = [f'# Amazon 候选 RL · epoch {config["epoch"]} 域外测评', '',
             '本轮仅用物理 GPU 6、7，两 rank；历史原始 v8/SFT 参考保留原四 rank 封存记录，逐题配对不要求相同分片数。', '',
             'RL 前策略固定为联合 SFT 第一轮 step4375；原始 v8 和 SFT4375 复用封存结果，不重新推理。', '',
             '所有提升均按本次 RL − exact SFT4375 同题比较；两轮 checkpoint 按 epoch 固定，禁止用域外表现选择。', '',
             '| 评分域 | N | v8 Acc | SFT Acc | RL Acc | ΔAcc(pp) | v8 F1 | SFT F1 | RL F1 | ΔF1 | SFT 期望 Pearson | RL 期望 Pearson | ΔPearson |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(v): return 'NA' if v is None else f'{v:.4f}'
    for domain in rating.DOMAINS:
        a, b = ratings['models']['sft_epoch1_step4375']['domains'][domain], ratings['models'][label]['domains'][domain]
        z = ratings['models']['base_zero_shot']['domains'][domain]
        d = ratings['comparisons'][domain]['delta']
        lines.append(f"| {domain} | {a['n_questions']} | {z['accuracy']:.2%} | {a['accuracy']:.2%} | {b['accuracy']:.2%} | {100*d['accuracy']:+.2f} | {z['macro_f1']:.4f} | {a['macro_f1']:.4f} | {b['macro_f1']:.4f} | {d['macro_f1']:+.4f} | {fmt(a['expected_pearson'])} | {fmt(b['expected_pearson'])} | {fmt(d['expected_pearson'])} |")
    lines += ['', '| 用户模拟域 | N | v8 Acc | SFT Acc | RL Acc | ΔAcc(pp) | v8任务平均 F1 | SFT 任务平均 F1 | RL 任务平均 F1 | ΔF1 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    a, b = usersim['metrics']['sft_epoch1_step4375'], usersim['metrics'][label]
    for domain in a['domains']:
        x, y, d = a['domains'][domain], b['domains'][domain], usersim['domain_deltas'][domain]
        z = usersim['metrics']['base_zero_shot']['domains'][domain]
        lines.append(f"| {domain} | {x['n_questions']} | {z['accuracy']:.2%} | {x['accuracy']:.2%} | {y['accuracy']:.2%} | {100*d['accuracy']:+.2f} | {z['task_macro_f1']:.4f} | {x['task_macro_f1']:.4f} | {y['task_macro_f1']:.4f} | {d['task_macro_f1']:+.4f} |")
    lines += ['', '| 域/动作 | N | SFT Acc | RL Acc | SFT F1 | RL F1 | SFT 期望 Pearson | RL 期望 Pearson | SFT 期望 Spearman | RL 期望 Spearman |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key, x in a['tasks'].items():
        y = b['tasks'][key]
        lines.append(f"| {key} | {x['n_questions']} | {x['accuracy']:.2%} | {y['accuracy']:.2%} | {x['macro_f1']:.4f} | {y['macro_f1']:.4f} | {fmt(x.get('expected_pearson'))} | {fmt(y.get('expected_pearson'))} | {fmt(x.get('expected_spearman'))} | {fmt(y.get('expected_spearman'))} |")
    lines += ['', '评分：硬预测为 argmax，期望评分为 Σp(r)r；Pearson/Spearman 仅在同一评分、二元或有序任务内计算。',
              '六档 watch_ratio 相关基于档位序号，不是原始观看比例。候选 item 是 nominal 类别，不计算位置 Pearson；跨动作/跨域不混算相关。', '',
              '每任务 95% 差值区间使用同用户配对 bootstrap，完整记录在 usersim4/comparison.json。域 F1 为任务 Macro-F1 等权平均。', '',
              '细评分、各动作各档 Precision/Recall/F1、硬/期望 Pearson/Spearman 及原始 v8 结果见对应 comparison.json；rating/report.md 保留原始 v8 对比。', '']
    lines += ['| 域/动作 | 档位 | SFT Precision | RL Precision | SFT Recall | RL Recall | SFT F1 | RL F1 |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for key, x in a['tasks'].items():
        y = b['tasks'][key]
        for cx, cy in zip(x['per_class'], y['per_class']):
            lines.append(f"| {key} | {cx.get('option', cx.get('class_index', cx.get('index')))} | {cx['precision']:.4f} | {cy['precision']:.4f} | {cx['recall']:.4f} | {cy['recall']:.4f} | {cx['f1']:.4f} | {cy['f1']:.4f} |")
    lines += ['', '| 评分域 | 分值 | SFT预测数 | RL预测数 | SFT Precision | RL Precision | SFT Recall | RL Recall | SFT F1 | RL F1 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for domain in rating.DOMAINS:
        x, y = ratings['models']['sft_epoch1_step4375']['domains'][domain], ratings['models'][label]['domains'][domain]
        for cx, cy in zip(x['per_class'], y['per_class']):
            lines.append(f"| {domain} | {cx['rating']} | {cx['predicted_count']} | {cy['predicted_count']} | {cx['precision']:.4f} | {cy['precision']:.4f} | {cx['recall']:.4f} | {cy['recall']:.4f} | {cx['f1']:.4f} | {cy['f1']:.4f} |")
    lines.append('')
    return '\n'.join(lines)


def completion_artifacts(out):
    paths = [out / name for name in ('epoch_config.json', 'comparison.json', 'report.md',
                                     'usersim4/comparison.json', 'rating/sft4375_comparison.json', 'rating/COMPLETE')]
    paths.extend(rating.completion_artifacts(out / 'rating'))
    directory = out / 'usersim4/inference'
    paths.extend(directory / name for name in ('run_config.json', 'COMPLETE', 'metrics.json', 'predictions.jsonl'))
    paths.extend(directory / f'loading_info.rank{rank}.json' for rank in range(WORLD_SIZE))
    cache = UserSimCache(USERSIM_CACHE)
    for task in cache.manifest['tasks']:
        paths.extend(directory / 'tasks' / f'{task}.{suffix}' for suffix in ('metrics.json', 'predictions.jsonl'))
        paths.extend(directory / 'shards' / f'{task}.rank{rank}{suffix}'
                     for rank in range(WORLD_SIZE) for suffix in ('.jsonl', '.COMPLETE.json'))
    return paths


def finalize(config):
    out = Path(config['out'])
    verify_frozen(config)
    if (out / 'COMPLETE').exists():
        marker = read(out / 'COMPLETE')
        require(marker.get('status') == 'PASS' and marker.get('epoch_config_sha256') == common.digest(out / 'epoch_config.json'), 'Epoch completion/configuration differs')
        require(marker.get('epoch') == config['epoch'] and marker.get('checkpoint') == config['adapter']
                and marker.get('n_rating_questions') == 16495 and marker.get('n_usersim_questions') == 15200
                and set(marker.get('files_sha256', {})) == {str(path.relative_to(out)) for path in completion_artifacts(out)}
                and bool(marker.get('evidence_sha256')), 'Epoch completion seal lacks required model/data/artifact coverage')
        for name, expected in marker['files_sha256'].items():
            path = (out / name).resolve()
            require(not Path(name).is_absolute() and path.is_relative_to(out), 'Epoch completion path escapes output')
            require(common.digest(path) == expected, 'Completed epoch artifact changed')
        for path, expected in marker['evidence_sha256'].items():
            require(common.digest(path) == expected, 'Completed epoch evidence changed')
        return marker
    evidence = dict(config['evidence_sha256'])
    for path, expected in config['source_sha256'].items():
        four.bind(path, evidence, expected)
    ratings, usersim = audit_components(config, evidence)
    payload = {'status': 'PASS', 'epoch': config['epoch'], 'contrast': config['contrast'],
               'world_size': WORLD_SIZE, 'physical_devices': list(DEVICES),
               'initialization': config['initialization'], 'checkpoint': config['adapter'],
               'rating': ratings, 'usersim4': usersim, 'evidence_sha256': evidence}
    common.atomic_json(out / 'comparison.json', payload)
    (out / 'report.md').write_text(report_lines(config, ratings, usersim), encoding='utf-8')
    for path in (out / 'epoch_config.json', out / 'comparison.json', out / 'report.md',
                 out / 'usersim4/comparison.json', out / 'rating/sft4375_comparison.json'):
        four.bind(path, evidence)
    files = {str(path.relative_to(out)): four.bind(path, evidence) for path in completion_artifacts(out)}
    marker = {'status': 'PASS', 'epoch': config['epoch'], 'completed_at': now(),
              'world_size': WORLD_SIZE, 'physical_devices': list(DEVICES),
              'n_rating_questions': 16495, 'n_usersim_questions': 15200,
              'checkpoint': config['adapter'], 'epoch_config_sha256': common.digest(out / 'epoch_config.json'),
              'files_sha256': files, 'evidence_sha256': evidence}
    common.atomic_json(out / 'COMPLETE', marker)
    return marker


def run_evaluation(args):
    require(args.prepare_only or args.parent_locks_held, 'GPU execution requires parent campaign locks on 6,7')
    require(Path(args.out).resolve() == CAMPAIGN / 'ood' / f'epoch{args.epoch}', 'Protected/foreign epoch output')
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((Path(args.out) / 'controller.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = prepare(args)
        if args.prepare_only:
            return {'status': 'PREPARED', 'epoch': args.epoch, 'out': str(args.out), 'epoch_config_sha256': common.digest(args.out / 'epoch_config.json')}
        if (args.out / 'COMPLETE').exists():
            return finalize(config)
        verify_frozen(config)
        rating.run_evaluation(rating_args(args))
        verify_frozen(config)
        launch_usersim(config)
        return finalize(config)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epoch', required=True, type=int, choices=(1, 2))
    parser.add_argument('--adapter', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--parent-locks-held', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    return parser.parse_args(argv)


if __name__ == '__main__':
    def interrupted(*_):
        raise KeyboardInterrupt('Stop only this epoch evaluator; preserve resumable journals')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    result = run_evaluation(parse_args())
    print(json.dumps({key: value for key, value in result.items() if key not in ('files_sha256', 'evidence_sha256')}, ensure_ascii=False))
