#!/usr/bin/env python3
"""Two-GPU SASRec candidates -> SFT4375-initialized nominal RL, with epoch OOD gates."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from usersim_ood4_common import ROOT, common, require
from amazon_candidate_resources import PHYSICAL_DEVICES, WORLD_SIZE, CUDA_DEVICE_MASK

OUT = ROOT / 'runs/decider_amazon_sasrec_rl50k_20261011'
DATA = ROOT / 'data/processed/decider_amazon_sasrec_candidates_20261011/native'
MODEL = ROOT / 'data/models/decider_2b_v8'
INIT = ROOT / 'runs/decider_joint_sft210k_then_rl50k_20261007/sft/checkpoints/step_00004375'
PREVIOUS = ROOT / 'runs/decider_usersim_ood4_sft2_vs_rl2_20261011'
PYTHON = ROOT / '.venv-decider/bin/python'
DOMAINS = ('amazon_industrial', 'amazon_games', 'amazon_office')
DEVICES = PHYSICAL_DEVICES
LOCKS = (ROOT / 'logs/runs/kev_gpu0_7.lock', ROOT / 'logs/runs/decider_gpu5_6.lock')
SOURCE_NAMES = (
    'scripts/amazon_candidate_resources.py',
    'scripts/evaluate_decider_amazon_candidate_rating_ood.py',
    'scripts/evaluate_decider_amazon_candidate_usersim_ood.py',
    'scripts/audit_decider_amazon_candidate_usersim_ood.py',
    'scripts/run_decider_amazon_candidate_campaign.py',
    'scripts/launch_decider_amazon_candidate_campaign.py',
    'scripts/check_decider_amazon_candidate_campaign.py',
    'scripts/report_decider_amazon_candidate_campaign.py',
    'scripts/build_decider_amazon_sasrec_candidates.py', 'scripts/train_amazon_sasrec.py',
    'src/decider_usersim/amazon_sasrec.py', 'src/decider_usersim/amazon_candidate_data.py',
    'scripts/train_decider_amazon_candidate_rl.py', 'scripts/evaluate_decider_amazon_candidates.py',
    'scripts/evaluate_decider_amazon_candidate_epoch_ood.py',
    'scripts/report_decider_usersim_ood4_rl_pair.py', 'scripts/evaluate_decider_usersim_ood.py',
    'scripts/evaluate_decider_joint_epoch_ood.py', 'scripts/evaluate_decider_benchmarks.py',
    'scripts/evaluate_decider_rating_ood.py',
    'scripts/usersim_ood4_common.py', 'scripts/audit_report_decider_usersim_ood.py',
    'scripts/append_mixed_experiment_report.py', 'scripts/run_decider_latest_rating_ood.py',
    'scripts/run_decider_usersim_ood4_rl_pair.py', 'scripts/report_decider_hist50_ood.py',
    'scripts/report_decider_stage3_hist50_ood.py',
    'src/decider_usersim/joint_rl_objective.py', 'src/decider_usersim/movielens_stage2.py',
    'src/decider_usersim/data.py', 'src/decider_usersim/runtime.py',
    'vendor/decider/decider/model.py', 'vendor/decider/decider/prompt.py',
    'vendor/decider/decider/systemone.py',
)


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def status(state, stage, **extra):
    OUT.mkdir(parents=True, exist_ok=True)
    common.atomic_json(OUT / 'campaign_status.json', {'state': state, 'stage': stage,
                       'pid': os.getpid(), 'time': now(), **extra})


def environment():
    return dict(os.environ, CUDA_VISIBLE_DEVICES=CUDA_DEVICE_MASK, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
                HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider'))


def verify_files(files):
    for path, expected in files.items():
        require(common.digest(path) == expected, 'Frozen evidence changed: ' + path)


class CampaignStopped(ValueError):
    pass


def guard_control(stage):
    if (OUT / 'control.json').exists():
        require(read(OUT / 'control.json').get('stop') is True, 'Unrecognized campaign control request')
        raise CampaignStopped('User control request pending during ' + stage)


def verify_seal(directory):
    directory = Path(directory)
    seal = read(directory / 'COMPLETE')
    require(seal.get('status', 'PASS') == 'PASS', 'Incomplete result: ' + str(directory))
    for name, expected in seal.get('files_sha256', {}).items():
        require(not Path(name).is_absolute() and (directory / name).resolve().is_relative_to(directory.resolve()),
                'Result seal file escaped its directory: ' + name)
        verify_files({str(directory / name): expected})
    verify_files(seal.get('evidence_sha256', {}))
    require(bool(seal.get('files_sha256') or seal.get('evidence_sha256')), 'Missing evidence seal: ' + str(directory))
    return seal


def freeze(prepared):
    prepared = Path(prepared).resolve()
    require((ROOT / 'data/processed/decider_amazon_sasrec_candidates_20261011') in prepared.parents,
            'Prepared selection must belong to this experiment')
    selection = read(prepared / 'selection_manifest.json')
    require(selection['status'] == 'PASS' and selection['schema'] == 'amazon_sasrec_selection_v1'
            and selection['sizes'] == {'train': 50000, 'validation': 5000, 'test': 5000}
            and set(selection['priors']) == set(DOMAINS), 'Wrong audited selection/quotas')
    verify_files(selection['source_evidence_sha256'])
    require(common.digest(prepared / 'targets.jsonl') == selection['files']['targets']['sha256'], 'Selected targets changed')
    base, adapter = common.model_identity(MODEL, INIT, ROOT / 'configs/decider_model_lock.json')
    from evaluate_decider_joint_epoch_ood import checkpoint_proof
    require(adapter['progress']['update'] == 4375 and adapter['progress']['epoch'] == 1
            and checkpoint_proof(adapter, MODEL)['n_tensors'] == 372, 'Wrong authorized SFT initialization')
    sources = {str(ROOT / name): common.digest(ROOT / name) for name in SOURCE_NAMES}
    checks = read(OUT / 'cpu_checks.json')
    require(checks['status'] == 'PASS' and checks['source_sha256'] == sources, 'Need matching CPU checks before submission')
    verify_files(checks['test_sha256'])
    require(common.digest(OUT / 'cpu_checks.log') == checks['log_sha256'], 'CPU test log changed')
    evidence = dict(selection['source_evidence_sha256'])
    for path in (prepared / 'selection_manifest.json', prepared / 'targets.jsonl', OUT / 'cpu_checks.json', OUT / 'cpu_checks.log'):
        evidence[str(path)] = common.digest(path)
    for domain, prior in selection['priors'].items():
        path = Path(prior['directory'])
        require(path.resolve() == prepared / 'sasrec_input' / domain, 'Prior directory differs from executable plan')
        require(common.digest(path / 'manifest.json') == prior['manifest_sha256'], 'Prior input changed: ' + domain)
        for name in ('manifest.json', 'vocab.json', 'sequences.jsonl'):
            evidence[str(path / name)] = common.digest(path / name)
    plan = {'schema': 'decider_amazon_candidate_campaign_v1', 'prepared': str(prepared),
            'selection': selection, 'base': base, 'init_adapter': adapter,
            'physical_devices': list(DEVICES), 'world_size': WORLD_SIZE, 'source_sha256': sources, 'evidence_sha256': evidence,
            'wait_for_completed_evaluation': str(PREVIOUS), 'training_dataset': str(DATA),
            'epochs': 2, 'n_train': 50000, 'n_validation': 5000, 'n_test': 5000,
            'K': [5, 6, 7, 8, 9, 10], 'max_tokens': 10000,
            'objective': '-0.7*p_GT + 0.3*CE + 0.001*KL(p||fixed_SFT4375)',
            'sasrec': {'max_epochs': 20, 'patience': 3, 'batch_size_per_rank': 512, 'lr': .001},
            'rl': {'steps_per_epoch': 1042, 'total_steps': 2084, 'global_batch': 48,
                   'per_rank_rows': 24, 'world_size': WORLD_SIZE, 'lr': 1e-6, 'warmup': 50, 'micro_rows': 12, 'micro_tokens': 100480},
            'mandatory_epoch_gates': ['candidate_test', 'rating_three_domains', 'usersim_four_domains'],
            'original_training_already_complete': True, 'resume_original_training': False}
    path = OUT / 'campaign_plan.json'
    if path.exists():
        require(read(path) == plan, 'Previously frozen campaign plan differs')
    else:
        common.atomic_json(path, plan)
    return plan


def verify_plan():
    plan = read(OUT / 'campaign_plan.json')
    require(plan['physical_devices'] == list(DEVICES) and plan.get('world_size') == WORLD_SIZE and plan['epochs'] == 2, 'Invalid campaign plan')
    verify_files(plan['source_sha256'])
    verify_files(plan['evidence_sha256'])
    verify_files({str(Path(plan['init_adapter']['path']) / name): value
                  for name, value in plan['init_adapter']['files_sha256'].items()})
    verify_files({str(Path(plan['base']['path']) / name): value for name, value in plan['base']['files_sha256'].items()})
    require(common.digest(plan['base']['model_lock_path']) == plan['base']['model_lock_sha256'], 'Base model lock changed')
    return plan


def child(command, stage, *, env=None):
    verify_plan()
    guard_control(stage)
    status('running', stage)
    with (OUT / (stage + '.log')).open('a', buffering=1) as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env or environment(), stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            common.atomic_json(OUT / (stage + '_launch.json'), {'pid': process.pid, 'command': command, 'time': now()})
            stop_sent = False
            while process.poll() is None:
                if (OUT / 'control.json').exists() and not stop_sent:
                    control = read(OUT / 'control.json')
                    require(control.get('stop') is True, 'Unrecognized campaign control request')
                    if stage.startswith(('rl_epoch', 'smoke_epoch')):
                        target = OUT / ('smoke_rl' if stage.startswith('smoke') else 'rl') / 'control.json'
                        if target.exists():
                            require(read(target) == control, 'Conflicting trainer stop request')
                        else:
                            common.atomic_json(target, control)
                    else:
                        try:
                            os.killpg(process.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                    stop_sent = True
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
            code = process.returncode
            if stop_sent:
                raise CampaignStopped('Saved authorized stop request during ' + stage)
        except BaseException:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
            raise
    require(code == 0, f'{stage} returned {code}; inspect its preserved log')


def torchrun(script, *args):
    return [str(PYTHON), '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={WORLD_SIZE}',
            str(ROOT / 'scripts' / script), *map(str, args)]


def rl_command(epoch, *, smoke=False):
    target = OUT / ('smoke_rl' if smoke else 'rl')
    args = ['--model', MODEL, '--data', DATA, '--out', target, '--init-adapter', INIT]
    if smoke:
        args += ['--smoke', '--train-limit', '96', '--validation-limit', '48', '--log-every', '1']
    if epoch == 1:
        args += ['--stop-after-epoch', '1']
    if (target / 'run_config.json').exists():
        args += ['--resume', 'auto']
    return torchrun('train_decider_amazon_candidate_rl.py', *args)


def prove_endpoint(target, epoch, *, smoke=False):
    step, visits = (2, 96) if smoke else (1042, 50000)
    checkpoint = target / 'checkpoints' / f'step_{step*epoch:08d}'
    config, progress, seal = (read(checkpoint / name) for name in ('run_config.json', 'progress.json', 'COMPLETE'))
    require(progress['update'] == step * epoch and progress['epoch'] == epoch
            and progress['questions_seen'] == visits * epoch and progress['epoch_endpoint'] is True
            and progress['next_batch'] == 0 and progress['last_eval_step'] == progress['update'],
            'Incorrect exact epoch endpoint')
    require(config['init_adapter'] == str(INIT) and config['reward_weight'] == .7
            and config['ce_weight'] == .3 and config['kl_weight'] == .001, 'Wrong RL objective or initialization')
    require(config['reference_adapter'] == str(INIT) and config['reference_adapter_identity'] == config['init_adapter_identity']
            and config['global_batch'] == 48 and config['epochs'] == 2 and config['max_length'] == 10000
            and config['lr'] == 1e-6 and config['warmup'] == 50 and config['physical_devices'] == list(DEVICES)
            and config['micro_max_rows'] == 12 and config['micro_max_tokens'] == 100480
            and config['nominal_exact_match_reward'] is True and config['ordered'] is False
            and config['smoke'] is smoke and config['world_size'] == WORLD_SIZE
            and config['n_train'] == visits and config['n_validation'] == (48 if smoke else 5000)
            and config['updates_per_epoch'] == step and config['total_updates'] == step * 2,
            'Wrong frozen RL/reference recipe')
    verify_files({str(INIT / name): value for name, value in config['init_adapter_identity'].items()})
    for file, key in (('adapter_model.safetensors', 'adapter_sha256'), ('run_config.json', 'run_config_sha256'),
                      ('trainer_state.pt', 'trainer_state_sha256'), ('progress.json', 'progress_sha256')):
        require(common.digest(checkpoint / file) == seal[key], 'Checkpoint is not complete: ' + file)
    require(common.digest(target / 'reference/COMPLETE') == seal['reference_complete_sha256'], 'Fixed reference changed')
    import torch
    state = torch.load(checkpoint / 'trainer_state.pt', map_location='cpu', weights_only=False)
    require(state['progress'] == progress and state['config'] == config
            and len(state['rng_by_rank']) == WORLD_SIZE and state['scheduler']['last_epoch'] == progress['update']
            and bool(state['optimizer']['state']), 'Missing exact optimizer/scheduler/all-rank RNG state')
    return {'status': 'PASS', 'checkpoint': str(checkpoint), 'progress': progress,
            'complete_sha256': common.digest(checkpoint / 'COMPLETE'),
            'trainer_state_sha256': common.digest(checkpoint / 'trainer_state.pt')}


def prove_smoke_selection(target):
    from decider_usersim.amazon_candidate_data import AmazonCandidateDataset, smoke_indices
    config = read(target / 'run_config.json')
    selection = config['smoke_selection']
    require(config['data_sha256'] == common.digest(DATA / 'manifest.json'), 'Smoke native data changed')
    require(config['seed'] == 20261011, 'Wrong smoke shuffle seed')
    splits = {}
    for split, size, seed in (('train', 96, config['seed']), ('validation', 48, config['seed'] + 1)):
        dataset = AmazonCandidateDataset(DATA, split)
        expected = smoke_indices(dataset.rows, size, seed)
        require(selection[split + '_source_indices'] == expected
                and selection[split + '_sample_ids'] == [dataset.rows[i]['sample_id'] for i in expected],
                'Smoke did not use the audited native row selection: ' + split)
        chosen = [dataset.rows[i] for i in expected]
        cells = {(row['domain'], row['n_options']) for row in chosen}
        require(cells == {(domain, k) for domain in DOMAINS for k in range(5, 11)}, 'Smoke missed domain/K cells')
        for domain, k in cells:
            require(max(row['sequence_length'] for row in chosen if (row['domain'], row['n_options']) == (domain, k))
                    == max(row['sequence_length'] for row in dataset.rows if (row['domain'], row['n_options']) == (domain, k)),
                    'Smoke missed a longest domain/K example')
        require(max(row['sequence_length'] for row in chosen) == max(row['sequence_length'] for row in dataset.rows),
                'Smoke missed the longest native input')
        if split == 'train':
            require({(row['n_options'], row['correct_index']) for row in chosen}
                    == {(k, label) for k in range(5, 11) for label in range(k)},
                    'Smoke training missed a candidate gold position')
        splits[split] = {'n': len(chosen), 'domain_K_cells': len(cells),
                         'max_tokens': max(row['sequence_length'] for row in chosen),
                         'source_indices': expected, 'sample_ids': [row['sample_id'] for row in chosen]}
    return {'status': 'PASS', 'splits': splits, 'native_manifest_sha256': config['data_sha256'],
            'smoke_run_config_sha256': common.digest(target / 'run_config.json')}


def smoke():
    target = OUT / 'smoke_rl'
    for epoch in (1, 2):
        checkpoint = target / 'checkpoints' / f'step_{2*epoch:08d}'
        if not (checkpoint / 'COMPLETE').exists():
            child(rl_command(epoch, smoke=True), f'smoke_epoch{epoch}')
        proof = prove_endpoint(target, epoch, smoke=True)
        common.atomic_json(OUT / f'smoke_epoch{epoch}_proof.json', proof)
    init = read(target / 'initialization_proof.json')
    require(init['adapter_tensors_exactly_verified'] == 372 and init['source_optimizer_loaded'] is False
            and init['optimizer_state_empty'] is True, 'Smoke must continue adapter weights with a fresh optimizer')
    first = read(OUT / 'smoke_epoch1_proof.json')
    finished = read(target / 'FINISHED.json')['progress']
    require(finished == read(OUT / 'smoke_epoch2_proof.json')['progress'], 'Smoke FINISHED differs from epoch2')
    for rank in range(WORLD_SIZE):
        audit = read(target / f'resume_audit_rank{rank}.json')
        require(audit['status'] == 'PASS' and audit['rank'] == rank and audit['world_size'] == WORLD_SIZE
                and audit['checkpoint'] == first['checkpoint']
                and audit['trainer_state_sha256'] == first['trainer_state_sha256']
                and audit['progress'] == first['progress'], 'Smoke did not resume exact epoch1')
        for name in ('optimizer', 'scheduler', 'rng'):
            require(audit['expected_' + name + '_sha256'] == audit['loaded_' + name + '_sha256'], 'Resume state mismatch')
    selection_proof = prove_smoke_selection(target)
    evidence = {str(p): common.digest(p) for p in [target / 'run_config.json', DATA / 'manifest.json',
                target / 'initialization_proof.json', target / 'FINISHED.json',
                OUT / 'smoke_epoch1_proof.json', OUT / 'smoke_epoch2_proof.json',
                *[target / f'resume_audit_rank{rank}.json' for rank in range(WORLD_SIZE)]]}
    common.atomic_json(OUT / 'smoke_audit.json', {'status': 'PASS', 'physical_devices': list(DEVICES),
                       'epoch_boundary_resume_verified': True, 'selection': selection_proof, 'evidence_sha256': evidence})


def test_model(adapter, label, reference=None):
    target = OUT / 'candidate_test' / label
    args = ['--data', DATA, '--split', 'test', '--adapter', adapter, '--out', target]
    if reference:
        args += ['--reference-results', reference]
    if (target / 'run_config.json').exists():
        args += ['--resume']
    child(torchrun('evaluate_decider_amazon_candidates.py', *args), 'candidate_test_' + label)
    verify_seal(target)


def execute(plan):
    while not (PREVIOUS / 'COMPLETE').exists():
        guard_control('previous evaluation wait')
        if (PREVIOUS / 'status.json').exists():
            require(read(PREVIOUS / 'status.json')['state'] != 'failed', 'Earlier four-domain evaluation failed')
        status('waiting', 'previous_four_domain_evaluation')
        time.sleep(15)
    prior_done = read(PREVIOUS / 'COMPLETE')
    require(prior_done['status'] == 'PASS', 'Earlier evaluation must complete first')
    verify_seal(PREVIOUS)
    from run_decider_latest_rating_ood import require_free_gpus
    with ExitStack() as stack:
        while True:
            guard_control('GPU availability wait')
            attempt = ExitStack()
            try:
                for path in LOCKS:
                    lock = attempt.enter_context(path.open('a'))
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                snapshot = require_free_gpus(DEVICES)
            except (BlockingIOError, RuntimeError) as error:
                attempt.close()
                status('waiting', 'gpu_availability', reason=str(error))
                time.sleep(5)
            else:
                stack.enter_context(attempt)
                break
        try:
            common.atomic_json(OUT / 'gpu_before_campaign.json', snapshot)
            prepared = Path(plan['prepared'])
            for domain in DOMAINS:
                data = prepared / 'sasrec_input' / domain
                target = OUT / 'sasrec' / domain
                args = ['train', '--data', data, '--out', target]
                if (target / 'latest_checkpoint.txt').exists():
                    args += ['--resume']
                child(torchrun('train_amazon_sasrec.py', *args), 'sasrec_train_' + domain)
                done = read(target / 'FINISHED.json')
                require(done['status'] == 'PASS', 'SASRec prior fitting incomplete')
                checkpoint = Path(done['best_checkpoint'])
                args = ['rank', '--data', data, '--checkpoint', checkpoint,
                        '--selection', prepared / 'targets.jsonl', '--out', OUT / 'ranked', '--domain', domain]
                if (OUT / 'ranked' / f'ranked.{domain}.run_config.json').exists():
                    args += ['--resume']
                child(torchrun('train_amazon_sasrec.py', *args), 'sasrec_rank_' + domain)
            if not (DATA / 'COMPLETE').exists():
                child([str(PYTHON), str(ROOT / 'scripts/build_decider_amazon_sasrec_candidates.py'), 'build',
                       '--prepared', str(prepared), '--ranked', str(OUT / 'ranked'), '--out', str(DATA)], 'build_native_cache')
            from decider_usersim.amazon_candidate_data import verify_amazon_candidate_dataset
            native_audit = verify_amazon_candidate_dataset(DATA)
            common.atomic_json(OUT / 'native_preflight.json', native_audit)
            smoke()
            test_model(INIT, 'sft_epoch1_step4375')
            for epoch in (1, 2):
                target = OUT / 'rl'
                checkpoint = target / 'checkpoints' / f'step_{1042*epoch:08d}'
                if not (checkpoint / 'COMPLETE').exists():
                    child(rl_command(epoch), f'rl_epoch{epoch}')
                endpoint = prove_endpoint(target, epoch)
                common.atomic_json(OUT / f'rl_epoch{epoch}_proof.json', endpoint)
                test_model(checkpoint, f'rl_epoch{epoch}', OUT / 'candidate_test/sft_epoch1_step4375')
                epoch_out = OUT / 'ood' / f'epoch{epoch}'
                child([str(PYTHON), str(ROOT / 'scripts/evaluate_decider_amazon_candidate_epoch_ood.py'),
                       '--epoch', str(epoch), '--adapter', str(checkpoint), '--out', str(epoch_out),
                       '--parent-locks-held'], f'ood_epoch{epoch}')
                verify_seal(epoch_out)
                from append_mixed_experiment_report import append_immutable_report
                evidence = {str(epoch_out / name): common.digest(epoch_out / name)
                            for name in ('COMPLETE', 'comparison.json', 'report.md')}
                append = append_immutable_report(epoch_out / 'report.md', f'decider-amazon-sasrec-rl50k-epoch{epoch}-20261011',
                         f'Amazon 候选推荐 RL 第{epoch}轮：七域域外测评', evidence, OUT / 'append' / f'epoch{epoch}')
                common.atomic_json(OUT / f'ood_epoch{epoch}_append.json', append)
            require(read(OUT / 'rl/FINISHED.json')['progress']['questions_seen'] == 100000,
                    'Exactly two epochs must finish')
            final = OUT / 'final_report'
            child([str(PYTHON), str(ROOT / 'scripts/report_decider_amazon_candidate_campaign.py'),
                   '--campaign', str(OUT), '--data', str(DATA), '--out', str(final)], 'final_report')
            verify_seal(final)
            final_evidence = {str(final / name): common.digest(final / name) for name in ('COMPLETE', 'comparison.json', 'report.md')}
            append = append_immutable_report(final / 'report.md', 'decider-amazon-sasrec-rl50k-final-20261011',
                     'Amazon 三域 SASRec 候选选择：双卡 RL 两轮完整结果', final_evidence, OUT / 'append/final')
            common.atomic_json(OUT / 'final_append.json', append)
            evidence = {str(p): common.digest(p) for p in [OUT / 'campaign_plan.json', OUT / 'smoke_audit.json',
                        OUT / 'rl/FINISHED.json', OUT / 'rl_epoch1_proof.json', OUT / 'rl_epoch2_proof.json',
                        OUT / 'final_append.json', *[final / name for name in ('COMPLETE', 'comparison.json', 'report.md')],
                        OUT / 'ood/epoch1/COMPLETE', OUT / 'ood/epoch2/COMPLETE',
                        OUT / 'candidate_test/sft_epoch1_step4375/COMPLETE',
                        OUT / 'candidate_test/rl_epoch1/COMPLETE', OUT / 'candidate_test/rl_epoch2/COMPLETE']}
            common.atomic_json(OUT / 'COMPLETE', {'status': 'PASS', 'finished_at': now(),
                               'n_train': 50000, 'epochs': 2, 'evidence_sha256': evidence})
            status('complete', 'complete')
        except BaseException as error:
            status('stopped' if isinstance(error, CampaignStopped) else 'failed', 'stopped' if isinstance(error, CampaignStopped) else 'failed', error=repr(error))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--prepared', type=Path)
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        require(args.prepared is not None, '--prepare needs the sealed selection directory')
        print(json.dumps({'status': 'PASS', 'plan': freeze(args.prepared)['schema']}))
        return
    with (OUT / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = verify_plan()
        if (OUT / 'COMPLETE').exists():
            require(read(OUT / 'COMPLETE')['status'] == 'PASS', 'Invalid completion')
            verify_seal(OUT)
            for target in [OUT / 'ood/epoch1', OUT / 'ood/epoch2',
                           OUT / 'final_report',
                           *[OUT / 'candidate_test' / label for label in ('sft_epoch1_step4375', 'rl_epoch1', 'rl_epoch2')]]:
                verify_seal(target)
            return
        try:
            execute(plan)
        except BaseException as error:
            status('stopped' if isinstance(error, CampaignStopped) else 'failed',
                   'stopped' if isinstance(error, CampaignStopped) else 'failed', error=repr(error))
            raise


if __name__ == '__main__':
    def interrupted(*_):
        raise KeyboardInterrupt('Reap only own process groups and release GPU locks; preserve checkpoints')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    main()
