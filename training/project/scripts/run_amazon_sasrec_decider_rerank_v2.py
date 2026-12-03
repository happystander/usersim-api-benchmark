"""Wait for the finished RL evaluation, then train and test natural reranking."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import time

from amazon_rerank_campaign_common import (
    ROOT, OUT, DATA, PREVIOUS, MODEL, SFT, RL, PYTHON, DOMAINS, DEVICES, LOCKS,
    atomic_json, digest, environment, now, read, require, status, verify_files, verify_seal,
)

TRIALS = (
    {'trial_id': 'bce_lr1e3', 'objective': 'bce', 'n_negatives': 1, 'lr': .001},
    {'trial_id': 'bce_lr3e4', 'objective': 'bce', 'n_negatives': 1, 'lr': .0003},
    {'trial_id': 'softmax16_lr1e3', 'objective': 'sampled_softmax', 'n_negatives': 16, 'lr': .001},
)
RECIPE = {'hidden_dim': 128, 'global_batch': 256, 'min_epochs': 20, 'max_epochs': 200,
          'eval_every_epochs': 5, 'patience': 10, 'workers': 4}
STOP = False


class CampaignStopped(RuntimeError):
    pass


def source_names():
    import train_amazon_sasrec_v2 as training
    import build_decider_amazon_natural_rerank as build
    import evaluate_decider_amazon_natural_rerank as evaluate
    import report_amazon_sasrec_decider_rerank_v2 as report
    own = ('scripts/amazon_rerank_campaign_common.py', 'scripts/run_amazon_sasrec_decider_rerank_v2.py',
           'scripts/launch_amazon_sasrec_decider_rerank_v2.py', 'scripts/check_amazon_sasrec_decider_rerank_v2.py',
           'scripts/preflight_amazon_sasrec_decider_rerank_v2.py',
           'scripts/report_amazon_sasrec_decider_rerank_v2.py',
           'scripts/build_amazon_sasrec_rerank_v2_data.py', 'scripts/audit_amazon_sasrec_rerank_v2_data.py',
           'scripts/append_mixed_experiment_report.py', 'scripts/run_decider_latest_rating_ood.py',
           'src/decider_usersim/data.py', 'src/decider_usersim/movielens_stage2.py',
           'vendor/decider/decider/systemone.py')
    return tuple(dict.fromkeys((*own, *training.SOURCES, *build.SOURCES, *evaluate.SOURCES, *report.SOURCES)))


def guard(stage):
    if STOP or (OUT / 'control.json').exists():
        if (OUT / 'control.json').exists():
            require(read(OUT / 'control.json').get('stop') is True, 'Unknown campaign control request')
        raise CampaignStopped('Stop requested during ' + stage)


def verify_dataset():
    collection = read(DATA / 'manifest.json')
    verify_seal(DATA)
    require(collection.get('status') == 'PASS' and collection['cutoff'] == 1608823676788,
            'Wrong legal training prefix cutoff')
    require(set(collection['domains']) == set(DOMAINS), 'Three exact Amazon domains are required')
    require(collection['counts']['validation'] == 5000 and collection['counts']['test'] == 5000,
            'Keep the original complete validation and test cohorts')
    require(collection.get('all_original_validation_test_targets_preserved') is True
            and collection.get('split_target_overlap') == 0 and collection.get('gt_injection') is False,
            'Held-out identities, split isolation, or natural candidate policy differs')
    evidence = {str(DATA / name): digest(DATA / name) for name in ('manifest.json', 'COMPLETE')}
    for domain, description in collection['domains'].items():
        directory = DATA / description['directory']
        require(directory.resolve() == (DATA / domain).resolve(), 'Dataset domain path escaped')
        require(digest(directory / 'manifest.json') == description['manifest_sha256']
                and digest(directory / 'COMPLETE') == description['complete_sha256'], 'Domain data seal changed')
        verify_seal(directory)
        manifest = read(directory / 'manifest.json')
        for name in ('manifest.json', 'COMPLETE'):
            evidence[str(directory / name)] = digest(directory / name)
        for specification in manifest['files'].values():
            path = directory / specification['file']
            require(path.resolve().is_relative_to(directory.resolve()) and path.stat().st_size == specification['bytes']
                    and digest(path) == specification['sha256'], 'Dataset file changed')
            evidence[str(path)] = specification['sha256']
    audit = read(DATA.with_suffix('.audit.json'))
    verify_audit_binding(audit, DATA)
    evidence[str(DATA.with_suffix('.audit.json'))] = digest(DATA.with_suffix('.audit.json'))
    evidence.update(audit['evidence_sha256'])
    evidence.update(audit['source_sha256'])
    for pinned in (collection['source_evidence_sha256'], collection['source_builder_sha256']):
        verify_files(pinned)
        evidence.update(pinned)
    return collection, evidence


def verify_audit_binding(audit, directory):
    directory = Path(directory).resolve()
    require(audit['status'] == 'PASS' and Path(audit['directory']).resolve() == directory,
            'Real full dataset audit must bind this exact dataset')
    manifest = directory / 'manifest.json'
    pins = [value for name, value in audit['evidence_sha256'].items() if Path(name).resolve() == manifest]
    require(len(pins) == 1 and pins[0] == digest(manifest), 'Dataset audit binds another collection manifest')
    verify_files(audit['evidence_sha256'])
    verify_files(audit['source_sha256'])


def freeze(k):
    require(k in (10, 20, 50), 'Only the stated whole-pool candidate sizes are allowed')
    collection, evidence = verify_dataset()
    sources = {str(ROOT / name): digest(ROOT / name) for name in source_names()}
    checks = read(OUT / 'cpu_checks.json')
    require(checks['status'] == 'PASS' and checks['source_sha256'] == sources,
            'Actual CPU tests must bind the final source closure')
    verify_files(checks['test_sha256'])
    require(checks['log_sha256'] == digest(OUT / 'cpu_checks.log'), 'CPU test log changed')
    preflight = read(OUT / 'real_cpu_preflight.json')
    require(preflight['status'] == 'PASS' and preflight['source_sha256'] == sources
            and preflight['test_used_for_selection'] is False
            and preflight['test_labels_loaded_by_trainer'] is False
            and set(preflight['domains']) == set(DOMAINS) and preflight['legacy_test_n'] == 5000,
            'All real datasets and original reference must pass the final CPU preflight')
    verify_files(preflight['evidence_sha256'])
    evidence.update(preflight['evidence_sha256'])
    evidence[str(OUT / 'real_cpu_preflight.json')] = digest(OUT / 'real_cpu_preflight.json')
    import evaluate_decider_benchmarks as common
    import evaluate_decider_amazon_natural_rerank as evaluator
    base, sft = common.model_identity(str(MODEL), str(SFT), str(ROOT / 'configs/decider_model_lock.json'))
    other_base, rl = common.model_identity(str(MODEL), str(RL), str(ROOT / 'configs/decider_model_lock.json'))
    require(base == other_base, 'Reranker policies must use the same original v8 backbone')
    evaluator.verify_policy(sft, 'sft4375')
    evaluator.verify_policy(rl, 'rl2084')
    previous_plan = PREVIOUS / 'campaign_plan.json'
    require(previous_plan.is_file(), 'Missing experiment that must finish first')
    evidence[str(previous_plan)] = digest(previous_plan)
    metadata = ROOT / 'data/processed/decider_amazon_sasrec_candidates_20261011/metadata_0core_valid_v1/metadata.sqlite3'
    metadata_shas = {value for name, value in collection['source_evidence_sha256'].items()
                     if name.endswith('/metadata_0core_valid_v1/metadata.sqlite3')}
    require(len(metadata_shas) == 1 and digest(metadata) in metadata_shas,
            'Reranker metadata must match the audited original dataset metadata')
    evidence[str(metadata)] = digest(metadata)
    for path in (OUT / 'cpu_checks.json', OUT / 'cpu_checks.log'):
        evidence[str(path)] = digest(path)
    plan = {'schema': 'amazon_sasrec_decider_natural_rerank_campaign_v2',
            'physical_devices': list(DEVICES), 'world_size': 2,
            'wait_for_complete': str(PREVIOUS), 'data': str(DATA), 'dataset': collection,
            'candidate_k': k, 'gt_injection': False, 'max_native_tokens': 10000,
            'validation_questions': 5000, 'test_questions': 5000,
            'trials': list(TRIALS), 'recipe': RECIPE,
            'selection': 'Per-domain all-cohort validation NDCG@10; Recall@10 then trial order break ties; no test feedback',
            'base': base, 'policies': {'sft4375': sft, 'rl2084': rl},
            'source_sha256': sources, 'evidence_sha256': evidence}
    if (OUT / 'plan.json').exists():
        require(read(OUT / 'plan.json') == plan, 'Cannot change a previously frozen campaign')
    else:
        atomic_json(OUT / 'plan.json', plan)
    return plan


def verify_plan():
    plan = read(OUT / 'plan.json')
    require(plan['schema'] == 'amazon_sasrec_decider_natural_rerank_campaign_v2'
            and plan['physical_devices'] == [6, 7] and plan['world_size'] == 2
            and plan['gt_injection'] is False and plan['candidate_k'] in (10, 20, 50), 'Wrong authorized campaign')
    verify_files(plan['source_sha256'])
    verify_files(plan['evidence_sha256'])
    for identity in (plan['base'], *plan['policies'].values()):
        verify_files({str(Path(identity['path']) / name): value for name, value in identity['files_sha256'].items()})
    return plan


def wait_for_previous(plan):
    while not (PREVIOUS / 'COMPLETE').exists():
        guard('previous complete evaluation')
        previous = read(PREVIOUS / 'campaign_status.json')
        require(previous['state'] not in ('failed', 'stopped'), 'The earlier evaluation needs repair or explicit resumption')
        status('waiting', 'previous_seven_domain_evaluation', previous_stage=previous['stage'])
        time.sleep(20)
    require(read(PREVIOUS / 'COMPLETE')['status'] == 'PASS', 'Previous experiment did not pass')
    verify_seal(PREVIOUS)
    verify_seal(PREVIOUS / 'ood/epoch2')
    verify_seal(PREVIOUS / 'final_report')
    atomic_json(OUT / 'previous_evaluation_complete.json',
                {'status': 'PASS', 'time': now(), 'complete_sha256': digest(PREVIOUS / 'COMPLETE'),
                 'epoch2_complete_sha256': digest(PREVIOUS / 'ood/epoch2/COMPLETE'),
                 'final_report_complete_sha256': digest(PREVIOUS / 'final_report/COMPLETE')})


def torchrun(script, *args):
    return [str(PYTHON), '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
            str(ROOT / 'scripts' / script), *map(str, args)]


def child(command, stage, *, cpu=False):
    verify_plan()
    guard(stage)
    status('running', stage)
    with (OUT / (stage + '.log')).open('a', buffering=1) as log:
        env = environment()
        if cpu:
            env['CUDA_VISIBLE_DEVICES'] = ''
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        stop_sent = False
        stop_deadline = None
        try:
            atomic_json(OUT / (stage + '_launch.json'), {'time': now(), 'pid': process.pid, 'command': command})
            while process.poll() is None:
                if (STOP or (OUT / 'control.json').exists()) and not stop_sent:
                    if (OUT / 'control.json').exists():
                        require(read(OUT / 'control.json').get('stop') is True, 'Unknown campaign control request')
                    os.killpg(process.pid, signal.SIGTERM)
                    stop_sent = True
                    stop_deadline = time.monotonic() + 60
                if stop_sent and time.monotonic() >= stop_deadline:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    break
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
            if stop_sent:
                raise CampaignStopped('Stopped own child safely during ' + stage)
            require(process.returncode == 0, stage + ' failed; inspect its preserved log')
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def train_command(domain, trial, *, smoke=False, stop_after_epoch=0):
    target = OUT / ('smoke' if smoke else 'sasrec') / domain / trial['trial_id']
    args = ['train', '--data', DATA / domain, '--out', target, '--hidden-dim', '128',
            '--lr', trial['lr'], '--objective', trial['objective'], '--n-negatives', trial['n_negatives'],
            '--global-batch', '64' if smoke else '256', '--min-epochs', '1' if smoke else '20',
            '--max-epochs', '2' if smoke else '200', '--eval-every-epochs', '1' if smoke else '5',
            '--patience', '10', '--workers', '0' if smoke else '4']
    if smoke:
        args += ['--smoke', '--train-limit', '128', '--validation-limit', '32', '--max-updates', '4']
    if stop_after_epoch:
        args += ['--stop-after-epoch', stop_after_epoch]
    if (target / 'run_config.json').exists():
        args += ['--resume', 'auto']
    return torchrun('train_amazon_sasrec_v2.py', *args), target


def smoke_checkpoint(checkpoint, target):
    """Bind a saved smoke checkpoint to its exact owned run and counters."""
    import train_amazon_sasrec_v2 as trainer
    checkpoint, target = Path(checkpoint).resolve(), Path(target).resolve()
    require(checkpoint.parent == (target / 'checkpoints').resolve(), 'Smoke checkpoint escaped its run')
    marker = verify_seal(checkpoint)
    require(marker.get('schema') == 'amazon_sasrec_v2_checkpoint_v1'
            and set(marker.get('files_sha256', {})) == {'model.pt', 'config.json', 'progress.json', 'training_state.pt'},
            'Smoke checkpoint lacks the exact model/optimizer/RNG artifact set')
    config, progress = read(checkpoint / 'config.json'), read(checkpoint / 'progress.json')
    require(config == read(target / 'run_config.json') and config.get('smoke') is True
            and config.get('world_size') == 2 and config.get('global_batch') == 64
            and config.get('training_windows') == 128 and config.get('updates_per_epoch') == 2
            and config.get('max_epochs') == 2 and config.get('physical_devices') == [6, 7],
            'Smoke checkpoint changed its exact two-rank four-update recipe')
    trainer.validate_progress(progress, config)
    return {'status': 'PASS', 'checkpoint': str(checkpoint), 'progress': progress,
            'complete_sha256': digest(checkpoint / 'COMPLETE')}


def smoke_first_proof(target):
    path = OUT / 'smoke_epoch1_proof.json'
    first = read(path)
    actual = smoke_checkpoint(first['checkpoint'], target)
    progress = actual['progress']
    require(first == actual and progress['epoch'] == 1 and progress['update'] == 2
            and progress['next_batch'] == 0, 'Original first-epoch smoke proof changed')
    return first


def verify_smoke_resume_audit(path, target, expected=None):
    audit = read(path)
    require(audit.get('status') == 'PASS' and audit.get('optimizer_and_rank_rng_loaded') is True
            and isinstance(audit.get('checkpoint'), str), 'Smoke optimizer/RNG resume is not proven')
    checkpoint = smoke_checkpoint(audit['checkpoint'], target)
    progress = checkpoint['progress']
    require((progress['epoch'], progress['update'], progress['next_batch']) in ((1, 2, 0), (1, 3, 1), (2, 4, 0)),
            'Smoke phase2 resumed from an unexpected checkpoint')
    require(audit['checkpoint'] == checkpoint['checkpoint']
            and audit.get('complete_sha256') == checkpoint['complete_sha256']
            and audit.get('progress') == progress, 'Smoke resume audit differs from its sealed checkpoint')
    if expected is not None:
        require(checkpoint == expected, 'Original smoke restore did not load the exact first epoch')
    return checkpoint


def archive_smoke_original_resumes(target, first, *, required=False):
    """Keep the actual CP2 rank audits before a CP3/CP4 retry overwrites them."""
    archive = OUT / 'smoke_original_cp2_resume_audits'
    archive.mkdir(parents=True, exist_ok=True)
    if (archive / 'COMPLETE').exists():
        marker = verify_seal(archive)
        require(marker.get('first_proof_sha256') == digest(OUT / 'smoke_epoch1_proof.json')
                and marker.get('first_checkpoint') == first
                and set(marker.get('files_sha256', {})) == {'resume_audit.rank0.json', 'resume_audit.rank1.json'},
                'Original smoke restore archive changed its first checkpoint proof')
        for rank in range(2):
            verify_smoke_resume_audit(archive / f'resume_audit.rank{rank}.json', target, first)
        return archive
    for rank in range(2):
        destination = archive / f'resume_audit.rank{rank}.json'
        if destination.exists():
            verify_smoke_resume_audit(destination, target, first)
            continue
        source = target / f'resume_audit.rank{rank}.json'
        if not source.exists():
            continue
        audit = read(source)
        # An interrupted first epoch can have CP1 audits; those are not CP2 proof.
        if audit.get('checkpoint') != first['checkpoint']:
            continue
        verify_smoke_resume_audit(source, target, first)
        temporary = destination.with_name(destination.name + f'.tmp.{os.getpid()}')
        with temporary.open('wb') as stream:
            stream.write(source.read_bytes()); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, destination)
    paths = [archive / f'resume_audit.rank{rank}.json' for rank in range(2)]
    complete = all(path.exists() for path in paths)
    require(complete or not required, 'Cannot retry advanced smoke without both original CP2 optimizer/RNG audits')
    if not complete:
        return None
    atomic_json(archive / 'COMPLETE', {'status': 'PASS', 'first_checkpoint': first,
                'first_proof_sha256': digest(OUT / 'smoke_epoch1_proof.json'),
                'files_sha256': {path.name: digest(path) for path in paths}})
    return archive


def smoke():
    if (OUT / 'smoke_audit.json').exists():
        audit = read(OUT / 'smoke_audit.json')
        require(audit['status'] == 'PASS' and audit['epoch_boundary_resume_verified'] is True
                and audit.get('original_cp2_optimizer_rng_restored') is True,
                'Existing smoke verification is incomplete')
        verify_files(audit['evidence_sha256'])
        return
    trial = TRIALS[-1]
    domain = 'amazon_office'
    command, target = train_command(domain, trial, smoke=True, stop_after_epoch=1)
    first_path = OUT / 'smoke_epoch1_proof.json'
    if not first_path.exists():
        require(not (target / 'FINISHED.json').exists(), 'Finished smoke lacks its original first epoch proof')
        pointer = target / 'latest_checkpoint.txt'
        epoch = read(Path(pointer.read_text().strip()) / 'progress.json')['epoch'] if pointer.exists() else 0
        if epoch < 1:
            child(command, 'smoke_epoch1')
        pointer = target / 'latest_checkpoint.txt'
        first = smoke_checkpoint(Path(pointer.read_text().strip()), target)
        progress = first['progress']
        require(progress['epoch'] == 1 and progress['update'] == 2 and progress['next_batch'] == 0,
                'Smoke must stop at the complete first epoch before exact resume')
        atomic_json(first_path, first)
    first_proof = smoke_first_proof(target)
    archive_smoke_original_resumes(target, first_proof)
    if not (target / 'FINISHED.json').exists():
        latest = smoke_checkpoint(Path((target / 'latest_checkpoint.txt').read_text().strip()), target)
        require((latest['progress']['epoch'], latest['progress']['update'], latest['progress']['next_batch'])
                in ((1, 2, 0), (1, 3, 1), (2, 4, 0)), 'Unexpected smoke state before phase2 retry')
        archive_smoke_original_resumes(target, first_proof, required=latest['progress']['update'] > 2)
        command, _ = train_command(domain, trial, smoke=True)
        try:
            child(command, 'smoke_epoch2')
        finally:
            # Preserve CP2 restore evidence even if this attempt raises before FINISHED.
            archive_smoke_original_resumes(target, first_proof)
    done = read(target / 'FINISHED.json')
    progress = done['progress']
    require(done['status'] == 'PASS' and progress['epoch'] == 2 and progress['update'] == 4
            and progress['next_batch'] == 0,
            'Two-epoch worst-catalog smoke must finish exactly four updates')
    require(smoke_checkpoint(done['latest_checkpoint'], target)['progress'] == progress,
            'Smoke FINISHED differs from its exact completed checkpoint')
    evidence = {str(target / name): digest(target / name) for name in ('FINISHED.json', 'run_config.json')}
    archive = archive_smoke_original_resumes(target, first_proof, required=True)
    verify_seal(Path(first_proof['checkpoint']))
    for checkpoint in {done['best_checkpoint'], done['latest_checkpoint'], first_proof['checkpoint']}:
        marker = verify_seal(checkpoint)
        evidence[str(Path(checkpoint) / 'COMPLETE')] = digest(Path(checkpoint) / 'COMPLETE')
        for name, value in marker.get('files_sha256', {}).items():
            evidence[str(Path(checkpoint) / name)] = value
    require(digest(Path(first_proof['checkpoint']) / 'COMPLETE') == first_proof['complete_sha256'],
            'First epoch checkpoint changed during smoke resume')
    evidence[str(OUT / 'smoke_epoch1_proof.json')] = digest(OUT / 'smoke_epoch1_proof.json')
    evidence[str(archive / 'COMPLETE')] = digest(archive / 'COMPLETE')
    current_restore = []
    for rank in range(2):
        original = archive / f'resume_audit.rank{rank}.json'
        verify_smoke_resume_audit(original, target, first_proof)
        evidence[str(original)] = digest(original)
        path = target / f'resume_audit.rank{rank}.json'
        restored = verify_smoke_resume_audit(path, target)
        current_restore.append(restored)
        evidence[str(path)] = digest(path)
        restored_marker = verify_seal(restored['checkpoint'])
        evidence[str(Path(restored['checkpoint']) / 'COMPLETE')] = restored['complete_sha256']
        for name, sha in restored_marker['files_sha256'].items():
            evidence[str(Path(restored['checkpoint']) / name)] = sha
    require(current_restore[0] == current_restore[1], 'Smoke ranks resumed from different checkpoint states')
    atomic_json(OUT / 'smoke_audit.json', {'status': 'PASS', 'time': now(), 'physical_devices': [6, 7],
                'epoch_boundary_resume_verified': True, 'original_cp2_optimizer_rng_restored': True,
                'latest_resume_checkpoint': current_restore[0], 'evidence_sha256': evidence})


def choose_trials(results):
    require(len(results) == len(TRIALS) and {r['trial_id'] for r in results} == {t['trial_id'] for t in TRIALS},
            'All validation-only trial results must be present')
    require({r['order'] for r in results} == {0, 1, 2}, 'Missing unique frozen trial order')
    for result in results:
        for key in ('ndcg_at_10', 'recall_at_10'):
            value = result['best_validation'][key]
            require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1,
                    'Validation selection requires finite all-cohort probabilities')
    return max(results, key=lambda r: (r['best_validation']['ndcg_at_10'],
                                      r['best_validation']['recall_at_10'], -r['order']))


def verify_trial_completion(domain, trial, target, done, config):
    require(done['status'] == 'PASS' and done['selection_metric'] == 'all_cohort_ndcg_at_10'
            and done.get('test_used_for_selection') is False
            and done['config_sha256'] == digest(target / 'run_config.json')
            and done['data_identity'] == config['data_identity']
            and done['source_sha256'] == config['source_sha256'], 'Incomplete or mismatched trial proof')
    require(config['schema'] == 'amazon_sasrec_v2_training_v1' and config['domain'] == domain
            and Path(config['out']).resolve() == target.resolve()
            and Path(config['data']).resolve() == (DATA / domain).resolve()
            and config['data_identity']['manifest_sha256'] == digest(DATA / domain / 'manifest.json')
            and config['smoke'] is False and config.get('train_limit') == 0
            and config.get('validation_limit') == 0 and config.get('max_updates') == 0,
            'Trial changed data or reduced production coverage')
    for key, value in RECIPE.items():
        require(config[key] == value, 'Trial differs from frozen training recipe: ' + key)
    for key in ('lr', 'objective', 'n_negatives'):
        require(config[key] == trial[key], 'Trial differs from its validation-only label')
    require(config['model']['hidden_dim'] == 128 and config['model']['num_layers'] == 2
            and config['model']['num_heads'] == 2 and config['model']['max_length'] == 200,
            'Different SASRec model structure')
    require(20 <= done['progress']['epoch'] <= 200
            and done['best_validation']['n_questions'] == config['validation_count']
            == read(DATA / domain / 'manifest.json')['counts']['validation'], 'Wrong validation cohort or fit budget')
    verify_files({str(ROOT / name): value for name, value in config['source_sha256'].items()})


def train_and_select():
    import decider_usersim.amazon_sasrec_v2 as sas
    domains, evidence = {}, {}
    for domain in DOMAINS:
        results = []
        for order, trial in enumerate(TRIALS):
            command, target = train_command(domain, trial)
            if not (target / 'FINISHED.json').exists():
                child(command, 'train_' + domain + '_' + trial['trial_id'])
            done, config = read(target / 'FINISHED.json'), read(target / 'run_config.json')
            verify_trial_completion(domain, trial, target, done, config)
            checkpoint = Path(done['best_checkpoint'])
            require(checkpoint.resolve().is_relative_to((target / 'checkpoints').resolve()), 'Checkpoint escaped its trial')
            sas.checkpoint_identity(checkpoint, config)
            require(digest(checkpoint / 'COMPLETE') == done['best_checkpoint_complete_sha256'], 'Selected model changed')
            result = {'trial_id': trial['trial_id'], 'order': order, 'out': str(target),
                      'finished_sha256': digest(target / 'FINISHED.json'), 'config_sha256': digest(target / 'run_config.json'),
                      'best_checkpoint': str(checkpoint), 'best_checkpoint_complete_sha256': digest(checkpoint / 'COMPLETE'),
                      'best_validation': done['best_validation'], 'completed_epochs': done['progress']['epoch']}
            results.append(result)
            for path in (target / 'FINISHED.json', target / 'run_config.json', checkpoint / 'COMPLETE'):
                evidence[str(path)] = digest(path)
        winner = choose_trials(results)
        domains[domain] = {'trial_id': winner['trial_id'], 'checkpoint': winner['best_checkpoint'],
                           'best_validation': winner['best_validation'], 'trial_results': results}
    selection = {'schema': 'amazon_sasrec_v2_val_selected_models_v1', 'status': 'PASS',
                 'selection_metric': 'all_cohort_ndcg_at_10', 'test_used_for_selection': False,
                 'selected_at': now(), 'domains': domains, 'evidence_sha256': evidence}
    path = OUT / 'selected_models.json'
    if path.exists():
        prior = read(path)
        require(prior['domains'] == domains and prior['evidence_sha256'] == evidence
                and prior['test_used_for_selection'] is False, 'Validation-only selection changed after test exposure')
        selection = prior
    else:
        atomic_json(path, selection)
    import report_amazon_sasrec_decider_rerank_v2 as report
    report.verify_selected_models(path, OUT, DATA, {})
    return selection


def rank_and_rerank(plan, selection):
    selected_sha = digest(OUT / 'selected_models.json')
    k = plan['candidate_k']
    for domain in DOMAINS:
        for split in ('validation', 'test'):
            target = OUT / 'ranked' / split / domain
            if not (target / 'COMPLETE').exists():
                args = ['rank', '--data', DATA / domain, '--checkpoint', selection['domains'][domain]['checkpoint'],
                        '--queries', DATA / domain / f'queries_{split}.jsonl', '--out', target, '--k', k,
                        '--policy', 'sasrec']
                if (target / 'run_config.json').exists():
                    args += ['--resume']
                child(torchrun('train_amazon_sasrec_v2.py', *args), 'rank_' + domain + '_' + split)
            verify_seal(target)
            require(digest(OUT / 'selected_models.json') == selected_sha, 'Selection changed during test ranking')
            popular = OUT / 'popularity' / split / domain
            if not (popular / 'COMPLETE').exists():
                args = ['rank', '--data', DATA / domain,
                        '--queries', DATA / domain / f'queries_{split}.jsonl', '--out', popular,
                        '--k', k, '--policy', 'popularity', '--cpu']
                if (popular / 'run_config.json').exists():
                    args += ['--resume']
                child([str(PYTHON), str(ROOT / 'scripts/train_amazon_sasrec_v2.py'), *map(str, args)],
                      'popularity_' + domain + '_' + split, cpu=True)
            verify_seal(popular)
    native, labels = OUT / 'native/test', OUT / 'labels/test'
    if not (native / 'COMPLETE').exists() or not (labels / 'COMPLETE').exists():
        require(not native.exists() and not labels.exists(), 'Incomplete native cache must be archived and rebuilt before resume')
        command = [str(PYTHON), str(ROOT / 'scripts/build_decider_amazon_natural_rerank.py'),
                   '--raw-history', *[str(DATA / domain / 'raw_test.jsonl') for domain in DOMAINS],
                   '--rankings', *[str(OUT / 'ranked/test' / domain / 'predictions.jsonl') for domain in DOMAINS],
                   '--metadata-db', str(ROOT / 'data/processed/decider_amazon_sasrec_candidates_20261011/metadata_0core_valid_v1/metadata.sqlite3'),
                   '--model', str(MODEL), '--out', str(native), '--labels-out', str(labels),
                   '--split', 'test', '--k', str(k), '--expected-rows', '5000', '--seed', '20261013']
        child(command, 'build_natural_native_test', cpu=True)
    verify_seal(native)
    verify_seal(labels)
    for policy, adapter in (('sft4375', SFT), ('rl2084', RL)):
        target = OUT / 'inference' / policy
        if not (target / 'COMPLETE').exists():
            args = ['evaluate', '--data', native, '--adapter', adapter, '--policy', policy,
                    '--out', target, '--devices', '6,7']
            if (target / 'run_config.json').exists():
                args += ['--resume']
            child(torchrun('evaluate_decider_amazon_natural_rerank.py', *args), 'rerank_' + policy)
        verify_seal(target)


def execute(plan):
    wait_for_previous(plan)
    from run_decider_latest_rating_ood import require_free_gpus
    with ExitStack() as stack:
        while True:
            guard('GPU wait')
            attempt = ExitStack()
            try:
                for path in LOCKS:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    lock = attempt.enter_context(path.open('a'))
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                snapshot = require_free_gpus(DEVICES)
            except (BlockingIOError, RuntimeError) as error:
                attempt.close()
                status('waiting', 'gpu_availability', reason=str(error))
                time.sleep(20)
            else:
                stack.enter_context(attempt)
                break
        atomic_json(OUT / 'gpu_before.json', snapshot)
        verify_plan()
        smoke()
        selection = train_and_select()
        rank_and_rerank(plan, selection)
        report = OUT / 'final_report'
        if not (report / 'COMPLETE').exists():
            child([str(PYTHON), str(ROOT / 'scripts/report_amazon_sasrec_decider_rerank_v2.py'),
                   '--campaign', str(OUT), '--data', str(DATA), '--out', str(report)], 'final_report', cpu=True)
        verify_seal(report)
        from append_mixed_experiment_report import append_immutable_report
        evidence = {str(report / name): digest(report / name) for name in ('COMPLETE', 'comparison.json', 'report.md')}
        receipt = append_immutable_report(report / 'report.md', 'amazon-sasrec-natural-decider-rerank-v2-20261013',
                    'Amazon 三域：重训 SASRec 与 Decider 概率重排', evidence, OUT / 'append')
        atomic_json(OUT / 'append_receipt.json', receipt)
        evidence.update({str(OUT / name): digest(OUT / name) for name in
                        ('plan.json', 'smoke_audit.json', 'selected_models.json', 'previous_evaluation_complete.json', 'append_receipt.json')})
        atomic_json(OUT / 'COMPLETE', {'status': 'PASS', 'finished_at': now(),
                    'n_test': 5000, 'candidate_k': plan['candidate_k'], 'evidence_sha256': evidence})
        status('complete', 'complete')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--k', type=int, default=10)
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        print({'status': 'PASS', 'plan': freeze(args.k)['schema']})
        return
    with (OUT / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = verify_plan()
        if (OUT / 'COMPLETE').exists():
            verify_seal(OUT)
            return
        try:
            execute(plan)
        except BaseException as error:
            status('stopped' if isinstance(error, CampaignStopped) else 'failed',
                   'stopped' if isinstance(error, CampaignStopped) else 'failed', error=repr(error))
            raise


if __name__ == '__main__':
    def stop(*_):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    main()
