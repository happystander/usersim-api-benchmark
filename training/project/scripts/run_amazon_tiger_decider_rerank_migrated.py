"""Continue the preserved TIGER experiment on current-host GPUs 3,6,7."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time

import amazon_tiger_migrated_campaign_common as c

STOP = False


class CampaignStopped(RuntimeError):
    pass


def source_names():
    import train_amazon_tiger_four_gpu as training
    import rank_amazon_tiger_four_gpu as ranking
    import evaluate_decider_amazon_natural_rerank_four_gpu as evaluation
    import build_amazon_tiger_natural_rerank as building
    import report_amazon_tiger_decider_rerank_migrated as report
    names = ['scripts/amazon_tiger_migrated_campaign_common.py',
             'scripts/run_amazon_tiger_decider_rerank_migrated.py',
             'scripts/launch_amazon_tiger_decider_rerank_migrated.py',
             'scripts/check_amazon_tiger_decider_rerank_migrated.py',
             'scripts/append_mixed_experiment_report.py', 'scripts/run_decider_latest_rating_ood.py']
    for mod in (training, ranking, evaluation, building, report):
        names.extend(mod.SOURCES)
    return tuple(dict.fromkeys(names))


def guard(stage):
    path = c.OUT / 'control.json'
    if STOP or path.exists():
        if path.exists():
            c.require(c.read(path).get('stop') is True, 'Unknown migrated campaign control request')
        raise CampaignStopped('Stop requested during ' + stage)


def old_office_endpoints():
    out = c.ORIGINAL / 'tiger/amazon_office'
    latest = Path((out / 'latest_checkpoint.txt').read_text().strip()).resolve()
    best = Path(c.read(out / 'best_checkpoint.json')['path']).resolve()
    for path in (latest, best):
        c.require(path.is_relative_to((out / 'checkpoints').resolve()), 'Original checkpoint escaped the archive')
        c.verify_seal(path)
    return latest, best


def communication_evidence():
    directory = c.ROOT / 'results/l20_return_migration_20261015'
    proof_path = directory / 'nccl_three_rank_probe.json'
    script, log = (directory / ('nccl_three_rank_probe.' + suffix) for suffix in ('py', 'log'))
    proof = c.read(proof_path)
    expected = {str(directory / f'nccl_probe.rank{rank}.json') for rank in range(3)}
    c.require(proof['status'] == 'PASS' and proof['physical_devices'] == list(c.DEVICES)
              and proof['communication_environment'] == c.COMMUNICATION_ENV
              and proof['script_sha256'] == c.digest(script)
              and set(proof['rank_evidence']) == expected,
              'The exact current-host three-rank NCCL transport probe must pass')
    c.verify_files(proof['rank_evidence'])
    for rank in range(3):
        row = c.read(directory / f'nccl_probe.rank{rank}.json')
        c.require(row['status'] == 'PASS' and row['rank'] == rank and row['world_size'] == 3
                  and row['sum'] == 6.0 and row['physical_devices'] == list(c.DEVICES)
                  and row['communication_environment'] == {key: c.COMMUNICATION_ENV[key]
                       for key in ('NCCL_IB_DISABLE', 'NCCL_P2P_DISABLE')},
                  'A current-host communication rank failed or used another topology')
    return {**proof['rank_evidence'], **{str(path): c.digest(path) for path in (proof_path, script, log)}}


def freeze():
    import report_amazon_tiger_decider_rerank_migrated as report
    import amazon_tiger_four_gpu_runtime as tiger
    migration = c.read(c.MIGRATION)
    c.require(migration['status'] == 'PASS' and migration['preserves_all_source_bytes'] is True
              and Path(migration['archive_root']).resolve() == c.ARCHIVE.resolve()
              and Path('/data2/lyq/laya_sim').resolve() == c.ARCHIVE.resolve(), 'Archive must be verified before continuation')
    original = c.read(c.ORIGINAL / 'plan.json')
    c.require(c.digest(c.ORIGINAL / 'plan.json') == '25268a10c43011ba740164433a5f5c891fb3c961eb711000429f21d89993dbc7',
              'Wrong original TIGER protocol')
    sources = {str(c.ROOT / name): c.digest(c.ROOT / name) for name in source_names()}
    checks = c.read(c.OUT / 'cpu_checks.json')
    c.require(checks['status'] == 'PASS' and checks['source_sha256'] == sources
              and checks['log_sha256'] == c.digest(c.OUT / 'cpu_checks.log'), 'Final migrated CPU checks required')
    c.verify_files(checks['test_sha256'])
    cpu_paths = [c.ROOT / 'results/tiger_world_size_migration_20261015' / name
                 for name in ('cpu_three_rank.json', 'cpu_three_rank_partial.json')]
    cpu_evidence = {}
    for cpu_path in cpu_paths:
        cpu = c.read(cpu_path)
        c.require(cpu['status'] == 'PASS', 'Actual two-to-three rank CPU bridge must pass')
        for name, sha in cpu.get('source_sha256', {}).items():
            c.require(c.digest(c.ROOT / name) == sha, 'CPU migration source changed: ' + name)
            cpu_evidence[str(c.ROOT / name)] = sha
        for proof in (cpu, cpu.get('migration_proof', {})):
            for name, sha in proof.get('evidence_sha256', {}).items():
                c.require(c.digest(name) == sha, 'CPU migration evidence changed: ' + name)
                cpu_evidence[name] = sha
    evidence = {str(path): c.digest(path) for path in
                (c.MIGRATION, c.ORIGINAL / 'plan.json', c.OUT / 'cpu_checks.json',
                 c.OUT / 'cpu_checks.log', *cpu_paths)}
    evidence.update(cpu_evidence)
    evidence.update(communication_evidence())
    dataset = c.read(c.DATA / 'manifest.json')
    c.require(dataset == original['dataset'] and dataset['counts']['validation'] == dataset['counts']['test'] == 5000,
              'The exact original held-out cohorts must remain')
    report.bind_seal(c.DATA, evidence)
    report.bind_seal(c.PREVIOUS / 'final_report', evidence)
    for domain in c.DOMAINS:
        report.bind_seal(c.DATA / domain, evidence)
        report.bind_seal(c.SEMANTICS / domain / 'semantic', evidence)
    latest, best = old_office_endpoints()
    latest_id, best_id = tiger.checkpoint_identity(latest), tiger.checkpoint_identity(best)
    for identity in (latest_id, best_id):
        report.bind_seal(identity['path'], evidence)
    stopped = c.read(c.ORIGINAL / 'tiger/amazon_office/STOPPED.json')
    c.require(stopped['progress'] == latest_id['progress'], 'Migration must resume the cleanly stopped exact cursor')
    allow = {'schema': 'amazon_tiger_legacy_checkpoint_allowlist_v1', 'status': 'PASS', 'checkpoints': {}}
    for domain in c.DOMAINS[:2]:
        out = c.ORIGINAL / 'tiger' / domain
        done = c.read(out / 'FINISHED.json')
        identity = tiger.checkpoint_identity(done['best_checkpoint'])
        c.require(done['status'] == 'PASS' and done.get('test_used_for_selection') is False,
                  'Reuse only completed original validation-selected models')
        allow['checkpoints'][identity['complete_sha256']] = identity
        report.bind_seal(identity['path'], evidence)
    allow_path = c.OUT / 'legacy_checkpoint_allowlist.json'
    if allow_path.exists():
        c.require(c.read(allow_path) == allow, 'Legacy endpoint allowlist changed')
    else:
        c.atomic_json(allow_path, allow)
    evidence[str(allow_path)] = c.digest(allow_path)
    import evaluate_decider_benchmarks as common
    import evaluate_decider_amazon_natural_rerank_four_gpu as evaluator
    base, sft = common.model_identity(str(c.MODEL), str(c.SFT), str(c.ARCHIVE / 'configs/decider_model_lock.json'))
    rl_base, rl = common.model_identity(str(c.MODEL), str(c.RL), str(c.ARCHIVE / 'configs/decider_model_lock.json'))
    c.require(base == rl_base, 'Fixed reranker controls must use the same base')
    evaluator.verify_policy(sft, 'sft4375'); evaluator.verify_policy(rl, 'rl2084')
    plan = {'schema': 'amazon_tiger_decider_natural_rerank_migrated_campaign_v1',
            'physical_devices': list(c.DEVICES), 'world_size': len(c.DEVICES),
            'original_campaign': str(c.ORIGINAL), 'original_plan_sha256': c.digest(c.ORIGINAL / 'plan.json'),
            'migration_manifest_path': str(c.MIGRATION), 'migration_manifest_sha256': c.digest(c.MIGRATION),
            'archive_root': str(c.ARCHIVE), 'data': str(c.DATA), 'dataset': dataset,
            'candidate_k': 10, 'gt_injection': False, 'max_native_tokens': 10000, 'seed': original['seed'],
            'recipe': original['recipe'], 'base': base, 'policies': {'sft4375': sft, 'rl2084': rl},
            'sasrec_campaign': str(c.PREVIOUS), 'legacy_checkpoint_allowlist': str(allow_path),
            'office_source_checkpoint': latest_id, 'office_source_best_checkpoint': best_id,
            'archive_is_read_only_input': True, 'source_sha256': sources, 'evidence_sha256': evidence}
    plan['communication_environment'] = c.COMMUNICATION_ENV
    plan['communication_proof'] = str(c.ROOT / 'results/l20_return_migration_20261015/nccl_three_rank_probe.json')
    path = c.OUT / 'plan.json'
    if path.exists():
        c.require(c.read(path) == plan, 'Cannot alter a frozen migrated experiment')
    else:
        c.atomic_json(path, plan)
    report.verify_migration_plan(plan, c.OUT, {})
    return plan


def verify_plan():
    plan = c.read(c.OUT / 'plan.json')
    c.require(plan['schema'] == 'amazon_tiger_decider_natural_rerank_migrated_campaign_v1'
              and plan['physical_devices'] == [3, 6, 7] and plan['world_size'] == 3
              and plan['communication_environment'] == c.COMMUNICATION_ENV
              and plan['candidate_k'] == 10 and plan['gt_injection'] is False, 'Wrong continued experiment')
    c.verify_files(plan['source_sha256']); c.verify_files(plan['evidence_sha256'])
    return plan


def torchrun(script, *args):
    return [str(c.PYTHON), '-B', '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=3',
            str(c.ROOT / 'scripts' / script), *map(str, args)]


def process_snapshot(pid, script, *, proc_root=Path('/proc')):
    """Bind a signal target to its owner, start time, exact script and cwd."""
    try:
        proc = Path(proc_root) / str(pid)
        if proc.stat().st_uid != os.getuid(): return None
        argv = [part.decode() for part in (proc / 'cmdline').read_bytes().split(b'\0') if part]
        if (script is not None and str(script) not in argv) or (proc / 'cwd').resolve() != c.ROOT.resolve(): return None
        fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z': return None
        return {'pid': int(pid), 'ppid': int(fields[1]), 'process_start_ticks': int(fields[19]),
                'script': str(script) if script is not None else None,
                'argv': argv, 'cwd': str(c.ROOT.resolve()), 'uid': os.getuid()}
    except (OSError, ValueError, UnicodeError, IndexError):
        return None


def same_process(identity, *, proc_root=Path('/proc')):
    current = process_snapshot(identity['pid'], identity['script'], proc_root=proc_root)
    return current is not None and all(current[key] == identity[key]
        for key in ('pid', 'process_start_ticks', 'script', 'cwd', 'uid', 'argv'))


def descendant_workers(parent, *, proc_root=Path('/proc')):
    if not same_process(parent, proc_root=proc_root): return []
    relations = {}
    for proc in Path(proc_root).iterdir():
        if not proc.name.isdigit(): continue
        try:
            fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
            relations[int(proc.name)] = int(fields[1])
        except (OSError, ValueError, IndexError): pass
    descendants = {parent['pid']}
    while True:
        found = {pid for pid, ppid in relations.items() if ppid in descendants}
        if found <= descendants: break
        descendants.update(found)
    workers = []
    for pid in sorted(descendants - {parent['pid']}):
        identity = process_snapshot(pid, parent.get('worker_script', parent['script']), proc_root=proc_root)
        if identity is not None: workers.append(identity)
    return workers


def signal_owned(identity, signum, *, group=False):
    if not same_process(identity): return False
    try:
        if group:
            c.require(os.getpgid(identity['pid']) == identity['pid'], 'Own subprocess no longer owns its session group')
            os.killpg(identity['pid'], signum)
        else:
            os.kill(identity['pid'], signum)
        return True
    except ProcessLookupError:
        return False


def stop_child(process, command, parent, known_workers=(), *, grace_seconds=180):
    """Let actual elastic workers save before terminating their launcher.

    Torchrun workers can each start a separate session. Killing only the launcher
    process group therefore cannot establish that the GPU workers have stopped.
    """
    is_elastic = 'torch.distributed.run' in command
    workers = {(row['pid'], row['process_start_ticks']): row for row in known_workers}
    sent, forced = set(), []
    start = time.monotonic()
    if not is_elastic:
        signal_owned(parent, signal.SIGTERM, group=True)
    while True:
        if is_elastic:
            for row in descendant_workers(parent):
                workers[(row['pid'], row['process_start_ticks'])] = row
            for key, row in workers.items():
                if key not in sent:
                    signal_owned(row, signal.SIGTERM); sent.add(key)
            # A launcher which has not created workers can be stopped directly.
            if not workers: signal_owned(parent, signal.SIGTERM, group=True)
        alive = [row for row in workers.values() if same_process(row)]
        if process.poll() is not None and not alive: break
        if time.monotonic() - start >= grace_seconds:
            for row in alive:
                if signal_owned(row, signal.SIGKILL): forced.append(row['pid'])
            if process.poll() is None and signal_owned(parent, signal.SIGKILL, group=True):
                forced.append(parent['pid'])
            break
        time.sleep(.25)
    if process.poll() is None:
        process.wait(timeout=10)
    return {'status': 'STOPPED', 'parent': parent, 'worker_snapshots': list(workers.values()),
            'forced_pids': forced, 'grace_seconds': grace_seconds, 'elapsed_seconds': time.monotonic() - start}


def cleanup_spawned_child(process, command, script):
    """Failure-only cleanup anchored to the direct Popen child and its session."""
    if process.poll() is not None: return None
    parent = process_snapshot(process.pid, None)
    c.require(parent is not None and parent['ppid'] == os.getpid()
              and os.getpgid(process.pid) == process.pid and os.getsid(process.pid) == process.pid,
              'Cannot verify direct-child session ownership for startup cleanup')
    parent['worker_script'] = str(script)
    return stop_child(process, command, parent)


def bind_child_identity(process, command, script, *, timeout=2):
    # /proc can transiently expose incomplete argv/ownership during exec. Retry
    # before declaring failure; never leave the Popen child running on timeout.
    deadline = time.monotonic() + timeout
    while True:
        parent = process_snapshot(process.pid, script)
        if parent is not None: return parent
        if process.poll() is not None: return None
        if time.monotonic() >= deadline:
            cleanup_spawned_child(process, command, script)
            raise ValueError('Cannot bind launched subprocess ownership after bounded startup retry; own child cleaned up')
        time.sleep(.02)


def child(command, stage, *, cpu=False):
    verify_plan(); guard(stage); c.status('running', stage)
    scripts = [value for value in command if str(value).endswith('.py')
               and Path(value).parent.resolve() == (c.ROOT / 'scripts').resolve()]
    c.require(len(scripts) == 1, 'Subprocess must identify its exact owned script')
    with (c.OUT / (stage + '.log')).open('a', buffering=1) as log:
        process = subprocess.Popen(command, cwd=c.ROOT, env=c.environment(cpu=cpu), stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        parent = bind_child_identity(process, command, scripts[0])
        if parent is None:
            c.require(process.returncode == 0, 'Migrated subprocess exited before ownership binding: ' + stage)
            return
        c.atomic_json(c.OUT / (stage + '_launch.json'), {'pid': process.pid, 'command': command,
            'time': c.now(), 'process_identity': parent})
        known = {}
        while process.poll() is None:
            for row in descendant_workers(parent): known[(row['pid'], row['process_start_ticks'])] = row
            if STOP or (c.OUT / 'control.json').exists():
                audit = stop_child(process, command, parent, known.values())
                c.atomic_json(c.OUT / (stage + '_stop_audit.json'), audit)
                raise CampaignStopped('Stopped own migrated child during ' + stage)
            try: process.wait(timeout=1)
            except subprocess.TimeoutExpired: pass
        if process.returncode != 0:
            audit = stop_child(process, command, parent, known.values())
            c.atomic_json(c.OUT / (stage + '_failure_cleanup.json'), audit)
        c.require(process.returncode == 0, 'Migrated subprocess failed: ' + stage)


def train_command(plan, *, smoke=False, stop_after_epoch=0):
    out = c.OUT / ('smoke/amazon_office' if smoke else 'tiger/amazon_office')
    args = ['--data', c.DATA / 'amazon_office', '--semantic', c.SEMANTICS / 'amazon_office/semantic',
            '--out', out, '--world-size', 3, '--devices', '3,6,7', '--resume', 'latest']
    for key, value in plan['recipe'].items():
        if smoke and key in ('min_epochs', 'max_epochs', 'eval_every_epochs'):
            value = {'min_epochs': 2, 'max_epochs': 2, 'eval_every_epochs': 1}[key]
        args.extend(['--' + key.replace('_', '-'), value])
    if smoke:
        args.extend(['--smoke', '--train-limit', 512, '--validation-limit', 32, '--max-updates', 4])
    else:
        args.extend(['--migration-source-checkpoint', plan['office_source_checkpoint']['path'],
                     '--migration-best-checkpoint', plan['office_source_best_checkpoint']['path']])
    if stop_after_epoch: args.extend(['--stop-after-epoch', stop_after_epoch])
    return torchrun('train_amazon_tiger_four_gpu.py', *args), out


def smoke(plan):
    if (c.OUT / 'smoke_audit.json').exists():
        c.verify_files(c.read(c.OUT / 'smoke_audit.json')['evidence_sha256']); return
    command, out = train_command(plan, smoke=True, stop_after_epoch=1)
    proof_path = c.OUT / 'smoke_epoch1_proof.json'
    if not proof_path.exists():
        child(command, 'smoke_epoch1')
        path = Path((out / 'latest_checkpoint.txt').read_text().strip())
        c.verify_seal(path); progress = c.read(path / 'progress.json')
        c.require(progress['epoch'] == 1 and progress['update'] == 2, 'Three-GPU smoke must make two global256 updates per epoch')
        c.atomic_json(proof_path, {'path': str(path), 'progress': progress, 'complete_sha256': c.digest(path / 'COMPLETE')})
    first = c.read(proof_path)
    if not (out / 'FINISHED.json').exists():
        command, _ = train_command(plan, smoke=True); child(command, 'smoke_epoch2')
    done = c.read(out / 'FINISHED.json')
    c.require(done['status'] == 'PASS' and done['progress']['epoch'] == 2 and done['progress']['update'] == 4,
              'Actual three-GPU smoke must complete the same four global updates')
    evidence = {str(proof_path): c.digest(proof_path), str(out / 'FINISHED.json'): c.digest(out / 'FINISHED.json')}
    for rank in range(3):
        path = out / f'resume_audit.rank{rank}.json'; audit = c.read(path)
        c.require(audit['checkpoint'] == first['path'] and audit['progress'] == first['progress']
                  and audit['optimizer_restored'] and audit['rng_restored']
                  and audit['optimizer_state_sha256'] == audit['checkpoint_optimizer_state_sha256']
                  and audit['rng_state_sha256'] == audit['checkpoint_rng_state_sha256'], 'Three-rank GPU recovery differs')
        evidence[str(path)] = c.digest(path)
    maximum = 0
    for path in out.glob('events.rank*.jsonl'):
        import json
        for line in path.read_text().splitlines():
            maximum = max(maximum, json.loads(line).get('max_encoder_tokens', 0))
    c.require(maximum == 801, 'Smoke must exercise the full 200-item encoder context')
    c.atomic_json(c.OUT / 'smoke_audit.json', {'status': 'PASS', 'physical_devices': list(c.DEVICES),
                  'world_size': 3, 'max_encoder_tokens': maximum, 'evidence_sha256': evidence})


def train_and_select(plan):
    command, out = train_command(plan)
    if not (out / 'FINISHED.json').exists(): child(command, 'train_amazon_office')
    domains, evidence = {}, {}
    for domain in c.DOMAINS:
        target = out if domain == 'amazon_office' else c.ORIGINAL / 'tiger' / domain
        done = c.read(target / 'FINISHED.json'); checkpoint = Path(done['best_checkpoint']).resolve()
        c.verify_seal(checkpoint)
        c.require(done['status'] == 'PASS' and done.get('test_used_for_selection') is False,
                  'Every domain must retain validation-only selection')
        semantic = c.SEMANTICS / domain / 'semantic'
        domains[domain] = {'checkpoint': str(checkpoint), 'out': str(target), 'best_validation': done['best_validation'],
            'finished_sha256': c.digest(target / 'FINISHED.json'), 'config_sha256': c.digest(target / 'run_config.json'),
            'best_checkpoint_complete_sha256': c.digest(checkpoint / 'COMPLETE'),
            'semantic_path': str(semantic), 'semantic_complete_sha256': c.digest(semantic / 'COMPLETE')}
        for path in (target / 'FINISHED.json', target / 'run_config.json', target / 'best_checkpoint.json', checkpoint / 'COMPLETE'):
            evidence[str(path.resolve())] = c.digest(path)
    result = {'schema': 'amazon_tiger_migrated_val_selected_models_v1', 'status': 'PASS',
              'selection_metric': 'all_cohort_ndcg_at_10', 'test_used_for_selection': False,
              'domains': domains, 'evidence_sha256': evidence}
    path = c.OUT / 'selected_models.json'
    if path.exists(): c.require(c.read(path) == result, 'Selected endpoints changed after test exposure')
    else: c.atomic_json(path, result)
    import report_amazon_tiger_decider_rerank_migrated as report
    report.verify_selected_models(path, c.OUT, c.DATA, {}, original_campaign=c.ORIGINAL, physical_devices=list(c.DEVICES))
    return result


def rank_and_rerank(plan, selection):
    for domain in c.DOMAINS:
        for split in ('validation', 'test'):
            out = c.OUT / 'ranked' / split / domain
            if not (out / 'COMPLETE').exists():
                args = ['--data', c.DATA / domain, '--semantic', c.SEMANTICS / domain / 'semantic',
                        '--checkpoint', selection['domains'][domain]['checkpoint'], '--out', out, '--split', split,
                        '--world-size', 3, '--devices', '3,6,7', '--k', 10, '--beam-size', plan['recipe']['beam_size'],
                        '--legacy-checkpoint-proof', plan['legacy_checkpoint_allowlist']]
                child(torchrun('rank_amazon_tiger_four_gpu.py', *args), 'rank_' + domain + '_' + split)
            c.verify_seal(out)
    native, labels = c.OUT / 'native/test', c.OUT / 'labels/test'
    if not (native / 'COMPLETE').exists():
        c.require(not native.exists() and not labels.exists(), 'Incomplete native cache needs an explicit rebuild')
        child([str(c.PYTHON), '-B', str(c.ROOT / 'scripts/build_amazon_tiger_natural_rerank.py'),
               '--raw-history', *[str(c.DATA / d / 'raw_test.jsonl') for d in c.DOMAINS],
               '--rankings', *[str(c.OUT / 'ranked/test' / d / 'predictions.jsonl') for d in c.DOMAINS],
               '--metadata-db', str(c.METADATA), '--model', str(c.MODEL), '--out', str(native), '--labels-out', str(labels),
               '--split', 'test', '--k', '10', '--expected-rows', '5000', '--seed', str(plan['seed'])], 'build_native', cpu=True)
    c.verify_seal(native); c.verify_seal(labels)
    for policy, adapter in (('sft4375', c.SFT), ('rl2084', c.RL)):
        out = c.OUT / 'inference' / policy
        if not (out / 'COMPLETE').exists():
            args = ['evaluate', '--data', native, '--adapter', adapter, '--policy', policy, '--out', out,
                    '--devices', '3,6,7', '--micro-max-rows', 12, '--micro-max-tokens', 100480]
            if (out / 'run_config.json').exists(): args.append('--resume')
            child(torchrun('evaluate_decider_amazon_natural_rerank_four_gpu.py', *args), 'rerank_' + policy)
        c.verify_seal(out)


def execute(plan):
    from run_decider_latest_rating_ood import require_free_gpus
    with ExitStack() as stack:
        while True:
            guard('gpu wait'); attempt = ExitStack()
            try:
                for path in c.LOCKS:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    handle = attempt.enter_context(path.open('a')); fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                gpu = require_free_gpus(c.DEVICES)
            except (BlockingIOError, RuntimeError) as error:
                attempt.close(); c.status('waiting', 'gpu_availability', reason=str(error)); time.sleep(20)
            else:
                stack.enter_context(attempt); break
        c.atomic_json(c.OUT / 'gpu_before.json', gpu)
        smoke(plan)
        selection = train_and_select(plan)
        rank_and_rerank(plan, selection)
        report = c.OUT / 'final_report'
        if not (report / 'COMPLETE').exists():
            child([str(c.PYTHON), '-B', str(c.ROOT / 'scripts/report_amazon_tiger_decider_rerank_migrated.py'),
                   '--campaign', str(c.OUT), '--data', str(c.DATA), '--out', str(report)], 'final_report', cpu=True)
        c.verify_seal(report)
        from append_mixed_experiment_report import append_immutable_report
        evidence = {str(report / name): c.digest(report / name) for name in
                    ('report.md', 'comparison.json', 'per_query.jsonl', 'COMPLETE')}
        receipt = append_immutable_report(report / 'report.md', 'amazon-tiger-migrated-20261015',
                    'Amazon TIGER 迁回本机三卡训练与 Decider 重排', evidence, c.OUT / 'append')
        c.atomic_json(c.OUT / 'append_receipt.json', receipt)
        for name in ('plan.json', 'smoke_audit.json', 'selected_models.json', 'append_receipt.json'):
            evidence[str(c.OUT / name)] = c.digest(c.OUT / name)
        c.atomic_json(c.OUT / 'COMPLETE', {'status': 'PASS', 'finished_at': c.now(), 'evidence_sha256': evidence,
                                        'n_test': 5000, 'physical_devices': list(c.DEVICES)})
        c.status('complete', 'complete')


def main(argv=None):
    global STOP
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args(argv); c.OUT.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        print({'status': 'PASS', 'schema': freeze()['schema']}); return
    def stopping(_sig, _frame):
        global STOP
        STOP = True
    signal.signal(signal.SIGINT, stopping); signal.signal(signal.SIGTERM, stopping)
    with (c.OUT / 'controller.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB); plan = verify_plan()
        if (c.OUT / 'COMPLETE').exists(): c.verify_seal(c.OUT); return
        try: execute(plan)
        except BaseException as error:
            c.status('stopped' if isinstance(error, CampaignStopped) else 'failed', 'failed', error=repr(error)); raise


if __name__ == '__main__': main()
