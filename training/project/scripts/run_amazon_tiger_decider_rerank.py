"""Run a sealed TIGER experiment only after the complete SASRec rerank report."""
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

import amazon_tiger_campaign_common as c

RECIPE = {'global_batch': 256, 'min_epochs': 10, 'max_epochs': 40,
          'eval_every_epochs': 2, 'patience': 5, 'max_history': 200,
          'lr': .001, 'seed': 20261014, 'beam_size': 64,
          'hidden_dim': 128, 'num_heads': 6, 'head_dim': 64,
          'num_encoder_layers': 4, 'num_decoder_layers': 4,
          'feedforward_dim': 1024, 'dropout': .1, 'workers': 0}
RQ_RECIPE = {'epochs': 30, 'global_batch': 1024, 'lr': .001,
             'codebook_size': 256, 'latent_dim': 32, 'seed': 20261014,
             'continuous_warmup_updates': 200}
STOP = False


class CampaignStopped(RuntimeError):
    pass


def source_names():
    import run_amazon_sasrec_decider_rerank_v2 as prior
    import prepare_amazon_tiger_semantics as embedding
    import fit_semantics_amazon_tiger as quantizer
    import train_amazon_tiger as training
    import rank_amazon_tiger as ranking
    import build_amazon_tiger_natural_rerank as build
    import report_amazon_tiger_decider_rerank as report
    own = ('scripts/amazon_tiger_campaign_common.py', 'scripts/run_amazon_tiger_decider_rerank.py',
           'scripts/launch_amazon_tiger_decider_rerank.py', 'scripts/check_amazon_tiger_decider_rerank.py',
           'scripts/check_amazon_tiger_cpu_integration.py', 'tests/test_amazon_tiger.py',
           'scripts/mirror_amazon_tiger_rerank_results.py', 'scripts/mirror_amazon_sasrec_rerank_v2_results.py',
           'src/decider_usersim/amazon_tiger.py', 'src/decider_usersim/amazon_tiger_semantics.py',
           'scripts/prepare_amazon_tiger_semantics.py', 'scripts/fit_semantics_amazon_tiger.py',
           'scripts/train_amazon_tiger.py', 'scripts/rank_amazon_tiger.py',
           'scripts/build_amazon_tiger_natural_rerank.py', 'scripts/report_amazon_tiger_decider_rerank.py')
    dependencies = [name for mod in (embedding, quantizer, training, ranking, build, report)
                    for name in getattr(mod, 'SOURCES', ())]
    return tuple(dict.fromkeys((*own, *prior.source_names(), *dependencies)))


def guard(stage):
    control = c.OUT / 'control.json'
    if STOP or control.exists():
        if control.exists():
            c.require(c.read(control).get('stop') is True, 'Unknown campaign control request')
        raise CampaignStopped('Stop requested during ' + stage)


def embedding_identity():
    import decider_usersim.amazon_tiger_semantics as semantic
    # Model verification is CPU-only and uses the fixed complete download proof.
    return semantic.model_identity(c.EMBED_MODEL)


def freeze():
    import run_amazon_sasrec_decider_rerank_v2 as prior
    collection, data_evidence = prior.verify_dataset()
    c.require(c.digest(c.PREVIOUS / 'plan.json') == c.read(c.PREVIOUS / 'launch.json')['plan_sha256'],
              'Earlier SASRec launch is not bound to its fixed plan')
    previous_plan = c.read(c.PREVIOUS / 'plan.json')
    c.require(previous_plan['candidate_k'] == 10 and previous_plan['gt_injection'] is False
              and Path(previous_plan['data']).resolve() == c.DATA.resolve(), 'SASRec protocol changed')
    c.verify_files(previous_plan['source_sha256'])
    sources = {str(c.ROOT / name): c.digest(c.ROOT / name) for name in source_names()}
    checks = c.read(c.OUT / 'cpu_checks.json')
    c.require(checks['status'] == 'PASS' and checks['source_sha256'] == sources,
              'Final source closure needs completed CPU checks')
    c.verify_files(checks['test_sha256'])
    c.require(checks['log_sha256'] == c.digest(c.OUT / 'cpu_checks.log'), 'CPU test evidence changed')
    integration_path = c.OUT / 'preflight/tiger_cpu_two_rank.json'
    integration = c.read(integration_path)
    c.require(integration.get('status') == 'PASS' and integration.get('world_size') == 2
              and integration.get('physical_devices') == [] and integration.get('gpu_started') is False
              and all(integration.get(key) is True for key in
                      ('training_resume_exact', 'semantic_resume_exact', 'top10_gt_free', 'train_query_coverage_verified')),
              'Actual two-rank CPU training, recovery and target-free retrieval preflight must pass')
    c.verify_files({str(c.ROOT / name): sha for name, sha in integration['source_sha256'].items()})
    c.verify_files(integration['evidence_sha256'])
    embedding_preflight_path = c.OUT / 'preflight/text_embedding_sources.json'
    embedding_preflight = c.read(embedding_preflight_path)
    c.require(embedding_preflight.get('status') == 'PASS' and embedding_preflight.get('uses_gpu') is False,
              'The real L20 text-encoder and fit-catalog CPU preflight must pass')
    import evaluate_decider_benchmarks as benchmark
    import evaluate_decider_amazon_natural_rerank as evaluator
    base, sft = benchmark.model_identity(str(c.MODEL), str(c.SFT), str(c.ROOT / 'configs/decider_model_lock.json'))
    rl_base, rl = benchmark.model_identity(str(c.MODEL), str(c.RL), str(c.ROOT / 'configs/decider_model_lock.json'))
    c.require(base == rl_base, 'Decider controls must share the original v8 backbone')
    evaluator.verify_policy(sft, 'sft4375')
    evaluator.verify_policy(rl, 'rl2084')
    model = embedding_identity()
    evidence = dict(data_evidence)
    evidence.update(integration['evidence_sha256'])
    for path in (integration_path, embedding_preflight_path):
        evidence[str(path)] = c.digest(path)
    for path in (c.PREVIOUS / 'plan.json', c.OUT / 'cpu_checks.json', c.OUT / 'cpu_checks.log', c.METADATA):
        evidence[str(path)] = c.digest(path)
    plan = {'schema': 'amazon_tiger_decider_natural_rerank_campaign_v1',
            'physical_devices': [6, 7], 'world_size': 2, 'sasrec_campaign': str(c.PREVIOUS),
            'wait_for_complete': str(c.PREVIOUS / 'COMPLETE'), 'data': str(c.DATA), 'dataset': collection,
            'semantic_root': str(c.SEMANTICS), 'embedding_model': model,
            'candidate_k': 10, 'gt_injection': False, 'max_native_tokens': 10000, 'seed': 20261013,
            'validation_questions': 5000, 'test_questions': 5000,
            'recipe': RECIPE, 'rq_recipe': RQ_RECIPE,
            'selection': 'Per-domain whole validation NDCG@10; no test feedback',
            'metrics': ['recall_at_1', 'recall_at_5', 'recall_at_10', 'ndcg_at_5', 'ndcg_at_10',
                        'mrr_at_pool', 'candidate_pool_recall'],
            'base': base, 'policies': {'sft4375': sft, 'rl2084': rl},
            'source_sha256': sources, 'evidence_sha256': evidence}
    path = c.OUT / 'plan.json'
    if path.exists():
        c.require(c.read(path) == plan, 'Cannot change a frozen TIGER campaign')
    else:
        c.atomic_json(path, plan)
    return plan


def verify_plan():
    plan = c.read(c.OUT / 'plan.json')
    c.require(plan['schema'] == 'amazon_tiger_decider_natural_rerank_campaign_v1'
              and plan['physical_devices'] == [6, 7] and plan['world_size'] == 2
              and plan['candidate_k'] == 10 and plan['gt_injection'] is False
              and plan['recipe'] == RECIPE and plan['rq_recipe'] == RQ_RECIPE,
              'Wrong frozen TIGER experiment')
    c.verify_files(plan['source_sha256'])
    c.verify_files(plan['evidence_sha256'])
    c.require(embedding_identity() == plan['embedding_model'], 'Frozen semantic text encoder changed')
    for identity in (plan['base'], *plan['policies'].values()):
        c.verify_files({str(Path(identity['path']) / name): value for name, value in identity['files_sha256'].items()})
    return plan


def wait_for_previous(plan):
    while not (c.PREVIOUS / 'COMPLETE').exists():
        guard('previous SASRec and Decider evaluation')
        previous = c.read(c.PREVIOUS / 'status.json')
        c.require(previous['state'] not in ('failed', 'stopped'),
                  'Earlier SASRec experiment must complete before TIGER can run')
        c.status('waiting', 'previous_sasrec_and_reranker', previous_stage=previous['stage'])
        time.sleep(20)
    c.verify_seal(c.PREVIOUS)
    c.verify_seal(c.PREVIOUS / 'final_report')
    previous_plan = c.read(c.PREVIOUS / 'plan.json')
    c.require(previous_plan['dataset'] == plan['dataset'] and previous_plan['candidate_k'] == 10
              and previous_plan['policies'] == plan['policies'], 'Completed SASRec comparison is not matched')
    proof = {'status': 'PASS', 'time': c.now(),
             'complete_sha256': c.digest(c.PREVIOUS / 'COMPLETE'),
             'final_report_complete_sha256': c.digest(c.PREVIOUS / 'final_report/COMPLETE')}
    path = c.OUT / 'previous_evaluation_complete.json'
    if path.exists():
        saved = c.read(path)
        c.require(saved['complete_sha256'] == proof['complete_sha256']
                  and saved['final_report_complete_sha256'] == proof['final_report_complete_sha256'],
                  'Completed reference experiment changed')
    else:
        c.atomic_json(path, proof)


def torchrun(script, *args):
    return [str(c.PYTHON), '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
            str(c.ROOT / 'scripts' / script), *map(str, args)]


def child(command, stage, *, cpu=False):
    verify_plan()
    guard(stage)
    c.status('running', stage)
    env = c.environment()
    if cpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    with (c.OUT / (stage + '.log')).open('a', buffering=1) as log:
        process = subprocess.Popen(command, cwd=c.ROOT, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        c.atomic_json(c.OUT / (stage + '_launch.json'), {'time': c.now(), 'pid': process.pid, 'command': command})
        try:
            while process.poll() is None:
                if STOP or (c.OUT / 'control.json').exists():
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    raise CampaignStopped('Stopped own child during ' + stage)
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
            c.require(process.returncode == 0, 'Own subprocess failed during ' + stage + '; inspect its log')
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise


def build_semantics(plan):
    for domain in c.DOMAINS:
        embedded = c.SEMANTICS / domain / 'embeddings'
        if not (embedded / 'COMPLETE').exists():
            args = ['--data', c.DATA / domain, '--metadata-db', c.METADATA,
                    '--model', c.EMBED_MODEL, '--out', embedded, '--batch-size', 128, '--world-size', 2,
                    '--max-tokens', 256, '--dtype', 'float32', '--after-complete', c.PREVIOUS / 'COMPLETE']
            child(torchrun('prepare_amazon_tiger_semantics.py', *args), 'embed_' + domain)
        c.verify_seal(embedded)
        semantic = c.SEMANTICS / domain / 'semantic'
        if not (semantic / 'COMPLETE').exists():
            args = ['--data', c.DATA / domain, '--embeddings', embedded,
                    '--out', semantic, '--world-size', 2, '--resume', 'latest']
            for key, value in plan['rq_recipe'].items():
                args.extend(['--' + key.replace('_', '-'), value])
            child(torchrun('fit_semantics_amazon_tiger.py', *args), 'semantic_' + domain)
        c.verify_seal(semantic)


def train_command(domain, *, smoke=False, stop_after_epoch=0):
    target = c.OUT / ('smoke' if smoke else 'tiger') / domain
    args = ['--data', c.DATA / domain, '--semantic', c.SEMANTICS / domain / 'semantic',
            '--out', target, '--world-size', 2]
    for key, value in RECIPE.items():
        if key != 'beam_size':
            if smoke and key in ('min_epochs', 'max_epochs', 'eval_every_epochs'):
                value = {'min_epochs': 2, 'max_epochs': 2, 'eval_every_epochs': 1}[key]
            args.extend(['--' + key.replace('_', '-'), value])
    args.extend(['--beam-size', RECIPE['beam_size']])
    if smoke:
        # Production-sized catalog, context and model; only update count is short.
        args.extend(['--smoke', '--train-limit', 512, '--validation-limit', 32, '--max-updates', 4])
    if stop_after_epoch:
        args.extend(['--stop-after-epoch', stop_after_epoch])
    pointer = target / 'latest_checkpoint.txt'
    if pointer.exists():
        checkpoint = Path(pointer.read_text().strip())
        c.require(checkpoint.resolve().is_relative_to((target / 'checkpoints').resolve()), 'Resume path escaped')
        c.verify_seal(checkpoint)
        args.extend(['--resume', checkpoint])
    return torchrun('train_amazon_tiger.py', *args), target


def verify_smoke_resume(path, first):
    audit = c.read(path)
    c.require(audit.get('status') == 'PASS' and audit.get('optimizer_restored') is True
              and audit.get('rng_restored') is True and audit.get('checkpoint') == first['checkpoint']
              and audit.get('progress') == first['progress'],
              'Smoke recovery must bind the exact first epoch on both ranks')
    for actual, expected in (('optimizer_state_sha256', 'checkpoint_optimizer_state_sha256'),
                             ('rng_state_sha256', 'checkpoint_rng_state_sha256')):
        value = audit.get(actual)
        c.require(isinstance(value, str) and len(value) == 64 and value == audit.get(expected),
                  'Smoke optimizer/RNG recovery needs exact content digests')
    return audit


def archive_smoke_resumes(target, first, *, required=False):
    """Keep CP1 restoration proof even if a later retry resumes CP2 instead."""
    archive = c.OUT / 'smoke_original_cp1_resume_audits'
    archive.mkdir(parents=True, exist_ok=True)
    paths = []
    for rank in range(2):
        saved = archive / f'resume_audit.rank{rank}.json'
        paths.append(saved)
        if saved.exists():
            verify_smoke_resume(saved, first)
            continue
        source = target / f'resume_audit.rank{rank}.json'
        if source.exists() and c.read(source).get('checkpoint') == first['checkpoint']:
            verified = verify_smoke_resume(source, first)
            c.atomic_json(saved, verified)
    complete = all(path.exists() for path in paths)
    c.require(complete or not required, 'Advanced smoke retry lost its original epoch boundary restoration proof')
    if complete:
        c.atomic_json(archive / 'COMPLETE', {'status': 'PASS', 'first': first,
                      'files_sha256': {path.name: c.digest(path) for path in paths}})
        return archive
    return None


def smoke():
    if (c.OUT / 'smoke_audit.json').exists():
        saved = c.read(c.OUT / 'smoke_audit.json')
        c.require(saved['status'] == 'PASS' and saved['epoch_boundary_resume_verified'] is True,
                  'Smoke requires actual two-rank exact recovery')
        c.verify_files(saved['evidence_sha256'])
        return
    command, target = train_command('amazon_office', smoke=True, stop_after_epoch=1)
    first_path = c.OUT / 'smoke_epoch1_proof.json'
    if not first_path.exists():
        child(command, 'smoke_epoch1')
        checkpoint = Path((target / 'latest_checkpoint.txt').read_text().strip())
        c.verify_seal(checkpoint)
        progress = c.read(checkpoint / 'progress.json')
        c.require(progress['epoch'] == 1 and progress['update'] == 2, 'First smoke epoch must make exactly two updates')
        c.atomic_json(first_path, {'checkpoint': str(checkpoint), 'complete_sha256': c.digest(checkpoint / 'COMPLETE'),
                                  'progress': progress})
    first = c.read(first_path)
    c.require(c.digest(Path(first['checkpoint']) / 'COMPLETE') == first['complete_sha256'], 'Smoke first checkpoint changed')
    latest = Path((target / 'latest_checkpoint.txt').read_text().strip())
    c.verify_seal(latest)
    latest_progress = c.read(latest / 'progress.json')
    archive_smoke_resumes(target, first, required=latest_progress['update'] > 2)
    if not (target / 'FINISHED.json').exists():
        command, _ = train_command('amazon_office', smoke=True)
        try:
            child(command, 'smoke_epoch2')
        finally:
            archive_smoke_resumes(target, first)
    done = c.read(target / 'FINISHED.json')
    c.require(done['status'] == 'PASS' and done['progress']['epoch'] == 2
              and done['progress']['update'] == 4, 'Smoke needs two complete epochs and four updates')
    evidence = {str(first_path): c.digest(first_path), str(target / 'FINISHED.json'): c.digest(target / 'FINISHED.json')}
    archive = archive_smoke_resumes(target, first, required=True)
    evidence[str(archive / 'COMPLETE')] = c.digest(archive / 'COMPLETE')
    for checkpoint in {first['checkpoint'], done['best_checkpoint'], done['latest_checkpoint']}:
        marker = c.verify_seal(checkpoint)
        evidence[str(Path(checkpoint) / 'COMPLETE')] = c.digest(Path(checkpoint) / 'COMPLETE')
        for name, sha in marker['files_sha256'].items():
            evidence[str(Path(checkpoint) / name)] = sha
    for rank in range(2):
        path = archive / f'resume_audit.rank{rank}.json'
        verify_smoke_resume(path, first)
        evidence[str(path)] = c.digest(path)
    c.atomic_json(c.OUT / 'smoke_audit.json', {'status': 'PASS', 'time': c.now(), 'physical_devices': [6, 7],
                  'epoch_boundary_resume_verified': True, 'evidence_sha256': evidence})


def train_and_select():
    domains, evidence = {}, {}
    for domain in c.DOMAINS:
        command, target = train_command(domain)
        if not (target / 'FINISHED.json').exists():
            child(command, 'train_' + domain)
        done, config = c.read(target / 'FINISHED.json'), c.read(target / 'run_config.json')
        c.require(done['status'] == 'PASS' and done.get('test_used_for_selection') is False
                  and done['config_sha256'] == c.digest(target / 'run_config.json'), 'TIGER training proof failed')
        c.require(config['domain'] == domain and Path(config['data']).resolve() == (c.DATA / domain).resolve()
                  and not config.get('smoke') and not config.get('train_limit')
                  and not config.get('validation_limit'), 'Production trainer reduced or changed its dataset')
        for key, value in RECIPE.items():
            c.require(config[key] == value, 'Production training recipe changed: ' + key)
        checkpoint = Path(done['best_checkpoint'])
        c.require(checkpoint.resolve().is_relative_to((target / 'checkpoints').resolve()), 'Best checkpoint escaped')
        c.verify_seal(checkpoint)
        c.require(c.digest(checkpoint / 'COMPLETE') == done['best_checkpoint_complete_sha256'], 'Selected checkpoint changed')
        validation = done['best_validation']
        c.require(validation['n_questions'] == c.read(c.DATA / domain / 'manifest.json')['counts']['validation'],
                  'Selection did not use every fixed validation query')
        for key in ('ndcg_at_10', 'recall_at_10'):
            c.require(isinstance(validation[key], (float, int)) and math.isfinite(validation[key])
                      and 0 <= validation[key] <= 1, 'Validation metric must be finite')
        semantic = c.SEMANTICS / domain / 'semantic'
        record = {'checkpoint': str(checkpoint), 'best_validation': validation, 'out': str(target),
                  'finished_sha256': c.digest(target / 'FINISHED.json'),
                  'config_sha256': c.digest(target / 'run_config.json'),
                  'best_checkpoint_complete_sha256': c.digest(checkpoint / 'COMPLETE'),
                  'semantic_path': str(semantic), 'semantic_complete_sha256': c.digest(semantic / 'COMPLETE')}
        domains[domain] = record
        for path in (target / 'FINISHED.json', target / 'run_config.json', target / 'best_checkpoint.json',
                     checkpoint / 'COMPLETE', semantic / 'COMPLETE'):
            evidence[str(path)] = c.digest(path)
    path = c.OUT / 'selected_models.json'
    selection = {'schema': 'amazon_tiger_val_selected_models_v1', 'status': 'PASS',
                 'selection_metric': 'all_cohort_ndcg_at_10', 'test_used_for_selection': False,
                 'domains': domains, 'evidence_sha256': evidence}
    if path.exists():
        c.require(c.read(path) == selection, 'Cannot change model selection after test exposure')
    else:
        c.atomic_json(path, selection)
    return selection


def rank_and_rerank(plan, selection):
    selected_sha = c.digest(c.OUT / 'selected_models.json')
    for domain in c.DOMAINS:
        record = selection['domains'][domain]
        for split in ('validation', 'test'):
            target = c.OUT / 'ranked' / split / domain
            if not (target / 'COMPLETE').exists():
                args = ['--data', c.DATA / domain, '--semantic', record['semantic_path'],
                        '--checkpoint', record['checkpoint'], '--split', split, '--out', target,
                        '--candidate-k', 10, '--beam-size', plan['recipe']['beam_size'], '--world-size', 2]
                child(torchrun('rank_amazon_tiger.py', *args), 'rank_' + domain + '_' + split)
            c.verify_seal(target)
            c.require(c.digest(c.OUT / 'selected_models.json') == selected_sha, 'Selection changed during ranking')
    native, labels = c.OUT / 'native/test', c.OUT / 'labels/test'
    if not (native / 'COMPLETE').exists() or not (labels / 'COMPLETE').exists():
        c.require(not native.exists() and not labels.exists(), 'Partial native output needs an explicit audited recovery')
        command = [str(c.PYTHON), str(c.ROOT / 'scripts/build_amazon_tiger_natural_rerank.py'),
                   '--raw-history', *[str(c.DATA / domain / 'raw_test.jsonl') for domain in c.DOMAINS],
                   '--rankings', *[str(c.OUT / 'ranked/test' / domain / 'predictions.jsonl') for domain in c.DOMAINS],
                   '--metadata-db', str(c.METADATA), '--model', str(c.MODEL), '--out', str(native),
                   '--labels-out', str(labels), '--split', 'test', '--k', '10', '--expected-rows', '5000',
                   '--seed', str(plan['seed'])]
        child(command, 'build_natural_native_test', cpu=True)
    c.verify_seal(native)
    c.verify_seal(labels)
    for policy, adapter in (('sft4375', c.SFT), ('rl2084', c.RL)):
        target = c.OUT / 'inference' / policy
        if not (target / 'COMPLETE').exists():
            args = ['evaluate', '--data', native, '--adapter', adapter, '--policy', policy,
                    '--out', target, '--devices', '6,7']
            if (target / 'run_config.json').exists():
                args += ['--resume']
            child(torchrun('evaluate_decider_amazon_natural_rerank.py', *args), 'rerank_' + policy)
        c.verify_seal(target)


def execute(plan):
    wait_for_previous(plan)
    from run_decider_latest_rating_ood import require_free_gpus
    with ExitStack() as stack:
        while True:
            guard('GPU wait')
            attempt = ExitStack()
            try:
                for path in c.LOCKS:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    lock = attempt.enter_context(path.open('a'))
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                snapshot = require_free_gpus(c.DEVICES)
            except (BlockingIOError, RuntimeError) as error:
                attempt.close()
                c.status('waiting', 'gpu_availability', reason=str(error))
                time.sleep(20)
            else:
                stack.enter_context(attempt)
                break
        c.atomic_json(c.OUT / 'gpu_before.json', snapshot)
        verify_plan()
        build_semantics(plan)
        smoke()
        selection = train_and_select()
        rank_and_rerank(plan, selection)
        report = c.OUT / 'final_report'
        if not (report / 'COMPLETE').exists():
            child([str(c.PYTHON), str(c.ROOT / 'scripts/report_amazon_tiger_decider_rerank.py'),
                   '--campaign', str(c.OUT), '--data', str(c.DATA), '--out', str(report)], 'final_report', cpu=True)
        c.verify_seal(report)
        from append_mixed_experiment_report import append_immutable_report
        evidence = {str(report / name): c.digest(report / name) for name in
                    ('COMPLETE', 'comparison.json', 'report.md', 'per_query.jsonl')}
        receipt = append_immutable_report(report / 'report.md', 'amazon-tiger-decider-rerank-20261014',
                    'Amazon 三域 TIGER 与 Decider 概率重排', evidence, c.OUT / 'append')
        c.atomic_json(c.OUT / 'append_receipt.json', receipt)
        for name in ('plan.json', 'smoke_audit.json', 'selected_models.json', 'previous_evaluation_complete.json', 'append_receipt.json'):
            evidence[str(c.OUT / name)] = c.digest(c.OUT / name)
        c.atomic_json(c.OUT / 'COMPLETE', {'status': 'PASS', 'finished_at': c.now(),
                      'n_test': 5000, 'candidate_k': 10, 'evidence_sha256': evidence})
        c.status('complete', 'complete')


def stopped(_signal, _frame):
    global STOP
    STOP = True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args(argv)
    c.OUT.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        print({'status': 'PASS', 'plan': freeze()['schema']})
        return
    signal.signal(signal.SIGTERM, stopped)
    signal.signal(signal.SIGINT, stopped)
    with (c.OUT / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = verify_plan()
        if (c.OUT / 'COMPLETE').exists():
            c.verify_seal(c.OUT)
            return
        try:
            execute(plan)
        except BaseException as error:
            c.status('stopped' if isinstance(error, CampaignStopped) else 'failed',
                     'stopped' if isinstance(error, CampaignStopped) else 'failed', error=repr(error))
            raise


if __name__ == '__main__':
    main()
