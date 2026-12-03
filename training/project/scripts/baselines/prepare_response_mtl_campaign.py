#!/usr/bin/env python3
"""Pre-register source-only MMoE/PLE controls; GPUs wait for CE4 completion."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts/baselines'), str(ROOT / 'src')]
import run_campaign_v2 as scheduler
import train_response_mtl_baselines as trainer
import source_response_metric_closure as closure

BASE = scheduler.SHARED
OUT = BASE / 'runs/response_mtl'
PLAN = BASE / 'runs/campaign/response_mtl_plan.json'
EXECUTION = BASE / 'runs/campaign/response_mtl_execution'
OLD_PLAN = BASE / 'runs/campaign/response_plan.json'
OWN = Path(__file__).resolve()
PYTHON = BASE / 'envs/response/bin/python'
SCHEMA = 'matched_source_mmoe_ple_response_campaign_v1'
DOMAINS = ('kuaisar', 'movielens')
ARCHITECTURES = ('mmoe', 'ple')
COUNTS = {'full': {'kuaisar': 196165, 'movielens': 10000},
    'matched': {'kuaisar': 20000, 'movielens': 10000}}
CE = BASE / 'runs/joint_ce_control'
CE_EXECUTION = BASE / 'runs/campaign/joint_ce_control_execution_v4'
read, sha, require, atomic = scheduler.read, scheduler.digest, scheduler.require, scheduler.atomic_json


def stable(path, payload):
    path = Path(path)
    if path.exists(): require(read(path) == payload, 'Immutable MTL declaration changed: ' + str(path))
    else: atomic(path, payload)


def pin(path): return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def source_identity():
    paths = {ROOT / p for p in trainer.SOURCES}
    paths.update({OWN, Path(scheduler.__file__).resolve(), *(ROOT / 'scripts/baselines' / n for n in (
        'predict_selected_response_mtl.py', 'audit_response_mtl_run.py', 'metrics.py',
        'source_response_metric_closure.py'))})
    return {str(p): sha(p) for p in sorted(paths)}


def data_directory(scope, domain):
    return BASE / 'runs/data' / ('source_test' if scope == 'full' else 'source_test_main30000') / domain


def build_plan(old, sources):
    stages = []
    shared = {'workdir': str(ROOT), 'env': {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
        'PYTHONDONTWRITEBYTECODE': '1', 'TOKENIZERS_PARALLELISM': 'false',
        'FLASHINFER_WORKSPACE_BASE': str(BASE / 'cache/flashinfer_workspace'),
        'CUDA_CACHE_PATH': str(BASE / 'cache/cuda')}, 'max_retries': 0}
    def add(key, resource, argv, dependencies, ready, complete):
        stages.append({**shared, 'key': key, 'resource': resource, 'argv': list(map(str, argv)),
            'dependencies': dependencies, 'ready_files': ready, 'complete_files': list(map(str, complete))})
    add('verify_ce4_terminal', 'cpu', [PYTHON, '-B', OWN, 'verify-priority'], [],
        [str(CE_EXECUTION / 'COMPLETE.json'), str(CE / 'final_report_execution/COMPLETE.json'),
         str(CE / 'report/COMPLETE.json')], [OUT / 'priority_gate/COMPLETE.json'])
    originals = {d: next(s for s in old['stages'] if s['key'] == 'train_din_' + d) for d in DOMAINS}
    scores = []
    for architecture in ARCHITECTURES:
        for domain in DOMAINS:
            key = architecture + '_' + domain
            run = OUT / key
            template = copy.deepcopy(originals[domain])
            argv = template['argv']
            argv[2] = str(ROOT / 'scripts/baselines/train_response_mtl_baselines.py')
            argv[argv.index('--out') + 1] = str(run)
            argv[argv.index('--architecture') + 1] = architecture
            add('train_' + key, 'gpu', argv, ['verify_ce4_terminal'], template['ready_files'], [run / 'COMPLETE'])
            stages[-1]['resume_files'] = [str(run / 'latest_checkpoint.txt')]
            for scope in COUNTS:
                destination = run / scope
                data = data_directory(scope, domain)
                pred = destination / 'predictions.jsonl'
                infer = 'predict_' + key + '_' + scope
                add(infer, 'gpu', [PYTHON, '-B', ROOT / 'scripts/baselines/predict_selected_response_mtl.py',
                    '--run-dir', run, '--inputs', data / 'inputs.jsonl', '--output', pred,
                    '--batch-size', 256, '--device', 'cuda:0'], ['train_' + key],
                    [str(data / 'READY.json')], [pred, pred.with_name(pred.name + '.COMPLETE.json')])
                audit = 'audit_' + key + '_' + scope
                add(audit, 'cpu', [PYTHON, '-B', ROOT / 'scripts/baselines/audit_response_mtl_run.py',
                    '--run-dir', run, '--inputs', data / 'inputs.jsonl', '--predictions', pred,
                    '--benchmark-manifest', BASE / 'runs/data/manifest.json',
                    '--output', destination / 'independent_audit.json'], [infer], [],
                    [destination / 'independent_audit.json', destination / 'independent_audit.json.COMPLETE.json'])
                score = 'score_' + key + '_' + scope
                add(score, 'cpu', [PYTHON, '-B', ROOT / 'scripts/baselines/metrics.py',
                    '--inputs', data / 'inputs.jsonl', '--labels', data / 'labels.jsonl', '--predictions', pred,
                    '--out', destination / 'metrics.json'], [audit], [], [destination / 'metrics.json'])
                scores.append(score)
    add('report', 'cpu', [PYTHON, '-B', OWN, 'report'], scores, [], [OUT / 'report/COMPLETE.json'])
    plan = {'schema': scheduler.SCHEMA, 'source_root': str(ROOT), 'gpu_ids': [0, 3, 6, 7],
        'source_sha256': sources, 'stages': stages, 'protocol': {'schema': SCHEMA,
            'domain_training_rows': {'kuaisar': 100000, 'movielens': 100000},
            'domain_validation_rows': {'kuaisar': 3000, 'movielens': 1000},
            'same_frozen_features_and_train_only_vocabulary': True,
            'optimization': 'Same DIN/KuaiSim seed20261022,3epochs,patience2,dim32,bs256,lr1e-3,wd1e-6,dropout.1,maxhistory512,metadata24,buckets8192',
            'selection': 'minimum validation task-equal NLL, earlier tie; no test tuning',
            'feature_adaptation': 'masked-mean pooled supplied past item/metadata/feedback, target metadata and user ID',
            'task_structure': 'KuaiSAR8binary+2six-class; MovieLens1ten-class(single-task degenerate expert control)',
            'objective': 'same per-observed-question unweighted categorical CE; no artificial missing-task targets',
            'scopes': COUNTS, 'full_total_per_architecture': 206165, 'matched_total_per_architecture': 30000,
            'ood_transfer_claimed': False, 'gpu_priority': 'no new GPU until original CE4 272stages and complete scientific report are terminal',
            'reference': 'DeepCTR-Torch9eccef78e581/Apache2 library implementation; not paper-author official code',
            'extra_cpu_prior_design': 'Optional train-only per-domain/task categorical counts; p(k)=(n_train_k+1)/(n_train+K). No validation/test fitting. Not part of these two learned architectures.'}}
    scheduler.validate_plan(plan)
    return plan


def prepare():
    old = read(OLD_PLAN)
    plan = build_plan(old, source_identity())
    # Source and validation identity must match both already trained controls.
    for domain in DOMAINS:
        cfg = read(BASE / 'runs/response' / ('din_' + domain) / 'config.json')
        require(cfg['train_identity']['n_selected'] == 100000 and cfg['validation_identity']['n_selected'] ==
            (3000 if domain == 'kuaisar' else 1000), 'Frozen source/validation denominator changed')
        for architecture in ARCHITECTURES:
            stage = next(s for s in plan['stages'] if s['key'] == 'train_' + architecture + '_' + domain)
            for flag, field in [('--train', 'train'), ('--validation', 'validation'), ('--dim', 'dim'),
                ('--epochs', 'epochs'), ('--patience', 'patience'), ('--batch-size', 'batch_size'),
                ('--max-history', 'max_history'), ('--metadata-tokens', 'metadata_tokens'),
                ('--feature-buckets', 'feature_buckets'), ('--lr', 'lr'), ('--weight-decay','weight_decay'),
                ('--dropout', 'dropout'), ('--seed', 'seed')]:
                got = stage['argv'][stage['argv'].index(flag) + 1]
                same = float(got) == float(cfg[field]) if type(cfg[field]) in (int,float) else str(cfg[field]) == got
                require(same, 'Optimization/data argument differs from frozen DIN: ' + flag)
    stable(PLAN, plan)
    result = {'schema': SCHEMA + '_prepared', 'status': 'PASS', 'plan_sha256': sha(PLAN),
        'n_stages': len(plan['stages']), 'source_sha256': plan['source_sha256'], 'gpu_started': False,
        'reference_plan': pin(OLD_PLAN), 'scientific_scope': COUNTS}
    stable(PLAN.with_suffix('.COMPLETE.json'), result)
    return result


def verify_priority():
    controller = read(CE_EXECUTION / 'COMPLETE.json')
    state = read(CE_EXECUTION / 'status.json')
    require(controller['status'] == 'PASS' and controller['status_sha256'] == sha(CE_EXECUTION / 'status.json') and
            controller['plan_sha256'] == state['plan_sha256'] and len(state['stages']) == 272 and
            all(s['status'] == 'PASS' for s in state['stages'].values()), 'CE4 is not fully complete')
    execution = read(CE / 'final_report_execution/COMPLETE.json')
    report = read(CE / 'report/COMPLETE.json')
    require(execution['status'] == 'PASS' and report['status'] in ('PASS', 'PARTIAL') and
            report['appended_to_exp_res'] is True, 'Complete CE4 scientific report is not yet available')
    evidence = {}
    for directory, marker in ((CE / 'final_report_execution', execution), (CE / 'report', report)):
        for name, expected in marker['files_sha256'].items():
            p = (directory / name).resolve()
            require(p.is_relative_to(directory) and sha(p) == expected, 'CE terminal report changed')
            evidence[str(p)] = expected
    for p in (CE_EXECUTION / 'COMPLETE.json', CE_EXECUTION / 'status.json',
        CE / 'report/COMPLETE.json', CE / 'final_report_execution/COMPLETE.json'):
        evidence[str(p)] = sha(p)
    result = {'schema': SCHEMA + '_priority_gate', 'status': 'PASS',
        'ce_scope_complete': 272, 'ce_scientific_status': report['status'],
        'test_scores_inspected_for_scheduling': False, 'evidence_sha256': evidence}
    stable(OUT / 'priority_gate/COMPLETE.json', result)
    return result


def report():
    results, evidence = {}, {}
    original_entries, comparison, comparison_path = closure.closed_matched_reference_registry(BASE, evidence)
    lines = ['# MMoE / PLE source response controls', '',
        'Source-domain categorical architecture adaptations, not paper benchmark reproductions. '
        'Both models use the same source inputs, train-only vocabularies, feature budgets, optimization budget '
        'and validation-only checkpoint rule as DIN/KuaiSim. MovieLens has only one task; its expert models '
        'cannot demonstrate multi-task transfer. No seven-domain zero-shot claim is made.', '',
        'Full source and matched30k denominators are separate. MovieLens original10000 is ten-rating-balanced, '
        'with2764 earlier cutoffs and1962 original raw-history truncations; frozen visible histories are retained. '
        'KuaiSAR matched20000 is GT-blind2000/task UID-hash selection, not class balancing. '
        'No population-calibration or closed-loop simulator claim is made.', '']
    for scope in COUNTS:
        lines += [f'## {scope}', '', '| Domain | Model | N | Accuracy | Task-equal Macro-F1 | NLL |',
            '|---|---|---:|---:|---:|---:|']
        for domain in DOMAINS:
            current = {}
            for arch in ARCHITECTURES:
                folder = OUT / (arch + '_' + domain) / scope
                metric, metric_source, bridge = closure.verified_new_response(folder, data_directory(scope,domain),
                    COUNTS[scope][domain], evidence)
                current[arch] = (metric, metric_source, bridge)
            if scope == 'full':
                for arch in ('din', 'kuaisim_response'):
                    p = BASE / 'runs/response' / (arch + '_' + domain) / 'evaluation/metrics.json'
                    metric = read(p)
                    data = data_directory(scope,domain)
                    bridge = closure.verify_metric_sources(metric,data/'inputs.jsonl',data/'labels.jsonl',
                        metric['sources_sha256']['predictions'].keys(),COUNTS[scope][domain],evidence)
                    current[arch] = (metric, {'path':str(p),'sha256':closure.current_hash(p,evidence),'json_pointer':''},bridge)
            else:
                selected = [e for e in original_entries if e['key'].endswith('_' + domain)]
                require(len(selected) == 5, 'Matched reference scope is not all three Decider plus two response controls')
                for entry in selected:
                    current[entry['key']] = closure.verified_matched_reference(entry,comparison,comparison_path,
                        data_directory(scope,domain),COUNTS[scope][domain],evidence)
            reference = current['mmoe'][2]
            results[scope + '/' + domain] = {}
            for name, (metric, metric_source, bridge) in current.items():
                require(metric['status'] == 'PASS' and metric['n_questions'] == COUNTS[scope][domain] and
                    bridge['original_inputs_sha256'] == reference['original_inputs_sha256'] and
                    bridge['labels_sha256'] == reference['labels_sha256'], 'Unequal input/GT/denominator; cannot compare')
                values = metric['domains'][domain]
                lines.append(f"| {domain} | {name} | {metric['n_questions']} | {values['accuracy']:.6f} | {values['task_mean_macro_f1']:.6f} | {values['nll']:.6f} |")
                results[scope + '/' + domain][name] = {'metrics':metric_source,'metric_source':metric_source,
                    'input_bridge':bridge,'all_metrics':metric}
    lines += ['', 'Full per-task/per-class/confusion, probability, calibration and within-task expected-score correlation '
        'metrics remain in the sealed originals and results.json. Point estimates alone do not establish significance.', '']
    directory = OUT / 'report'
    payload = {'schema': SCHEMA + '_report', 'status': 'PASS', 'results': results,
        'evidence_sha256': evidence, 'plan': pin(PLAN), 'test_model_selection': False, 'matched_input_bridge_verified':True}
    stable(directory / 'results.json', payload)
    text = '\n'.join(lines)
    p = directory / 'report.md'
    if p.exists(): require(p.read_text() == text, 'Report changed')
    else: p.write_text(text)
    marker = {'schema': SCHEMA + '_report', 'status': 'PASS',
        'files_sha256': {n: sha(directory / n) for n in ('results.json', 'report.md')},
        'evidence_sha256': evidence, 'appended_to_canonical': False}
    stable(directory / 'COMPLETE.json', marker)
    return marker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'verify-priority', 'report'))
    args = parser.parse_args()
    result = {'prepare': prepare, 'verify-priority': verify_priority, 'report': report}[args.command]()
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__': main()
