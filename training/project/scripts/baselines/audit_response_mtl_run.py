#!/usr/bin/env python3
"""Independently audit frozen source-response training and held-out probabilities.

This CPU-only post-inference audit reads training/validation labels, but never
held-out labels. It does not train, select on test, or calculate test metrics.
Historical file-access claims are supported by pinned inference code plus its
irreversible label-sidecar guard; they are not a retrospective syscall trace.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'source_multitask_categorical_response_training_v1'
AUDIT_SCHEMA = 'source_multitask_response_run_independent_audit_v1'
sys.path[:0] = [str(ROOT/'scripts/baselines'),str(ROOT/'src')]
from train_response_mtl_baselines import SOURCES as RUNTIME_FILES
REQUIRED_TRAIN_FORBIDDEN = (
    '/data3/lyq/usersim_baselines_20261022/runs/data/test',
    '/data3/lyq/usersim_baselines_20261022/runs/data/source_test',
    '/data3/lyq/usersim_baselines_20261022/runs/data/source_test_main30000',
    str(ROOT/'data/processed/decider_usersim_ood4_20261009'),
    str(ROOT/'data/processed/decider_rating_ood_hist50_capped10k_8k_v1'),
    str(ROOT/'data/processed/decider_rating_ood_hist50_capped10k_v1'))
FORBIDDEN_INPUT_FIELDS = {'label', 'label_index', 'gold', 'ground_truth', '_provenance'}


def require(value, message):
    if not value: raise ValueError(message)


def read(path): return json.loads(Path(path).read_text())
def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':')).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 << 20), b''): h.update(block)
    return h.hexdigest()


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp.'+str(os.getpid()))
    temp.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, indent=2)+'\n')
    os.replace(temp, path)


def install_label_guard(inputs):
    """Never open any label sidecar at/above the held-out input directory."""
    inputs = Path(inputs).resolve()
    forbidden = {str(inputs.parent/'labels.jsonl')}
    # Domain-specific inputs live source_test/<domain>/inputs.jsonl.
    if inputs.parent.parent.name == 'source_test':
        forbidden.add(str(inputs.parent.parent/'labels.jsonl'))
    def guard(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            candidate = str(Path(os.fsdecode(args[0])).resolve())
            if candidate in forbidden:
                raise PermissionError('Independent response audit forbids held-out labels: '+candidate)
    sys.addaudithook(guard)
    return sorted(forbidden)


def event_key(row):
    """Independent copy of the canonical source UID contract, no GT required."""
    domain, uid = row['domain'], row['row_uid']
    if domain == 'kuaisar': match = re.search(r'/([0-9]+)(?:/question/|$)', uid)
    elif domain == 'movielens': match = re.search(r'movielens32m:([0-9]+)', uid)
    else: raise ValueError('Unsupported source domain')
    require(match is not None, 'Unrecognized canonical source UID: '+uid)
    return domain+':'+match.group(1)


def sealed_files(directory, seal, *, exact=None):
    directory = Path(directory).resolve()
    require(isinstance(seal.get('files_sha256'), dict), 'Missing artifact hash table')
    if exact is not None:
        require(set(seal['files_sha256']) == set(exact), 'Unexpected sealed payload set')
    for name, expected in seal['files_sha256'].items():
        require(not Path(name).is_absolute(), 'Absolute path in sealed payload')
        path = (directory/name).resolve()
        require(path.is_relative_to(directory), 'Sealed payload escapes its artifact directory')
        require(sha(path) == expected, 'Changed sealed payload: '+str(path))


def source_identity(config):
    expected = config.get('source_sha256', {})
    require(set(expected) == set(RUNTIME_FILES), 'Unexpected response runtime source closure')
    for name in RUNTIME_FILES:
        require(sha(ROOT/name) == expected[name], 'Changed frozen response implementation: '+name)
    return expected


def source_split(identity, domain, *, smoke=False):
    """Check the actual allowed source inputs/labels, all rows and event IDs."""
    directory = Path(identity['directory']).resolve()
    require('test' not in directory.name.lower(), 'Training provenance points to a held-out directory')
    for name in ('inputs', 'labels'):
        require(sha(directory/(name+'.jsonl')) == identity[name+'_sha256'], 'Changed source '+name)
    uids, events, seen, tasks = [], set(), set(), Counter()
    with (directory/'inputs.jsonl').open() as inputs, (directory/'labels.jsonl').open() as labels:
        for raw, gold in zip_longest(inputs, labels):
            require(raw is not None and gold is not None, 'Source input/label cardinality differs')
            row, label = json.loads(raw), json.loads(gold)
            require(row['row_uid'] == label['row_uid'], 'Source input/label UID differs')
            require(row['row_uid'] not in seen, 'Duplicate UID in allowed source split')
            seen.add(row['row_uid'])
            if row['domain'] != domain: continue
            if smoke and len(uids) >= identity['n_selected']: continue
            require(not FORBIDDEN_INPUT_FIELDS.intersection(row), 'Source input contains a GT field')
            key = event_key(row)
            require(key == label.get('_provenance', {}).get('event_key'), 'Source canonical/provenance event mismatch')
            require(label['n_options'] == len(row['options']) and
                    0 <= label['label_index'] < label['n_options'], 'Invalid source option label')
            uids.append(row['row_uid']); events.add(key); tasks[row['task']] += 1
    require(len(uids) == identity['n_selected'], 'Source selected row denominator differs')
    require(digest(uids) == identity['uids_sha256'], 'Source UID sequence differs')
    require(sorted(events) == identity['events'], 'Source event exclusion set differs')
    return {'n_rows':len(uids), 'n_events':len(events), 'tasks':dict(tasks)}, set(uids), events


def audit_training(run, *, allow_smoke=False, benchmark_manifest=None):
    import torch
    run = Path(run).resolve(); complete = read(run/'COMPLETE')
    require(complete.get('schema') == SCHEMA and complete.get('status') == 'PASS', 'Training is not COMPLETE/PASS')
    require(complete.get('production_result_eligible') or allow_smoke, 'Smoke training is not a production result')
    require(complete.get('test_read') is False, 'Training test-access claim differs')
    sealed_files(run, complete)
    config, prep = read(run/'config.json'), read(run/'preprocessor.json')
    require(config['schema'] == SCHEMA and str(run) == config['out'], 'Training identity/path differs')
    require(config['production_result_eligible'] == complete['production_result_eligible'], 'Production eligibility mismatch')
    require(config['test_selection'] is False and config['objective'] ==
        'unweighted native categorical cross entropy on raw option logits', 'Unexpected objective or test selection')
    require('sys.audit' in config.get('isolation', '') and config.get('forbidden_paths'), 'Missing training open isolation')
    require({str(Path(p).resolve()) for p in REQUIRED_TRAIN_FORBIDDEN}.issubset(config['forbidden_paths']),
            'Training isolation omits required held-out paths')
    source_identity(config)
    require(prep['id_vocabulary_source'] == 'training_inputs_only', 'ID vocabulary was not train-only')
    train_summary, train_uids, train_events = source_split(config['train_identity'], config['domain'], smoke=allow_smoke)
    val_summary, val_uids, val_events = source_split(config['validation_identity'], config['domain'], smoke=allow_smoke)
    require(not train_uids.intersection(val_uids) and not train_events.intersection(val_events), 'Source train/validation leakage')
    manifest_evidence = None
    if benchmark_manifest is not None:
        benchmark_manifest = Path(benchmark_manifest).resolve(); manifest = read(benchmark_manifest)
        require(manifest['schema'] == 'usersim_baseline_benchmark_v1', 'Unknown source benchmark manifest')
        for split, identity in [('train',config['train_identity']),('validation',config['validation_identity'])]:
            for name in ('inputs','labels'):
                entry = manifest['splits'][split][name]
                require(Path(entry['path']).resolve() == Path(identity['directory'])/(name+'.jsonl') and
                        entry['sha256'] == identity[name+'_sha256'], 'Source/global manifest identity differs')
        manifest_evidence = {'path':str(benchmark_manifest),'sha256':sha(benchmark_manifest)}
        forbidden=manifest.get('test_forbidden_paths',[])
        require({str(Path(p).resolve()) for p in forbidden}.issubset(config['forbidden_paths']),
                'Training isolation omits source manifest held-out paths')
    paths = list(run.glob('validation_epoch*.json'))
    declared = {name for name in complete['files_sha256'] if re.fullmatch(r'validation_epoch[0-9]+\.json',name)}
    require({p.name for p in paths} == declared and paths, 'Unsealed/missing validation report')
    reports = {}
    for path in paths:
        epoch = int(path.stem.removeprefix('validation_epoch')); report = read(path)
        value = report['mean_task_nll']
        require(type(value) in (int,float) and math.isfinite(value), 'Nonfinite validation score')
        require(report['n_questions'] == val_summary['n_rows'], 'Validation report denominator differs')
        require(sum(r['n_questions'] for r in report['tasks'].values()) == val_summary['n_rows'], 'Validation task denominator differs')
        task_nll = [r['nll'] for r in report['tasks'].values()]
        require(task_nll and all(math.isfinite(v) for v in task_nll) and
                math.isclose(sum(task_nll)/len(task_nll),value,rel_tol=1e-10,abs_tol=1e-10), 'Validation selection is not task-average NLL')
        reports[epoch] = value
    epochs = sorted(reports)
    require(epochs == list(range(1,len(epochs)+1)) and len(epochs) <= min(3,config['epochs']), 'Invalid training epoch coverage')
    checkpoint_dirs = list((run/'checkpoints').glob('epoch*'))
    require({p.name for p in checkpoint_dirs} == {f'epoch{e}' for e in epochs}, 'Checkpoint/report epoch set differs')
    best_score, best_epoch, bad_epochs = math.inf, None, 0
    for epoch in epochs:
        require(bad_epochs < config['patience'], 'Training continued past fixed validation early-stop rule')
        improved = reports[epoch] < best_score
        if improved: best_score,best_epoch,bad_epochs = reports[epoch],epoch,0
        else: bad_epochs += 1
        cp = run/'checkpoints'/f'epoch{epoch}'; seal = read(cp/'COMPLETE')
        require(seal.get('status') == 'PASS' and seal.get('schema') == SCHEMA and seal.get('epoch') == epoch, 'Invalid checkpoint COMPLETE')
        require(f'checkpoints/epoch{epoch}/COMPLETE' in complete['files_sha256'], 'Checkpoint seal is not pinned by run COMPLETE')
        sealed_files(cp,seal,exact={'model.pt','preprocessor.json','config.json'})
        require(read(cp/'config.json') == config and read(cp/'preprocessor.json') == prep, 'Checkpoint run/preprocessor identity differs')
        state = torch.load(cp/'model.pt',map_location='cpu',weights_only=False)
        require(state['epoch'] == epoch and state['validation_mean_task_nll'] == reports[epoch] and
                state['best_score'] == best_score and state['bad_epochs'] == bad_epochs, 'Checkpoint validation/resume state differs')
        require(all(name in state for name in ('optimizer','torch_rng','numpy_rng','python_rng','cuda_rng','state_dict')), 'Incomplete exact-resume state')
        require(all(bool(torch.isfinite(t).all()) for t in state['state_dict'].values()), 'Nonfinite trained parameter')
    require(len(epochs) == config['epochs'] or bad_epochs >= config['patience'], 'Training stopped without budget or early-stop completion')
    selected = (run/'checkpoints'/f'epoch{best_epoch}').resolve()
    require(Path(complete['best_checkpoint']).resolve() == selected ==
            Path((run/'best_checkpoint.txt').read_text().strip()).resolve(), 'Selected checkpoint is not minimum validation NLL')
    require(Path((run/'latest_checkpoint.txt').read_text().strip()).resolve() ==
            (run/'checkpoints'/f'epoch{epochs[-1]}').resolve(), 'Latest checkpoint pointer differs')
    require(complete['best_validation_nll'] == best_score, 'Run best validation score differs')
    return {'run':str(run),'complete_sha256':sha(run/'COMPLETE'),'selected_checkpoint':str(selected),
        'selected_checkpoint_complete_sha256':sha(selected/'COMPLETE'),'selected_epoch':best_epoch,
        'selection':'minimum source validation mean-task NLL, earlier epoch tie; no test labels',
        'validation_nll_by_epoch':reports,'training':train_summary,'validation':val_summary,
        'benchmark_manifest':manifest_evidence}, config, prep, train_events|val_events


def audit_predictions(inputs, predictions, training, config, prep, blocked_events):
    inputs,predictions = Path(inputs).resolve(),Path(predictions).resolve()
    cfg = read(predictions.with_name(predictions.name+'.config.json'))
    complete = read(predictions.with_name(predictions.name+'.COMPLETE.json'))
    require(cfg['schema'] == SCHEMA+'_prediction' and complete['schema'] == cfg['schema'], 'Unknown prediction schema')
    require(complete['status'] == 'PASS' and complete['n_failures'] == 0 and
            complete['test_labels_read'] is False, 'Prediction is not completely successful/input-only')
    require(Path(cfg['checkpoint']).resolve() == Path(training['selected_checkpoint']) and
            cfg['checkpoint_complete_sha256'] == training['selected_checkpoint_complete_sha256'], 'Prediction selected model differs')
    require(cfg['source_sha256'] == config['source_sha256'], 'Prediction runtime source identity differs')
    require(cfg['input_sha256'] == sha(inputs) and complete['output_sha256'] == sha(predictions), 'Changed prediction input/output')
    if config['production_result_eligible']:
        ready=read(inputs.parent/'READY.json')
        require(Path(ready['inputs']['path']).resolve() == inputs and
                ready['inputs']['sha256'] == cfg['input_sha256'] and
                ready['inputs']['bytes'] == inputs.stat().st_size, 'Held-out READY/input identity differs')
    config_sha = digest(cfg)
    require(complete['config_sha256'] == config_sha, 'Prediction config seal differs')
    require(cfg['production_result_eligible'] == complete['production_result_eligible'] ==
            config['production_result_eligible'], 'Prediction production eligibility differs')
    expected_model = {'architecture':config['architecture'],'domain':config['domain']}
    require(cfg['model'] == expected_model, 'Prediction model identity differs')
    rows,seen,events,tasks = 0,set(),set(),Counter()
    def selected_rows(handle):
        for line in handle:
            row=json.loads(line)
            if row['domain'] == config['domain']: yield row
    with inputs.open() as raw, predictions.open() as predicted:
        for row,line in zip_longest(selected_rows(raw),predicted):
            require(row is not None and line is not None, 'Prediction/input coverage cardinality differs')
            value=json.loads(line); uid=row['row_uid']; key=event_key(row)
            require(uid not in seen, 'Duplicate held-out UID')
            require(key not in blocked_events, 'Held-out target overlaps training/selection event')
            require(not FORBIDDEN_INPUT_FIELDS.intersection(row), 'Held-out model input contains GT')
            require(value['row_uid'] == uid and value['input_row_sha256'] == digest(row), 'Prediction UID/input content differs')
            record_sha=value.pop('record_sha256')
            require(record_sha == digest(value), 'Prediction record hash differs')
            require(value['status'] == 'success' and value['schema'] == 'conditional_usersim_baseline_prediction_v1', 'Invalid prediction result')
            require(value['config_sha256'] == config_sha and value['model'] == expected_model, 'Per-row model/config identity differs')
            for field in ('id','domain','dataset','task','user_id'):
                require(value[field] == row[field], 'Prediction row metadata differs: '+field)
            spec=prep['specs'].get(row['domain']+'/'+row['task'])
            require(spec and spec['n_options'] == len(row['options']) and spec['option_values'] == row['option_values'], 'Held-out option semantics differ')
            p,lp=value['probabilities'],value['log_probabilities']; n=len(row['options'])
            require(len(p)==len(lp)==n and all(type(x) in (int,float) and math.isfinite(x) for x in p+lp), 'Nonfinite/wrong-cardinality probabilities')
            require(all(0<=x<=1 for x in p) and abs(sum(p)-1)<1e-5, 'Invalid normalized option probabilities')
            require(all(math.isclose(math.exp(a),b,rel_tol=2e-6,abs_tol=2e-7) for a,b in zip(lp,p)), 'Probability/log-probability mismatch')
            require(value['prediction_index'] == max(range(n),key=p.__getitem__), 'Prediction is not probability argmax')
            require(value['exposure_audit']['test_labels_read'] is False and
                    value['exposure_audit']['training_domains'] == [config['domain']], 'Per-row exposure audit differs')
            require(value['context_audit']['history_limit'] == prep['max_history'], 'History feature budget differs')
            seen.add(uid);events.add(key);tasks[row['task']]+=1;rows+=1
    require(rows > 0 and cfg['n_rows'] == complete['n_rows'] == rows, 'Prediction denominator/seal differs')
    return {'inputs':str(inputs),'inputs_sha256':cfg['input_sha256'],'predictions':str(predictions),
        'predictions_sha256':complete['output_sha256'],'prediction_complete_sha256':sha(predictions.with_name(predictions.name+'.COMPLETE.json')),
        'n_rows':rows,'n_events':len(events),'task_rows':dict(tasks),'exact_uid_and_order_coverage':True,
        'training_validation_event_overlap':0,'all_records_sealed':True,'option_probability_normalization':'PASS'}


def audit(run_dir, inputs, predictions, *, benchmark_manifest=None, allow_smoke=False):
    forbidden=install_label_guard(inputs)
    training,config,prep,blocked=audit_training(run_dir,allow_smoke=allow_smoke,benchmark_manifest=benchmark_manifest)
    prediction=audit_predictions(inputs,predictions,training,config,prep,blocked)
    return {'schema':AUDIT_SCHEMA,'status':'PASS','time':datetime.now().astimezone().isoformat(),
        'architecture':config['architecture'],'domain':config['domain'],'production_result_eligible':config['production_result_eligible'],
        'training':training,'prediction':prediction,'heldout_labels_read':False,'audit_forbidden_paths':forbidden,
        'isolation_evidence':'Pinned trainer/predictor source with irreversible open guard; this independent audit also denies held-out label opens. Historical syscall tracing was not performed.',
        'runtime_source_sha256':config['source_sha256'],'audit_source_sha256':sha(__file__)}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',required=True);parser.add_argument('--inputs',required=True)
    parser.add_argument('--predictions',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--benchmark-manifest');parser.add_argument('--allow-smoke',action='store_true')
    args=parser.parse_args(argv)
    require(not Path(args.output).exists() and not Path(str(args.output)+'.COMPLETE.json').exists(),
            'Refusing to overwrite a prior independent audit receipt')
    try:
        result=audit(args.run_dir,args.inputs,args.predictions,
            benchmark_manifest=args.benchmark_manifest,allow_smoke=args.allow_smoke)
    except Exception as exc:
        atomic(args.output,{'schema':AUDIT_SCHEMA,'status':'FAIL','error_type':type(exc).__name__,
            'error':str(exc),'audit_source_sha256':sha(__file__)})
        raise
    atomic(args.output,result)
    atomic(str(args.output)+'.COMPLETE.json',{'schema':AUDIT_SCHEMA,'status':'PASS',
        'output_sha256':sha(args.output),'audit_source_sha256':sha(__file__)})
    print(json.dumps({'status':'PASS','output':str(Path(args.output).resolve()),
        'n_rows':result['prediction']['n_rows'],'selected_epoch':result['training']['selected_epoch']}),flush=True)


if __name__ == '__main__': main()
