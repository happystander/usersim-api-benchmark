#!/usr/bin/env python3
"""CPU-only Laplace-1 response prior: source train counts, no validation fitting.

Fit, input-only prediction, label-sidecar scoring and reporting are different
process stages. Options/values/order must match the training task exactly;
shuffled option indices are rejected rather than silently treated as labels.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/data3/lyq/usersim_baselines_20261022')
OUT = BASE / 'runs/task_prior_laplace1'
PLAN = BASE / 'runs/campaign/task_prior_laplace1_plan.json'
EXECUTION = BASE / 'runs/campaign/task_prior_laplace1_execution'
NAME = 'train_only_task_prior_laplace1'
FIT_SCHEMA = NAME + '_fit_v1'
PRED_SCHEMA = NAME + '_prediction_v1'
REPORT_SCHEMA = NAME + '_report_v1'
EXPECTED_TRAIN = {'kuaisar': 100000, 'movielens': 100000}
COUNTS = {'full': {'kuaisar': 196165, 'movielens': 10000},
    'matched': {'kuaisar': 20000, 'movielens': 10000}}
ALPHA = 1
OWN = Path(__file__).resolve()
sys.path.insert(0, str(OWN.parent))


def require(ok, message):
    if not ok: raise ValueError(message)
def read(path): return json.loads(Path(path).read_text())
def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''): h.update(block)
    return h.hexdigest()
def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    p = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'); p.replace(path)
def stable(path, value):
    path = Path(path)
    if path.exists(): require(read(path) == value, 'Immutable prior artifact changed')
    else: atomic(path, value)
def sources():
    return {str(p): sha(p) for p in (OWN, ROOT / 'scripts/baselines/metrics.py',
        ROOT / 'scripts/baselines/run_campaign_v2.py', ROOT / 'scripts/baselines/run_campaign.py',
        ROOT / 'scripts/baselines/source_response_metric_closure.py')}


def event_key(row):
    uid, domain = row['row_uid'], row['domain']
    pattern = r'/([0-9]+)(?:/question/|$)' if domain == 'kuaisar' else r'movielens32m:([0-9]+)'
    match = re.search(pattern, uid)
    require(match is not None, 'Unrecognized source target event UID')
    return domain + ':' + match.group(1)


def semantics(row):
    require(not {'label','label_index','answer_index','gold','gold_rating','target_rating',
        'ground_truth','_provenance'}.intersection(row), 'Input contains GT')
    options = row['options']; values = row.get('option_values')
    require(isinstance(options, list) and len(options) >= 2 and all(isinstance(v,str) for v in options),
        'Invalid canonical options')
    require(values is None or isinstance(values,list) and len(values)==len(options), 'Invalid option values')
    return {'options': options, 'option_values': values, 'ordered': row.get('ordered',False)}


def count_training(pairs, expected_rows):
    tasks, rows, events, seen = {}, Counter(), set(), set()
    for row, label in pairs:
        require(row['row_uid'] == label['row_uid'], 'Training input/label UID differs')
        if row['domain'] not in EXPECTED_TRAIN: continue
        uid = row['row_uid']; require(uid not in seen, 'Duplicate training question UID'); seen.add(uid)
        key = row['domain'] + '/' + row['task']; spec = semantics(row)
        n = len(spec['options']); y = label['label_index']
        require(type(y) is int and 0 <= y < n and label['n_options'] == n, 'Invalid training class')
        if key not in tasks: tasks[key] = {'semantics': spec, 'counts': [0] * n}
        require(tasks[key]['semantics'] == spec, 'Training task option order/semantics changed')
        tasks[key]['counts'][y] += 1; rows[row['domain']] += 1
        event = event_key(row)
        if label.get('_provenance', {}).get('event_key') is not None:
            require(label['_provenance']['event_key'] == event, 'Training provenance event differs')
        events.add(event)
    require(dict(rows) == expected_rows, 'Prior must fit exactly the declared source training question counts')
    for task in tasks.values():
        n = sum(task['counts']); k = len(task['counts'])
        task['n_train'] = n
        task['probabilities'] = [(v + ALPHA) / (n + ALPHA * k) for v in task['counts']]
    return {'tasks': dict(sorted(tasks.items())), 'domain_rows': dict(rows),
        'train_events': sorted(events), 'train_uids_sha256': digest(sorted(seen))}


def fit_guard(train):
    blocked = [BASE / 'runs/data' / n for n in ('validation','test','source_test','source_test_main30000')]
    blocked += [ROOT / 'data/processed' / n for n in ('decider_usersim_ood4_20261009',
        'decider_rating_ood_hist50_capped10k_8k_v1','decider_rating_ood_hist50_capped10k_v1')]
    manifest = Path(train).resolve().parent / 'manifest.json'
    if manifest.exists():
        declared = read(manifest).get('test_forbidden_paths', [])
        blocked += list(declared.keys() if isinstance(declared,dict) else declared)
    roots = tuple(str(Path(p).resolve()) for p in blocked)
    def guard(event, args):
        if event == 'open' and args and isinstance(args[0], (str,bytes,os.PathLike)):
            p = str(Path(os.fsdecode(args[0])).resolve())
            if any(p == r or p.startswith(r + os.sep) for r in roots):
                raise PermissionError('Prior fitting denies validation/test: ' + p)
    sys.addaudithook(guard)
    return list(roots)


def fit(train, out, expected_rows=None):
    train, out = Path(train).resolve(), Path(out).resolve()
    require('test' not in train.name.lower() and 'validation' not in train.name.lower(), 'Fit accepts source train only')
    forbidden = fit_guard(train)
    expected_rows = expected_rows or EXPECTED_TRAIN
    hi, hl = hashlib.sha256(), hashlib.sha256()
    def pairs():
        with (train / 'inputs.jsonl').open('rb') as inp, (train / 'labels.jsonl').open('rb') as lab:
            for a, b in zip_longest(inp,lab):
                require(a is not None and b is not None, 'Training cardinality differs')
                hi.update(a); hl.update(b)
                yield json.loads(a), json.loads(b)
    model = {'schema': FIT_SCHEMA, 'status': 'PASS', 'name': NAME, 'alpha': ALPHA,
        'fit_scope': 'train_only', 'validation_or_test_labels_used_for_fitting': False,
        **count_training(pairs(), expected_rows), 'source_sha256': sources(),
        'production_result_eligible': expected_rows == EXPECTED_TRAIN,
        'formula': 'p_task(k)=(n_train_task_k+1)/(n_train_task+K)',
        'train': {'directory': str(train), 'inputs_sha256': hi.hexdigest(), 'labels_sha256': hl.hexdigest()},
        'forbidden_fit_paths': forbidden, 'validation_selection': 'none; alpha1 fixed before test'}
    ready=read(train/'READY.json')
    require(Path(ready['inputs']['path']).resolve()==train/'inputs.jsonl' and
        Path(ready['labels']['path']).resolve()==train/'labels.jsonl' and
        ready['inputs']['sha256']==model['train']['inputs_sha256'] and
        ready['labels']['sha256']==model['train']['labels_sha256'], 'Prior fitting source differs from sealed train')
    model['train']['ready_sha256']=sha(train/'READY.json')
    out.mkdir(parents=True,exist_ok=True)
    stable(out / 'prior.json', model)
    stable(out / 'COMPLETE.json', {'schema': FIT_SCHEMA, 'status': 'PASS',
        'files_sha256': {'prior.json': sha(out / 'prior.json')}, 'alpha': 1, 'fit_scope': 'train_only'})
    return model


def load_prior(directory):
    directory = Path(directory).resolve(); seal = read(directory / 'COMPLETE.json')
    require(seal['schema'] == FIT_SCHEMA and seal['status'] == 'PASS' and
        seal['files_sha256'] == {'prior.json': sha(directory / 'prior.json')}, 'Prior fit is not sealed')
    model = read(directory / 'prior.json')
    require(model['alpha'] == 1 and model['fit_scope'] == 'train_only' and
        model['validation_or_test_labels_used_for_fitting'] is False and model['source_sha256'] == sources(),
        'Prior recipe/runtime changed')
    require(model['schema']==FIT_SCHEMA and model['status']=='PASS' and model['name']==NAME and
        model['production_result_eligible']==(model['domain_rows']==EXPECTED_TRAIN),
        'Prior fitted source count/eligibility changed')
    ready_path=Path(model['train']['directory'])/'READY.json'
    require(sha(ready_path)==model['train']['ready_sha256'], 'Prior source train READY changed')
    ready=read(ready_path)
    require(ready['inputs']['sha256']==model['train']['inputs_sha256'] and
        ready['labels']['sha256']==model['train']['labels_sha256'], 'Prior source train hash bridge changed')
    totals=Counter()
    for key,task in model['tasks'].items():
        k=len(task['counts']);n=sum(task['counts'])
        require(k==len(task['semantics']['options']) and n==task['n_train'] and
            all(type(v) is int and v>=0 for v in task['counts']) and
            task['probabilities']==[(v+1)/(n+k) for v in task['counts']], 'Prior probabilities are not Laplace1 train counts')
        totals[key.split('/',1)[0]]+=n
    require(dict(totals)==model['domain_rows'], 'Prior source/task count totals differ')
    return model


def make_record(row, model, config_sha, model_sha):
    key = row['domain'] + '/' + row['task']
    require(key in model['tasks'] and semantics(row) == model['tasks'][key]['semantics'],
        'Prediction task option order/semantics were not trained')
    p = model['tasks'][key]['probabilities']
    record = {k: row[k] for k in ('row_uid','id','domain','dataset','task','user_id')}
    record.update(schema='conditional_usersim_baseline_prediction_v1', status='success',
        model={'name':NAME,'alpha':1,'fit_model_sha256':model_sha}, input_row_sha256=digest(row),
        config_sha256=config_sha, probabilities=p, log_probabilities=[math.log(v) for v in p],
        prediction_index=max(range(len(p)),key=p.__getitem__),
        context_audit={'features':'train-only source/task frequencies; no history/user personalization'},
        exposure_audit={'test_labels_read':False,'fit_scope':'train_only','alpha':1,'validation_selection':False})
    record['record_sha256'] = digest(record)
    return record


def prediction_guard():
    blocked=[ROOT/'data/processed'/n for n in ('decider_usersim_ood4_20261009',
        'decider_rating_ood_hist50_capped10k_8k_v1','decider_rating_ood_hist50_capped10k_v1')]
    manifest=BASE/'runs/data/manifest.json'
    if manifest.exists():
        declared=read(manifest).get('test_forbidden_paths',[])
        blocked+=list(declared.keys() if isinstance(declared,dict) else declared)
    roots=tuple(str(Path(p).resolve()) for p in blocked)
    def guard(event,args):
        if event == 'open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(args[0])).resolve();name=p.name
            if name=='labels.jsonl' or name=='golds.bin' or ('gold' in name and name.endswith('.npy')) or \
                any(str(p)==r or str(p).startswith(r+os.sep) for r in roots):
                raise PermissionError('Prior inference never opens a GT sidecar')
    sys.addaudithook(guard)


def predict(model_dir, inputs, out, domain, expected_rows, allow_smoke=False):
    prediction_guard()
    model = load_prior(model_dir)
    require(model['production_result_eligible'] or allow_smoke, 'Smoke fit cannot be a production result')
    inputs, out = Path(inputs).resolve(), Path(out).resolve()
    ready=read(inputs.parent / 'READY.json')
    require(Path(ready['inputs']['path']).resolve()==inputs and ready['inputs']['sha256']==sha(inputs),
        'Prior prediction inputs are not the sealed cohort')
    model_sha=sha(Path(model_dir)/'prior.json')
    config={'schema':PRED_SCHEMA,'name':NAME,'alpha':1,'fit_scope':'train_only','domain':domain,
        'model_directory':str(Path(model_dir).resolve()),'model_sha256':model_sha,
        'model_complete_sha256':sha(Path(model_dir)/'COMPLETE.json'),
        'input_path':str(inputs),'input_sha256':sha(inputs),'n_rows':expected_rows,
        'input_ready_sha256':sha(inputs.parent/'READY.json'),
        'source_sha256':sources(),'test_labels_read':False,
        'production_result_eligible':model['production_result_eligible']}
    if (out/'COMPLETE.json').exists():
        require(read(out/'config.json')==config,'Prior resume configuration differs')
        verify_prediction_files(out)
        return read(out/'COMPLETE.json')
    require(not out.exists(),'Retain unsealed prior output; do not overwrite')
    out.mkdir(parents=True)
    stable(out/'config.json',config)
    seen, events = set(), set(model['train_events'])
    with inputs.open() as inp, (out/'predictions.jsonl.building').open('w') as target:
        for line in inp:
            row=json.loads(line);uid=row['row_uid']
            require(row['domain']==domain and uid not in seen,'Prior prediction domain/UID differs')
            require(event_key(row) not in events,'Prior test target overlaps source train event')
            seen.add(uid);record=make_record(row,model,digest(config),model_sha)
            target.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
        target.flush();os.fsync(target.fileno())
    require(len(seen)==expected_rows==ready['rows'],'Prior input denominator differs')
    require(sha(inputs)==config['input_sha256'],'Prior inputs changed during prediction')
    (out/'predictions.jsonl.building').replace(out/'predictions.jsonl')
    result={'schema':PRED_SCHEMA,'status':'PASS','n_rows':len(seen),'n_failures':0,
        'test_labels_read':False,'config_sha256':digest(config),'production_result_eligible':model['production_result_eligible'],
        'files_sha256':{n:sha(out/n) for n in ('config.json','predictions.jsonl')}}
    stable(out/'COMPLETE.json',result)
    return result


def verify_prediction_files(directory):
    directory=Path(directory).resolve();seal=read(directory/'COMPLETE.json');cfg=read(directory/'config.json')
    require(cfg['schema']==PRED_SCHEMA and cfg['name']==NAME and cfg['alpha']==1 and
        cfg['fit_scope']=='train_only' and cfg['test_labels_read'] is False and
        seal['schema']==PRED_SCHEMA and seal['status']=='PASS' and seal['n_failures']==0 and
        seal['test_labels_read'] is False and seal['config_sha256']==digest(cfg) and
        cfg['source_sha256']==sources(),'Prior inference is not sealed/input-only')
    require(set(seal['files_sha256'])=={'config.json','predictions.jsonl'} and
        all(sha(directory/n)==h for n,h in seal['files_sha256'].items()),'Prior inference payload changed')
    model=load_prior(cfg['model_directory']);model_sha=sha(Path(cfg['model_directory'])/'prior.json')
    require(model_sha==cfg['model_sha256'] and
        sha(Path(cfg['model_directory'])/'COMPLETE.json')==cfg['model_complete_sha256'] and
        sha(cfg['input_path'])==cfg['input_sha256'] and
        sha(Path(cfg['input_path']).parent/'READY.json')==cfg['input_ready_sha256'] and
        model['production_result_eligible']==cfg['production_result_eligible']==seal['production_result_eligible'],
        'Prior model/input changed')
    ready=read(Path(cfg['input_path']).parent/'READY.json')
    require(Path(ready['inputs']['path']).resolve()==Path(cfg['input_path']) and
        ready['inputs']['sha256']==cfg['input_sha256'] and ready['rows']==cfg['n_rows'],
        'Prior sealed input READY differs')
    seen=set();train_events=set(model['train_events'])
    with Path(cfg['input_path']).open() as inp,(directory/'predictions.jsonl').open() as pred:
        for a,b in zip_longest(inp,pred):
            require(a is not None and b is not None,'Prior full UID coverage differs')
            row,value=json.loads(a),json.loads(b)
            require(row['domain']==cfg['domain'] and event_key(row) not in train_events and
                row['row_uid'] not in seen and value==make_record(row,model,digest(cfg),model_sha),
                'Prior record/UID/options/probability differs')
            seen.add(row['row_uid'])
    require(len(seen)==cfg['n_rows']==seal['n_rows'],'Prior sealed denominator differs')
    return cfg


def score(directory, labels):
    directory=Path(directory).resolve()
    cfg=verify_prediction_files(directory)  # All prediction verification precedes the first GT read.
    from metrics import score as metric_score
    result=metric_score(cfg['input_path'],labels,[directory/'predictions.jsonl'])
    stable(directory/'metrics.json',result)
    return result


def data_directory(scope,domain):
    return BASE/'runs/data'/('source_test' if scope=='full' else 'source_test_main30000')/domain


def report():
    from source_response_metric_closure import verify_metric_sources
    results,evidence={},{}
    lines=['# Train-only Laplace-1 task prior','',
        'Fixed alpha=1. Only the same 100k source training questions per domain determine task frequencies. '
        'No validation or test labels fit or select this control; source/task option text, values and ordering '
        'must match exactly. This is an unpersonalized reference, not a user-history model.', '',
        '| Scope | Domain | N | Accuracy | Task-equal Macro-F1 | NLL |','|---|---|---:|---:|---:|---:|']
    for scope in COUNTS:
        for domain,n in COUNTS[scope].items():
            directory=OUT/scope/domain;cfg=verify_prediction_files(directory)
            require(cfg['production_result_eligible'],'Prior smoke cannot enter production report')
            metric=read(directory/'metrics.json');data=data_directory(scope,domain)
            bridge=verify_metric_sources(metric,data/'inputs.jsonl',data/'labels.jsonl',[directory/'predictions.jsonl'],n,evidence)
            result={'all_metrics':metric,'metrics':{'path':str(directory/'metrics.json'),'sha256':sha(directory/'metrics.json'),'json_pointer':''},
                'input_bridge':bridge}
            results[scope+'/'+domain]={NAME:result}
            for p in (directory/'COMPLETE.json',directory/'config.json',directory/'metrics.json',OUT/'fit/COMPLETE.json',OUT/'fit/prior.json'):
                evidence[str(p)]=sha(p)
            v=metric['domains'][domain]
            lines.append(f"| {scope} | {domain} | {n} | {v['accuracy']:.6f} | {v['task_mean_macro_f1']:.6f} | {v['nll']:.6f} |")
    lines += ['', 'Full 206165 and matched 30000 are distinct cohorts. MovieLens original 10000 uses ten-rating-balanced '
        'sampling, with 2764 earlier cutoffs and 1962 original raw-history truncations; the prior intentionally '
        'ignores history. KuaiSAR matched 20000 uses GT-blind 2000/task UID-hash selection; this does not force '
        'exact preservation of label proportions in finite samples. '
        'Constant within-task expected predictions have undefined correlation (NA), not zero. '
        'No natural-population calibration, causal, closed-loop or significance claim is made.','']
    payload={'schema':REPORT_SCHEMA,'status':'PASS','alpha':1,'fit_scope':'train_only',
        'validation_or_test_labels_used_for_fitting':False,'results':results,'evidence_sha256':evidence,
        'source_sha256':sources()}
    stable(OUT/'report/results.json',payload)
    p=OUT/'report/report.md';text='\n'.join(lines)
    if p.exists():require(p.read_text()==text,'Prior report changed')
    else:p.write_text(text)
    marker={'schema':REPORT_SCHEMA,'status':'PASS','alpha':1,'fit_scope':'train_only',
        'files_sha256':{n:sha(OUT/'report'/n) for n in ('results.json','report.md')},
        'evidence_sha256':evidence,'appended_to_canonical':False}
    stable(OUT/'report/COMPLETE.json',marker)
    return marker


def build_plan():
    import run_campaign_v2 as scheduler
    stages=[];python=BASE/'envs/response/bin/python'
    def ready_pin(path):
        return {'path':str(path),'sha256':sha(path)}
    def stage(key,argv,deps,ready,complete):
        stages.append({'key':key,'resource':'cpu','argv':list(map(str,[python,'-B',OWN,*argv])),
            'workdir':str(ROOT),'env':{'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','PYTHONDONTWRITEBYTECODE':'1'},
            'max_retries':0,'dependencies':deps,
            'ready_files':[p if isinstance(p,dict) else str(p) for p in ready],
            'complete_files':list(map(str,complete))})
    stage('fit',['fit','--train',BASE/'runs/data/train','--out',OUT/'fit'],[],
        [ready_pin(BASE/'runs/data/train/READY.json')],[OUT/'fit/COMPLETE.json'])
    scores=[]
    for scope in COUNTS:
        for domain in EXPECTED_TRAIN:
            data=data_directory(scope,domain);dest=OUT/scope/domain;key=scope+'_'+domain
            stage('predict_'+key,['predict','--model',OUT/'fit','--inputs',data/'inputs.jsonl','--out',dest,
                '--scope',scope,'--domain',domain],['fit'],[ready_pin(data/'READY.json')],[dest/'COMPLETE.json'])
            stage('score_'+key,['score','--out',dest,'--labels',data/'labels.jsonl'],['predict_'+key],[],[dest/'metrics.json'])
            scores.append('score_'+key)
    stage('report',['report'],scores,[],[OUT/'report/COMPLETE.json'])
    plan={'schema':scheduler.SCHEMA,'gpu_ids':[0,3,6,7],'source_root':str(ROOT),'source_sha256':sources(),
        'stages':stages,'protocol':{'name':NAME,'alpha':1,'fit_scope':'train_only','train_rows':EXPECTED_TRAIN,
            'validation_or_test_labels_used_for_fitting':False,'scopes':COUNTS,'gpu_stages':0,
            'semantic_rule':'exact options,option_values,ordered per domain/task; changed order fails closed'}}
    scheduler.validate_plan(plan)
    return plan


def prepare():
    plan=build_plan();stable(PLAN,plan)
    result={'schema':NAME+'_prepared_v1','status':'PASS','plan_sha256':sha(PLAN),'n_stages':10,
        'gpu_started':False,'fitting_started':False,'source_sha256':sources()}
    stable(PLAN.with_suffix('.COMPLETE.json'),result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    f=sub.add_parser('fit');f.add_argument('--train',type=Path,required=True);f.add_argument('--out',type=Path,required=True)
    p=sub.add_parser('predict');p.add_argument('--model',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--domain',choices=tuple(EXPECTED_TRAIN),required=True)
    p.add_argument('--scope',choices=tuple(COUNTS),required=True)
    s=sub.add_parser('score');s.add_argument('--out',type=Path,required=True);s.add_argument('--labels',type=Path,required=True)
    sub.add_parser('report');sub.add_parser('prepare')
    args=parser.parse_args()
    if args.command=='fit':result=fit(args.train,args.out)
    elif args.command=='predict':result=predict(args.model,args.inputs,args.out,args.domain,COUNTS[args.scope][args.domain])
    elif args.command=='score':result=score(args.out,args.labels)
    elif args.command=='report':result=report()
    else:result=prepare()
    print(json.dumps({'status':result['status']},ensure_ascii=False))


if __name__=='__main__':main()
